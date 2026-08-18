#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
piper_teleop_tcp_pin_ik_scipy_FIXED_HW_HOME_LGRIP.py
(TCP -> Pinocchio/CasADi IK -> Piper JointCtrl + GripperCtrl)
最终丝滑，姿态正确版 + ✅Action Sender（发送 action 给 Recorder）

python piper_record_v0.py --root ./piper_dataset --hz 50 --can can0 --listen_action --action_port 9001

export REC_HOST=127.0.0.1
export REC_PORT=9001
python piper_teleop_tcp_ik_with_sender.py

"""

import socket
import threading
import time
import re
import os
import math
import json
import queue
import numpy as np

import casadi
import pinocchio as pin
from pinocchio import casadi as cpin
from pinocchio.visualize import MeshcatVisualizer
from scipy.spatial.transform import Rotation as R

from piper_sdk import C_PiperInterface_V2


# ===================== 用户需要改的参数 =====================
HOST = "0.0.0.0"
PORT = 8000

CTRL_HZ = 50
DT = 1.0 / CTRL_HZ

URDF_PATH = os.environ.get(
    "PIPER_URDF",
    os.path.join(os.path.dirname(__file__), "piper", "piper_description.urdf"),
)
URDF_PKG_DIR = os.path.dirname(os.path.dirname(URDF_PATH))

CAN_IFACE = os.environ.get("PIPER_CAN", "can0")

ENABLE_MESHCAT = False

# Gripper
GRIP_MIN_MM = 20.0
GRIP_MAX_MM = 100.0
GRIP_SPEED = 1000
GRIP_EPS_MM = 0.2
GRIP_SEND_HZ = 20.0
GRIP_SEND_DT = 1.0 / GRIP_SEND_HZ

# IK weights
WEIGHT_POS = 1.0
WEIGHT_ORI = 0.1

# joint safety step limit
MAX_STEP_DEG_PER_TICK = 3.0  # 5.0

# optional: keep only pitch
PITCH_ONLY = False

# RR / transform params
FIRST_MATRIX_RPY = (0.0, -1.57, 0.0)
SECOND_MATRIX_XYZ = (0.13, 0.0, 0.0)
ZERO_MATRIX_XYZ = (0.19, 0.0, 0.2)

# clutch source: True -> RGrip; False -> B
USE_RGRIP_CLUTCH = True

# ========== 启动回 home ==========
HOME_Q_DEG = [0.0, 20.0, -30.0, 0.0, 40.0, 0.0]   # 仅示例：你可改
HOME_MOVE_TIME_S = 2.0
HOME_SETTLE_S = 0.3

# Joint control mode flags
MOTION_VEL_ALL = 50
MOTION_MIT_FLAG = 0xAD
# ============================================================

# ===================== Action Sender (to Recorder) =====================
SEND_ACTION = True
REC_HOST = os.environ.get("REC_HOST", "127.0.0.1")
REC_PORT = int(os.environ.get("REC_PORT", "9001"))
ACTION_SEND_HZ = 50  # 建议=CTRL_HZ
ACTION_SEND_DT = 1.0 / ACTION_SEND_HZ


class ActionSender:
    """
    非阻塞、断线自动重连：控制线程只 enqueue，一条后台线程负责 socket send.
    每条消息 JSONL:
      {"t":..., "action":[dq1..dq6, grip_mm], "clutch":bool, "ik_ok":bool}
    """
    def __init__(self, host: str, port: int, max_queue: int = 2000):
        self.host = host
        self.port = int(port)
        self.q = queue.Queue(maxsize=max_queue)
        self.sock = None
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def _connect(self):
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(1.0)
            s.connect((self.host, self.port))
            s.settimeout(None)
            self.sock = s
            print(f"[ActionSender] connected to {self.host}:{self.port}")
        except Exception:
            self.sock = None

    def send(self, action7, clutch: bool, ik_ok: bool):
        """
        控制线程调用：尽量不阻塞。队列满则丢弃最旧数据（“最新优先”）。
        """
        if not self.running:
            return
        msg = {
            "t": time.time(),
            "action": [float(x) for x in action7],
            "clutch": bool(clutch),
            "ik_ok": bool(ik_ok),
        }
        line = (json.dumps(msg, ensure_ascii=False) + "\n").encode("utf-8")

        try:
            self.q.put_nowait(line)
        except queue.Full:
            try:
                _ = self.q.get_nowait()
                self.q.put_nowait(line)
            except Exception:
                pass

    def _loop(self):
        last_try = 0.0
        while self.running:
            if self.sock is None:
                now = time.time()
                if now - last_try > 1.0:
                    last_try = now
                    self._connect()
                time.sleep(0.01)
                continue

            try:
                line = self.q.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                self.sock.sendall(line)
            except Exception:
                try:
                    self.sock.close()
                except Exception:
                    pass
                self.sock = None

    def close(self):
        self.running = False
        try:
            self.th.join(timeout=1.0)
        except Exception:
            pass
        if self.sock:
            try:
                self.sock.close()
            except Exception:
                pass
        self.sock = None


PIPER_FACTOR = 57295.7795  # 1000*180/pi


def rad_to_piper_unit(rad: float) -> int:
    return int(round(rad * PIPER_FACTOR))


def mm_to_piper_unit(mm: float) -> int:
    return int(round(mm * 1000.0))


# ===================== 官方数学函数（保持一致） =====================
def matrix_to_xyzrpy(matrix):
    x = matrix[0, 3]
    y = matrix[1, 3]
    z = matrix[2, 3]
    roll = math.atan2(matrix[2, 1], matrix[2, 2])
    pitch = math.asin(-matrix[2, 0])
    yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    return [x, y, z, roll, pitch, yaw]


def create_transformation_matrix(x, y, z, roll, pitch, yaw):
    transformation_matrix = np.eye(4)
    A = np.cos(yaw)
    B = np.sin(yaw)
    C = np.cos(pitch)
    D = np.sin(pitch)
    E = np.cos(roll)
    F = np.sin(roll)
    DE = D * E
    DF = D * F
    transformation_matrix[0, 0] = A * C
    transformation_matrix[0, 1] = A * DF - B * E
    transformation_matrix[0, 2] = B * F + A * DE
    transformation_matrix[0, 3] = x
    transformation_matrix[1, 0] = B * C
    transformation_matrix[1, 1] = A * E + B * DF
    transformation_matrix[1, 2] = B * DE - A * F
    transformation_matrix[1, 3] = y
    transformation_matrix[2, 0] = -D
    transformation_matrix[2, 1] = C * F
    transformation_matrix[2, 2] = C * E
    transformation_matrix[2, 3] = z
    transformation_matrix[3, 0] = 0
    transformation_matrix[3, 1] = 0
    transformation_matrix[3, 2] = 0
    transformation_matrix[3, 3] = 1
    return transformation_matrix


def calc_pose_incre(base_pose, pose_data):
    begin_matrix = create_transformation_matrix(
        base_pose[0], base_pose[1], base_pose[2], base_pose[3], base_pose[4], base_pose[5]
    )
    zero_matrix = create_transformation_matrix(
        ZERO_MATRIX_XYZ[0], ZERO_MATRIX_XYZ[1], ZERO_MATRIX_XYZ[2], 0, 0, 0
    )
    end_matrix = create_transformation_matrix(
        pose_data[0], pose_data[1], pose_data[2], pose_data[3], pose_data[4], pose_data[5]
    )
    result_matrix = np.dot(zero_matrix, np.dot(np.linalg.inv(begin_matrix), end_matrix))
    xyzrpy = matrix_to_xyzrpy(result_matrix)
    return xyzrpy


# ===================== TCP 输入解析 =====================
VAL3_RE = re.compile(
    r"""
    (?P<tag>RPos)\s*:\s*
    \(\s*(?P<x>[-+]?[\d\.eE]+)\s*,\s*
       (?P<y>[-+]?[\d\.eE]+)\s*,\s*
       (?P<z>[-+]?[\d\.eE]+)\s*\)
""",
    re.VERBOSE,
)

VAL4_RE = re.compile(
    r"""
    (?P<tag>RQuat)\s*:\s*
    \(\s*(?P<x>[-+]?[\d\.eE]+)\s*,\s*
       (?P<y>[-+]?[\d\.eE]+)\s*,\s*
       (?P<z>[-+]?[\d\.eE]+)\s*,\s*
       (?P<w>[-+]?[\d\.eE]+)\s*\)
""",
    re.VERBOSE,
)


def _parse_tf(v: str) -> bool:
    v = v.strip().lower()
    return v in ("t", "true", "1", "yes", "y")


class Shared:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True

        self.rpos = None
        self.rquat = None

        self.A = False
        self.B = False

        self.RGrip = False   # 右手 grip：clutch
        self.LGrip = False   # 左手 grip：重标定 base_RR

        self.RTrig = 0.0
        self.exit_cmd = False


shared = Shared()


def parse_line(line: str):
    line = line.strip()
    if not line:
        return

    ll = line.lower()
    if ll.startswith("exit="):
        with shared.lock:
            shared.exit_cmd = _parse_tf(ll.split("=", 1)[1])
        return
    if ll.startswith("a="):
        with shared.lock:
            shared.A = _parse_tf(ll.split("=", 1)[1])
        return
    if ll.startswith("b="):
        with shared.lock:
            shared.B = _parse_tf(ll.split("=", 1)[1])
        return

    # 连续包：key=value;key=value;...
    if ";" in line:
        parts = [p for p in line.split(";") if p]
        for p in parts:
            if "=" not in p:
                continue
            k, v = p.split("=", 1)
            k = k.strip()
            v = v.strip()

            if k == "RTrig":
                try:
                    t = float(v)
                    t = float(np.clip(t, 0.0, 1.0))
                    with shared.lock:
                        shared.RTrig = t
                except Exception:
                    pass

            elif k == "RGrip":
                with shared.lock:
                    shared.RGrip = _parse_tf(v)

            elif k == "LGrip":
                with shared.lock:
                    shared.LGrip = _parse_tf(v)

            elif k == "a":
                with shared.lock:
                    shared.A = _parse_tf(v)
            elif k == "b":
                with shared.lock:
                    shared.B = _parse_tf(v)
            elif k == "EXIT":
                with shared.lock:
                    shared.exit_cmd = _parse_tf(v)

    # 位姿字段：RPos / RQuat
    rpos = None
    rquat = None
    for m in VAL3_RE.finditer(line):
        rpos = (float(m.group("x")), float(m.group("y")), float(m.group("z")))
    for m in VAL4_RE.finditer(line):
        rquat = (float(m.group("x")), float(m.group("y")), float(m.group("z")), float(m.group("w")))

    with shared.lock:
        if rpos is not None:
            shared.rpos = rpos
        if rquat is not None:
            shared.rquat = rquat


def client_thread(conn: socket.socket, addr):
    try:
        with conn:
            buf = b""
            while shared.running:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    s = line.decode("ascii", errors="ignore").strip()
                    if s:
                        parse_line(s)
    except Exception:
        pass


def tcp_server_thread():
    print(f"[TCP] Listening on {HOST}:{PORT}")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(8)
    srv.settimeout(1.0)
    while shared.running:
        try:
            conn, addr = srv.accept()
            print(f"[TCP] Client connected: {addr}")
            threading.Thread(target=client_thread, args=(conn, addr), daemon=True).start()
        except socket.timeout:
            continue
        except Exception:
            break
    try:
        srv.close()
    except Exception:
        pass
    print("[TCP] Server stopped.")


# ===================== IK（去 ROS 化） =====================
class ArmIK:
    def __init__(self, urdf_path: str, package_dirs: str, enable_meshcat: bool = False):
        np.set_printoptions(precision=5, suppress=True, linewidth=200)

        if not os.path.isfile(urdf_path):
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        self.robot = pin.RobotWrapper.BuildFromURDF(urdf_path, package_dirs=package_dirs)

        self.joints_to_lock = ["joint7", "joint8"]
        self.reduced_robot = self.robot.buildReducedRobot(
            list_of_joints_to_lock=self.joints_to_lock,
            reference_configuration=np.array([0] * self.robot.model.nq),
        )

        first_matrix = create_transformation_matrix(
            0, 0, 0, FIRST_MATRIX_RPY[0], FIRST_MATRIX_RPY[1], FIRST_MATRIX_RPY[2]
        )
        second_matrix = create_transformation_matrix(
            SECOND_MATRIX_XYZ[0], SECOND_MATRIX_XYZ[1], SECOND_MATRIX_XYZ[2], 0, 0, 0
        )
        self.last_matrix = np.dot(first_matrix, second_matrix)

        rot = R.from_matrix(self.last_matrix[:3, :3])
        q_xyzw = rot.as_quat()  # [x,y,z,w]
        self.reduced_robot.model.addFrame(
            pin.Frame(
                "ee",
                self.reduced_robot.model.getJointId("joint6"),
                pin.SE3(
                    pin.Quaternion(q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]),
                    np.array([self.last_matrix[0, 3], self.last_matrix[1, 3], self.last_matrix[2, 3]]),
                ),
                pin.FrameType.OP_FRAME,
            )
        )

        self.init_data = np.zeros(self.reduced_robot.model.nq)
        self.history_data = np.zeros(self.reduced_robot.model.nq)

        self.enable_meshcat = enable_meshcat
        if self.enable_meshcat:
            self.vis = MeshcatVisualizer(
                self.reduced_robot.model, self.reduced_robot.collision_model, self.reduced_robot.visual_model
            )
            self.vis.initViewer(open=True)
            self.vis.loadViewerModel("pinocchio")
            self.vis.display(pin.neutral(self.reduced_robot.model))

        self.cmodel = cpin.Model(self.reduced_robot.model)
        self.cdata = self.cmodel.createData()
        self.cq = casadi.SX.sym("q", self.reduced_robot.model.nq, 1)
        self.cTf = casadi.SX.sym("tf", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)

        self.ee_fid = self.reduced_robot.model.getFrameId("ee")
        self.error = casadi.Function(
            "error",
            [self.cq, self.cTf],
            [casadi.vertcat(cpin.log6(self.cdata.oMf[self.ee_fid].inverse() * cpin.SE3(self.cTf)).vector)],
        )

        self.opti = casadi.Opti()
        self.var_q = self.opti.variable(self.reduced_robot.model.nq)
        self.param_tf = self.opti.parameter(4, 4)

        err = self.error(self.var_q, self.param_tf)
        pos_err = err[:3]
        ori_err = err[3:]

        total = casadi.sumsqr(WEIGHT_POS * pos_err) + casadi.sumsqr(WEIGHT_ORI * ori_err)
        reg = casadi.sumsqr(self.var_q)

        self.opti.subject_to(
            self.opti.bounded(
                self.reduced_robot.model.lowerPositionLimit,
                self.var_q,
                self.reduced_robot.model.upperPositionLimit,
            )
        )
        self.opti.minimize(20 * total + 0.01 * reg)

        opts = {"ipopt": {"print_level": 0, "max_iter": 50, "tol": 1e-4}, "print_time": False}
        self.opti.solver("ipopt", opts)

        self.joint_lo = np.array(self.reduced_robot.model.lowerPositionLimit[:6], dtype=float)
        self.joint_hi = np.array(self.reduced_robot.model.upperPositionLimit[:6], dtype=float)

    def ik(self, target_T_4x4: np.ndarray, motorstate6=None):
        if motorstate6 is not None:
            self.init_data[:6] = motorstate6

        self.opti.set_initial(self.var_q, self.init_data)
        self.opti.set_value(self.param_tf, target_T_4x4)

        try:
            self.opti.solve_limited()
            sol_q = np.array(self.opti.value(self.var_q), dtype=float).reshape(-1)

            max_diff = float(np.max(np.abs(self.history_data - sol_q)))
            self.init_data = sol_q.copy()
            if max_diff > (30.0 / 180.0 * math.pi):
                self.init_data = np.zeros(self.reduced_robot.model.nq)

            self.history_data = sol_q.copy()

            q6 = sol_q[:6].copy()
            q6 = np.minimum(np.maximum(q6, self.joint_lo), self.joint_hi)
            return q6, True
        except Exception as e:
            print(f"[IK] Failed: {e}")
            return None, False


# ===================== Piper 控制（已验证可动） =====================
class PiperHW:
    def __init__(self, can_iface: str):
        self.piper = C_PiperInterface_V2(can_iface)
        self.piper.ConnectPort()

        print("[Robot] Enabling...")
        while not self.piper.EnablePiper():
            time.sleep(0.01)
        print("[Robot] Enabled.")

        self._vel_all = int(MOTION_VEL_ALL)
        self._mit_flag = int(MOTION_MIT_FLAG)
        self._ensure_joint_mode()

        self.last_grip_mm = None
        self.last_grip_send_t = 0.0
        self.last_q_cmd = None  # rad

    def _ensure_joint_mode(self):
        try:
            self.piper.MotionCtrl_2(0x01, 0x01, int(self._vel_all), int(self._mit_flag))
        except Exception as e:
            print(f"[Robot] MotionCtrl_2 failed: {e}")

    def init_gripper_open(self):
        self.piper.GripperCtrl(mm_to_piper_unit(GRIP_MAX_MM), GRIP_SPEED, 0x02, 0)
        time.sleep(0.5)
        self.piper.GripperCtrl(mm_to_piper_unit(GRIP_MAX_MM), GRIP_SPEED, 0x01, 0)
        time.sleep(0.8)

    def send_gripper_mm(self, mm: float):
        now = time.time()
        need = False
        if self.last_grip_mm is None:
            need = True
        elif abs(mm - self.last_grip_mm) > GRIP_EPS_MM:
            need = True
        elif now - self.last_grip_send_t > GRIP_SEND_DT:
            need = True

        if need:
            self.piper.GripperCtrl(mm_to_piper_unit(mm), GRIP_SPEED, 0x01, 0)
            self.last_grip_mm = mm
            self.last_grip_send_t = now

    def send_joint_rad(self, q6_rad: np.ndarray) -> np.ndarray:
        """
        发送关节并返回本 tick 实际下发的 dq_cmd（rad）
        """
        if self.last_q_cmd is None:
            q_prev = q6_rad.copy()
            q_safe = q6_rad.copy()
        else:
            q_prev = self.last_q_cmd.copy()
            dq = q6_rad - self.last_q_cmd
            max_step = math.radians(MAX_STEP_DEG_PER_TICK)
            dq = np.clip(dq, -max_step, +max_step)
            q_safe = self.last_q_cmd + dq

        units = [rad_to_piper_unit(float(r)) for r in q_safe.tolist()]
        self._ensure_joint_mode()
        self.piper.JointCtrl(units[0], units[1], units[2], units[3], units[4], units[5])
        self._ensure_joint_mode()

        self.last_q_cmd = q_safe.copy()
        dq_cmd = (q_safe - q_prev).astype(float)
        return dq_cmd

    def goto_joint_deg(self, q_deg, move_time_s=2.0):
        q_deg = np.array(q_deg, dtype=float).reshape(6)
        q_rad = np.deg2rad(q_deg)

        steps = max(1, int(move_time_s * CTRL_HZ))
        q0 = self.last_q_cmd.copy() if self.last_q_cmd is not None else np.zeros(6, dtype=float)

        for i in range(steps):
            a = (i + 1) / steps
            q_tgt = (1 - a) * q0 + a * q_rad
            _ = self.send_joint_rad(q_tgt)
            time.sleep(DT)


# ===================== 主循环 =====================
def main():
    print(f"[Config] URDF_PATH={URDF_PATH}")
    print(f"[Config] CAN_IFACE={CAN_IFACE}")
    print(f"[Config] CTRL_HZ={CTRL_HZ}, PITCH_ONLY={PITCH_ONLY}, Meshcat={ENABLE_MESHCAT}")
    print(f"[Control] CLUTCH = {'RGrip hold-to-move' if USE_RGRIP_CLUTCH else 'B hold-to-move'}")
    print(f"[Control] Rebase = LGrip rising-edge (替代 A)")
    print(f"[Init] HOME_Q_DEG = {HOME_Q_DEG}")
    if SEND_ACTION:
        print(f"[ActionSender] ENABLED -> {REC_HOST}:{REC_PORT}")

    threading.Thread(target=tcp_server_thread, daemon=True).start()

    ik = ArmIK(URDF_PATH, URDF_PKG_DIR, enable_meshcat=ENABLE_MESHCAT)
    hw = PiperHW(CAN_IFACE)

    sender = None
    last_send_t = 0.0
    if SEND_ACTION:
        sender = ActionSender(REC_HOST, REC_PORT)

    # 夹爪先张开
    hw.init_gripper_open()

    # 启动后回 home
    print("[Init] Moving to HOME...")
    hw.goto_joint_deg(HOME_Q_DEG, move_time_s=HOME_MOVE_TIME_S)
    time.sleep(HOME_SETTLE_S)
    print("[Init] HOME reached.")

    base_RR = [ZERO_MATRIX_XYZ[0], ZERO_MATRIX_XYZ[1], ZERO_MATRIX_XYZ[2], 0.0, 0.0, 0.0]

    prevLGrip = False
    last_print = 0.0
    PRINT_DT = 0.2

    try:
        while shared.running:
            t0 = time.time()

            with shared.lock:
                exit_cmd = shared.exit_cmd
                A = shared.A
                B = shared.B
                RGrip = shared.RGrip
                LGrip = shared.LGrip
                rpos = shared.rpos
                rquat = shared.rquat
                rtrig = float(shared.RTrig)

            if exit_cmd:
                break

            # gripper
            grip_mm = GRIP_MIN_MM + (1.0 - rtrig) * (GRIP_MAX_MM - GRIP_MIN_MM)
            grip_mm = float(np.clip(grip_mm, GRIP_MIN_MM, GRIP_MAX_MM))
            hw.send_gripper_mm(grip_mm)

            if rpos is None or rquat is None:
                time.sleep(DT)
                continue

            # --- position Unity -> Robot ---
            x_u, y_u, z_u = rpos
            x = -y_u
            y = -x_u
            z = z_u

            # --- orientation Unity -> Robot ---
            qx, qy, qz, qw = rquat
            R_u = R.from_quat([qx, qy, qz, qw]).as_matrix()

            M = np.array([
                [0.0, 0.0, 1.0],
                [-1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ], dtype=float)

            R_r = M @ R_u @ M.T
            roll, pitch, yaw = R.from_matrix(R_r).as_euler("xyz", degrees=False)

            RR = [x, y, z, roll, pitch, yaw]

            # LGrip rising edge -> rebase
            if LGrip and (not prevLGrip):
                base_RR = RR.copy()
                print("[LGrip EDGE] base_RR updated")
            prevLGrip = LGrip

            RR_inc = calc_pose_incre(base_RR, RR)

            if PITCH_ONLY:
                RR_inc[3] = 0.0
                RR_inc[5] = 0.0

            q_xyzw = R.from_euler("xyz", [RR_inc[3], RR_inc[4], RR_inc[5]], degrees=False).as_quat()
            target = pin.SE3(
                pin.Quaternion(q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]),
                np.array([RR_inc[0], RR_inc[1], RR_inc[2]], dtype=float),
            )

            q6, ok = ik.ik(target.homogeneous)

            # clutch gate
            clutch = (RGrip if USE_RGRIP_CLUTCH else B)

            dq_cmd = np.zeros(6, dtype=float)
            if clutch and ok and q6 is not None:
                dq_cmd = hw.send_joint_rad(q6)

            # send action to recorder
            if sender is not None:
                now2 = time.time()
                if now2 - last_send_t >= ACTION_SEND_DT:
                    action7 = np.concatenate([dq_cmd.reshape(6), np.array([grip_mm], dtype=float)], axis=0)
                    sender.send(action7, clutch=clutch, ik_ok=ok)
                    last_send_t = now2

            now = time.time()
            if now - last_print > PRINT_DT:
                deg = np.degrees(q6) if (q6 is not None) else None
                print(
                    f"[CLUTCH={'1' if clutch else '0'} RGrip={'1' if RGrip else '0'} "
                    f"LGrip={'1' if LGrip else '0'} B={'1' if B else '0'} A={'1' if A else '0'}] "
                    f"RRinc xyz=({RR_inc[0]:+.3f},{RR_inc[1]:+.3f},{RR_inc[2]:+.3f}) "
                    f"rpy(deg)=({math.degrees(RR_inc[3]):+.1f},{math.degrees(RR_inc[4]):+.1f},{math.degrees(RR_inc[5]):+.1f}) "
                    f"| grip={grip_mm:.1f}mm "
                    f"| IK={'OK' if ok else 'FAIL'} "
                    + (f"| q(deg)={np.array2string(deg, precision=1)}" if deg is not None else "")
                )
                last_print = now

            dt_sleep = DT - (time.time() - t0)
            if dt_sleep > 0:
                time.sleep(dt_sleep)

    finally:
        shared.running = False
        if sender is not None:
            sender.close()
        print("[Main] Exit.")


if __name__ == "__main__":
    main()
