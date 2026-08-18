#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可用
piper_teleop_tcp_pin_ik_scipy_FIXED_HW.py
(TCP -> Pinocchio/CasADi IK -> Piper JointCtrl + GripperCtrl)

你原来的控制逻辑保持不变，只“改控制接口/下发方式”，让真机能动起来：
✅ 关键修复点：
1) 进入“关节控制模式”：MotionCtrl_2(0x01, 0x01, vel, 0xAD)
2) 下发 JointCtrl 前后都刷一次 MotionCtrl_2（官方 ROS 节点就是这么干的）
3) 仍然用 C_PiperInterface_V2（不依赖 ROS）
"""

import socket
import threading
import time
import re
import os
import math
import numpy as np

import casadi
import meshcat.geometry as mg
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

GRIP_MIN_MM = 20.0
GRIP_MAX_MM = 100.0
GRIP_SPEED = 1000
GRIP_EPS_MM = 0.2
GRIP_SEND_HZ = 20.0
GRIP_SEND_DT = 1.0 / GRIP_SEND_HZ

WEIGHT_POS = 1.0
WEIGHT_ORI = 0.1

MAX_STEP_DEG_PER_TICK = 5.0

PITCH_ONLY = False

FIRST_MATRIX_RPY = (0.0, -1.57, 0.0)
SECOND_MATRIX_XYZ = (0.13, 0.0, 0.0)

ZERO_MATRIX_XYZ = (0.19, 0.0, 0.2)

# ✅ 是否优先使用 RGrip 作为离合器（推荐 True）
USE_RGRIP_CLUTCH = True
# ============================================================

PIPER_FACTOR = 57295.7795  # 1000*180/pi


def rad_to_piper_unit(rad: float) -> int:
    return int(round(rad * PIPER_FACTOR))


def mm_to_piper_unit(mm: float) -> int:
    return int(round(mm * 1000.0))


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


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
        self.RGrip = False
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
                except:
                    pass
            elif k == "RGrip":
                with shared.lock:
                    shared.RGrip = _parse_tf(v)
            elif k == "a":
                with shared.lock:
                    shared.A = _parse_tf(v)
            elif k == "b":
                with shared.lock:
                    shared.B = _parse_tf(v)
            elif k == "EXIT":
                with shared.lock:
                    shared.exit_cmd = _parse_tf(v)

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
    except:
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
        except:
            break
    try:
        srv.close()
    except:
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

        self.geom_model = pin.buildGeomFromUrdf(self.robot.model, urdf_path, pin.GeometryType.COLLISION)
        for i in range(4, 9):
            for j in range(0, 3):
                self.geom_model.addCollisionPair(pin.CollisionPair(i, j))
        self.geometry_data = pin.GeometryData(self.geom_model)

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


# ===================== Piper 控制（这里是关键修复） =====================
class PiperHW:
    def __init__(self, can_iface: str):
        self.piper = C_PiperInterface_V2(can_iface)
        self.piper.ConnectPort()

        print("[Robot] Enabling...")
        while not self.piper.EnablePiper():
            time.sleep(0.01)
        print("[Robot] Enabled.")

        # ✅ 关键：切到“关节控制模式”（和官方 ROS 一致）
        # MotionCtrl_2(mode1, mode2, vel_all, 0xAD)
        # - mode1=0x01 使能运动
        # - mode2=0x01 关节控制
        # - 0xAD：官方节点一直带着（你如果不想 MIT，也可以改 0）
        self._vel_all = 50
        self._mit_flag = 0xAD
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

    def send_joint_rad(self, q6_rad: np.ndarray):
        # 1) 限制单步，避免大跳
        if self.last_q_cmd is None:
            q_safe = q6_rad.copy()
        else:
            dq = q6_rad - self.last_q_cmd
            max_step = math.radians(MAX_STEP_DEG_PER_TICK)
            dq = np.clip(dq, -max_step, +max_step)
            q_safe = self.last_q_cmd + dq

        units = [rad_to_piper_unit(float(r)) for r in q_safe.tolist()]

        # 2) ✅ 关键：每次下发关节前后都刷 MotionCtrl_2（官方 ROS 就这么写）
        self._ensure_joint_mode()
        self.piper.JointCtrl(units[0], units[1], units[2], units[3], units[4], units[5])
        self._ensure_joint_mode()

        self.last_q_cmd = q_safe.copy()


# ===================== 主循环 =====================
def main():
    print(f"[Config] URDF_PATH={URDF_PATH}")
    print(f"[Config] CAN_IFACE={CAN_IFACE}")
    print(f"[Config] CTRL_HZ={CTRL_HZ}, PITCH_ONLY={PITCH_ONLY}, Meshcat={ENABLE_MESHCAT}")
    print(f"[Control] CLUTCH = {'RGrip (Right Grip hold-to-move)' if USE_RGRIP_CLUTCH else 'B (Right B hold-to-move)'}")

    threading.Thread(target=tcp_server_thread, daemon=True).start()

    ik = ArmIK(URDF_PATH, URDF_PKG_DIR, enable_meshcat=ENABLE_MESHCAT)
    hw = PiperHW(CAN_IFACE)
    hw.init_gripper_open()

    base_RR = [ZERO_MATRIX_XYZ[0], ZERO_MATRIX_XYZ[1], ZERO_MATRIX_XYZ[2], 0.0, 0.0, 0.0]

    prevA = False

    last_print = 0.0
    PRINT_DT = 0.2

    while shared.running:
        t0 = time.time()

        with shared.lock:
            exit_cmd = shared.exit_cmd
            A = shared.A
            B = shared.B
            RGrip = shared.RGrip
            rpos = shared.rpos
            rquat = shared.rquat
            rtrig = float(shared.RTrig)

        if exit_cmd:
            break

        grip_mm = GRIP_MIN_MM + (1.0 - rtrig) * (GRIP_MAX_MM - GRIP_MIN_MM)
        grip_mm = float(np.clip(grip_mm, GRIP_MIN_MM, GRIP_MAX_MM))
        hw.send_gripper_mm(grip_mm)

        if rpos is None or rquat is None:
            time.sleep(DT)
            continue

        # x, y, z = rpos
        # --- 坐标轴修正：解决“左右->前后、前后->左右” ---
        x_u, y_u, z_u = rpos
        x = z_u
        y = y_u
        z = x_u

        qx, qy, qz, qw = rquat
 
        # 如需 Unity->Robot 坐标变换，就在这里改 x/y/z 或四元数轴
        roll, pitch, yaw = R.from_quat([qx, qy, qz, qw]).as_euler("xyz", degrees=False)
        RR = [x, y, z, roll, pitch, yaw]

        if A and (not prevA):
            base_RR = RR.copy()
            print("[A EDGE] base_RR updated")
        prevA = A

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

        clutch = (RGrip if USE_RGRIP_CLUTCH else B)

        if clutch and ok and q6 is not None:
            hw.send_joint_rad(q6)

        now = time.time()
        if now - last_print > PRINT_DT:
            deg = np.degrees(q6) if (q6 is not None) else None
            print(
                f"[CLUTCH={'1' if clutch else '0'} RGrip={'1' if RGrip else '0'} B={'1' if B else '0'} A={'1' if A else '0'}] "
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

    shared.running = False
    print("[Main] Exit.")


if __name__ == "__main__":
    main()
