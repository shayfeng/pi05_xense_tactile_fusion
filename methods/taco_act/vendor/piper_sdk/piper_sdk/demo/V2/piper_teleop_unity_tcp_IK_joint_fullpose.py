#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
piper_teleop_unity_tcp_IK_DLS.py

IK -> JointCtrl 遥操作（不依赖 pinocchio/URDF mesh）
- TCP 协议与之前一致：RPos/RRot/RGrip/RTrig + a/b/PauseL/EXIT + LJoy/RJoy
- 右手 Grip: clutch（按住才跟随；松开冻结）
- 右手 Trigger: 0=全开，1=全闭（按你的习惯）
- 末端姿态：手柄旋转会影响末端 rpy（通过 IK 求解）
- 控制方式：数值 IK（Damped Least Squares），用你提供的 DH-FK 做雅可比数值差分

依赖：
pip install numpy

注意：
- JointCtrl 的单位是 0.001 度（mdeg），来自 V2 接口文档。:contentReference[oaicite:1]{index=1}
- GripperCtrl 单位在官方文档写的是 0.001 度，但你之前用“um 行程”也能用；
  这里保持你之前“MAX_STROKE=100000(=100mm->100000um)”那套写法不动（最少改动）。
"""

import socket
import threading
import time
import re
import math
import numpy as np
from piper_sdk import *

# ================= 配置参数 =================
HOST = "0.0.0.0"
PORT = 8000

CTRL_HZ = 50
DT = 1.0 / CTRL_HZ

# --- VR -> Robot 映射（和你旧映射一致）---
VR_SCALE = 1.5

# --- 机械臂速度百分比（ModeCtrl / MotionCtrl_2 取决于你 SDK 版本，下面用 ModeCtrl）---
MOVE_SPD_RATE = 50

# --- 机械臂安全范围 (mm) ---
LIMIT_X = [50, 450]
LIMIT_Y = [-250, 250]
LIMIT_Z = [100, 350]

# --- 末端姿态限位（deg，按你实际调）---
LIMIT_RX = [-180.0, 180.0]
LIMIT_RY = [0.0, 150.0]
LIMIT_RZ = [-180.0, 180.0]

# --- 夹爪（保持你之前的“行程 um”用法：0=闭合, MAX_STROKE=全开）---
MAX_STROKE = 100000      # um (100mm -> 100000)
GRIPPER_EFFORT = 1000
GRIPPER_STEP_MM = 1.0

# --- 摇杆微调 ---
JOY_DEADZONE = 0.10
JOY_POS_SPEED_MM_S = 60.0
JOY_ROT_SPEED_DEG_S = 45.0

# --- IK 数值求解参数 ---
IK_MAX_ITERS = 15
IK_POS_EPS_MM = 0.5
IK_ROT_EPS_DEG = 1.0
IK_LAMBDA = 0.15           # 阻尼
IK_STEP_SCALE = 0.8        # 步长缩放
JAC_EPS = 1e-4             # 数值差分步长（rad）

# 旋转误差与位置误差的权重（把 deg 映射到“相当于 mm”）
ROT_DEG_TO_MM = 2.0        # 1deg 约当 2mm（你可调：大=更重视姿态）

# --- 关节限位（rad，来自官方文档表格）:contentReference[oaicite:2]{index=2} ---
JLIM = np.array([
    [-2.6179,  2.6179],   # j1
    [ 0.0,     3.14  ],   # j2
    [-2.967,   0.0   ],   # j3
    [-1.745,   1.745 ],   # j4
    [-1.22,    1.22  ],   # j5
    [-2.09439, 2.09439],  # j6
], dtype=float)

# --- 打印限频 ---
PRINT_HZ = 10.0
PRINT_DT = 1.0 / PRINT_HZ


# ================= 全局状态共享 =================
class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True

        self.r_pos = None          # [x,y,z] meters
        self.r_rot = None          # [x,y,z] degrees (0~360)
        self.r_grip = False        # RGrip=T/F
        self.r_trig = 0.0          # RTrig=0~1

        self.l_joy = (0.0, 0.0)    # LJoy=(x,y)
        self.r_joy = (0.0, 0.0)    # RJoy=(x,y)

        self.exit_cmd = False
        self.pause_toggle = False
        self.a_event = False
        self.b_event = False

shared = SharedState()

# ================= 正则：位姿与摇杆 =================
VAL_RE = re.compile(r"""
    (?P<tag>LPos|RPos|LRot|RRot)\s*:\s*
    \(\s*(?P<x>[-+]?[\d\.eE]+)\s*,\s*
       (?P<y>[-+]?[\d\.eE]+)\s*,\s*
       (?P<z>[-+]?[\d\.eE]+)\s*\)
""", re.VERBOSE)

JOY_RE = re.compile(r"""
    (?P<tag>LJoy|RJoy)\s*=\s*
    \(\s*(?P<x>[-+]?[\d\.eE]+)\s*,\s*
       (?P<y>[-+]?[\d\.eE]+)\s*\)
""", re.VERBOSE)


# ================= 工具函数 =================
def deadzone(v: float, dz: float = JOY_DEADZONE) -> float:
    return 0.0 if abs(v) < dz else v

def wrap_deg(d):
    """wrap to [-180, 180)"""
    d = (d + 180.0) % 360.0 - 180.0
    return d

def angle_diff(curr: float, start: float) -> float:
    """Unity 欧拉角 0~360 跳变 -> 返回 -180~180 的差值"""
    return wrap_deg(curr - start)

def clamp_pose(x, y, z, rx, ry, rz):
    x = float(np.clip(x, LIMIT_X[0], LIMIT_X[1]))
    y = float(np.clip(y, LIMIT_Y[0], LIMIT_Y[1]))
    z = float(np.clip(z, LIMIT_Z[0], LIMIT_Z[1]))
    rx = float(np.clip(rx, LIMIT_RX[0], LIMIT_RX[1]))
    ry = float(np.clip(ry, LIMIT_RY[0], LIMIT_RY[1]))
    rz = float(np.clip(rz, LIMIT_RZ[0], LIMIT_RZ[1]))
    return x, y, z, rx, ry, rz

def clamp_joints(q):
    q = np.asarray(q, dtype=float)
    for i in range(6):
        q[i] = float(np.clip(q[i], JLIM[i,0], JLIM[i,1]))
    return q

def rad2mdeg(rad):
    # JointCtrl 参数单位：0.001 deg（mdeg）:contentReference[oaicite:3]{index=3}
    return int(np.degrees(rad) * 1000.0)

def init_gripper_max_open(piper: C_PiperInterface_V2):
    # 按你原来逻辑：先清错复位，再 enable 并最大张开
    piper.GripperCtrl(int(MAX_STROKE), GRIPPER_EFFORT, 0x02, 0)
    time.sleep(0.4)
    piper.GripperCtrl(int(MAX_STROKE), GRIPPER_EFFORT, 0x01, 0)
    time.sleep(0.8)

def map_vr_to_robot_mm(vr_pos_m, vr_ref_pos_m, robot_ref_xyz_mm):
    """
    VR: X右 Y上 Z前 (m)
    Robot: X前 Y左 Z上 (mm) —— 你旧映射
    """
    dx = (vr_pos_m[0] - vr_ref_pos_m[0]) * VR_SCALE
    dy = (vr_pos_m[1] - vr_ref_pos_m[1]) * VR_SCALE
    dz = (vr_pos_m[2] - vr_ref_pos_m[2]) * VR_SCALE

    base_x, base_y, base_z = robot_ref_xyz_mm

    tx = base_x + dz * 1000.0
    ty = base_y - dx * 1000.0
    tz = base_z + dy * 1000.0
    tx = float(np.clip(tx, LIMIT_X[0], LIMIT_X[1]))
    ty = float(np.clip(ty, LIMIT_Y[0], LIMIT_Y[1]))
    tz = float(np.clip(tz, LIMIT_Z[0], LIMIT_Z[1]))
    return tx, ty, tz


# ================= 解析一行数据 =================
def parse_line(line: str):
    line = line.strip()
    if not line:
        return
    line_l = line.lower()

    if line_l.startswith("exit="):
        v = line_l.split("=", 1)[1].strip()
        with shared.lock:
            shared.exit_cmd = (v == "t")
        return

    if line_l.startswith("pausel="):
        v = line_l.split("=", 1)[1].strip()
        if v == "t":
            with shared.lock:
                shared.pause_toggle = True
        return

    if line_l.startswith("a="):
        v = line_l.split("=", 1)[1].strip()
        if v == "t":
            with shared.lock:
                shared.a_event = True
        return

    if line_l.startswith("b="):
        v = line_l.split("=", 1)[1].strip()
        if v == "t":
            with shared.lock:
                shared.b_event = True
        return

    parts = [p for p in line.split(";") if p]
    local_rgrip = None
    local_rtrig = None
    local_ljoy = None
    local_rjoy = None

    for p in parts:
        if "=" not in p:
            continue
        k, v = p.split("=", 1)
        k = k.strip()
        v = v.strip()

        if k == "RGrip":
            local_rgrip = (v == "T")
        elif k == "RTrig":
            try:
                local_rtrig = float(np.clip(float(v), 0.0, 1.0))
            except:
                pass

    for m in JOY_RE.finditer(line):
        tag = m.group("tag")
        try:
            x = float(m.group("x"))
            y = float(m.group("y"))
        except:
            continue
        x = float(np.clip(x, -1.0, 1.0))
        y = float(np.clip(y, -1.0, 1.0))
        if tag == "LJoy":
            local_ljoy = (x, y)
        elif tag == "RJoy":
            local_rjoy = (x, y)

    local_rpos = None
    local_rrot = None
    for m in VAL_RE.finditer(line):
        tag = m.group("tag")
        try:
            x = float(m.group("x"))
            y = float(m.group("y"))
            z = float(m.group("z"))
        except:
            continue
        if tag == "RPos":
            local_rpos = [x, y, z]
        elif tag == "RRot":
            local_rrot = [x, y, z]

    with shared.lock:
        if local_rgrip is not None:
            shared.r_grip = local_rgrip
        if local_rtrig is not None:
            shared.r_trig = local_rtrig
        if local_ljoy is not None:
            shared.l_joy = local_ljoy
        if local_rjoy is not None:
            shared.r_joy = local_rjoy
        if local_rpos is not None:
            shared.r_pos = local_rpos
        if local_rrot is not None:
            shared.r_rot = local_rrot


# ================= TCP 服务器 =================
def client_thread(conn, addr):
    try:
        with conn:
            data = b""
            while shared.running:
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
                while b"\n" in data:
                    line, data = data.split(b"\n", 1)
                    s = line.decode("ascii", errors="ignore").strip()
                    if s:
                        parse_line(s)
    except:
        pass

def tcp_server_thread():
    print(f"[Network] Listening on {HOST}:{PORT}")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(32)
    srv.settimeout(1.0)

    while shared.running:
        try:
            conn, addr = srv.accept()
            threading.Thread(target=client_thread, args=(conn, addr), daemon=True).start()
        except socket.timeout:
            continue
        except:
            break

    try:
        srv.close()
    except:
        pass
    print("[Network] Server stopped.")


# ================= 你的 FK（按你贴的类，略做整理可直接用） =================
class C_PiperForwardKinematics:
    def __init__(self, dh_is_offset: int = 0x01):
        self.RADIAN = 180 / math.pi
        self.PI = math.pi

        self._a     = [0, 0, 285.03, -21.98, 0, 0]
        self._alpha = [0, -self.PI/2, 0, self.PI/2, -self.PI/2, self.PI/2]
        self._theta = [0, -self.PI*174.22/180, -100.78/180*self.PI, 0, 0, 0]
        self._d     = [123, 0, 0, 250.75, 0, 91]
        self.init_pos = [55.0, 0.0, 205.0, 0.0, 85.0, 0.0]  # xyz-mm, rpy-deg

        if dh_is_offset == 0x01:
            self._theta = [0, -self.PI*172.22/180, -102.78/180*self.PI, 0, 0, 0]
            self.init_pos = [56.128, 0.0, 213.266, 0.0, 85.0, 0.0]

    def __MatMultiply(self, A, B, m, l, n):
        out = [0.0] * (m*n)
        for i in range(m):
            for j in range(n):
                s = 0.0
                for k in range(l):
                    s += A[l*i+k] * B[n*k+j]
                out[n*i+j] = s
        return out

    def __LinkT(self, alpha, a, theta, d):
        calpha = math.cos(alpha); salpha = math.sin(alpha)
        ctheta = math.cos(theta); stheta = math.sin(theta)

        T = [0.0]*16
        T[0] = ctheta;   T[1] = -stheta;  T[2] = 0;   T[3] = a
        T[4] = stheta*calpha; T[5] = ctheta*calpha; T[6] = -salpha; T[7] = -salpha*d
        T[8] = stheta*salpha; T[9] = ctheta*salpha; T[10]= calpha;  T[11]= calpha*d
        T[12]=0; T[13]=0; T[14]=0; T[15]=1
        return T

    def __MatrixToEuler(self, T):
        # 输出: [x,y,z, roll, pitch, yaw]，单位：mm/deg
        Pos = [0.0]*6
        Pos[0] = T[3]
        Pos[1] = T[7]
        Pos[2] = T[11]
        if T[8] < -1 + 1e-4:
            Pos[4] = self.PI/2 * self.RADIAN
            Pos[5] = 0
            Pos[3] = math.atan2(T[1], T[5]) * self.RADIAN
        elif T[8] > 1 - 1e-4:
            Pos[4] = -self.PI/2 * self.RADIAN
            Pos[5] = 0
            Pos[3] = -math.atan2(T[1], T[5]) * self.RADIAN
        else:
            bt = math.atan2(-T[8], math.sqrt(T[0]*T[0] + T[4]*T[4]))
            Pos[4] = bt * self.RADIAN
            Pos[5] = math.atan2(T[4]/math.cos(bt), T[0]/math.cos(bt)) * self.RADIAN
            Pos[3] = math.atan2(T[9]/math.cos(bt), T[10]/math.cos(bt)) * self.RADIAN
        return Pos

    def fk6(self, q_rad):
        # 只要末端（第6节）
        Rt = []
        for i in range(6):
            c_theta = q_rad[i] + self._theta[i]
            Rt.append(self.__LinkT(self._alpha[i], self._a[i], c_theta, self._d[i]))
        R02 = self.__MatMultiply(Rt[0], Rt[1], 4,4,4)
        R03 = self.__MatMultiply(R02, Rt[2], 4,4,4)
        R04 = self.__MatMultiply(R03, Rt[3], 4,4,4)
        R05 = self.__MatMultiply(R04, Rt[4], 4,4,4)
        R06 = self.__MatMultiply(R05, Rt[5], 4,4,4)
        return self.__MatrixToEuler(R06)


# ================= IK：DLS 数值求解 =================
def pose_err(cur, tgt):
    # cur/tgt: [x,y,z, rx,ry,rz]  (mm, deg)
    ex = tgt[0]-cur[0]
    ey = tgt[1]-cur[1]
    ez = tgt[2]-cur[2]
    erx = wrap_deg(tgt[3]-cur[3])
    ery = wrap_deg(tgt[4]-cur[4])
    erz = wrap_deg(tgt[5]-cur[5])
    # 把旋转误差按权重换算到“相当于mm”
    e = np.array([ex, ey, ez, erx*ROT_DEG_TO_MM, ery*ROT_DEG_TO_MM, erz*ROT_DEG_TO_MM], dtype=float)
    return e

def numeric_jacobian(fk: C_PiperForwardKinematics, q):
    # 返回 6x6: [dx,dy,dz, drx*ROT_DEG_TO_MM, dry*..., drz*...]/dq
    base = fk.fk6(q)
    J = np.zeros((6,6), dtype=float)
    for i in range(6):
        dq = np.zeros(6, dtype=float)
        dq[i] = JAC_EPS
        q2 = clamp_joints(q + dq)
        p2 = fk.fk6(q2)
        # 位置
        dp = np.array([p2[0]-base[0], p2[1]-base[1], p2[2]-base[2]], dtype=float)
        # 角度（wrap）
        dr = np.array([
            wrap_deg(p2[3]-base[3]),
            wrap_deg(p2[4]-base[4]),
            wrap_deg(p2[5]-base[5]),
        ], dtype=float) * ROT_DEG_TO_MM
        J[:, i] = np.concatenate([dp, dr]) / JAC_EPS
    return J

def solve_ik_dls(fk: C_PiperForwardKinematics, q_init, tgt_pose, max_iters=IK_MAX_ITERS):
    q = np.array(q_init, dtype=float)
    for _ in range(max_iters):
        cur = fk.fk6(q)
        e = pose_err(cur, tgt_pose)

        pos_ok = (abs(e[0]) < IK_POS_EPS_MM and abs(e[1]) < IK_POS_EPS_MM and abs(e[2]) < IK_POS_EPS_MM)
        rot_ok = (abs(e[3]) < IK_ROT_EPS_DEG*ROT_DEG_TO_MM and
                  abs(e[4]) < IK_ROT_EPS_DEG*ROT_DEG_TO_MM and
                  abs(e[5]) < IK_ROT_EPS_DEG*ROT_DEG_TO_MM)
        if pos_ok and rot_ok:
            break

        J = numeric_jacobian(fk, q)

        # DLS: dq = (J^T J + λ^2 I)^-1 J^T e
        JT = J.T
        H = JT @ J + (IK_LAMBDA**2) * np.eye(6)
        dq = np.linalg.solve(H, JT @ e)

        q = q + IK_STEP_SCALE * dq
        q = clamp_joints(q)
    return q


# ================= 主程序 =================
def main():
    threading.Thread(target=tcp_server_thread, daemon=True).start()

    fk = C_PiperForwardKinematics(dh_is_offset=0x01)

    piper = C_PiperInterface_V2("can0")
    piper.ConnectPort()
    print("[Robot] Enabling...")

    # V2 文档：EnableArm(enable_flag=0x02) :contentReference[oaicite:4]{index=4}
    # 你之前用 EnablePiper() 也能工作；这里优先用文档里的 EnableArm
    try:
        piper.EnableArm(7, 0x02)
        time.sleep(0.2)
    except:
        # 兼容旧 demo
        while not piper.EnablePiper():
            time.sleep(0.01)

    # 进入关节控制模式 MOVE J :contentReference[oaicite:5]{index=5}
    try:
        piper.ModeCtrl(0x01, 0x01, MOVE_SPD_RATE, 0x00)
    except:
        # 有些 demo 用 MotionCtrl_2，这里保留兼容
        try:
            piper.MotionCtrl_2(0x01, 0x00, MOVE_SPD_RATE, 0x00)
        except:
            pass

    # 初始目标位姿（用 FK init_pos 做一个“参考工作点”）
    home_pose = list(fk.init_pos)  # [x,y,z,rx,ry,rz] mm/deg

    # 启动时先最大张开夹爪
    init_gripper_max_open(piper)

    print("=========================================")
    print(" Teleop Ready (IK -> JointCtrl, DLS)")
    print(" - Right Grip: CLUTCH hold-to-move")
    print(" - RTrig: 0->OPEN(MAX)  1->CLOSE(0)")
    print(" - a/b: 微调夹爪开合")
    print("=========================================")

    vr_ref_pos = None
    vr_ref_rot = None
    robot_ref_pose = None  # 参考目标位姿（mm/deg）
    is_clutch = False
    paused = False

    stroke_bias_um = 0
    q_sol = np.zeros(6, dtype=float)  # IK 迭代初值

    last_print = 0.0

    try:
        while True:
            t0 = time.time()

            with shared.lock:
                exit_cmd = shared.exit_cmd
                pause_evt = shared.pause_toggle
                a_evt = shared.a_event
                b_evt = shared.b_event

                rpos = None if shared.r_pos is None else list(shared.r_pos)
                rrot = None if shared.r_rot is None else list(shared.r_rot)
                rgrip = bool(shared.r_grip)
                rtrig = float(shared.r_trig)
                ljoy = tuple(shared.l_joy)
                rjoy = tuple(shared.r_joy)

                shared.pause_toggle = False
                shared.a_event = False
                shared.b_event = False

            if exit_cmd:
                print("[Main] EXIT received.")
                break

            if pause_evt:
                paused = not paused
                print(f"[Event] PauseL -> paused={paused}")

            # 摇杆死区
            rjoy = (deadzone(rjoy[0]), deadzone(rjoy[1]))
            ljoy = (deadzone(ljoy[0]), deadzone(ljoy[1]))

            # ========== 夹爪 ==========
            step_um = int(GRIPPER_STEP_MM * 1000)
            if a_evt:
                stroke_bias_um = int(np.clip(stroke_bias_um + step_um, -MAX_STROKE, MAX_STROKE))
            if b_evt:
                stroke_bias_um = int(np.clip(stroke_bias_um - step_um, -MAX_STROKE, MAX_STROKE))

            # ✅ Trigger 映射：0=全开，1=全闭
            if rtrig < 0.02:
                stroke_bias_um = 0
            stroke_um = int((1.0 - rtrig) * MAX_STROKE) + stroke_bias_um
            stroke_um = int(np.clip(stroke_um, 0, MAX_STROKE))
            piper.GripperCtrl(int(abs(stroke_um)), GRIPPER_EFFORT, 0x01, 0)

            # 没位姿就跳过
            if rpos is None or rrot is None:
                dt_sleep = DT - (time.time() - t0)
                if dt_sleep > 0:
                    time.sleep(dt_sleep)
                continue

            # ========== clutch：按住才更新目标 ==========
            if rgrip and (not paused):
                if not is_clutch:
                    is_clutch = True
                    vr_ref_pos = list(rpos)
                    vr_ref_rot = list(rrot)
                    robot_ref_pose = list(home_pose)
                    print("[Control] CLUTCH engaged")

                # 位置目标（mm）
                tx, ty, tz = map_vr_to_robot_mm(rpos, vr_ref_pos, robot_ref_pose[:3])

                # 姿态目标（deg）：把“手柄相对旋转”叠加到参考姿态
                d_rot_x = angle_diff(rrot[0], vr_ref_rot[0])  # Unity X
                d_rot_y = angle_diff(rrot[1], vr_ref_rot[1])  # Unity Y
                d_rot_z = angle_diff(rrot[2], vr_ref_rot[2])  # Unity Z

                # Unity Z -> RX, Unity X -> RY, Unity Y -> RZ（沿用你旧逻辑）
                t_rx = robot_ref_pose[3] + d_rot_z
                t_ry = robot_ref_pose[4] + d_rot_x
                t_rz = robot_ref_pose[5] + d_rot_y

                # 摇杆角度微调：ljoy.x->RZ, ljoy.y->RY
                t_rz += (ljoy[0] * JOY_ROT_SPEED_DEG_S) * DT
                t_ry += (ljoy[1] * JOY_ROT_SPEED_DEG_S) * DT

                # 摇杆位置微调：rjoy.y->X, rjoy.x->Y
                tx += (rjoy[1] * JOY_POS_SPEED_MM_S) * DT
                ty += (rjoy[0] * JOY_POS_SPEED_MM_S) * DT

                tx, ty, tz, t_rx, t_ry, t_rz = clamp_pose(tx, ty, tz, t_rx, t_ry, t_rz)
                tgt_pose = [tx, ty, tz, t_rx, t_ry, t_rz]

                # ========== IK 求解 ==========
                q_sol = solve_ik_dls(fk, q_sol, tgt_pose, IK_MAX_ITERS)

                # ========== 发关节指令 ==========
                piper.JointCtrl(
                    rad2mdeg(q_sol[0]),
                    rad2mdeg(q_sol[1]),
                    rad2mdeg(q_sol[2]),
                    rad2mdeg(q_sol[3]),
                    rad2mdeg(q_sol[4]),
                    rad2mdeg(q_sol[5]),
                )

                home_pose[:] = tgt_pose

                now = time.time()
                if now - last_print >= PRINT_DT:
                    cur = fk.fk6(q_sol)
                    print(f"RTrig={rtrig:.3f} stroke_um={stroke_um}  "
                          f"Tgt(mm/deg)=({tx:.1f},{ty:.1f},{tz:.1f},{t_rx:.1f},{t_ry:.1f},{t_rz:.1f})  "
                          f"FK(mm/deg)=({cur[0]:.1f},{cur[1]:.1f},{cur[2]:.1f},{cur[3]:.1f},{cur[4]:.1f},{cur[5]:.1f})")
                    last_print = now

            else:
                if is_clutch:
                    is_clutch = False
                    print("[Control] CLUTCH released (freeze)")

            dt_sleep = DT - (time.time() - t0)
            if dt_sleep > 0:
                time.sleep(dt_sleep)

    except KeyboardInterrupt:
        print("[Main] KeyboardInterrupt")
    finally:
        shared.running = False
        try:
            init_gripper_max_open(piper)
        except:
            pass
        print("[Main] Exit.")


if __name__ == "__main__":
    main()
