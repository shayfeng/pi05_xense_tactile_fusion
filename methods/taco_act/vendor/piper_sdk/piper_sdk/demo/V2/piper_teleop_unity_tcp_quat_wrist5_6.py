#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""可用
piper_teleop_unity_tcp_quat_safe_minchange.py
(Unity TCP -> Piper, Quaternion + deadzone + lowpass)

在你原版本上最小改动：
1) 夹爪限制 20~100mm（Trigger: 0->100mm, 1->20mm）
2) 控制器自身 pitch/yaw 正常控制末端 RY/RZ（不加夸张放大，不加 bias 累积）
"""

import socket
import threading
import time
import re
import numpy as np
from piper_sdk import *

# ================= 配置参数 =================
HOST = "0.0.0.0"
PORT = 8000

CTRL_HZ = 50
DT = 1.0 / CTRL_HZ

VR_SCALE = 2
ROBOT_VEL_FACTOR = 100

# --- 机械臂安全范围 (mm) ---
LIMIT_X = [0, 450]
LIMIT_Y = [-320, 320]
LIMIT_Z = [80, 420]

# --- 姿态限位（deg）---
LIMIT_RX = [-180.0, 180.0]
LIMIT_RY = [-120,120.0]
LIMIT_RZ = [-180.0, 180.0]

# --- 姿态稳定 ---
ALPHA_ROT = 0.2        # 低通滤波 0~1（越小越稳）

# --- 摇杆微调 ---
JOY_DEADZONE = 0.10
JOY_POS_SPEED_MM_S = 60.0
JOY_ROT_SPEED_DEG_S = 45.0

# --- 夹爪（按你键盘脚本：20~100mm）---
GRIPPER_MIN_MM = 20.0
GRIPPER_MAX_MM = 100.0
GRIPPER_SPEED = 1000         # 速度/力（保持你原来的安全值）
GRIPPER_STEP_MM = 1.0        # a/b 每次微调(mm)

# --- 打印限频 ---
PRINT_HZ = 10.0
PRINT_DT = 1.0 / PRINT_HZ


# ================= 全局状态共享 =================
class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True

        # 连续数据
        self.r_pos = None          # [x,y,z] meters
        self.r_quat = None         # [qx,qy,qz,qw]
        self.r_grip = False        # RGrip=T/F
        self.r_trig = 0.0          # RTrig=0~1

        self.l_joy = (0.0, 0.0)    # LJoy=(x,y)
        self.r_joy = (0.0, 0.0)    # RJoy=(x,y)

        # 事件（一次性）
        self.exit_cmd = False
        self.pause_toggle = False
        self.a_event = False
        self.b_event = False


shared = SharedState()

# ================= 正则 =================
VAL3_RE = re.compile(r"""
    (?P<tag>RPos)\s*:\s*
    \(\s*(?P<x>[-+]?[\d\.eE]+)\s*,\s*
       (?P<y>[-+]?[\d\.eE]+)\s*,\s*
       (?P<z>[-+]?[\d\.eE]+)\s*\)
""", re.VERBOSE)

VAL4_RE = re.compile(r"""
    (?P<tag>RQuat)\s*:\s*
    \(\s*(?P<x>[-+]?[\d\.eE]+)\s*,\s*
       (?P<y>[-+]?[\d\.eE]+)\s*,\s*
       (?P<z>[-+]?[\d\.eE]+)\s*,\s*
       (?P<w>[-+]?[\d\.eE]+)\s*\)
""", re.VERBOSE)

JOY_RE = re.compile(r"""
    (?P<tag>LJoy|RJoy)\s*=\s*
    \(\s*(?P<x>[-+]?[\d\.eE]+)\s*,\s*
       (?P<y>[-+]?[\d\.eE]+)\s*\)
""", re.VERBOSE)


# ================= 工具函数 =================
def deadzone(v: float, dz: float = JOY_DEADZONE) -> float:
    return 0.0 if abs(v) < dz else v

def clamp_pose(x, y, z, rx, ry, rz):
    x = float(np.clip(x, LIMIT_X[0], LIMIT_X[1]))
    y = float(np.clip(y, LIMIT_Y[0], LIMIT_Y[1]))
    z = float(np.clip(z, LIMIT_Z[0], LIMIT_Z[1]))
    rx = float(np.clip(rx, LIMIT_RX[0], LIMIT_RX[1]))
    ry = float(np.clip(ry, LIMIT_RY[0], LIMIT_RY[1]))
    rz = float(np.clip(rz, LIMIT_RZ[0], LIMIT_RZ[1]))
    return x, y, z, rx, ry, rz

def quat_normalize(q):
    q = np.array(q, dtype=float)
    n = np.linalg.norm(q)
    if n < 1e-9:
        return np.array([0, 0, 0, 1], dtype=float)
    return q / n

def quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)

def quat_mul(q1, q2):
    # [x,y,z,w]
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ], dtype=float)

def quat_to_euler_deg(q):
    # 返回 roll(x), pitch(y), yaw(z) in deg
    x, y, z, w = q

    sinr_cosp = 2 * (w*x + y*z)
    cosr_cosp = 1 - 2 * (x*x + y*y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (w*y - z*x)
    sinp = np.clip(sinp, -1.0, 1.0)
    pitch = np.arcsin(sinp)

    siny_cosp = 2 * (w*z + x*y)
    cosy_cosp = 1 - 2 * (y*y + z*z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return np.degrees([roll, pitch, yaw])


# ================= 解析一行数据 =================
def parse_line(line: str):
    line = line.strip()
    if not line:
        return
    line_l = line.lower()

    # --- 事件 ---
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

    # --- 连续包：key=value ---
    parts = [p for p in line.split(";") if p]
    local_rgrip = None
    local_rtrig = None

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

    # 摇杆
    local_ljoy = None
    local_rjoy = None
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

    # 位姿：RPos / RQuat
    local_rpos = None
    local_rquat = None

    for m in VAL3_RE.finditer(line):
        try:
            x = float(m.group("x"))
            y = float(m.group("y"))
            z = float(m.group("z"))
        except:
            continue
        local_rpos = [x, y, z]

    for m in VAL4_RE.finditer(line):
        try:
            x = float(m.group("x"))
            y = float(m.group("y"))
            z = float(m.group("z"))
            w = float(m.group("w"))
        except:
            continue
        local_rquat = [x, y, z, w]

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
        if local_rquat is not None:
            shared.r_quat = local_rquat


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


# ================= 映射：VR -> Robot 位置（mm） =================
def map_vr_to_robot_mm(vr_pos_m, vr_ref_pos_m, robot_ref_pose_mm_deg):
    """
    VR: X右 Y上 Z前 (m)
    Robot: X前 Y左 Z上 (mm)
    """
    dx = (vr_pos_m[0] - vr_ref_pos_m[0]) * VR_SCALE
    dy = (vr_pos_m[1] - vr_ref_pos_m[1]) * VR_SCALE
    dz = (vr_pos_m[2] - vr_ref_pos_m[2]) * VR_SCALE

    base_x, base_y, base_z = robot_ref_pose_mm_deg[0], robot_ref_pose_mm_deg[1], robot_ref_pose_mm_deg[2]

    tx = base_x + dz * 1000.0
    ty = base_y - dx * 1000.0
    tz = base_z + dy * 1000.0

    tx = float(np.clip(tx, LIMIT_X[0], LIMIT_X[1]))
    ty = float(np.clip(ty, LIMIT_Y[0], LIMIT_Y[1]))
    tz = float(np.clip(tz, LIMIT_Z[0], LIMIT_Z[1]))
    return tx, ty, tz


# ================= 夹爪初始化：最大张开 =================
def init_gripper_max_open(piper: C_PiperInterface_V2):
    print(f"🤖 初始化夹爪至最大张开 ({GRIPPER_MAX_MM:.1f}mm)...")
    piper.GripperCtrl(int(GRIPPER_MAX_MM * 1000), GRIPPER_SPEED, 0x02, 0)
    time.sleep(0.5)
    piper.GripperCtrl(int(GRIPPER_MAX_MM * 1000), GRIPPER_SPEED, 0x01, 0)
    time.sleep(1.0)


# ================= 主控制循环 =================
def main():
    threading.Thread(target=tcp_server_thread, daemon=True).start()

    # ---- 初始化机械臂 ----
    piper = C_PiperInterface_V2("can0")
    piper.ConnectPort()
    print("[Robot] Enabling...")
    while not piper.EnablePiper():
        time.sleep(0.01)

    home_pose = [180.0, 0.0, 200.0, 0.0, 85.0, 0.0]  # [X,Y,Z,RX,RY,RZ] mm/deg

    piper.MotionCtrl_2(0x01, 0x00, ROBOT_VEL_FACTOR, 0x00)
    piper.EndPoseCtrl(*[int(v * 1000) for v in home_pose])

    # ✅ 启动时夹爪最大张开
    init_gripper_max_open(piper)

    print("=========================================")
    print(" Teleop Ready (Unity TCP quat, SAFE MIN CHANGE)")
    print(f" - Gripper range: {GRIPPER_MIN_MM:.0f}~{GRIPPER_MAX_MM:.0f} mm")
    print(" - RTrig: 0->OPEN(MAX)  1->CLOSE(MIN=20mm)")
    print(" - Right Grip: CLUTCH hold-to-move")
    print(" - a/b: gripper bias +/-")
    print("=========================================")

    vr_ref_pos = None
    q_ref = None
    robot_ref_pose = None
    is_clutch = False
    paused = False

    # 姿态滤波状态（用欧拉输出做低通）
    rot_filt = np.array([home_pose[3], home_pose[4], home_pose[5]], dtype=float)

    # 夹爪偏置(mm)
    gripper_bias_mm = 0.0
    # bias 的最大幅度，避免把 20~100 推出界
    GRIP_BIAS_LIM = (GRIPPER_MAX_MM - GRIPPER_MIN_MM)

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
                rquat = None if shared.r_quat is None else list(shared.r_quat)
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

            # ---- 摇杆死区 ----
            rjoy = (deadzone(rjoy[0]), deadzone(rjoy[1]))
            ljoy = (deadzone(ljoy[0]), deadzone(ljoy[1]))

            # ---- a/b 微调（mm）----
            if a_evt:
                gripper_bias_mm = float(np.clip(gripper_bias_mm + GRIPPER_STEP_MM, -GRIP_BIAS_LIM, GRIP_BIAS_LIM))
                print(f"[Event] a -> gripper_bias_mm={gripper_bias_mm:.2f} (more open)")
            if b_evt:
                gripper_bias_mm = float(np.clip(gripper_bias_mm - GRIPPER_STEP_MM, -GRIP_BIAS_LIM, GRIP_BIAS_LIM))
                print(f"[Event] b -> gripper_bias_mm={gripper_bias_mm:.2f} (more close)")

            # ---- Trigger 连续夹爪（20~100mm）----
            gripper_cmd_mm = GRIPPER_MIN_MM + (1.0 - rtrig) * (GRIPPER_MAX_MM - GRIPPER_MIN_MM)
            gripper_cmd_mm = float(np.clip(gripper_cmd_mm + gripper_bias_mm, GRIPPER_MIN_MM, GRIPPER_MAX_MM))
            piper.GripperCtrl(int(gripper_cmd_mm * 1000), GRIPPER_SPEED, 0x01, 0)

            # 没位姿数据就不动
            if rpos is None or rquat is None:
                now = time.time()
                if now - last_print >= PRINT_DT:
                    print(f"[NoPose] RTrig={rtrig:.3f} grip_open_mm={gripper_cmd_mm:.1f}")
                    last_print = now

                dt_sleep = DT - (time.time() - t0)
                if dt_sleep > 0:
                    time.sleep(dt_sleep)
                continue

            # ---- 右摇杆：位置微调（mm）----
            joy_dx_mm = (rjoy[1] * JOY_POS_SPEED_MM_S) * DT
            joy_dy_mm = (rjoy[0] * JOY_POS_SPEED_MM_S) * DT
            joy_dz_mm = 0.0

            # ---- 左摇杆：角度微调（deg）----
            # 注意：这只是微调，与“控制器自身 quat 的 pitch/yaw”是两条通道，不冲突
            joy_drz = (ljoy[0] * JOY_ROT_SPEED_DEG_S) * DT
            joy_dry = (ljoy[1] * JOY_ROT_SPEED_DEG_S) * DT
            joy_drx = 0.0

            # ---- clutch ----
            if rgrip and (not paused):
                if not is_clutch:
                    is_clutch = True
                    vr_ref_pos = list(rpos)
                    q_ref = quat_normalize(rquat)
                    robot_ref_pose = list(home_pose)
                    rot_filt = np.array([home_pose[3], home_pose[4], home_pose[5]], dtype=float)
                    print("[Control] CLUTCH engaged")

                # 位置映射（mm）
                tx, ty, tz = map_vr_to_robot_mm(rpos, vr_ref_pos, robot_ref_pose)

                # Quaternion 相对旋转（控制器自身姿态）
                q_now = quat_normalize(rquat)
                q_rel = quat_mul(quat_conj(q_ref), q_now)
                d_roll, d_pitch, d_yaw = quat_to_euler_deg(q_rel)

                # 目标欧拉（deg）
                # 你要的：pitch -> RY（对应 joint5 体感），yaw -> RZ（对应 joint6 体感）
                t_rx = robot_ref_pose[3] + d_roll
                t_ry = robot_ref_pose[4] + d_pitch
                t_rz = robot_ref_pose[5] + d_yaw

                # 摇杆角度微调（可选保留）
                t_rx += joy_drx
                t_ry += joy_dry
                t_rz += joy_drz

                # 低通滤波
                rot_target = np.array([t_rx, t_ry, t_rz], dtype=float)
                rot_filt = (1.0 - ALPHA_ROT) * rot_filt + ALPHA_ROT * rot_target
                t_rx, t_ry, t_rz = rot_filt.tolist()

                # 摇杆位置微调
                tx += joy_dx_mm
                ty += joy_dy_mm
                tz += joy_dz_mm

                # 限位
                tx, ty, tz, t_rx, t_ry, t_rz = clamp_pose(tx, ty, tz, t_rx, t_ry, t_rz)

                # 发送：mm->um, deg->mdeg
                piper.EndPoseCtrl(
                    int(tx * 1000), int(ty * 1000), int(tz * 1000),
                    int(t_rx * 1000), int(t_ry * 1000), int(t_rz * 1000)
                )

                home_pose[:] = [tx, ty, tz, t_rx, t_ry, t_rz]

                now = time.time()
                if now - last_print >= PRINT_DT:
                    print(f"d_roll={d_roll:+.2f}  d_pitch={d_pitch:+.2f}  d_yaw={d_yaw:+.2f}   "
                          f"RTrig={rtrig:.3f} grip_open_mm={gripper_cmd_mm:.1f}")
                    last_print = now

            else:
                if is_clutch:
                    is_clutch = False
                    q_ref = None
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
