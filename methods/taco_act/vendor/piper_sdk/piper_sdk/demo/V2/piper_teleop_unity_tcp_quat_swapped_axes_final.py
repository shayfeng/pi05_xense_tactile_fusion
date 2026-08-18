#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
piper_teleop_unity_tcp_quat_twist_J5_ONLY_LOCK_RX_RZ.py

目标（更硬、更安全）：
- Quest 原地上仰/下俯 -> 只控制 RY（Joint5）
- 锁死 RX + RZ（避免 IK 冗余把 joint4/joint6 乱分配导致自转）
- 保留：位置跟随、夹爪 Trigger + A/B bias、发送限频、限位诊断打印

你已确认：抬头 => RY 增加（ROT_DIR[1]=+1）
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

VR_SCALE = 1.8
ROBOT_VEL_FACTOR = 100

# --- 机械臂安全范围 (mm) ---
LIMIT_X = [0.0, 450.0]
LIMIT_Y = [-320.0, 320.0]
LIMIT_Z = [80.0, 420.0]

# --- 姿态限位（deg）---
LIMIT_RX = [-180.0, 180.0]
LIMIT_RY = [-120.0, 120.0]
LIMIT_RZ = [-180.0, 180.0]

# --- 旋转方向修正 ---
ROT_DIR = [1.0, 1.0, 1.0]    # ✅ 抬头 => RY 增加

# --- 姿态稳定 ---
ALPHA_ROT = 0.30

# --- 摇杆微调 ---
JOY_DEADZONE = 0.10
JOY_POS_SPEED_MM_S = 60.0
JOY_ROT_SPEED_DEG_S = 45.0

# --- 夹爪（20~100mm）---
GRIPPER_MIN_MM = 20.0
GRIPPER_MAX_MM = 100.0
GRIPPER_SPEED = 1000
GRIPPER_STEP_MM = 1.0

# --- 发送限频 ---
POSE_SEND_HZ = 30.0
GRIP_SEND_HZ = 20.0
POSE_SEND_DT = 1.0 / POSE_SEND_HZ
GRIP_SEND_DT = 1.0 / GRIP_SEND_HZ
GRIP_SEND_EPS_MM = 0.2

# --- 打印限频 ---
PRINT_HZ = 10.0
PRINT_DT = 1.0 / PRINT_HZ

# --- Twist 轴定义（只用 Joint5） ---
AXIS_J5 = np.array([0.0, 1.0, 0.0], dtype=float)  # pitch axis -> RY

# ================== 🔒 关键：只允许 RY，其它锁死 ==================
LOCK_RX = True
LOCK_RZ = True
# ===============================================================

# ================= 全局诊断 =================
last_rx_time = time.time()
last_seq = None
last_ts_ms = None


class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True

        self.r_pos = None
        self.r_quat = None
        self.r_grip = False
        self.r_trig = 0.0

        self.l_joy = (0.0, 0.0)
        self.r_joy = (0.0, 0.0)

        self.seq = None
        self.ts_ms = None

        self.exit_cmd = False
        self.pause_toggle = False
        self.a_event = False
        self.b_event = False


shared = SharedState()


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


def deadzone(v: float, dz: float = JOY_DEADZONE) -> float:
    return 0.0 if abs(v) < dz else v


def clamp_pose(x, y, z, rx, ry, rz):
    x0 = float(np.clip(x, LIMIT_X[0], LIMIT_X[1]))
    y0 = float(np.clip(y, LIMIT_Y[0], LIMIT_Y[1]))
    z0 = float(np.clip(z, LIMIT_Z[0], LIMIT_Z[1]))
    rx0 = float(np.clip(rx, LIMIT_RX[0], LIMIT_RX[1]))
    ry0 = float(np.clip(ry, LIMIT_RY[0], LIMIT_RY[1]))
    rz0 = float(np.clip(rz, LIMIT_RZ[0], LIMIT_RZ[1]))
    hit = {
        "x": (x0 != x),
        "y": (y0 != y),
        "z": (z0 != z),
        "rx": (rx0 != rx),
        "ry": (ry0 != ry),
        "rz": (rz0 != rz),
    }
    return x0, y0, z0, rx0, ry0, rz0, hit


def near_limit(v: float, lo: float, hi: float, eps: float) -> str:
    if v <= lo + eps:
        return "LOW"
    if v >= hi - eps:
        return "HIGH"
    return ""


def fmt_limit(name: str, v: float, lo: float, hi: float, eps: float, unit: str) -> str:
    tag = near_limit(v, lo, hi, eps)
    if tag:
        return f"{name}={v:+7.1f}{unit}({tag} {lo:+.1f}..{hi:+.1f})"
    return f"{name}={v:+7.1f}{unit}"


def quat_normalize(q):
    q = np.array(q, dtype=float)
    n = float(np.linalg.norm(q))
    if n < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
    return q / n


def quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype=float)


def quat_mul(q1, q2):
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
        w1*w2 - x1*x2 - y1*y2 - z1*z2
    ], dtype=float)


def quat_to_axis_angle(q):
    x, y, z, w = q
    w = float(np.clip(w, -1.0, 1.0))
    angle = 2.0 * np.arccos(w)
    s = np.sqrt(max(1e-12, 1.0 - w*w))
    axis = np.array([x, y, z], dtype=float) / s
    if angle > np.pi:
        angle -= 2*np.pi
    return axis, float(angle)


def twist_angle_about_axis(q_rel, axis):
    axis = np.array(axis, dtype=float)
    axis = axis / (np.linalg.norm(axis) + 1e-12)

    v = np.array(q_rel[:3], dtype=float)
    w = float(q_rel[3])

    proj = axis * float(np.dot(v, axis))
    twist = np.array([proj[0], proj[1], proj[2], w], dtype=float)
    twist = quat_normalize(twist)

    _, ang = quat_to_axis_angle(twist)
    return float(ang)


def parse_line(line: str):
    global last_rx_time, last_seq, last_ts_ms

    line = line.strip()
    if not line:
        return

    line_l = line.lower()

    if line_l.startswith("exit="):
        with shared.lock:
            shared.exit_cmd = (line_l.split("=", 1)[1].strip() == "t")
        return

    if line_l.startswith("pausel="):
        if line_l.split("=", 1)[1].strip() == "t":
            with shared.lock:
                shared.pause_toggle = True
        return

    if line_l.startswith("a="):
        if line_l.split("=", 1)[1].strip() == "t":
            with shared.lock:
                shared.a_event = True
        return

    if line_l.startswith("b="):
        if line_l.split("=", 1)[1].strip() == "t":
            with shared.lock:
                shared.b_event = True
        return

    parts = [p for p in line.split(";") if p]

    local_rgrip, local_rtrig = None, None
    local_seq, local_ts = None, None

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
        elif k == "SEQ":
            try:
                local_seq = int(v)
            except:
                pass
        elif k == "TS":
            try:
                local_ts = int(v)
            except:
                pass

    local_ljoy, local_rjoy = None, None
    for m in JOY_RE.finditer(line):
        tag, x, y = m.group("tag"), float(m.group("x")), float(m.group("y"))
        x, y = float(np.clip(x, -1, 1)), float(np.clip(y, -1, 1))
        if tag == "LJoy":
            local_ljoy = (x, y)
        elif tag == "RJoy":
            local_rjoy = (x, y)

    local_rpos, local_rquat = None, None
    for m in VAL3_RE.finditer(line):
        local_rpos = [float(m.group("x")), float(m.group("y")), float(m.group("z"))]
    for m in VAL4_RE.finditer(line):
        local_rquat = [float(m.group("x")), float(m.group("y")), float(m.group("z")), float(m.group("w"))]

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

        if local_seq is not None:
            shared.seq = local_seq
            last_seq = local_seq
        if local_ts is not None:
            shared.ts_ms = local_ts
            last_ts_ms = local_ts

        last_rx_time = time.time()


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


def map_vr_to_robot_mm(vr_pos_m, vr_ref_pos_m, robot_ref_pose_mm_deg):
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


def init_gripper_max_open(piper: C_PiperInterface_V2):
    print(f"🤖 初始化夹爪至最大张开 ({GRIPPER_MAX_MM:.1f}mm)...")
    piper.GripperCtrl(int(GRIPPER_MAX_MM * 1000), GRIPPER_SPEED, 0x02, 0)
    time.sleep(0.5)
    piper.GripperCtrl(int(GRIPPER_MAX_MM * 1000), GRIPPER_SPEED, 0x01, 0)
    time.sleep(1.0)


def main():
    threading.Thread(target=tcp_server_thread, daemon=True).start()

    last_pose_send_t = 0.0
    last_grip_send_t = 0.0
    last_gripper_sent_mm = None

    piper = C_PiperInterface_V2("can0")
    piper.ConnectPort()
    print("[Robot] Enabling...")
    while not piper.EnablePiper():
        time.sleep(0.01)

    home_pose = [180.0, 0.0, 260.0, 0.0, 85.0, 0.0]  # mm/deg
    piper.MotionCtrl_2(0x01, 0x00, ROBOT_VEL_FACTOR, 0x00)
    piper.EndPoseCtrl(*[int(v * 1000) for v in home_pose])

    init_gripper_max_open(piper)

    print("=========================================")
    print(" Teleop Ready (J5 ONLY)")
    print(" -> Only RY follows (pitch). RX/RZ locked.")
    print(f" -> LOCK_RX={LOCK_RX}  LOCK_RZ={LOCK_RZ}")
    print("=========================================")

    vr_ref_pos = None
    q_ref = None
    q_prev = None
    robot_ref_pose = None
    is_clutch = False
    paused = False

    rot_filt = np.array([home_pose[3], home_pose[4], home_pose[5]], dtype=float)

    # 锁定角（deg）
    rx_lock_deg = home_pose[3]
    rz_lock_deg = home_pose[5]

    gripper_bias_mm = 0.0
    GRIP_BIAS_LIM = (GRIPPER_MAX_MM - GRIPPER_MIN_MM)

    last_print = 0.0

    try:
        while True:
            t0 = time.time()

            with shared.lock:
                exit_cmd = shared.exit_cmd
                pause_evt = shared.pause_toggle
                a_evt, b_evt = shared.a_event, shared.b_event

                rpos = None if shared.r_pos is None else list(shared.r_pos)
                rquat = None if shared.r_quat is None else list(shared.r_quat)

                rgrip = bool(shared.r_grip)
                rtrig = float(shared.r_trig)

                ljoy = tuple(shared.l_joy)
                rjoy = tuple(shared.r_joy)

                seq = shared.seq

                shared.pause_toggle = False
                shared.a_event = False
                shared.b_event = False

            if exit_cmd:
                break
            if pause_evt:
                paused = not paused
                print(f"[Event] PauseL -> paused={paused}")

            rjoy = (deadzone(rjoy[0]), deadzone(rjoy[1]))
            ljoy = (deadzone(ljoy[0]), deadzone(ljoy[1]))

            if a_evt:
                gripper_bias_mm = float(np.clip(gripper_bias_mm + GRIPPER_STEP_MM, -GRIP_BIAS_LIM, GRIP_BIAS_LIM))
            if b_evt:
                gripper_bias_mm = float(np.clip(gripper_bias_mm - GRIPPER_STEP_MM, -GRIP_BIAS_LIM, GRIP_BIAS_LIM))

            gripper_cmd_mm = GRIPPER_MIN_MM + (1.0 - rtrig) * (GRIPPER_MAX_MM - GRIPPER_MIN_MM)
            gripper_cmd_mm = float(np.clip(gripper_cmd_mm + gripper_bias_mm, GRIPPER_MIN_MM, GRIPPER_MAX_MM))

            now = time.time()
            need_send_grip = False
            if last_gripper_sent_mm is None:
                need_send_grip = True
            elif abs(gripper_cmd_mm - last_gripper_sent_mm) > GRIP_SEND_EPS_MM:
                need_send_grip = True
            elif now - last_grip_send_t > GRIP_SEND_DT:
                need_send_grip = True

            if need_send_grip:
                piper.GripperCtrl(int(gripper_cmd_mm * 1000), GRIPPER_SPEED, 0x01, 0)
                last_grip_send_t = now
                last_gripper_sent_mm = gripper_cmd_mm

            if rpos is None or rquat is None:
                dt_sleep = DT - (time.time() - t0)
                if dt_sleep > 0:
                    time.sleep(dt_sleep)
                continue

            # 摇杆：只允许 XY 位移；只允许 RY 微调；禁止 RX/RZ 微调
            joy_dx_mm = (rjoy[1] * JOY_POS_SPEED_MM_S) * DT
            joy_dy_mm = (rjoy[0] * JOY_POS_SPEED_MM_S) * DT
            joy_dry = (ljoy[1] * JOY_ROT_SPEED_DEG_S) * DT

            if rgrip and (not paused):
                if not is_clutch:
                    is_clutch = True
                    vr_ref_pos = list(rpos)
                    q_ref = quat_normalize(rquat)
                    q_prev = None
                    robot_ref_pose = list(home_pose)
                    rot_filt = np.array([home_pose[3], home_pose[4], home_pose[5]], dtype=float)

                    # 🔒 clutch 进入：锁定 RX/RZ 为当下参考值
                    rx_lock_deg = float(robot_ref_pose[3])
                    rz_lock_deg = float(robot_ref_pose[5])

                    print(f"[Control] CLUTCH engaged | rx_lock={rx_lock_deg:+.1f} rz_lock={rz_lock_deg:+.1f}")

                tx, ty, tz = map_vr_to_robot_mm(rpos, vr_ref_pos, robot_ref_pose)

                q_now = quat_normalize(rquat)
                if q_prev is not None and float(np.dot(q_now, q_prev)) < 0.0:
                    q_now = -q_now
                q_prev = q_now.copy()

                q_rel = quat_mul(quat_conj(q_ref), q_now)

                ang_j5 = twist_angle_about_axis(q_rel, AXIS_J5)
                delta_ry = np.degrees(ang_j5) * ROT_DIR[1]

                # 姿态：只让 RY 变，其它锁死
                t_rx = rx_lock_deg if LOCK_RX else (robot_ref_pose[3])
                t_ry = robot_ref_pose[4] + delta_ry
                t_rz = rz_lock_deg if LOCK_RZ else (robot_ref_pose[5])

                # 只允许 RY 微调
                t_ry += joy_dry

                # 滤波（注意：滤波也可能把锁死轴拉偏，所以锁死轴最后再强制一次）
                rot_target = np.array([t_rx, t_ry, t_rz], dtype=float)
                rot_filt = (1.0 - ALPHA_ROT) * rot_filt + ALPHA_ROT * rot_target
                t_rx, t_ry, t_rz = rot_filt.tolist()

                # 🔒 再强制锁死一次（最关键）
                if LOCK_RX:
                    t_rx = rx_lock_deg
                if LOCK_RZ:
                    t_rz = rz_lock_deg

                tx += joy_dx_mm
                ty += joy_dy_mm

                tx0, ty0, tz0, rx0, ry0, rz0, hit = clamp_pose(tx, ty, tz, t_rx, t_ry, t_rz)

                # 🔒 clamp 后仍然强制锁（防止 hit / 数值漂移）
                if LOCK_RX:
                    rx0 = rx_lock_deg
                    hit["rx"] = False
                if LOCK_RZ:
                    rz0 = rz_lock_deg
                    hit["rz"] = False

                now = time.time()
                if now - last_pose_send_t >= POSE_SEND_DT:
                    piper.EndPoseCtrl(
                        int(tx0 * 1000), int(ty0 * 1000), int(tz0 * 1000),
                        int(rx0 * 1000), int(ry0 * 1000), int(rz0 * 1000)
                    )
                    last_pose_send_t = now

                home_pose[:] = [tx0, ty0, tz0, rx0, ry0, rz0]

                now = time.time()
                if now - last_print >= PRINT_DT:
                    seq_str = f"seq={seq}" if seq is not None else "seq=?"
                    rx_age = (time.time() - last_rx_time) * 1000.0
                    loop_ms = (time.time() - t0) * 1000.0
                    lim_tag = "[LIM]" if any(hit.values()) else "[OK ]"

                    eps_xyz = 2.0
                    eps_rot = 1.0

                    xyz_msg = " | ".join([
                        fmt_limit("X", tx0, LIMIT_X[0], LIMIT_X[1], eps_xyz, "mm"),
                        fmt_limit("Y", ty0, LIMIT_Y[0], LIMIT_Y[1], eps_xyz, "mm"),
                        fmt_limit("Z", tz0, LIMIT_Z[0], LIMIT_Z[1], eps_xyz, "mm"),
                    ])
                    rot_msg = " | ".join([
                        fmt_limit("RX", rx0, LIMIT_RX[0], LIMIT_RX[1], eps_rot, "deg"),
                        fmt_limit("RY", ry0, LIMIT_RY[0], LIMIT_RY[1], eps_rot, "deg"),
                        fmt_limit("RZ", rz0, LIMIT_RZ[0], LIMIT_RZ[1], eps_rot, "deg"),
                    ])

                    print(f"{lim_tag} {seq_str} | {xyz_msg} || {rot_msg}")
                    print(
                        f"{seq_str} | dt={loop_ms:5.1f}ms | rx_age={rx_age:4.0f}ms | "
                        f"dRY(J5)={delta_ry:+6.1f}deg | "
                        f"LOCK_RX({rx_lock_deg:+.1f}) LOCK_RZ({rz_lock_deg:+.1f}) | "
                        f"Grip={gripper_cmd_mm:5.1f}mm"
                    )
                    last_print = now

            else:
                if is_clutch:
                    is_clutch = False
                    print("[Control] CLUTCH released")

            dt_sleep = DT - (time.time() - t0)
            if dt_sleep > 0:
                time.sleep(dt_sleep)

    except KeyboardInterrupt:
        pass
    finally:
        shared.running = False
        try:
            init_gripper_max_open(piper)
        except:
            pass
        print("[Main] Exit.")


if __name__ == "__main__":
    main()
