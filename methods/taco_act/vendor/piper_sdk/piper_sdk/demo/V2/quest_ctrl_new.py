#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
piper_teleop_unity_tcp_v2_2.py  (对齐新版 C# 协议 / 夹爪初始化=最大张开 / RTrig=0开 1闭)

✅ 已按你要求替换：
- 启动时：夹爪先 0x02 复位，再 0x01 使能并“张开到最大”
- RTrig=0.0 -> 全开（MAX_STROKE）
- RTrig=1.0 -> 全闭（0）
- a/b：微调夹爪开合
  - a：微微打开（stroke + step）
  - b：微微闭合（stroke - step）
- RPos/RRot：末端 6D（位置+姿态）
- 右手 Grip：clutch（按住跟随；松开冻结）
- 事件：a/b/PauseL/EXIT 可接收并触发
- 摇杆微调：
  - RJoy(x,y)：微调末端位置（Y / X）
  - LJoy(x,y)：微调末端角度（RZ / RY）
- 姿态：angle wrap + 增量限幅 + 低通滤波

注意：
- MAX_STROKE 单位：按你用法是 “um(微米)” (例如 100mm -> 100000)
- EndPoseCtrl：位置(mm)*1000 -> um；角度(deg)*1000 -> mdeg（保持你一贯写法）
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

# --- 控制频率 ---
CTRL_HZ = 50
DT = 1.0 / CTRL_HZ

# --- 位置映射 ---
VR_SCALE = 1.5
ROBOT_VEL_FACTOR = 100

# --- 机械臂安全范围 (mm) ---
LIMIT_X = [50, 450]
LIMIT_Y = [-250, 250]
LIMIT_Z = [100, 350]

# --- 姿态映射系数（按你手感调整正负）---
# Unity 欧拉角: X(Pitch), Y(Yaw), Z(Roll)
ROT_SCALE_PITCH = 1.0   # Unity X -> Robot RY
ROT_SCALE_YAW   = 1.0   # Unity Y -> Robot RZ
ROT_SCALE_ROLL  = 1.0   # Unity Z -> Robot RX

# --- 姿态稳定 ---
MAX_DANG = 120.0        # 单次 clutch 姿态增量限幅(度)
ALPHA_ROT = 0.25        # 低通滤波 0~1（越小越稳）

# --- 姿态限位（示例，按你真实可动范围调）---
LIMIT_RX = [-180.0, 180.0]
LIMIT_RY = [0.0, 150.0]
LIMIT_RZ = [-180.0, 180.0]

# --- 夹爪控制（按你的初始化写法）---
# ✅ 最大张开：100mm -> 100000um（你可以按实际行程修改）
MAX_STROKE = 100000          # um  (100mm)
GRIPPER_EFFORT = 1000        # 力/速度（按你原来用法）
GRIPPER_STEP_MM = 1.0        # a/b 每次微调(mm)

# --- 摇杆微调 ---
JOY_DEADZONE = 0.10
JOY_POS_SPEED_MM_S = 60.0
JOY_ROT_SPEED_DEG_S = 45.0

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
        self.r_rot = None          # [x,y,z] degrees (0~360)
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

def angle_diff(curr: float, start: float) -> float:
    """Unity 欧拉角 0~360 跳变 -> 返回 -180~180 的差值"""
    diff = curr - start
    while diff > 180.0:
        diff -= 360.0
    while diff < -180.0:
        diff += 360.0
    return diff

def clamp_pose(x, y, z, rx, ry, rz):
    x = float(np.clip(x, LIMIT_X[0], LIMIT_X[1]))
    y = float(np.clip(y, LIMIT_Y[0], LIMIT_Y[1]))
    z = float(np.clip(z, LIMIT_Z[0], LIMIT_Z[1]))
    rx = float(np.clip(rx, LIMIT_RX[0], LIMIT_RX[1]))
    ry = float(np.clip(ry, LIMIT_RY[0], LIMIT_RY[1]))
    rz = float(np.clip(rz, LIMIT_RZ[0], LIMIT_RZ[1]))
    return x, y, z, rx, ry, rz


# ================= 解析一行数据 =================
def parse_line(line: str):
    line = line.strip()
    if not line:
        return

    line_l = line.lower()

    # --- 事件包（单行）---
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

    # --- 连续包：解析 key=value (RGrip, RTrig ...) ---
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

    # 摇杆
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

    # 位姿：RPos / RRot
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


# ================= 映射：VR -> Robot 位置（mm） =================
def map_vr_to_robot_mm(vr_pos_m, vr_ref_pos_m, robot_ref_pose_mm_deg):
    """
    VR: X右 Y上 Z前 (m)
    Robot: X前 Y左 Z上 (mm) —— 保持你旧映射
    """
    dx = (vr_pos_m[0] - vr_ref_pos_m[0]) * VR_SCALE
    dy = (vr_pos_m[1] - vr_ref_pos_m[1]) * VR_SCALE
    dz = (vr_pos_m[2] - vr_ref_pos_m[2]) * VR_SCALE

    base_x, base_y, base_z = robot_ref_pose_mm_deg[0], robot_ref_pose_mm_deg[1], robot_ref_pose_mm_deg[2]

    tx = base_x + dz * 1000.0
    ty = base_y - dx * 1000.0     # 方向反了就改成 +dx
    tz = base_z + dy * 1000.0

    tx = float(np.clip(tx, LIMIT_X[0], LIMIT_X[1]))
    ty = float(np.clip(ty, LIMIT_Y[0], LIMIT_Y[1]))
    tz = float(np.clip(tz, LIMIT_Z[0], LIMIT_Z[1]))
    return tx, ty, tz


# ================= 夹爪：初始化最大张开（你的代码） =================
def init_gripper_max_open(piper: C_PiperInterface_V2):
    print(f"🤖 初始化夹爪至最大张开 ({MAX_STROKE/1000:.1f}mm)...")
    # 复位
    piper.GripperCtrl(abs(int(MAX_STROKE)), GRIPPER_EFFORT, 0x02, 0)
    time.sleep(0.5)
    # 使能并张开到最大
    piper.GripperCtrl(abs(int(MAX_STROKE)), GRIPPER_EFFORT, 0x01, 0)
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

    # 初始姿态 [X,Y,Z,RX,RY,RZ] (mm/deg)
    home_pose = [180.0, 0.0, 200.0, 0.0, 85.0, 0.0]

    piper.MotionCtrl_2(0x01, 0x00, ROBOT_VEL_FACTOR, 0x00)
    piper.EndPoseCtrl(*[int(v * 1000) for v in home_pose])

    # ✅ 启动时夹爪最大张开（按你的初始化逻辑）
    init_gripper_max_open(piper)

    print("=========================================")
    print(" Teleop Ready (Unity TCP v2.2)")
    print(f" - Gripper: START -> MAX OPEN ({MAX_STROKE/1000:.1f}mm)")
    print(" - RTrig: 0->OPEN(MAX)  1->CLOSE(0)")
    print(" - Right Grip: CLUTCH hold-to-move")
    print(" - a: 微微打开夹爪  b: 微微闭合夹爪")
    print(" - RJoy: 微调位置(X/Y)   LJoy: 微调角度(RZ/RY)")
    print(" - PauseL: 暂停/继续 (toggle)   EXIT: 退出")
    print("=========================================")

    # ---- 状态机 ----
    vr_ref_pos = None
    vr_ref_rot = None
    robot_ref_pose = None
    is_clutch = False
    paused = False

    # 姿态滤波状态
    rot_filt = np.array([home_pose[3], home_pose[4], home_pose[5]], dtype=float)

    # 夹爪偏置（以“stroke(开口)”为基准更直观）
    # a -> stroke 增大（更开），b -> stroke 减小（更闭）
    stroke_bias_um = 0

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

                # 清事件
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

            # ---- a/b 微调（单位 um）----
            step_um = int(GRIPPER_STEP_MM * 1000)  # 1mm -> 1000um
            if a_evt:
                stroke_bias_um = int(np.clip(stroke_bias_um + step_um, -MAX_STROKE, MAX_STROKE))
                print(f"[Event] a -> stroke_bias_um={stroke_bias_um} (more open)")
            if b_evt:
                stroke_bias_um = int(np.clip(stroke_bias_um - step_um, -MAX_STROKE, MAX_STROKE))
                print(f"[Event] b -> stroke_bias_um={stroke_bias_um} (more close)")

            # ---- 夹爪映射：关键对齐 ----
            # 你定义：RTrig=0 全开(MAX_STROKE), RTrig=1 全闭(0)
            # stroke_um = (1-rtrig)*MAX_STROKE + bias
            # 另外：当 rtrig 很小（接近全开）时，把 bias 归零，避免残留导致“没按扳机还在动”
            if rtrig < 0.02:
                stroke_bias_um = 0

            stroke_um = int((1.0 - rtrig) * MAX_STROKE) + stroke_bias_um
            stroke_um = int(np.clip(stroke_um, 0, MAX_STROKE))
            piper.GripperCtrl(abs(stroke_um), GRIPPER_EFFORT, 0x01, 0)

            # 没有位姿就不做运动
            if rpos is None or rrot is None:
                dt_sleep = DT - (time.time() - t0)
                if dt_sleep > 0:
                    time.sleep(dt_sleep)
                continue

            # ---- 右摇杆：位置微调（mm）----
            # rjoy.x -> Robot Y, rjoy.y -> Robot X
            joy_dx_mm = (rjoy[1] * JOY_POS_SPEED_MM_S) * DT   # 前后 -> X
            joy_dy_mm = (rjoy[0] * JOY_POS_SPEED_MM_S) * DT   # 左右 -> Y
            joy_dz_mm = 0.0

            # ---- 左摇杆：角度微调（deg）----
            # ljoy.x -> RZ, ljoy.y -> RY
            joy_drz = (ljoy[0] * JOY_ROT_SPEED_DEG_S) * DT
            joy_dry = (ljoy[1] * JOY_ROT_SPEED_DEG_S) * DT
            joy_drx = 0.0

            # ---- clutch（右手 Grip 按住才跟随）----
            if rgrip and (not paused):
                if not is_clutch:
                    is_clutch = True
                    vr_ref_pos = list(rpos)
                    vr_ref_rot = list(rrot)
                    robot_ref_pose = list(home_pose)
                    rot_filt = np.array([home_pose[3], home_pose[4], home_pose[5]], dtype=float)
                    print("[Control] CLUTCH engaged")

                # 位置映射（mm）
                tx, ty, tz = map_vr_to_robot_mm(rpos, vr_ref_pos, robot_ref_pose)

                # 姿态增量（deg）
                d_rot_x = angle_diff(rrot[0], vr_ref_rot[0])  # Unity X
                d_rot_y = angle_diff(rrot[1], vr_ref_rot[1])  # Unity Y
                d_rot_z = angle_diff(rrot[2], vr_ref_rot[2])  # Unity Z

                d_rot_x = float(np.clip(d_rot_x, -MAX_DANG, MAX_DANG))
                d_rot_y = float(np.clip(d_rot_y, -MAX_DANG, MAX_DANG))
                d_rot_z = float(np.clip(d_rot_z, -MAX_DANG, MAX_DANG))

                # 映射：Unity Z -> RX, Unity X -> RY, Unity Y -> RZ
                t_rx = robot_ref_pose[3] + d_rot_z * ROT_SCALE_ROLL
                t_ry = robot_ref_pose[4] + d_rot_x * ROT_SCALE_PITCH
                t_rz = robot_ref_pose[5] + d_rot_y * ROT_SCALE_YAW

                # 摇杆角度微调
                t_rx += joy_drx
                t_ry += joy_dry
                t_rz += joy_drz

                # 低通滤波（角度）
                rot_target = np.array([t_rx, t_ry, t_rz], dtype=float)
                rot_filt = (1.0 - ALPHA_ROT) * rot_filt + ALPHA_ROT * rot_target
                t_rx, t_ry, t_rz = rot_filt.tolist()

                # 摇杆位置微调
                tx += joy_dx_mm
                ty += joy_dy_mm
                tz += joy_dz_mm

                # 总限位
                tx, ty, tz, t_rx, t_ry, t_rz = clamp_pose(tx, ty, tz, t_rx, t_ry, t_rz)

                # 发送：mm->um, deg->mdeg
                piper.EndPoseCtrl(
                    int(tx * 1000), int(ty * 1000), int(tz * 1000),
                    int(t_rx * 1000), int(t_ry * 1000), int(t_rz * 1000)
                )

                home_pose[:] = [tx, ty, tz, t_rx, t_ry, t_rz]

                now = time.time()
                if now - last_print >= PRINT_DT:
                    print(f"RTrig={rtrig:.3f}  stroke_um={stroke_um} ({stroke_um/1000:.1f}mm open)  "
                          f"RJoy={rjoy} LJoy={ljoy}  "
                          f"Pose(mm/deg)=({tx:.1f},{ty:.1f},{tz:.1f},{t_rx:.1f},{t_ry:.1f},{t_rz:.1f})")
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
        # 安全：最大张开
        try:
            init_gripper_max_open(piper)
        except:
            pass
        print("[Main] Exit.")


if __name__ == "__main__":
    main()
