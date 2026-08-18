#!/usr/bin/env python3
# -*-coding:utf8-*-

import socket
import threading
import time
import re
import collections
import numpy as np
from piper_sdk import *

# ================= 配置参数 =================
HOST = "0.0.0.0"
PORT = 8000

# --- 位置参数 ---
VR_SCALE = 1.5           # 1.5倍位移放大
LIMIT_X = [50, 450]      # 前后限制 (mm)
LIMIT_Y = [-250, 250]    # 左右限制 (mm)
LIMIT_Z = [100, 350]     # 上下限制 (mm)

# --- 旋转参数 (新加) ---
# Unity 欧拉角: X(Pitch/俯仰), Y(Yaw/偏航), Z(Roll/翻滚)
# 映射系数: 1.0 为同向, -1.0 为反向, 0.0 为禁用
ROT_SCALE_PITCH = 1.0  # Unity X -> Robot RY (通常控制手腕上下扣)
ROT_SCALE_YAW   = 1.0  # Unity Y -> Robot RZ (通常控制手腕左右摆)
ROT_SCALE_ROLL  = 1.0  # Unity Z -> Robot RX (通常控制夹爪旋转)

# ================= 全局状态共享 =================
class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True
        
        # 实时数据
        self.r_pos = None    # [x, y, z] unity position
        self.r_rot = None    # [x, y, z] unity rotation (euler angles) <--- 新增
        self.r_grip = False  
        self.r_trig = False  
        self.exit_cmd = False
        self.has_new_data = False

shared_state = SharedState()

# ================= 正则与解析 =================
# 匹配: RPos: (x,y,z) 和 RRot: (x,y,z)
# 示例: RPos: (0.1, 0.2, 0.3) RRot: (30.0, 90.0, 0.0)
VAL_RE = re.compile(r"""
    (?P<tag>LPos|RPos|LRot|RRot)\s*:\s*
    \(\s*(?P<x>[-+]?[\d\.eE]+)\s*,\s*
       (?P<y>[-+]?[\d\.eE]+)\s*,\s*
       (?P<z>[-+]?[\d\.eE]+)\s*\)
""", re.VERBOSE)

def parse_line(line: str):
    line = line.strip()
    if not line: return

    # 1. 开关量
    local_grip = None; local_trig = None; local_exit = False
    parts = [p for p in line.split(";") if p]
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            k = k.strip(); v = v.strip()
            if k == "RGrip": local_grip = (v == "T")
            elif k == "RTrig": local_trig = (v == "T")
            elif k == "EXIT" and v == "T": local_exit = True

    # 2. 位置与旋转
    local_pos = None
    local_rot = None
    
    for m in VAL_RE.finditer(line):
        tag = m.group("tag")
        try:
            x, y, z = float(m.group("x")), float(m.group("y")), float(m.group("z"))
            if tag == "RPos":
                local_pos = [x, y, z]
            elif tag == "RRot": # <--- 解析旋转
                local_rot = [x, y, z]
        except ValueError:
            pass

    # 3. 更新状态
    with shared_state.lock:
        if local_exit: shared_state.exit_cmd = True
        if local_grip is not None: shared_state.r_grip = local_grip
        if local_trig is not None: shared_state.r_trig = local_trig
        if local_pos is not None: shared_state.r_pos = local_pos
        if local_rot is not None: shared_state.r_rot = local_rot # <--- 存储旋转

# ================= 网络线程 (保持不变) =================
def client_thread(conn, addr):
    try:
        with conn:
            data = b""
            while True:
                chunk = conn.recv(4096)
                if not chunk: break
                data += chunk
                while b"\n" in data:
                    line, data = data.split(b"\n", 1)
                    try:
                        parse_line(line.decode("ascii", errors="ignore"))
                    except: pass
    except: pass

def tcp_server_thread():
    print(f"[Network] Listening on {HOST}:{PORT}")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(32)
    srv.settimeout(1.0)
    while shared_state.running:
        try:
            conn, addr = srv.accept()
            threading.Thread(target=client_thread, args=(conn, addr), daemon=True).start()
        except socket.timeout: continue
        except: break

# ================= 辅助函数：角度计算 =================
def angle_diff(curr, start):
    """计算角度差，处理 0-360 的跳变"""
    diff = curr - start
    # 将差值规范化到 -180 ~ 180 之间
    while diff > 180: diff -= 360
    while diff < -180: diff += 360
    return diff

# ================= 主控制循环 =================
def main_control_loop():
    threading.Thread(target=tcp_server_thread, daemon=True).start()

    piper = C_PiperInterface_V2("can0")
    piper.ConnectPort()
    print("[Robot] Enabling...")
    while not piper.EnablePiper(): time.sleep(0.01)
    
    # 定义初始姿态 [X, Y, Z, RX, RY, RZ]
    # RX(Roll), RY(Pitch), RZ(Yaw)
    home_pose = [160.0, 0.0, 220.0, 0.0, 85.0, 0.0] 
    
    piper.MotionCtrl_2(0x01, 0x00, 100, 0x00)
    piper.EndPoseCtrl(*[int(v * 1000) for v in home_pose])
    piper.GripperCtrl(0, 1000, 0x01, 0)
    time.sleep(2.0)
    print("Remote Ready! Hold Grip to Move & Rotate.")

    # 状态机变量
    vr_ref_pos = None  # 按下瞬间的手柄位置
    vr_ref_rot = None  # 按下瞬间的手柄旋转
    robot_ref_pose = None # 按下瞬间的机械臂全姿态
    is_controlling = False

    try:
        while True:
            # 1. 读取数据
            with shared_state.lock:
                if shared_state.exit_cmd: break
                curr_pos = shared_state.r_pos
                curr_rot = shared_state.r_rot # Unity Euler (X, Y, Z)
                curr_grip = shared_state.r_grip
                curr_trig = shared_state.r_trig
            
            if curr_pos is not None and curr_rot is not None:
                
                # 2. Clutching 逻辑
                if curr_grip:
                    if not is_controlling:
                        # === START: 按下瞬间 ===
                        is_controlling = True
                        vr_ref_pos = list(curr_pos)
                        vr_ref_rot = list(curr_rot)
                        robot_ref_pose = list(home_pose) # 以当前机械臂目标为基准
                        print("[Control] Engaged")

                    # === UPDATE: 保持按下 ===
                    
                    # --- 位置计算 (XYZ) ---
                    d_x = (curr_pos[0] - vr_ref_pos[0]) * VR_SCALE
                    d_y = (curr_pos[1] - vr_ref_pos[1]) * VR_SCALE
                    d_z = (curr_pos[2] - vr_ref_pos[2]) * VR_SCALE
                    
                    # 映射: VR 前(Z)->Robot X, VR 右(X)->Robot Y-, VR 上(Y)->Robot Z
                    tx = robot_ref_pose[0] + (d_z * 1000)
                    ty = robot_ref_pose[1] - (d_x * 1000)
                    tz = robot_ref_pose[2] + (d_y * 1000)

                    # --- 旋转计算 (RX, RY, RZ) ---
                    # 计算 VR 角度增量 (处理环绕)
                    d_rot_x = angle_diff(curr_rot[0], vr_ref_rot[0]) # Unity Pitch
                    d_rot_y = angle_diff(curr_rot[1], vr_ref_rot[1]) # Unity Yaw
                    d_rot_z = angle_diff(curr_rot[2], vr_ref_rot[2]) # Unity Roll
                    
                    # 映射: (根据 Piper 构型调整)
                    # 假设: 
                    # Unity X (点头) -> Robot RY (手腕俯仰 Axis 5)
                    # Unity Y (转头) -> Robot RZ (手腕偏航 Axis 6/End) ? 或者 RX ?
                    # Unity Z (歪头) -> Robot RX (末端旋转 Axis 6) ?
                    
                    # 这里的映射需要根据你的手感来调，下面是一个通用猜测：
                    # Robot RX (通常是 Roll/翻滚) <--- Unity Z (Roll)
                    t_rx = robot_ref_pose[3] + (d_rot_z * ROT_SCALE_ROLL)
                    
                    # Robot RY (通常是 Pitch/俯仰) <--- Unity X (Pitch)
                    # 注意：Unity抬头可能是负值，需要测试符号
                    t_ry = robot_ref_pose[4] + (d_rot_x * ROT_SCALE_PITCH)
                    
                    # Robot RZ (通常是 Yaw/偏航) <--- Unity Y (Yaw)
                    t_rz = robot_ref_pose[5] + (d_rot_y * ROT_SCALE_YAW)

                    # --- 发送指令 ---
                    # 限制位置
                    tx = np.clip(tx, LIMIT_X[0], LIMIT_X[1])
                    ty = np.clip(ty, LIMIT_Y[0], LIMIT_Y[1])
                    tz = np.clip(tz, LIMIT_Z[0], LIMIT_Z[1])

                    # 实时更新 home_pose 方便下一次抓取接续
                    home_pose = [tx, ty, tz, t_rx, t_ry, t_rz]

                    # 发送 (注意角度也要 *1000 转为 0.001度)
                    piper.EndPoseCtrl(
                        int(tx * 1000), int(ty * 1000), int(tz * 1000),
                        int(t_rx * 1000), int(t_ry * 1000), int(t_rz * 1000)
                    )

                else:
                    if is_controlling:
                        is_controlling = False
                        print("[Control] Paused")
                
                # 3. 夹爪
                grip_val = 80 * 1000 if curr_trig else 0
                piper.GripperCtrl(abs(grip_val), 1000, 0x01, 0)

            time.sleep(0.02)

    except KeyboardInterrupt: pass
    finally:
        shared_state.running = False
        piper.GripperCtrl(0, 1000, 0x01, 0)

if __name__ == "__main__":
    main_control_loop()