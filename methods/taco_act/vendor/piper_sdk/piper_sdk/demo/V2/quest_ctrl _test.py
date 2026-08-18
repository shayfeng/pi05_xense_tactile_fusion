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
VR_SCALE = 1.5           # 灵敏度倍率：VR移动1米，机械臂移动 1.5米 (1.0 = 1:1)
ROBOT_VEL_FACTOR = 100   # 运动指令的速度百分比 (0-100)

# 机械臂安全范围 (mm) - 请根据实际环境调整
LIMIT_X = [50, 450]      # 前后
LIMIT_Y = [-250, 250]    # 左右
LIMIT_Z = [100, 350]     # 上下

# ================= 全局状态共享 =================
# 用于在网络线程和控制线程之间共享数据
class SharedState:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True
        
        # 实时数据
        self.r_pos = None    # [x, y, z] unity 坐标
        self.r_grip = False  # 右手 Grip 状态 (用于激活移动)
        self.r_trig = False  # 右手 Trigger 状态 (用于控制夹爪)
        self.exit_cmd = False
        
        # 状态标记
        self.has_new_data = False

shared_state = SharedState()

# ================= 正则与解析 (源自你的脚本) =================
# 匹配: RPos: (0.12, 0.45, 0.78)
POS_RE = re.compile(r"""
    (?P<tag>LPos|RPos)\s*:\s*
    \(\s*(?P<x>[-+]?[\d\.eE]+)\s*,\s*
       (?P<y>[-+]?[\d\.eE]+)\s*,\s*
       (?P<z>[-+]?[\d\.eE]+)\s*\)
""", re.VERBOSE)

def parse_line(line: str):
    """解析 Unity 发送的一行数据并更新全局状态"""
    line = line.strip()
    if not line:
        return

    # 1. 解析开关量 (Grip, Trigger, Exit)
    # 格式示例: LGrip=F;RGrip=T;...
    parts = [p for p in line.split(";") if p]
    
    local_grip = None
    local_trig = None
    local_exit = False

    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            k, v = k.strip(), v.strip()
            
            if k == "RGrip":
                local_grip = (v == "T")
            elif k == "RTrig":
                local_trig = (v == "T")
            elif k == "EXIT" and v == "T":
                local_exit = True

    # 2. 解析位置 (只关心右手 RPos)
    local_pos = None
    for m in POS_RE.finditer(line):
        tag = m.group("tag")
        if tag == "RPos":
            try:
                x = float(m.group("x"))
                y = float(m.group("y"))
                z = float(m.group("z"))
                local_pos = [x, y, z]
            except ValueError:
                pass

    # 3. 更新全局状态 (加锁)
    with shared_state.lock:
        if local_exit:
            shared_state.exit_cmd = True
        if local_grip is not None:
            shared_state.r_grip = local_grip
        if local_trig is not None:
            shared_state.r_trig = local_trig
        if local_pos is not None:
            shared_state.r_pos = local_pos
            shared_state.has_new_data = True

def client_thread(conn, addr):
    """处理单个 TCP 连接"""
    try:
        with conn:
            data = b""
            while True:
                # Quest 发送频率较高，每次包很小
                chunk = conn.recv(4096)
                if not chunk:
                    break
                data += chunk
                
                # 处理粘包/拆包
                while b"\n" in data:
                    line, data = data.split(b"\n", 1)
                    try:
                        s = line.decode("ascii", errors="ignore").strip()
                        parse_line(s)
                    except Exception as e:
                        pass # 忽略单行解析错误
    except Exception as e:
        # Unity 端断开连接是正常的(每帧断开)，不需要打印错误
        pass

def tcp_server_thread():
    """TCP 服务器监听线程"""
    print(f"[Network] Listening TCP on {HOST}:{PORT}")
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(32)
    
    # 设置非阻塞或超时，以便能响应主程序的退出信号
    srv.settimeout(1.0) 

    while shared_state.running:
        try:
            conn, addr = srv.accept()
            # 开启子线程处理该次连接
            t = threading.Thread(target=client_thread, args=(conn, addr), daemon=True)
            t.start()
        except socket.timeout:
            continue
        except Exception as e:
            print(f"[Network] Server error: {e}")
            break
    print("[Network] Server stopped.")

# ================= 机械臂控制逻辑 =================

# def map_vr_to_robot(vr_pos, vr_start_pos, robot_start_pose):
#     """
#     将 VR 的相对位移映射到机械臂的绝对坐标
#     VR坐标系: X右, Y上, Z前
#     Robot坐标系: X前, Y左, Z上 (假设)
#     """
#     # 计算 VR 增量 (Unity 单位: 米)
#     delta_x = (vr_pos[0] - vr_start_pos[0]) * VR_SCALE
#     delta_y = (vr_pos[1] - vr_start_pos[1]) * VR_SCALE
#     delta_z = (vr_pos[2] - vr_start_pos[2]) * VR_SCALE

#     # 基础位置 (Robot 单位: mm)
#     base_x, base_y, base_z = robot_start_pose[0], robot_start_pose[1], robot_start_pose[2]

#     # 映射逻辑 (根据实际坐姿调整符号)
#     # Robot X (前) <--- VR Z (前) +
#     # Robot Y (左) <--- VR X (右) - (假设 Robot Y向左为正)
#     # Robot Z (上) <--- VR Y (上) +
    
#     target_x = base_x + (delta_z * 1000) 
#     target_y = base_y - (delta_x * 1000) # 注意：如果你的机械臂Y向左为正，这里VR X(右)应该减
#     target_z = base_z + (delta_y * 1000)

#     # 安全限位
#     target_x = np.clip(target_x, LIMIT_X[0], LIMIT_X[1])
#     target_y = np.clip(target_y, LIMIT_Y[0], LIMIT_Y[1])
#     target_z = np.clip(target_z, LIMIT_Z[0], LIMIT_Z[1])

#     return int(target_x), int(target_y), int(target_z)
# 修改 map_vr_to_robot，确保计算过程清晰（输入输出都是 mm）
def map_vr_to_robot(vr_pos, vr_start_pos, robot_start_pose):
    """
    计算目标位置（单位：mm）
    """
    # 1. 计算 VR 增量 (Unity 单位: 米)
    delta_x = (vr_pos[0] - vr_start_pos[0]) * VR_SCALE
    delta_y = (vr_pos[1] - vr_start_pos[1]) * VR_SCALE
    delta_z = (vr_pos[2] - vr_start_pos[2]) * VR_SCALE

    # 2. 基础位置 (Robot 单位: mm)
    # 注意：home_pose 是 [x, y, z, rx, ry, rz]
    base_x = robot_start_pose[0]
    base_y = robot_start_pose[1]
    base_z = robot_start_pose[2]

    # 3. 映射逻辑 (VR -> Robot)
    # VR 前(Z) -> Robot 前(X)
    target_x = base_x + (delta_z * 1000) # 米转毫米
    # VR 右(X) -> Robot 左(Y) (根据你的实际方向调整符号)
    target_y = base_y - (delta_x * 1000) 
    # VR 上(Y) -> Robot 上(Z)
    target_z = base_z + (delta_y * 1000)

    # 4. 安全限位 (mm)
    target_x = np.clip(target_x, LIMIT_X[0], LIMIT_X[1])
    target_y = np.clip(target_y, LIMIT_Y[0], LIMIT_Y[1])
    target_z = np.clip(target_z, LIMIT_Z[0], LIMIT_Z[1])

    # 返回毫米值，发送时再转微米
    return int(target_x), int(target_y), int(target_z)

def main_control_loop():
    # 1. 启动网络线程
    net_thread = threading.Thread(target=tcp_server_thread, daemon=True)
    net_thread.start()

    # 2. 初始化机械臂
    piper = C_PiperInterface_V2("can0")
    piper.ConnectPort()
    print("[Robot] Activating Piper...")
    while not piper.EnablePiper():
        time.sleep(0.01)
    
    # 3. 归位到初始姿态
    # X, Y, Z, RX, RY, RZ
    home_pose = [180.0, 0.0, 200.0, 0.0, 85.0, 0.0] 
    print("[Robot] Moving to HOME...")
    
    # 使用 MotionCtrl_2 设置速度
    piper.MotionCtrl_2(0x01, 0x00, ROBOT_VEL_FACTOR, 0x00)
    
    piper.EndPoseCtrl(
        *[int(val * 1000) for val in home_pose]
    )
    piper.GripperCtrl(0, 1000, 0x01, 0) # 张开夹爪
    time.sleep(2.0)

    print("=========================================")
    print(" 遥操作就绪！")
    print(" [按住 右手 Grip] : 移动机械臂")
    print(" [按住 右手 Trig] : 闭合夹爪")
    print(" [按下 左手 Y]    : 退出程序")
    print("=========================================")

    # 遥操作状态机变量
    # ... 在 main_control_loop 函数内部 ...

    # 遥操作状态机变量
    vr_ref_pos = None     
    robot_ref_pose = None 
    is_controlling = False

    try:
        while True:
            # --- 1. 获取最新状态 ---
            curr_pos = None
            curr_grip = False
            curr_trig = False
            do_exit = False

            with shared_state.lock:
                if shared_state.exit_cmd: do_exit = True
                curr_pos = shared_state.r_pos
                curr_grip = shared_state.r_grip
                curr_trig = shared_state.r_trig
            
            if do_exit:
                print("[Main] Exit command received.")
                break
            
            if curr_pos is not None:
                # --- 2. 移动逻辑 (Deadman Switch) ---
                if curr_grip:
                    # [关键修复] 上升沿：记录参考点
                    if not is_controlling:
                        print("[Control] Start Moving")
                        is_controlling = True
                        vr_ref_pos = list(curr_pos)  # 复制值
                        # 使用当前的 home_pose 作为基准，这里必须用 list() 复制一份副本！
                        # 否则 robot_ref_pose 会随 home_pose 变化，导致双重累积误差
                        robot_ref_pose = list(home_pose) 

                    # 计算目标位置 (mm)
                    tx, ty, tz = map_vr_to_robot(curr_pos, vr_ref_pos, robot_ref_pose)
                    
                    # 打印调试 (查看计算出的毫米值是否在变)
                    # print(f"Target(mm): {tx}, {ty}, {tz}")

                    # [关键修复] 发送指令 (mm -> um)
                    # 姿态保持不变 (home_pose[3~5]已经是度数，SDK需要微度? 不，SDK MotionCtrl通常角度单位各异)
                    # 根据你的示例: RX = round(position[3]*factor)，说明角度也要 *1000 (0.001度)
                    piper.EndPoseCtrl(
                        tx * 1000,       # X (um)
                        ty * 1000,       # Y (um)
                        tz * 1000,       # Z (um)
                        int(home_pose[3] * 1000), # RX (0.001 deg)
                        int(home_pose[4] * 1000), # RY
                        int(home_pose[5] * 1000)  # RZ
                    )
                    
                    # 更新 home_pose 的位置部分，以便下次松手后再抓起时，从新位置开始
                    # 注意：只更新位置，不更新列表引用
                    home_pose[0] = tx
                    home_pose[1] = ty
                    home_pose[2] = tz

                else:
                    if is_controlling:
                        print("[Control] Stop Moving (Paused)")
                        is_controlling = False
                    
                # --- 3. 夹爪逻辑 ---
                # 假设行程 0-100mm, SDK单位 um
                # 你的示例: GripperCtrl(abs(joint_6), 1000, 0x01, 0)
                # joint_6 是 position[6]*factor
                gripper_val = 80 * 1000 if curr_trig else 0 
                piper.GripperCtrl(abs(gripper_val), 1000, 0x01, 0)

            time.sleep(0.02)
# ...

    except KeyboardInterrupt:
        print("用户中断")
    finally:
        shared_state.running = False
        # 归位或放松
        piper.GripperCtrl(0, 1000, 0x01, 0)
        time.sleep(1)

if __name__ == "__main__":
    main_control_loop()