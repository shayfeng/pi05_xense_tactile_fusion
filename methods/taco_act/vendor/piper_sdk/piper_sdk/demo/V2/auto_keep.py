#!/usr/bin/env python3
# -*-coding:utf8-*-
import time
import cv2
import numpy as np
from piper_sdk import *

# =============================================================================
# [配置区域] - 根据您的硬件和需求调整以下参数
# =============================================================================

# --- 1. 机械臂与夹爪物理参数 ---
# 注意：Piper SDK使用微米(0.001mm)作为单位，所以毫米需要乘以1000
MAX_STROKE = 100 * 1000   # 最大张开行程: 100mm (如果用的是小夹爪，请改为 70*1000)
MIN_STROKE = 50 * 1000    # 最小行程限制: 50mm (防止无物体时闭合过度，或者防止压坏厚传感器)
INIT_EFFORT = 1500        # 初始保持力: 约1.5N (轻轻夹住物体的力度)
MAX_EFFORT = 5000         # 最大力限制: 5.0N (保护电机和物体，不超过此值)
CLOSE_SPEED = 200         # 闭合速度: 每次循环减少的行程单位 (数值越大闭合越快)

# --- 2. [核心] 快速响应控制参数 (P控制) ---
# 当检测到物体掉落时，力矩计算公式：新增力矩 = 基础步长 + (滑动量 * Kp增益)
BASE_TIGHTEN_STEP = 100   # 基础步长：只要检测到打滑，至少增加这么多力矩
SLIP_GAIN_KP = 800        # 比例增益 (Kp)：响应灵敏度。
                          # -> 如果觉得反应太慢/力不够，把这个数改大 (如 1200)
                          # -> 如果觉得反应太剧烈/容易震荡，把这个数改小 (如 500)

RELAX_FORCE_STEP = 30     # 卸力速度：当物体稳定时，每次循环减小的力矩值。
                          # -> 设小一点可以让系统更稳定，避免"加力-卸力"反复跳变

# --- 3. 触觉/视觉算法阈值 ---
SLIP_THRESHOLD = 0.8      # 滑动触发阈值 (光流Sy分量)
                          # -> 也就是判定"物体正在掉"的灵敏度。数值越小越灵敏，但容易误触发。
FN_CONTACT_THRESH = 1   # 接触判定阈值 (Fn)
                          # -> 大于此值认为已经接触到物体，停止闭合。
FN_MAX_LIMIT = 4.0        # 最大压力保护 (Fn)
                          # -> 如果光流形变超过此值，说明压得非常紧了，禁止继续增加力矩。

class TactileProcessor:
    """
    触觉算法处理类：负责光流计算和数据提取
    """
    def __init__(self):
        # 噪声过滤阈值：忽略微小的光照变化噪声
        self.noise_threshold = 0.8
        
        # Farneback 光流法参数 (OpenCV标准参数，通常不用改)
        self.flow_params = dict(
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        self.baseline = None # 基准图像 (未受力时的图像)

    def reset_baseline(self, gray_frame):
        """重置基准图：将当前帧保存为零点"""
        self.baseline = gray_frame.copy()
        print("✅ 触觉基准 (Baseline) 已重置")

    def process(self, curr_gray):
        """
        核心算法：计算当前帧与基准帧的差异
        返回: 
        - flow_b: 光流向量场
        - metrics: 包含 Fn(压力) 和 Sy(滑移) 的字典
        """
        if self.baseline is None:
            return None, None, None, None
        
        # 计算光流：对比 基准帧 vs 当前帧
        flow_b = cv2.calcOpticalFlowFarneback(
            self.baseline, curr_gray, None, **self.flow_params
        )
        
        # fx_b: 水平方向形变, fy_b: 垂直方向形变
        fx_b, fy_b = flow_b[..., 0], flow_b[..., 1]
        
        # mag_b: 形变总模长 (代表受力大小)
        mag_b = np.sqrt(fx_b**2 + fy_b**2)
        
        # mask_b: 有效区域 (滤除噪声)
        mask_b = mag_b > self.noise_threshold
        
        # 计算物理指标
        metrics = {'Fn': 0.0, 'Sy': 0.0, 'Area': np.sum(mask_b)}
        if metrics['Area'] > 100: # 只有当有效面积足够大才计算
            metrics['Fn'] = np.mean(mag_b[mask_b]) # Fn: 平均形变程度 (代表正压力)
            metrics['Sy'] = np.mean(fy_b[mask_b])  # Sy: Y轴平均位移 (代表滑动)
        
        return flow_b, mag_b, mask_b, metrics

    def draw(self, img, flow, mag, mask, metrics, arm_data):
        """绘制可视化界面 (HUD)"""
        if metrics is None:
            # 提示初始化的文字
            cv2.putText(img, "Press 'r' to Reset", (10, 50), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            return img

        vis = img.copy()
        
        # --- 1. 绘制绿色光流箭头 ---
        h, w = img.shape[:2]
        step = 24 # 箭头稀疏度，越大越稀疏
        y, x = np.mgrid[step//2:h:step, step//2:w:step].reshape(2, -1).astype(int)
        if flow is not None:
            fx, fy = flow[y, x].T
            for i in range(len(x)):
                # 只在有形变的地方画箭头
                if mag[y[i], x[i]] > self.noise_threshold:
                    cv2.arrowedLine(vis, (x[i], y[i]), 
                                   (int(x[i]+fx[i]*2), int(y[i]+fy[i]*2)), 
                                   (0, 255, 0), 1)

        # --- 2. 绘制黑色背景板 ---
        cv2.rectangle(vis, (0, 0), (500, 200), (0,0,0), -1)
        
        # 获取数值
        sy_val = metrics['Sy']
        fn_val = metrics['Fn']
        is_slipping = abs(sy_val) > SLIP_THRESHOLD
        
        # --- 3. 颜色逻辑 ---
        # 压力颜色: 红色(过大) -> 绿色(正常) -> 灰色(无接触)
        clr_fn = (0, 0, 255) if fn_val > FN_MAX_LIMIT else ((0, 255, 0) if fn_val > FN_CONTACT_THRESH else (200, 200, 200))
        # 滑动颜色: 红色(打滑) -> 绿色(静止)
        clr_sy = (0, 0, 255) if is_slipping else (0, 255, 0)
        
        # --- 4. 绘制文字信息 ---
        cv2.putText(vis, f"Force(Fn): {fn_val:.3f} (Max:{FN_MAX_LIMIT})", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, clr_fn, 2)
        cv2.putText(vis, f"Slip(Sy): {sy_val:.3f} (Thresh:{SLIP_THRESHOLD})", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, clr_sy, 2)
        
        cv2.putText(vis, f"Torque: {arm_data['effort']} (Init:{INIT_EFFORT})", (10, 100), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(vis, f"Pos: {arm_data['pos']/1000:.1f} mm (FIXED)", (10, 130), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

        return vis

def main():
    # ================= 1. 初始化连接 =================
    piper = C_PiperInterface_V2("can0")
    piper.ConnectPort()
    print("Connecting...")
    # 等待机械臂使能
    while not piper.EnablePiper(): time.sleep(0.01)
    
    # ================= 2. 夹爪复位 =================
    print(f"Resetting Gripper to {MAX_STROKE/1000}mm...")
    # 先失能并设定目标位置
    piper.GripperCtrl(abs(MAX_STROKE), INIT_EFFORT, 0x02, 0)
    time.sleep(0.5)
    # 再使能，让夹爪张开
    piper.GripperCtrl(abs(MAX_STROKE), INIT_EFFORT, 0x01, 0)
    time.sleep(1.0)
    
    # 记录当前状态变量
    current_pos = MAX_STROKE
    current_effort = INIT_EFFORT

    # ================= 3. 打开相机 =================
    cap = cv2.VideoCapture(8) # 注意: 如果是笔记本自带相机可能是0，外接相机可能是1
    if not cap.isOpened(): return
    tactile = TactileProcessor()

    # ================= 4. 状态机定义 =================
    STATE_IDLE = 0      # 空闲
    STATE_CLOSING = 1   # 正在闭合
    STATE_HOLDING = 2   # 保持并自适应调整
    
    state = STATE_IDLE
    status_msg = "IDLE (Press 's')"
    last_dynamic_step = 0 # 用于UI显示上一次瞬间加了多少力

    print("\n" + "="*50)
    print("🚀 IMPULSIVE FORCE RESPONSE SYSTEM (爆发式响应系统)")
    print(f"⚙️ Kp Gain: {SLIP_GAIN_KP} (增益系数)")
    print(f"⚙️ Max Torque: {MAX_EFFORT} (最大力矩)")
    print("="*50 + "\n")

    try:
        while True:
            # --- A. 读取传感器 ---
            ret, frame = cap.read()
            if not ret: break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            
            # 读取机械臂真实状态
            gripper_msg = piper.GetArmGripperMsgs()
            real_effort = gripper_msg.gripper_state.grippers_effort
            arm_data = {'effort': real_effort, 'pos': current_pos}

            # 触觉算法处理
            flow, mag, mask, metrics = tactile.process(gray)
            vis = tactile.draw(frame, flow, mag, mask, metrics, arm_data)

            if metrics:
                fn, sy = metrics['Fn'], metrics['Sy']
            else:
                fn, sy = 0.0, 0.0

            # --- B. 核心控制逻辑 ---
            
            # [状态 1] 闭合阶段：寻找物体
            if state == STATE_CLOSING:
                status_msg = "CLOSING..."
                
                # 条件1: 碰到物体 (Fn 变大)
                if fn > FN_CONTACT_THRESH:
                    state = STATE_HOLDING
                    print(f"\n✅ Contact (Fn={fn:.2f}) -> HOLDING")
                
                # 条件2: 走到最小行程 (没抓到)
                elif current_pos <= MIN_STROKE:
                    state = STATE_HOLDING
                
                # 动作: 匀速闭合
                else:
                    current_pos -= CLOSE_SPEED
                    if current_pos < MIN_STROKE: current_pos = MIN_STROKE
                    piper.GripperCtrl(abs(int(current_pos)), int(current_effort), 0x01, 0)

            # [状态 2] 保持阶段：自适应调整 (核心)
            elif state == STATE_HOLDING:
                
                # 优先级 1: 安全保护 (Fn过大)
                # 如果压力已经超过 FN_MAX_LIMIT，无论是否打滑，都不再加力
                if fn > FN_MAX_LIMIT:
                    status_msg = "⚠️ MAX FN LIMIT!"
                    pass 

                # 优先级 2: 快速响应打滑 (Proportional Control)
                # 只要滑动值 abs(Sy) 超过阈值，立刻加力
                elif abs(sy) > SLIP_THRESHOLD:
                    status_msg = "⚠️ SLIP! SURGE FORCE!"
                    
                    # === 核心算法：P控制计算 ===
                    excess_slip = abs(sy) - SLIP_THRESHOLD  # 计算超出了多少
                    
                    # 动态增量 = 基础值 + (超出量 * 增益Kp)
                    # 这里的 int(...) 保证了力度是整数
                    dynamic_step = BASE_TIGHTEN_STEP + int(excess_slip * SLIP_GAIN_KP)
                    
                    last_dynamic_step = dynamic_step # 记录用于显示
                    
                    # 执行加力
                    if current_effort < MAX_EFFORT:
                        current_effort += dynamic_step
                        # 封顶限制
                        if current_effort > MAX_EFFORT: 
                            current_effort = MAX_EFFORT
                    
                    print(f"\r⚠️ Slip({sy:.2f}) -> Surge +{dynamic_step} -> Torque:{current_effort}", end="")
                    
                    # 发送指令: 仅改变力矩，位置保持不变
                    piper.GripperCtrl(abs(int(current_pos)), int(current_effort), 0x01, 0)

                # 优先级 3: 缓慢卸力 (Stabilization)
                # 如果没有打滑，且当前力矩大于初始力，则慢慢减小力矩
                elif current_effort > INIT_EFFORT:
                    status_msg = "STABILIZING..."
                    last_dynamic_step = 0
                    
                    current_effort -= RELAX_FORCE_STEP # 线性递减
                    if current_effort < INIT_EFFORT: current_effort = INIT_EFFORT
                    
                    print(f"\r♻️ Relax -> Torque:{current_effort}   ", end="")
                    piper.GripperCtrl(abs(int(current_pos)), int(current_effort), 0x01, 0)
                
                else:
                    status_msg = "STABLE"
                    last_dynamic_step = 0

            # --- C. 界面显示补充 ---
            # 如果刚刚发生了爆发式加力，在屏幕上显示红色的加力数值
            if last_dynamic_step > 0 and state == STATE_HOLDING:
                cv2.putText(vis, f"Surge: +{last_dynamic_step}", (300, 100), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

            cv2.putText(vis, f"MODE: {status_msg}", (10, vis.shape[0]-20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            
            cv2.imshow("Impulsive Gripper", vis)

            # --- D. 键盘控制 ---
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break # 退出
            elif key == ord('r'):
                # 重置逻辑
                tactile.reset_baseline(gray)
                state = STATE_IDLE
                current_pos = MAX_STROKE
                current_effort = INIT_EFFORT
                piper.GripperCtrl(abs(MAX_STROKE), INIT_EFFORT, 0x01, 0)
                print("\n🔄 Reset")
            elif key == ord('s'):
                # 开始逻辑
                if tactile.baseline is not None: 
                    # 延迟5秒方便手离开
                    print("\n▶️ Start Closing in 5 seconds...") 
                    time.sleep(5.0) 
                    state = STATE_CLOSING

    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()