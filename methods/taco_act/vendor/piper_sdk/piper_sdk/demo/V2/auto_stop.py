#!/usr/bin/env python3
# -*-coding:utf8-*-
import time
import cv2
import numpy as np
from piper_sdk import *

# --- 机械臂与夹爪参数 ---
MAX_STROKE = 100 * 1000  # 100mm
MIN_STROKE = 50 * 1000   # 50mm (防夹伤限制)
GRIPPER_EFFORT = 1500    # 力度
CLOSE_SPEED = 100        # 闭合速度: 每帧移动 0.2mm (200单位)
                         # 假设相机30fps, 速度约为 6mm/s，这是一个比较慢的安全速度

# --- 相机设备索引 (需根据实际情况修改) ---
CAM_ID_1 = 8  # 第一个USB摄像头
CAM_ID_2 = 10  # 第二个USB摄像头 (根据你电脑连接情况，可能是1, 2, 4等)

class TactileProcessor:
    """
    将触觉算法封装为处理类，负责计算物理量
    """
    def __init__(self, name="Sensor"):
        self.name = name
        self.noise_threshold = 0.8
        self.flow_params = dict(
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0
        )
        self.baseline = None

    def reset_baseline(self, gray_frame):
        self.baseline = gray_frame.copy()
        print(f"✅ {self.name}: 触觉基准 (Baseline) 已重置")

    def process(self, curr_gray):
        """计算光流和 Fn"""
        if self.baseline is None:
            return None, None, None, None

        flow = cv2.calcOpticalFlowFarneback(
            self.baseline, curr_gray, None, **self.flow_params
        )
        fx, fy = flow[..., 0], flow[..., 1]
        mag = np.sqrt(fx ** 2 + fy ** 2)
        mask = mag > self.noise_threshold
        contact_px = np.sum(mask)

        metrics = {'Fn': 0.0, 'Area': contact_px}

        if contact_px > 100:
            metrics['Fn'] = np.mean(mag[mask])
        
        return flow, mag, mask, metrics

    def draw(self, img, flow, mag, mask, metrics):
        """绘制可视化界面"""
        vis = img.copy()
        
        # 顶部加个标题区分是哪个传感器
        cv2.putText(vis, self.name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        if metrics is None:
            # 如果还没初始化baseline，显示提示
            cv2.putText(vis, "Press 'r' to reset", (10, 80), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            return vis

        # 简单的光流可视化（为了性能，只画一部分）
        h, w = img.shape[:2]
        step = 20 # 稀疏画箭头
        y, x = np.mgrid[step//2:h:step, step//2:w:step].reshape(2, -1).astype(int)
        fx, fy = flow[y, x].T
        
        # 画箭头
        for i in range(len(x)):
            if mag[y[i], x[i]] > self.noise_threshold:
                cv2.arrowedLine(vis, (x[i], y[i]), 
                               (int(x[i]+fx[i]*2), int(y[i]+fy[i]*2)), 
                               (0, 255, 0), 1)

        # HUD 信息
        color = (0, 0, 255) if metrics['Fn'] > 0.5 else (0, 255, 0)
        info = f"Fn: {metrics['Fn']:.4f}"
        
        # 放在下方显示 Fn
        cv2.putText(vis, info, (10, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
        return vis

def main():
    # ---------------------------------------------------------
    # 1. 初始化机械臂
    # ---------------------------------------------------------
    piper = C_PiperInterface_V2("can0")
    piper.ConnectPort()
    
    print("🤖 正在使能机械臂...")
    while not piper.EnablePiper():
        time.sleep(0.01)
    print("✅ 机械臂已使能")

    # 初始化夹爪位置到最大 (100mm)
    print(f"🤖 初始化夹爪至最大张开 ({MAX_STROKE/1000}mm)...")
    piper.GripperCtrl(abs(MAX_STROKE), GRIPPER_EFFORT, 0x02, 0) # 复位
    time.sleep(0.5)
    piper.GripperCtrl(abs(MAX_STROKE), GRIPPER_EFFORT, 0x01, 0) # 使能并张开
    time.sleep(1.0)
    
    current_pos = MAX_STROKE # 记录当前软件位置

    # ---------------------------------------------------------
    # 2. 初始化双相机与触觉算法
    # ---------------------------------------------------------
    print(f"📷 正在打开摄像头 (ID: {CAM_ID_1}, {CAM_ID_2})...")
    cap1 = cv2.VideoCapture(CAM_ID_1)
    cap2 = cv2.VideoCapture(CAM_ID_2)

    if not cap1.isOpened() or not cap2.isOpened():
        print("❌ 无法打开其中一个或两个相机，请检查连接和 ID")
        return

    # 为两个传感器分别创建处理器
    tactile1 = TactileProcessor(name="Left Sensor")
    tactile2 = TactileProcessor(name="Right Sensor")
    
    # ---------------------------------------------------------
    # 3. 控制状态机
    # ---------------------------------------------------------
    is_auto_closing = False # 是否处于自动闭合模式
    stop_reason = ""

    print("\n" + "="*50)
    print("🚀 系统就绪！")
    print("⌨️  按 'r' : 重置两个传感器的 Baseline")
    print("⌨️  按 's' : 开始自动闭合（Start）")
    print("⌨️  按 'space' : 紧急停止")
    print("⌨️  按 'q' : 退出程序")
    print(f"⚙️  闭合范围: {MAX_STROKE/1000}mm -> {MIN_STROKE/1000}mm")
    print(f"⚙️  触觉阈值: 任意传感器 Fn > 1.0")
    print("="*50 + "\n")

    try:
        while True:
            # --- A. 视觉处理 (双路) ---
            ret1, frame1 = cap1.read()
            ret2, frame2 = cap2.read()
            
            if not ret1 or not ret2:
                print("❌ 视频流中断")
                break
            
            # 转灰度
            gray1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2GRAY)
            gray2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2GRAY)
            
            # 算法计算 (双路)
            flow1, mag1, mask1, metrics1 = tactile1.process(gray1)
            flow2, mag2, mask2, metrics2 = tactile2.process(gray2)
            
            # 可视化绘制 (双路)
            vis1 = tactile1.draw(frame1, flow1, mag1, mask1, metrics1)
            vis2 = tactile2.draw(frame2, flow2, mag2, mask2, metrics2)
            
            # 调整大小以便拼接 (假设两个相机分辨率可能不同，强制统一高度)
            h1, w1 = vis1.shape[:2]
            h2, w2 = vis2.shape[:2]
            if h1 != h2:
                vis2 = cv2.resize(vis2, (int(w2 * h1 / h2), h1))
            
            # 拼接显示
            combined_vis = np.hstack((vis1, vis2))

            # --- B. 逻辑控制 ---
            fn1 = metrics1['Fn'] if metrics1 else 0.0
            fn2 = metrics2['Fn'] if metrics2 else 0.0

            if is_auto_closing:
                # 1. 检查触觉阈值 (任意一个触发即停止)
                if fn1 > 1.0 or fn2 > 1.0:
                    is_auto_closing = False
                    trigger_sensor = "Left" if fn1 > 1.0 else "Right"
                    stop_reason = f"{trigger_sensor} 触发! Fn1={fn1:.2f}, Fn2={fn2:.2f}"
                    print(f"\n🛑 {stop_reason}")
                
                # 2. 检查行程下限
                elif current_pos <= MIN_STROKE:
                    is_auto_closing = False
                    stop_reason = "达到最小行程限制"
                    print(f"\n🛑 {stop_reason}")
                
                # 3. 执行闭合动作
                else:
                    current_pos -= CLOSE_SPEED
                    # 限制不要低于最小值
                    if current_pos < MIN_STROKE:
                        current_pos = MIN_STROKE
                    
                    # 发送指令
                    piper.GripperCtrl(abs(int(current_pos)), GRIPPER_EFFORT, 0x01, 0)
                    
                    # 在拼接图中央显示运行状态
                    cv2.putText(combined_vis, "AUTO CLOSING...", (combined_vis.shape[1]//2 - 100, 100), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)

            # --- C. 显示全局状态信息 ---
            status_text = f"Pos: {current_pos/1000:.1f}mm"
            if not is_auto_closing and stop_reason:
                status_text += f" | STOP: {stop_reason}"
            
            # 在底部绘制黑色背景条以便看清文字
            cv2.rectangle(combined_vis, (0, combined_vis.shape[0]-40), (combined_vis.shape[1], combined_vis.shape[0]), (0,0,0), -1)
            cv2.putText(combined_vis, status_text, (20, combined_vis.shape[0]-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            # 显示合成画面
            cv2.imshow("Dual Tactile-Gripper Control", combined_vis)

            # --- D. 键盘输入处理 ---
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'): # 退出
                break
            
            elif key == ord('r'): # 重置基准 (同时重置两个)
                tactile1.reset_baseline(gray1)
                tactile2.reset_baseline(gray2)
                stop_reason = "Baseline Reset (Both)"
            
            elif key == ord('s'): # 开始闭合
                if tactile1.baseline is None or tactile2.baseline is None:
                    print("⚠️ 请先按 'r' 初始化 Baseline！")
                else:
                    is_auto_closing = True
                    stop_reason = ""
                    print("▶️ 开始自动闭合...等待5s")
                    time.sleep(5)
            
            elif key == ord(' '): # 空格键急停
                if is_auto_closing:
                    is_auto_closing = False
                    stop_reason = "用户急停"
                    print("\n🛑 用户手动停止")

    except KeyboardInterrupt:
        print("程序中断")
    finally:
        cap1.release()
        cap2.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()