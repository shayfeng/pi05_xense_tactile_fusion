#!/usr/bin/env python3
# -*-coding:utf8-*-
import time
from piper_sdk import *

def main():
    piper = C_PiperInterface_V2("can0")
    piper.ConnectPort()
    
    print("正在使能机械臂...")
    while not piper.EnablePiper():
        time.sleep(0.01)
    print("机械臂已使能")

    # --- 参数设置 ---
    MAX_STROKE = 100 * 1000  
    MIN_STROKE = 20 * 1000   
    STEP = 2 * 1000          
    

    GRIPPER_EFFORT = 1500 

    current_pos = MAX_STROKE

    # --- 初始化 ---
    print(f"初始化... 力度: {GRIPPER_EFFORT/1000}N")
    # 先发送 0x02 复位
    piper.GripperCtrl(abs(MAX_STROKE), GRIPPER_EFFORT, 0x02, 0)
    time.sleep(0.5)
    # 再发送 0x01 使能
    piper.GripperCtrl(abs(MAX_STROKE), GRIPPER_EFFORT, 0x01, 0)
    time.sleep(1.0) 
    
    print(f"当前模式: 键盘控制 (步进: {STEP/1000}mm)")
    print(f"当前力度: {GRIPPER_EFFORT} ({GRIPPER_EFFORT/1000}N)")
    print("操作: 'o'=张开, 'c'=闭合, 'q'=退出")

    try:
        while True:
            # 获取真实位置反馈
            gripper_msg = piper.GetArmGripperMsgs()
            real_pos = gripper_msg.gripper_state.grippers_angle / 1000.0
            
            # 打印状态
            print(f"\r目标: {current_pos/1000:.1f}mm | 真实: {real_pos:.1f}mm >> ", end="")
            
            key = input()
            target_changed = False

            if key.lower() == 'o':
                if current_pos + STEP <= MAX_STROKE:
                    current_pos += STEP
                    target_changed = True
                else:
                    if current_pos < MAX_STROKE:
                        current_pos = MAX_STROKE
                        target_changed = True
                    else:
                        print(f"\n已达到最大张开行程！")

            elif key.lower() == 'c':
                if current_pos - STEP >= MIN_STROKE:
                    current_pos -= STEP
                    target_changed = True
                else:
                    if current_pos > MIN_STROKE:
                        current_pos = MIN_STROKE
                        target_changed = True
                    else:
                        print(f"\n已达到最小限制 ({MIN_STROKE/1000}mm)！")

            elif key.lower() == 'q':
                print("\n退出")
                break
            
            if target_changed:
                print(f"执行 -> 目标: {current_pos/1000:.1f} mm")
                piper.GripperCtrl(abs(current_pos), GRIPPER_EFFORT, 0x01, 0)
            
            time.sleep(0.01)

    except KeyboardInterrupt:
        print("\n中断")

if __name__ == "__main__":
    main()