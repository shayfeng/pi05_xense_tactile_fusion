import time
import threading
from pynput import keyboard
from piper_sdk import *

# =========================
# 参数（按你的夹爪实测：20mm ~ 100mm）
# =========================
CAN_IFACE = "can0"

SEND_PERIOD_S = 0.01     # 下发周期
ARM_SPEED = 100          # MotionCtrl_2 speed

# 关节步进（单位：度）
DEFAULT_STEP_DEG = 1.0

# 夹爪步进（单位：mm）
DEFAULT_GRIP_STEP_MM = 2.0

# 夹爪力度（与你测试脚本一致）
GRIPPER_EFFORT = 1500

# 夹爪范围（mm）
GRIP_MIN_MM = 20.0
GRIP_MAX_MM = 100.0

# 关节限位（单位：度）——按需要改
JOINT_LIMITS_DEG = [
    (-180.0, 180.0),
    (-180.0, 180.0),
    (-180.0, 180.0),
    (-180.0, 180.0),
    (-180.0, 180.0),
    (-180.0, 180.0),
]

# 你的关节换算
factor = 57295.7795  # 1000*180/pi

# =========================
# 内部状态
# =========================
lock = threading.Lock()
running = True

# 关节目标（度）
target_deg = [0.0] * 6
selected_joint = 0
step_deg = DEFAULT_STEP_DEG

# 夹爪目标（mm）
target_grip_mm = GRIP_MAX_MM
grip_step_mm = DEFAULT_GRIP_STEP_MM


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def deg_to_piper_unit(deg: float) -> int:
    # deg -> rad -> piper unit (rad*factor)
    return int(round(deg * (3.1415926 / 180.0) * factor))


def grip_mm_to_piper_unit(mm: float) -> int:
    # 你的 GripperCtrl / GetArmGripperMsgs 都是 /1000 => mm
    # 所以这里 mm -> (mm*1000)
    return int(round(mm * 1000.0))


def apply_joint_delta(j_idx: int, delta_deg: float):
    lo, hi = JOINT_LIMITS_DEG[j_idx]
    target_deg[j_idx] = clamp(target_deg[j_idx] + delta_deg, lo, hi)


def apply_grip_delta_mm(delta_mm: float):
    global target_grip_mm
    target_grip_mm = clamp(target_grip_mm + delta_mm, GRIP_MIN_MM, GRIP_MAX_MM)


def print_help():
    print("\n=== Piper Keyboard Teleop (Joints + Gripper 20~100mm) ===")
    print("1~6 : 选择关节")
    print("w/s : 当前关节 +/ -（步进：deg）")
    print("o/p : 夹爪 张开/闭合（步进：mm）")
    print("[/] : 关节步进 变小/变大")
    print("-/= : 夹爪步进 变小/变大")
    print("r   : 关节回零，夹爪到 100mm")
    print("q   : 退出")
    print("=========================================================\n")


def on_press(key):
    global selected_joint, step_deg, grip_step_mm, running
    try:
        k = key.char
    except AttributeError:
        return

    with lock:
        if k in ['1', '2', '3', '4', '5', '6']:
            selected_joint = int(k) - 1
            print(f"[select] joint {selected_joint+1}")

        elif k == 'w':
            apply_joint_delta(selected_joint, +step_deg)
            print(f"[joint{selected_joint+1}] {target_deg[selected_joint]:.2f} deg (step {step_deg:.2f})")

        elif k == 's':
            apply_joint_delta(selected_joint, -step_deg)
            print(f"[joint{selected_joint+1}] {target_deg[selected_joint]:.2f} deg (step {step_deg:.2f})")

        elif k == 'o':
            # 张开：mm 增大
            apply_grip_delta_mm(+grip_step_mm)
            print(f"[grip] {target_grip_mm:.1f} mm (step {grip_step_mm:.1f} mm)")

        elif k == 'p':
            # 闭合：mm 减小（最小 20mm）
            apply_grip_delta_mm(-grip_step_mm)
            print(f"[grip] {target_grip_mm:.1f} mm (step {grip_step_mm:.1f} mm)")

        elif k == '[':
            step_deg = max(0.1, step_deg * 0.8)
            print(f"[step_deg] {step_deg:.2f}")

        elif k == ']':
            step_deg = min(30.0, step_deg * 1.25)
            print(f"[step_deg] {step_deg:.2f}")

        elif k == '-':
            grip_step_mm = max(0.1, grip_step_mm * 0.8)
            print(f"[grip_step_mm] {grip_step_mm:.2f}")

        elif k == '=':
            grip_step_mm = min(20.0, grip_step_mm * 1.25)
            print(f"[grip_step_mm] {grip_step_mm:.2f}")

        elif k == 'r':
            for i in range(6):
                target_deg[i] = 0.0
            # 回到最大张开 100mm
            globals()['target_grip_mm'] = GRIP_MAX_MM
            print("[reset] joints -> 0 deg, gripper -> 100.0 mm")

        elif k == 'q':
            running = False
            print("[quit] stopping...")


def keyboard_thread():
    print_help()
    with keyboard.Listener(on_press=on_press) as listener:
        while running:
            time.sleep(0.05)
        listener.stop()


def init_gripper(piper: C_PiperInterface_V2):
    # 复位(0x02) + 使能(0x01)，与你的测试脚本一致
    max_u = grip_mm_to_piper_unit(GRIP_MAX_MM)
    piper.GripperCtrl(abs(max_u), GRIPPER_EFFORT, 0x02, 0)
    time.sleep(0.5)
    piper.GripperCtrl(abs(max_u), GRIPPER_EFFORT, 0x01, 0)
    time.sleep(1.0)


def main():
    global running

    piper = C_PiperInterface_V2(CAN_IFACE)
    piper.ConnectPort()

    print("正在使能机械臂...")
    while not piper.EnablePiper():
        time.sleep(0.01)
    print("机械臂已使能")

    print(f"初始化夹爪... 力度: {GRIPPER_EFFORT/1000:.2f}N，范围 {GRIP_MIN_MM:.0f}-{GRIP_MAX_MM:.0f}mm")
    init_gripper(piper)

    t = threading.Thread(target=keyboard_thread, daemon=True)
    t.start()

    last_print = 0.0
    try:
        while running:
            with lock:
                j_units = [deg_to_piper_unit(d) for d in target_deg]
                g_units = grip_mm_to_piper_unit(target_grip_mm)

            # 模式/速度设置
            piper.MotionCtrl_2(0x01, 0x01, ARM_SPEED, 0x00)

            # 下发关节 + 夹爪（夹爪维持 0x01 使能）
            piper.JointCtrl(j_units[0], j_units[1], j_units[2], j_units[3], j_units[4], j_units[5])
            piper.GripperCtrl(abs(g_units), GRIPPER_EFFORT, 0x01, 0)

            


            time.sleep(SEND_PERIOD_S)

    except KeyboardInterrupt:
        running = False

    print("Done.")


if __name__ == "__main__":
    main()
