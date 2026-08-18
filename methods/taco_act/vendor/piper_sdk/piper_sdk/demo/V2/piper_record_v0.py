#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
piper_record_v0.py

Piper 独立数据记录器（仿照 LeRobot V2 record.py 的 episode/reset 逻辑）:contentReference[oaicite:2]{index=2}

功能：
- 只读连接 Piper：读取 Joint + Gripper（不 Enable、不发控制，避免与 teleop 冲突）
- 多相机 OpenCV 采集保存
- episode 以按键触发开始/结束；结束后进入 reset 模式，等待下一次开始
- 保存目录结构（LeRobot V2-like MVP）：
  root/
    meta/modality.json
    meta/dataset_info.json
    episode_000001/
      observations/state.npy          # [T, 13] = q(6)+dq(6)+grip_mm(1)
      actions.npy                     # [T, 7]  = dq_cmd(6)+grip_cmd(1) (若未提供 action 则为 0)
      timestamps.npy                  # [T]
      observations/images/<cam>/000000.jpg ...

按键：
- s : Start recording（开始录制 episode）
- e : End & Save episode（结束并保存）
- x : Re-record（丢弃当前 episode 缓冲，重新录）
- r : Reset mode toggle（进入/退出 reset 提示；一般结束后自动进入 reset）
- q : Quit（退出程序）
"""

import os
import cv2
import json
import time
import glob
import math
import queue
import argparse
import threading
import numpy as np
import re
import sys
from dataclasses import dataclass
from typing import Optional, Dict, Any, Tuple

# =========================
# Keyboard (non-blocking)
# =========================
class KeyPoller:
    """
    Linux/WSL: 使用 termios 做非阻塞单字符读取
    """
    def __init__(self):
        self.enabled = False
        self.fd = None
        self.old = None

    def __enter__(self):
        try:
            import termios, tty, fcntl
            self.fd = sys.stdin.fileno()
            self.old = termios.tcgetattr(self.fd)
            tty.setcbreak(self.fd)
            flags = fcntl.fcntl(self.fd, fcntl.F_GETFL)
            fcntl.fcntl(self.fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
            self.enabled = True
        except Exception:
            self.enabled = False
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.enabled:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
        return False

    def poll(self) -> Optional[str]:
        if not self.enabled:
            return None
        try:
            ch = sys.stdin.read(1)
            if ch:
                return ch
            return None
        except Exception:
            return None


# =========================
# Camera worker
# =========================
class CameraWorker:
    def __init__(self, name: str, src: str, width=640, height=480, fps=30):
        self.name = name
        self.src = src
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)

        self.cap = None
        self.lock = threading.Lock()
        self.latest = None  # (t, frame_bgr)
        self.running = False
        self.th = None

    def start(self):
        # src can be int index or path
        try:
            idx = int(self.src)
            self.cap = cv2.VideoCapture(idx)
        except ValueError:
            self.cap = cv2.VideoCapture(self.src)

        if not self.cap or not self.cap.isOpened():
            raise RuntimeError(f"[Camera:{self.name}] Open failed: {self.src}")

        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)

        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True)
        self.th.start()

    def stop(self):
        self.running = False
        if self.th:
            self.th.join(timeout=1.0)
        if self.cap:
            try:
                self.cap.release()
            except Exception:
                pass

    def _loop(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok and frame is not None:
                with self.lock:
                    self.latest = (time.time(), frame)
            else:
                time.sleep(0.01)

    def get_latest(self):
        with self.lock:
            return self.latest


# =========================
# Optional: Teleop action server
# Each line JSON: {"action":[dq1..dq6, grip_cmd], ...}
# =========================
class TeleopActionServer:
    def __init__(self, host="0.0.0.0", port=9001):
        self.host = host
        self.port = int(port)
        self.running = False
        self.latest = None  # (t, msg_dict)
        self.lock = threading.Lock()
        self.th = None

    def start(self):
        self.running = True
        self.th = threading.Thread(target=self._serve, daemon=True)
        self.th.start()

    def stop(self):
        self.running = False
        if self.th:
            self.th.join(timeout=1.0)

    def _serve(self):
        import socket
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.host, self.port))
        srv.listen(4)
        srv.settimeout(1.0)
        print(f"[TeleopActionServer] Listening on {self.host}:{self.port}")

        while self.running:
            try:
                conn, addr = srv.accept()
                conn.settimeout(1.0)
                print(f"[TeleopActionServer] Client connected: {addr}")
                threading.Thread(target=self._client_loop, args=(conn,), daemon=True).start()
            except socket.timeout:
                continue
            except Exception:
                break

        try:
            srv.close()
        except Exception:
            pass
        print("[TeleopActionServer] Stopped.")

    def _client_loop(self, conn):
        buf = b""
        with conn:
            while self.running:
                try:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        s = line.decode("utf-8", errors="ignore").strip()
                        if not s:
                            continue
                        try:
                            msg = json.loads(s)
                            with self.lock:
                                self.latest = (time.time(), msg)
                        except Exception:
                            pass
                except Exception:
                    break

    def get_latest(self):
        with self.lock:
            return self.latest


# =========================
# Piper state reader (robust)
# =========================
@dataclass
class RobotState:
    q_rad: np.ndarray        # (6,)
    dq_rad_s: np.ndarray     # (6,) -> currently zeros
    gripper_mm: float        # mm


JOINT_RE = re.compile(r"Joint\s+([1-6])\s*:\s*([-+]?\d+)")
GRIP_RE = re.compile(r"grippers_angle\s*:\s*([-+]?\d+)\s*,\s*([-+]?\d+(?:\.\d+)?)")

def build_piper_reader(can_iface: str):
    """
    只读连接 Piper:
    - Joint: mdeg (0.001 deg) -> rad
    - Gripper: grippers_angle raw/1000 -> mm (与你打印一致：99200 -> 99.200)
    """
    try:
        from piper_sdk import C_PiperInterface_V2  # type: ignore
    except Exception as e:
        raise RuntimeError(f"piper_sdk import failed: {e}")

    piper = C_PiperInterface_V2(can_iface)
    piper.ConnectPort()
    print(f"[Robot] Connected to Piper on {can_iface} (read-only).")

    MDEG_TO_RAD = math.pi / 180000.0

    def _get_attr_any(obj, names, default=None):
        for n in names:
            if hasattr(obj, n):
                return getattr(obj, n)
        return default

    def _parse_joint_from_str(s: str) -> np.ndarray:
        vals = [0.0] * 6
        for m in JOINT_RE.finditer(s):
            idx = int(m.group(1)) - 1
            vals[idx] = float(m.group(2))
        return np.array(vals, dtype=np.float32)

    def _parse_grip_from_str(s: str) -> float:
        m = GRIP_RE.search(s)
        if not m:
            return -1.0
        raw = float(m.group(1))
        # float_val = float(m.group(2))  # 99.200（可用来校验）
        return raw / 1000.0

    def _read() -> RobotState:
        # ---- joints ----
        jm = piper.GetArmJointMsgs()  # :contentReference[oaicite:3]{index=3}
        q_mdeg = None

        # (1) 尝试字段
        # 常见可能：joint1..joint6 / Joint1..Joint6 / joints(list)
        joints_list = _get_attr_any(jm, ["joints", "joint_states", "JointStates"], None)
        if isinstance(joints_list, (list, tuple)) and len(joints_list) >= 6:
            q_mdeg = np.array([float(joints_list[i]) for i in range(6)], dtype=np.float32)
        else:
            vals = []
            ok = True
            for i in range(1, 7):
                v = _get_attr_any(jm, [f"Joint{i}", f"joint{i}", f"joint_{i}", f"Joint_{i}"], None)
                if v is None:
                    ok = False
                    break
                vals.append(float(v))
            if ok:
                q_mdeg = np.array(vals, dtype=np.float32)

        # (2) fallback: parse from string (最稳，和你打印一致)
        if q_mdeg is None:
            q_mdeg = _parse_joint_from_str(str(jm))

        q_rad = q_mdeg * MDEG_TO_RAD

        # ---- gripper ----
        gm = piper.GetArmGripperMsgs()  # :contentReference[oaicite:4]{index=4}
        grip_mm = None

        angle_raw = _get_attr_any(gm, ["grippers_angle", "gripper_angle", "angle", "pos", "position"], None)
        if angle_raw is not None:
            grip_mm = float(angle_raw) / 1000.0
        else:
            grip_mm = _parse_grip_from_str(str(gm))

        dq = np.zeros(6, dtype=np.float32)  # 当前 demo 没速度字段，先置 0
        return RobotState(q_rad=q_rad.astype(np.float32), dq_rad_s=dq, gripper_mm=float(grip_mm))

    return _read


# =========================
# Dataset helpers (LeRobot V2-like MVP)
# =========================
def parse_cameras_arg(cameras_str: str) -> Dict[str, Dict[str, Any]]:
    obj = json.loads(cameras_str)
    assert isinstance(obj, dict) and obj, "cameras json must be a non-empty dict"
    return obj

def next_episode_id(root: str) -> int:
    os.makedirs(root, exist_ok=True)
    eps = sorted(glob.glob(os.path.join(root, "episode_*")))
    if not eps:
        return 1
    last = eps[-1].split("_")[-1]
    try:
        return int(last) + 1
    except Exception:
        return len(eps) + 1

def ensure_meta(root: str, hz: int, camera_names, task: str):
    meta_dir = os.path.join(root, "meta")
    os.makedirs(meta_dir, exist_ok=True)

    modality_path = os.path.join(meta_dir, "modality.json")
    if not os.path.exists(modality_path):
        modality = {
            "state": {
                "arm": {"start": 0, "end": 6},
                "arm_vel": {"start": 6, "end": 12},
                "gripper": {"start": 12, "end": 13}
            },
            "action": {
                "arm": {"start": 0, "end": 6},
                "gripper": {"start": 6, "end": 7}
            },
            "video": {name: {"original_key": f"observations/images/{name}"} for name in camera_names},
            "annotation": {
                "human.action.task_description": {"original_key": "task"}
            }
        }
        with open(modality_path, "w", encoding="utf-8") as f:
            json.dump(modality, f, indent=2, ensure_ascii=False)

    info_path = os.path.join(meta_dir, "dataset_info.json")
    if not os.path.exists(info_path):
        info = {
            "robot": "piper",
            "format": "lerobot_v2_like_mvp",
            "control_hz": hz,
            "cameras": list(camera_names),
            "default_task": task
        }
        with open(info_path, "w", encoding="utf-8") as f:
            json.dump(info, f, indent=2, ensure_ascii=False)


class EpisodeBuffer:
    def __init__(self):
        self.states = []
        self.actions = []
        self.timestamps = []
        self.action_raw = []

    def clear(self):
        self.states.clear()
        self.actions.clear()
        self.timestamps.clear()
        self.action_raw.clear()

    def add(self, ts: float, state_vec: np.ndarray, action_vec: np.ndarray, raw: Optional[Dict[str, Any]]):
        self.timestamps.append(float(ts))
        self.states.append(state_vec.astype(np.float32))
        self.actions.append(action_vec.astype(np.float32))
        if raw is not None:
            self.action_raw.append(raw)

    def size(self) -> int:
        return len(self.timestamps)


def save_episode(root: str, episode_id: int, cam_names, frames_by_cam, buf: EpisodeBuffer, img_ext="jpg", jpg_quality=90, task: str = ""):
    ep_dir = os.path.join(root, f"episode_{episode_id:06d}")
    obs_dir = os.path.join(ep_dir, "observations")
    img_root = os.path.join(obs_dir, "images")
    os.makedirs(img_root, exist_ok=True)

    # Save arrays
    state = np.stack(buf.states, axis=0) if buf.states else np.zeros((0, 13), dtype=np.float32)
    action = np.stack(buf.actions, axis=0) if buf.actions else np.zeros((0, 7), dtype=np.float32)
    ts = np.array(buf.timestamps, dtype=np.float64)

    os.makedirs(obs_dir, exist_ok=True)
    np.save(os.path.join(obs_dir, "state.npy"), state)
    np.save(os.path.join(ep_dir, "actions.npy"), action)
    np.save(os.path.join(ep_dir, "timestamps.npy"), ts)

    # Save task annotation
    with open(os.path.join(ep_dir, "task.txt"), "w", encoding="utf-8") as f:
        f.write(task.strip() + "\n")

    # Save images
    for cam in cam_names:
        d = os.path.join(img_root, cam)
        os.makedirs(d, exist_ok=True)
        frames = frames_by_cam.get(cam, [])
        for i, frame in enumerate(frames):
            path = os.path.join(d, f"{i:06d}.{img_ext}")
            if img_ext in ("jpg", "jpeg"):
                cv2.imwrite(path, frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)])
            else:
                cv2.imwrite(path, frame)

    # Optional raw action jsonl
    if buf.action_raw:
        with open(os.path.join(ep_dir, "teleop_action_raw.jsonl"), "w", encoding="utf-8") as f:
            for obj in buf.action_raw:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"[SAVE] episode_{episode_id:06d}: T={len(ts)}  -> {ep_dir}")


# =========================
# Main loop (record/reset like LeRobot)
# =========================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./piper_dataset", help="dataset root folder")
    ap.add_argument("--hz", type=int, default=50, help="record hz (建议=控制hz)")
    ap.add_argument("--can", type=str, default="can0", help="piper can iface")
    ap.add_argument("--task", type=str, default="(fill your task description)", help="task description saved per episode")
    ap.add_argument("--img_ext", type=str, default="jpg", choices=["jpg", "png"])
    ap.add_argument("--jpg_quality", type=int, default=90)

    ap.add_argument("--cameras", type=str, default='{"front":{"src":"0","width":640,"height":480,"fps":30},"wrist":{"src":"2","width":640,"height":480,"fps":30}}')

    # action server
    ap.add_argument("--listen_action", action="store_true", help="listen teleop action JSONL over TCP")
    ap.add_argument("--action_host", type=str, default="0.0.0.0")
    ap.add_argument("--action_port", type=int, default=9001)

    args = ap.parse_args()

    cameras_cfg = parse_cameras_arg(args.cameras)
    cam_names = list(cameras_cfg.keys())

    os.makedirs(args.root, exist_ok=True)
    ensure_meta(args.root, args.hz, cam_names, args.task)

    # Cameras
    cams = []
    for name, cfg in cameras_cfg.items():
        cw = CameraWorker(
            name=name,
            src=str(cfg.get("src")),
            width=int(cfg.get("width", 640)),
            height=int(cfg.get("height", 480)),
            fps=int(cfg.get("fps", 30)),
        )
        cw.start()
        cams.append(cw)
        print(f"[Camera] {name} src={cfg.get('src')} {cfg.get('width',640)}x{cfg.get('height',480)}@{cfg.get('fps',30)}")

    # Action server (optional)
    act_srv = None
    if args.listen_action:
        act_srv = TeleopActionServer(host=args.action_host, port=args.action_port)
        act_srv.start()

    # Piper reader
    read_state = build_piper_reader(args.can)

    # State machine
    episode_id = next_episode_id(args.root)
    mode = "IDLE"   # IDLE / RECORDING / RESET
    buf = EpisodeBuffer()
    frames_by_cam = {cam: [] for cam in cam_names}

    dt = 1.0 / float(args.hz)
    next_t = time.perf_counter()

    print("\n=== Piper Recorder ===")
    print("Keys: [s]=start  [e]=end&save  [x]=discard&rerecord  [r]=toggle reset  [q]=quit\n")

    with KeyPoller() as kp:
        while True:
            # keyboard
            k = kp.poll()
            if k:
                k = k.lower()
                if k == "q":
                    print("[EXIT] quit")
                    break

                if k == "s":
                    if mode != "RECORDING":
                        mode = "RECORDING"
                        buf.clear()
                        frames_by_cam = {cam: [] for cam in cam_names}
                        print(f"[MODE] RECORDING episode_{episode_id:06d} ... (press 'e' to end)")
                    continue

                if k == "e":
                    if mode == "RECORDING":
                        # Save episode
                        save_episode(
                            root=args.root,
                            episode_id=episode_id,
                            cam_names=cam_names,
                            frames_by_cam=frames_by_cam,
                            buf=buf,
                            img_ext=args.img_ext,
                            jpg_quality=args.jpg_quality,
                            task=args.task,
                        )
                        episode_id += 1
                        mode = "RESET"
                        print("[MODE] RESET: 请手动重置环境/物体。完成后按 's' 开始下一次录制。")
                    continue

                if k == "x":
                    if mode == "RECORDING":
                        # Discard buffer like LeRobot "rerecord_episode"
                        buf.clear()
                        frames_by_cam = {cam: [] for cam in cam_names}
                        print("[RERECORD] discarded current buffer, continue recording...")
                    continue

                if k == "r":
                    # Toggle reset prompt
                    mode = "RESET" if mode != "RESET" else "IDLE"
                    print(f"[MODE] {mode}")
                    continue

            # timing (fixed-rate loop)
            now = time.perf_counter()
            if now < next_t:
                time.sleep(min(0.001, next_t - now))
                continue
            next_t += dt

            # Only collect when recording
            if mode != "RECORDING":
                continue

            ts = time.time()

            # Read robot state
            st = read_state()
            state_vec = np.concatenate([st.q_rad, st.dq_rad_s, np.array([st.gripper_mm], dtype=np.float32)], axis=0)

            # Get action (optional)
            raw = None
            action_vec = np.zeros(7, dtype=np.float32)
            if act_srv is not None:
                latest = act_srv.get_latest()
                if latest is not None:
                    _, msg = latest
                    raw = msg
                    if isinstance(msg, dict) and "action" in msg:
                        a = np.array(msg["action"], dtype=np.float32).reshape(-1)
                        if a.size == 7:
                            action_vec = a

            # Get images (latest)
            for cw in cams:
                latest = cw.get_latest()
                if latest is None:
                    continue
                frame = latest[1]
                frames_by_cam[cw.name].append(frame)

            buf.add(ts=ts, state_vec=state_vec, action_vec=action_vec, raw=raw)

            # light log
            if buf.size() % (args.hz * 1) == 0:
                q_deg = np.degrees(st.q_rad)
                print(f"[REC] T={buf.size():5d}  q_deg={np.round(q_deg,2)}  grip_mm={st.gripper_mm:.3f}")

    # cleanup
    for cw in cams:
        cw.stop()
    if act_srv:
        act_srv.stop()


if __name__ == "__main__":
    main()
