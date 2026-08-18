#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
piper_inference_utils.py — Shared utilities for Piper real-robot inference

Model-agnostic helpers for building observations from Piper CAN + cameras,
sending actions, keyboard polling, and camera auto-detection.
Reusable across ACT, GR00T, pi0, and any future policy.

Usage:
    from piper_inference_utils import (
        build_observation, send_action_direct, KeyPoller,
        auto_detect_cam, rad_to_mdeg, mdeg_to_rad,
        PIPER_FACTOR,
    )
"""

import math
import os
import sys
import logging

import numpy as np
import torch
import cv2

logger = logging.getLogger(__name__)

# ── Best-effort shutdown helpers ──

def _run_best_effort(fn, *, timeout_s: float, what: str) -> bool:
    """Run a potentially-blocking cleanup function without hanging the main thread.

    Some V4L2/OpenCV backends can block in `cap.release()` when a device glitches
    or another thread is stuck in `cap.read()`. We prefer to exit cleanly and
    rely on process teardown to close file descriptors rather than hang forever.
    """
    import threading

    done = threading.Event()

    def _runner():
        try:
            fn()
        except Exception:
            pass
        finally:
            done.set()

    t = threading.Thread(target=_runner, daemon=True)
    t.start()
    t.join(timeout=max(0.0, float(timeout_s)))
    if not done.is_set():
        logger.warning(f"Timeout while {what}; continuing (best-effort cleanup).")
        return False
    return True


def safe_release_cv2_cap(cap, *, what: str, timeout_s: float = 0.5) -> None:
    """Best-effort `cv2.VideoCapture.release()` with a timeout."""
    if cap is None:
        return
    _run_best_effort(lambda: cap.release(), timeout_s=timeout_s, what=what)

# ── Piper unit conversions ──

PIPER_FACTOR = 57295.7795  # 1000 * 180 / pi — for rad ↔ mdeg
PIPER_GRIPPER_MIN_MM = 8.0
PIPER_GRIPPER_MAX_MM = 100.0


def rad_to_mdeg(rad: float) -> int:
    return int(round(rad * PIPER_FACTOR))


def mdeg_to_rad(mdeg: float) -> float:
    return mdeg / PIPER_FACTOR


# ── Keyboard polling (non-blocking, terminal raw mode) ──

class KeyPoller:
    """Non-blocking single-key reader for terminal control (SPACE=toggle, q=quit)."""

    def __init__(self):
        self.enabled = False
        self.fd = self.old = None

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

    def __exit__(self, *_):
        if self.enabled:
            import termios
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)

    def poll(self):
        if not self.enabled:
            return None
        try:
            return sys.stdin.read(1) or None
        except Exception:
            return None


# ── Camera auto-detection ──

def auto_detect_cam(keyword: str) -> int | None:
    """Find a V4L2 camera device whose name contains *keyword*.

    Tries each matching device and returns the first one that can
    actually be opened by OpenCV (skips metadata-only nodes).

    Returns:
        /dev/videoN number, or None if not found.
    """
    sys_base = "/sys/class/video4linux"
    if not os.path.isdir(sys_base):
        return None
    candidates = []
    is_realsense = False
    for dev_name in sorted(os.listdir(sys_base)):
        name_path = os.path.join(sys_base, dev_name, "name")
        if not os.path.exists(name_path):
            continue
        try:
            with open(name_path) as f:
                cam_name = f.read().strip()
            if keyword.lower() not in cam_name.lower():
                continue
            if "realsense" in cam_name.lower():
                is_realsense = True
            num = int(dev_name.replace("video", ""))
            candidates.append(num)
        except Exception:
            continue

    openable = []
    for num in candidates:
        cap = cv2.VideoCapture(num, cv2.CAP_V4L2)
        if cap.isOpened():
            ret, _ = cap.read()
            cap.release()
            if ret:
                openable.append(num)
        else:
            cap.release()

    if not openable:
        return None
    return max(openable) if is_realsense else openable[0]


def open_ext_cameras(
    front_dev=None, wrist_dev=None,
    front_keyword: str = "icspring",
    wrist_keyword: str = "RealSense",
    width: int = 640, height: int = 480,
) -> dict[str, cv2.VideoCapture]:
    """Open front and wrist cameras, returning {name: VideoCapture}."""
    ext_cameras: dict[str, cv2.VideoCapture] = {}
    for cam_name, arg_val, keyword in [
        ("front", front_dev, front_keyword),
        ("wrist", wrist_dev, wrist_keyword),
    ]:
        dev = arg_val
        if dev is None:
            dev = auto_detect_cam(keyword)
        if dev is not None:
            src = int(dev) if str(dev).isdigit() else dev
            cap = cv2.VideoCapture(src, cv2.CAP_V4L2)
            if cap.isOpened():
                if keyword != "RealSense":
                    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
                # Reduce internal buffering: favors "latest frame" behavior and helps
                # avoid long stalls when USB bandwidth is saturated.
                try:
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                except Exception:
                    pass
                for _ in range(5):
                    cap.read()
                ext_cameras[cam_name] = cap
                logger.info(f"Opened {cam_name} camera: /dev/video{dev}")
            else:
                logger.warning(f"Cannot open {cam_name} camera: {dev}")
    return ext_cameras


# ── Observation builder ──

def build_observation(
    piper, config: dict, ext_cameras: dict,
    tactile_frames: dict | None = None,
    reflex_metrics: dict | None = None,
) -> dict[str, torch.Tensor]:
    """Build observation dict matching LeRobot training data format.

    Returns:
        dict with "observation.state" (1, state_dim),
        "observation.images.*" (1, 3, H, W) float32 in [0, 1].
    """
    jm = piper.GetArmJointMsgs()
    js = jm.joint_state
    q_rad = np.array([
        js.joint_1 / 1000.0, js.joint_2 / 1000.0, js.joint_3 / 1000.0,
        js.joint_4 / 1000.0, js.joint_5 / 1000.0, js.joint_6 / 1000.0,
    ], dtype=np.float32) * (math.pi / 180.0)

    gm = piper.GetArmGripperMsgs()
    grip_mm = float(gm.gripper_state.grippers_angle / 1000.0)

    state_slice_end = config.get("state_slice_end")

    state = np.zeros(15, dtype=np.float32)
    state[0:6] = q_rad
    state[6] = grip_mm
    if reflex_metrics:
        state[7] = reflex_metrics.get("Fn_min", 0.0)
        state[8] = reflex_metrics.get("Sy_max", 0.0)
        state[9] = reflex_metrics.get("cop_y_avg", 0.0)
        state[10] = 1.0 if reflex_metrics.get("slip_any", False) else 0.0
        state[11] = reflex_metrics.get("reflex_state", 0.0)
        state[12] = reflex_metrics.get("effort", 1200.0)
        state[13] = reflex_metrics.get("pos_um", 100000.0)
        state[14] = reflex_metrics.get("adjusted_um", 0.0)

    if state_slice_end:
        state = state[:state_slice_end]

    obs = {"observation.state": torch.from_numpy(state).unsqueeze(0)}

    for cam_name, cap in ext_cameras.items():
        ret, frame = cap.read()
        if ret:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
            obs[f"observation.images.{cam_name}"] = tensor

    if tactile_frames:
        for tac_name in ("tactile_left", "tactile_right"):
            frame = tactile_frames.get(tac_name)
            if frame is not None:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
                tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
                obs[f"observation.images.{tac_name}"] = tensor

    # Fill missing images with black frames (camera unavailable at runtime)
    for img_key in config.get("image_keys", []):
        if img_key not in obs:
            obs[img_key] = torch.zeros(1, 3, 480, 640, dtype=torch.float32)
    if config.get("use_contact_encoder", False):
        for tac_key in ("observation.images.tactile_left", "observation.images.tactile_right"):
            if tac_key not in obs:
                obs[tac_key] = torch.zeros(1, 3, 480, 640, dtype=torch.float32)

    return obs


# ── Action sender ──

def send_action_direct(
    piper, action_7: np.ndarray, max_step_rad: float = 0.05,
    last_q_cmd: np.ndarray | None = None, gripper_speed: int = 1000,
) -> np.ndarray:
    """Send 7-dim action [q1..q6 rad, gripper mm] directly to Piper CAN.

    Returns the joint command actually sent (for smoothing continuity).
    """
    q_target = action_7[:6].copy()
    grip_mm = float(action_7[6])

    if last_q_cmd is not None:
        dq = q_target - last_q_cmd
        dq = np.clip(dq, -max_step_rad, max_step_rad)
        q_target = last_q_cmd + dq

    mdeg = [rad_to_mdeg(float(r)) for r in q_target]
    piper.MotionCtrl_2(0x01, 0x01, 50, 0xAD)
    piper.JointCtrl(mdeg[0], mdeg[1], mdeg[2], mdeg[3], mdeg[4], mdeg[5])
    piper.MotionCtrl_2(0x01, 0x01, 50, 0xAD)

    grip_mm = max(PIPER_GRIPPER_MIN_MM, min(PIPER_GRIPPER_MAX_MM, grip_mm))
    piper.GripperCtrl(int(round(grip_mm * 1000)), gripper_speed, 0x01, 0)

    return q_target


# ── Piper connection helper ──

def connect_piper(can_interface: str = "can0"):
    """Connect and enable Piper arm, open gripper. Returns piper interface."""
    import time
    from piper_sdk import C_PiperInterface_V2

    piper = C_PiperInterface_V2(can_interface)
    piper.ConnectPort()
    logger.info("Enabling Piper...")
    enable_piper = getattr(piper, "EnablePiper", None)
    if callable(enable_piper):
        while not enable_piper():
            time.sleep(0.01)
    else:
        enable_arm = getattr(piper, "EnableArm", None)
        if not callable(enable_arm):
            raise RuntimeError("piper_sdk exposes neither EnablePiper nor EnableArm")
        enable_arm(7, 0x02)
        time.sleep(0.5)
    logger.info("Piper enabled.")
    piper.MotionCtrl_2(0x01, 0x01, 50, 0xAD)

    logger.info("Opening gripper...")
    piper.GripperCtrl(int(PIPER_GRIPPER_MAX_MM * 1000), 1000, 0x02, 0)
    time.sleep(0.5)
    piper.GripperCtrl(int(PIPER_GRIPPER_MAX_MM * 1000), 1000, 0x01, 0)
    time.sleep(0.8)
    logger.info("Gripper open.")

    return piper


# ── Reflex robot helper ──

def init_reflex_robot(
    piper,
    can_interface: str = "can0",
    enable_reflex: bool = True,
    reflex_log_csv: str | None = None,
    reflex_log_append: bool = False,
    enable_tactile_stream: bool = False,
):
    """Attach a PiperFollowerTactile to an already-connected Piper for tactile + reflex.

    Returns reflex_robot (or None on failure).
    """
    try:
        from piper_follower_tactile import PiperFollowerTactile
        from lerobot.robots.piper_follower.config_piper_follower import PiperFollowerConfig

        robot_cfg = PiperFollowerConfig(can_interface=can_interface)
        reflex_robot = PiperFollowerTactile(
            config=robot_cfg,
            enable_reflex=enable_reflex,
            reflex_log_csv=reflex_log_csv,
            reflex_log_append=reflex_log_append,
        )
        reflex_robot._piper = piper
        reflex_robot._connected = True

        reflex_robot._init_tactile_sensors()
        should_stream = bool(
            reflex_robot.enable_reflex or enable_tactile_stream or reflex_log_csv
        )
        if should_stream:
            reflex_robot._start_tactile_thread()

        return reflex_robot
    except Exception as e:
        logger.warning(f"Tactile/reflex init failed: {e}")
        return None


def read_reflex_state(reflex_robot, include_frames: bool = True) -> tuple[dict, dict]:
    """Read tactile frames and reflex metrics from a running reflex_robot.

    Returns (tactile_frames, reflex_metrics) dicts.
    """
    tactile_frames = {}
    reflex_metrics = {}
    if reflex_robot is None:
        return tactile_frames, reflex_metrics
    with reflex_robot._lock:
        reflex_metrics = dict(reflex_robot.last_tactile_metrics)
        reflex_metrics["reflex_state"] = float(reflex_robot.reflex_state)
        reflex_metrics["effort"] = float(reflex_robot._current_effort)
        reflex_metrics["pos_um"] = float(reflex_robot._current_pos_um)
        reflex_metrics["adjusted_um"] = float(reflex_robot._current_adjusted_um)
        if include_frames:
            for tac_name in ("tactile_left", "tactile_right"):
                f = reflex_robot._last_tactile_frames.get(tac_name)
                if f is not None:
                    tactile_frames[tac_name] = f.copy()
    return tactile_frames, reflex_metrics


def flatten_rollout_reflex_metrics(reflex_metrics: dict | None) -> dict:
    """Normalize tactile/reflex metrics into stable scalar CSV fields."""
    m = reflex_metrics or {}
    return {
        "reflex_state": float(m.get("reflex_state", 0.0)),
        "dual_contact": int(bool(m.get("dual_contact", False))),
        "slip_l": int(bool(m.get("slip_l", False))),
        "slip_r": int(bool(m.get("slip_r", False))),
        "slip_any": int(bool(m.get("slip_any", False))),
        "Fn_min": float(m.get("Fn_min", 0.0)),
        "Fn_l": float(m.get("Fn_l", 0.0)),
        "Fn_r": float(m.get("Fn_r", 0.0)),
        "Sy_max": float(m.get("Sy_max", 0.0)),
        "Sy_l": float(m.get("Sy_l", 0.0)),
        "Sy_r": float(m.get("Sy_r", 0.0)),
        "CoP_lx": float(m.get("CoP_lx", 0.0)),
        "CoP_ly": float(m.get("CoP_ly", 0.0)),
        "CoP_rx": float(m.get("CoP_rx", 0.0)),
        "CoP_ry": float(m.get("CoP_ry", 0.0)),
        "cop_x_avg": float(m.get("cop_x_avg", 0.0)),
        "cop_y_avg": float(m.get("cop_y_avg", 0.0)),
        "effort": float(m.get("effort", 0.0)),
        "pos_um": float(m.get("pos_um", 0.0)),
        "adjusted_um": float(m.get("adjusted_um", 0.0)),
    }


def publish_rollout_snapshot(
    reflex_robot,
    episode_id: int | None = None,
    frame_id: int | None = None,
    q_cmd_deg: list[float] | tuple[float, ...] | np.ndarray | None = None,
    q_actual_deg: list[float] | tuple[float, ...] | np.ndarray | None = None,
    grip_policy_mm: float | None = None,
    grip_cmd_mm: float | None = None,
    grip_actual_mm: float | None = None,
    grip_source: str | None = None,
):
    """Publish the latest rollout-step snapshot to the 25 Hz tactile logger."""
    if reflex_robot is None:
        return
    updater = getattr(reflex_robot, "update_runtime_snapshot", None)
    if updater is not None:
        updater(
            episode_id=episode_id,
            frame_id=frame_id,
            q_cmd_deg=q_cmd_deg,
            q_actual_deg=q_actual_deg,
            grip_policy_mm=grip_policy_mm,
            grip_cmd_mm=grip_cmd_mm,
            grip_actual_mm=grip_actual_mm,
            grip_source=grip_source,
        )


def push_reflex_event(reflex_robot, name: str):
    """Queue an event marker to the next 25 Hz tactile log row."""
    if reflex_robot is None:
        return
    pusher = getattr(reflex_robot, "push_event_marker", None)
    if pusher is not None:
        pusher(name)


def reflex_arbitrate(
    grip_policy_mm: float,
    reflex_robot,
    close_threshold_mm: float = 62.0,
    open_threshold_mm: float = 60.0,
    open_hold_steps: int = 2,
    default_effort: int = 1000,
) -> tuple[float, int, str]:
    """Latched gripper arbiter: policy controls arm, reflex can latch gripper.

    Behavior:
      - IDLE: policy controls the gripper.
      - If policy grip <= close_threshold_mm, reflex is armed immediately.
      - Once reflex is active, it keeps control even if policy grip jitters.
      - Reflex only releases after a sustained open intent:
        grip_policy_mm >= open_threshold_mm for open_hold_steps consecutive ticks.

    A small post-release suppression prevents immediate re-latching when the
    open/close thresholds overlap (for example the current 60/62 mm defaults).

    Returns:
        (grip_mm, effort, source) where source is "policy" or "reflex".
    """
    if reflex_robot is None:
        return grip_policy_mm, default_effort, "policy"

    if not getattr(reflex_robot, "enable_reflex", False):
        return grip_policy_mm, default_effort, "policy"

    reflex_thread = getattr(reflex_robot, "_reflex_thread", None)
    if reflex_thread is not None and not reflex_thread.is_alive():
        return grip_policy_mm, default_effort, "policy"

    with reflex_robot._lock:
        rs = int(reflex_robot.reflex_state)
        if not hasattr(reflex_robot, "_policy_open_intent_steps"):
            reflex_robot._policy_open_intent_steps = 0
        if not hasattr(reflex_robot, "_arbiter_release_suppressed"):
            reflex_robot._arbiter_release_suppressed = False
        release_suppressed = bool(reflex_robot._arbiter_release_suppressed)

    # Active reflex has priority until the policy shows a sustained open intent.
    if rs > 0:
        if grip_policy_mm >= open_threshold_mm:
            should_mark_stop = False
            with reflex_robot._lock:
                reflex_robot._policy_open_intent_steps += 1
                if reflex_robot._policy_open_intent_steps >= open_hold_steps:
                    reflex_robot._reflex_cmd = "stop"
                    reflex_robot._policy_open_intent_steps = 0
                    reflex_robot._arbiter_release_suppressed = True
                    should_mark_stop = True
            if should_mark_stop:
                # Avoid re-entering the same non-reentrant lock via
                # push_reflex_event() -> push_event_marker().
                push_reflex_event(reflex_robot, "reflex_stop_cmd")
                return grip_policy_mm, default_effort, "policy"
        else:
            with reflex_robot._lock:
                reflex_robot._policy_open_intent_steps = 0

        with reflex_robot._lock:
            rs = int(reflex_robot.reflex_state)
            if rs > 0:
                return reflex_robot._reflex_grip_mm, int(reflex_robot._reflex_effort), "reflex"

        return grip_policy_mm, default_effort, "policy"

    with reflex_robot._lock:
        reflex_robot._policy_open_intent_steps = 0

    # After policy-driven release, stay in policy mode until the policy drops
    # back below the open threshold and clearly re-enters a close phase.
    if release_suppressed:
        if grip_policy_mm < open_threshold_mm:
            with reflex_robot._lock:
                reflex_robot._arbiter_release_suppressed = False
        else:
            return grip_policy_mm, default_effort, "policy"

    # Reflex is idle: a close intent arms the tactile controller.
    if grip_policy_mm <= close_threshold_mm:
        with reflex_robot._lock:
            should_mark_start = reflex_robot._reflex_cmd != "start"
            reflex_robot._reflex_cmd = "start"
        if should_mark_start:
            push_reflex_event(reflex_robot, "reflex_start_cmd")

    # Re-read after requesting start. The first start tick may still return policy
    # if the 25 Hz reflex thread has not latched the command yet.
    with reflex_robot._lock:
        rs = int(reflex_robot.reflex_state)
        if rs > 0:
            return reflex_robot._reflex_grip_mm, int(reflex_robot._reflex_effort), "reflex"

    # Reflex still idle → policy controls this step.
    return grip_policy_mm, default_effort, "policy"


def shutdown_reflex_robot(reflex_robot):
    """Gracefully stop reflex thread."""
    if reflex_robot is None:
        return
    stopper = getattr(reflex_robot, "_stop_tactile_thread", None)
    if stopper is not None:
        _run_best_effort(stopper, timeout_s=2.5, what="stopping tactile/reflex thread")
        # Best-effort cleanup for threaded camera resources. In rollout scripts we
        # don't call reflex_robot.disconnect(), so we must stop camera threads
        # explicitly to avoid hangs/crashes on exit.
        for attr in ("_tcam_l", "_tcam_r"):
            cam = getattr(reflex_robot, attr, None)
            try:
                if cam is not None:
                    _run_best_effort(lambda: cam.stop(), timeout_s=2.5, what=f"stopping {attr}")
            except Exception:
                pass
        executor = getattr(reflex_robot, "_executor", None)
        if executor is not None:
            def _shutdown_executor():
                try:
                    executor.shutdown(wait=False, cancel_futures=True)
                except TypeError:
                    executor.shutdown(wait=False)
            _run_best_effort(_shutdown_executor, timeout_s=1.0, what="shutting down tactile executor")
            try:
                reflex_robot._executor = None
            except Exception:
                pass
        for attr in ("_cap_l", "_cap_r"):
            cap = getattr(reflex_robot, attr, None)
            safe_release_cv2_cap(cap, what=f"releasing {attr}", timeout_s=0.8)
            try:
                setattr(reflex_robot, attr, None)
            except Exception:
                pass
        return
    reflex_robot._reflex_running = False
    if hasattr(reflex_robot, "_reflex_thread") and reflex_robot._reflex_thread:
        reflex_robot._reflex_thread.join(timeout=2.0)
