#!/usr/bin/env python3
"""Run the trained TacO B1 policy on a Piper arm with two Xense sensors."""

from __future__ import annotations

import argparse
import logging
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_ROOT = PROJECT_ROOT / "scripts"
DEFAULT_XENSE_SDK = PROJECT_ROOT / "xensesdk"
PIPER_SDK_ROOT = Path(os.environ.get("TACO_PIPER_SDK_DIR", PROJECT_ROOT / "vendor" / "piper_sdk"))
PYTHON_CAN_ROOT = Path(os.environ.get("TACO_PYTHON_CAN_DIR", PROJECT_ROOT / "vendor" / "python_can"))

sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(SCRIPTS_ROOT))
sys.path.insert(0, str(PIPER_SDK_ROOT))
sys.path.insert(0, str(PYTHON_CAN_ROOT))

from paper1_taco.train import load_policy_checkpoint
from piper_inference_utils import (
    KeyPoller,
    PIPER_GRIPPER_MAX_MM,
    PIPER_GRIPPER_MIN_MM,
    connect_piper,
    open_ext_cameras,
    safe_release_cv2_cap,
    send_action_direct,
)
from xense_tactile_pair import DEFAULT_LEFT_SERIAL, DEFAULT_RIGHT_SERIAL, XenseTactilePair
from taco_inference import TacOInference
from rollout_logging import RolloutCsvLogger


LOGGER = logging.getLogger("taco_rollout")
PIPER_JOINT_LIMITS_DEG = np.asarray(
    [
        [-150.0, 150.0],
        [0.0, 180.0],
        [-170.0, 0.0],
        [-100.0, 100.0],
        [-70.0, 70.0],
        [-120.0, 120.0],
    ],
    dtype=np.float32,
)


def _read_piper_state(piper: object) -> np.ndarray:
    joint_messages = piper.GetArmJointMsgs()
    joint_state = joint_messages.joint_state
    joint_degrees = np.asarray(
        [
            joint_state.joint_1 / 1000.0,
            joint_state.joint_2 / 1000.0,
            joint_state.joint_3 / 1000.0,
            joint_state.joint_4 / 1000.0,
            joint_state.joint_5 / 1000.0,
            joint_state.joint_6 / 1000.0,
        ],
        dtype=np.float32,
    )
    gripper_messages = piper.GetArmGripperMsgs()
    gripper_mm = float(gripper_messages.gripper_state.grippers_angle / 1000.0)
    return np.concatenate(
        [np.deg2rad(joint_degrees).astype(np.float32), np.asarray([gripper_mm], dtype=np.float32)]
    )


def _capture_rgb(camera: cv2.VideoCapture, name: str) -> np.ndarray:
    ok, frame = camera.read()
    if not ok or frame is None:
        raise RuntimeError(f"failed to read {name} camera")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _safety_clip_action(action: np.ndarray) -> np.ndarray:
    safe_action = action.copy()
    action_degrees = np.degrees(safe_action[:6])
    safe_degrees = np.clip(
        action_degrees,
        PIPER_JOINT_LIMITS_DEG[:, 0],
        PIPER_JOINT_LIMITS_DEG[:, 1],
    )
    if not np.array_equal(action_degrees, safe_degrees):
        LOGGER.warning("policy action exceeded Piper joint limits; clipping before send")
    safe_action[:6] = np.radians(safe_degrees)
    safe_action[6] = np.clip(
        safe_action[6],
        PIPER_GRIPPER_MIN_MM,
        PIPER_GRIPPER_MAX_MM,
    )
    return safe_action


def _return_to_initial_pose(
    piper: object,
    initial_state: np.ndarray,
    max_step_deg: float,
    rate: float,
    max_seconds: float,
    tolerance_deg: float,
) -> np.ndarray:
    target = _safety_clip_action(initial_state.copy())
    started_at = time.monotonic()
    last_command = _read_piper_state(piper)[:6]
    print("\nReturning Piper to the rollout initial pose...")
    while True:
        current_state = _read_piper_state(piper)
        error_deg = np.max(np.abs(np.degrees(target[:6] - current_state[:6])))
        if error_deg <= tolerance_deg:
            send_action_direct(
                piper,
                target,
                max_step_rad=math.radians(max_step_deg),
                last_q_cmd=last_command,
            )
            print("Piper reached the rollout initial pose.")
            return target[:6].copy()
        if time.monotonic() - started_at >= max_seconds:
            raise TimeoutError(
                f"timed out returning Piper to initial pose; remaining error {error_deg:.2f} deg"
            )
        loop_started_at = time.monotonic()
        last_command = send_action_direct(
            piper,
            target,
            max_step_rad=math.radians(max_step_deg),
            last_q_cmd=last_command,
        )
        print(
            f"\rreset error={error_deg:.1f} deg q={np.degrees(last_command).round(1).tolist()}",
            end="",
            flush=True,
        )
        remaining = (1.0 / rate) - (time.monotonic() - loop_started_at)
        if remaining > 0:
            time.sleep(remaining)


def _start_xense_pair(args: argparse.Namespace) -> XenseTactilePair:
    pair = XenseTactilePair(
        left_serial=args.xense_left_serial,
        right_serial=args.xense_right_serial,
        sdk_dir=args.xense_sdk_dir,
    )
    pair.start(timeout_s=args.xense_start_timeout)
    if pair.shapes["tactile_left"] != pair.shapes["tactile_right"]:
        pair.stop()
        raise RuntimeError(f"Xense left/right shapes differ: {pair.shapes}")
    return pair


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TacO B1 Xense visuotactile Piper rollout")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints/B1_xense_daimon_act_best.pt",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--can-interface", default="can0")
    parser.add_argument("--front-camera", default=None)
    parser.add_argument("--wrist-camera", default=None)
    parser.add_argument("--xense-left-serial", default=DEFAULT_LEFT_SERIAL)
    parser.add_argument("--xense-right-serial", default=DEFAULT_RIGHT_SERIAL)
    parser.add_argument("--xense-sdk-dir", type=Path, default=DEFAULT_XENSE_SDK)
    parser.add_argument("--xense-start-timeout", type=float, default=60.0)
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--max-step-deg", type=float, default=2.0)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--reset-max-seconds", type=float, default=60.0)
    parser.add_argument("--reset-tolerance-deg", type=float, default=0.5)
    parser.add_argument("--log-csv", type=Path, default=None)
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--execute", action="store_true", help="enable real Piper motion")
    parser.add_argument("--check-only", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if (
        args.rate <= 0
        or args.max_step_deg <= 0
        or args.max_seconds <= 0
        or args.reset_max_seconds <= 0
        or args.reset_tolerance_deg < 0
    ):
        raise ValueError(
            "rate, motion limits, and reset-max-seconds must be positive; "
            "reset-tolerance-deg must be non-negative"
        )
    if args.execute and args.check_only:
        raise ValueError("--execute and --check-only are mutually exclusive")

    device = torch.device(args.device)
    model, checkpoint = load_policy_checkpoint(args.checkpoint, device)
    if checkpoint["variant"] != "B1":
        raise ValueError(f"expected a B1 checkpoint, got {checkpoint['variant']}")
    model.eval()
    inference = TacOInference(checkpoint, device)
    stats = checkpoint["normalization_stats"]
    print(
        {
            "checkpoint": str(args.checkpoint),
            "variant": checkpoint["variant"],
            "device": str(device),
            "visual_input": ["wrist", "front"],
            "tactile_input": ["tactile_left", "tactile_right"],
            "state_dim": len(stats["state_mean"]),
            "action_dim": len(stats["action_mean"]),
            "action_chunk": int(checkpoint["config"]["model"]["chunk_size"]),
            "gripper_limits_mm": [PIPER_GRIPPER_MIN_MM, PIPER_GRIPPER_MAX_MM],
            "task": "place the red rubber-bulb dropper into the plastic cup",
        }
    )
    if args.check_only:
        return 0
    if not args.execute:
        raise RuntimeError("real rollout requires the explicit --execute flag")

    piper = None
    tactile_pair = None
    cameras: dict[str, cv2.VideoCapture] = {}
    active = bool(args.auto_start)
    episode_started_at = time.monotonic() if active else None
    last_q_command = None
    initial_state = None
    rollout_log = RolloutCsvLogger(args.log_csv, "B1") if args.log_csv else None
    try:
        piper = connect_piper(args.can_interface)
        initial_state = _read_piper_state(piper)
        if rollout_log is not None:
            rollout_log.record(event="connected", state=initial_state)
        print(
            f"Rollout initial q={np.degrees(initial_state[:6]).round(1).tolist()} "
            f"grip={initial_state[6]:.1f}mm"
        )
        cameras = open_ext_cameras(
            front_dev=args.front_camera,
            wrist_dev=args.wrist_camera,
            width=640,
            height=480,
        )
        if set(cameras) != {"front", "wrist"}:
            raise RuntimeError(f"both front and wrist cameras are required, got {sorted(cameras)}")
        tactile_pair = _start_xense_pair(args)
        print("Ready. Press s to start, r to reset, e to stop the episode, q to return and quit.")
        if args.auto_start:
            print("Auto-start enabled.")

        with KeyPoller() as key_poller:
            while True:
                key = key_poller.poll()
                if key in {"r", "R"}:
                    active = False
                    episode_started_at = None
                    if initial_state is None:
                        raise RuntimeError("rollout initial pose is unavailable")
                    last_q_command = _return_to_initial_pose(
                        piper,
                        initial_state,
                        args.max_step_deg,
                        args.rate,
                        args.reset_max_seconds,
                        args.reset_tolerance_deg,
                    )
                    if rollout_log is not None:
                        rollout_log.record(event="reset", state=_read_piper_state(piper))
                    print("Reset complete. Press s to start again, q to return and quit.")
                    continue
                if key in {"q", "Q"}:
                    active = False
                    episode_started_at = None
                    if initial_state is None:
                        raise RuntimeError("rollout initial pose is unavailable")
                    _return_to_initial_pose(
                        piper,
                        initial_state,
                        args.max_step_deg,
                        args.rate,
                        args.reset_max_seconds,
                        args.reset_tolerance_deg,
                    )
                    if rollout_log is not None:
                        rollout_log.record(event="quit_reset", state=_read_piper_state(piper))
                    break
                if key in {"s", "S"} and not active:
                    active = True
                    episode_started_at = time.monotonic()
                    last_q_command = _read_piper_state(piper)[:6]
                    print("\nEpisode started.")
                if key in {"e", "E"} and active:
                    active = False
                    episode_started_at = None
                    print("\nEpisode stopped.")
                if not active:
                    time.sleep(0.05)
                    continue
                if episode_started_at is not None and time.monotonic() - episode_started_at >= args.max_seconds:
                    active = False
                    episode_started_at = None
                    print("\nMaximum episode time reached.")
                    continue

                loop_start = time.monotonic()
                state_raw = _read_piper_state(piper)
                packets = tactile_pair.latest_packets()
                visual, tactile, state = inference.prepare(
                    state_raw,
                    _capture_rgb(cameras["front"], "front"),
                    _capture_rgb(cameras["wrist"], "wrist"),
                    packets["tactile_left"].image,
                    packets["tactile_right"].image,
                )
                policy_action = inference.predict_first_action(model, visual, tactile, state)
                action = _safety_clip_action(policy_action)
                last_q_command = send_action_direct(
                    piper,
                    action,
                    max_step_rad=math.radians(args.max_step_deg),
                    last_q_cmd=last_q_command,
                )
                elapsed = time.monotonic() - loop_start
                if rollout_log is not None:
                    command_action = np.concatenate(
                        [last_q_command, np.asarray([action[6]], dtype=np.float32)]
                    )
                    rollout_log.record(
                        event="step",
                        state=state_raw,
                        policy_action=policy_action,
                        command_action=command_action,
                        latency_ms=elapsed * 1000.0,
                    )
                print(
                    f"\rq={np.degrees(last_q_command).round(1).tolist()} "
                    f"grip={action[6]:.1f}mm latency={elapsed * 1000:.0f}ms",
                    end="",
                    flush=True,
                )
                remaining = (1.0 / args.rate) - elapsed
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        if tactile_pair is not None:
            tactile_pair.stop()
        for camera in cameras.values():
            safe_release_cv2_cap(camera, what="releasing rollout camera")
        if piper is not None:
            disable = getattr(piper, "DisablePiper", None)
            if callable(disable):
                try:
                    disable()
                except Exception:
                    LOGGER.exception("failed to disable Piper during cleanup")
            else:
                disable_arm = getattr(piper, "DisableArm", None)
                if callable(disable_arm):
                    try:
                        disable_arm(7, 0x01)
                    except Exception:
                        LOGGER.exception("failed to disable Piper arm during cleanup")
        if rollout_log is not None:
            rollout_log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
