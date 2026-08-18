#!/usr/bin/env python3
"""Run the trained B0 vision-only ACT policy on a Piper arm."""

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
PIPER_SDK_ROOT = Path(os.environ.get("TACO_PIPER_SDK_DIR", PROJECT_ROOT / "vendor" / "piper_sdk"))
PYTHON_CAN_ROOT = Path(os.environ.get("TACO_PYTHON_CAN_DIR", PROJECT_ROOT / "vendor" / "python_can"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))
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
from rollout_xense_daimon_act import (
    PIPER_JOINT_LIMITS_DEG,
    _capture_rgb,
    _read_piper_state,
    _return_to_initial_pose,
    _safety_clip_action,
)
from taco_inference import TacOInference
from rollout_logging import RolloutCsvLogger


LOGGER = logging.getLogger("vision_rollout")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="B0 vision-only ACT Piper rollout")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints/B0_xense_vision_act_best.pt",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--can-interface", default="can0")
    parser.add_argument("--front-camera", default=None)
    parser.add_argument("--wrist-camera", default=None)
    parser.add_argument("--rate", type=float, default=10.0)
    parser.add_argument("--max-step-deg", type=float, default=2.0)
    parser.add_argument("--max-seconds", type=float, default=60.0)
    parser.add_argument("--reset-max-seconds", type=float, default=60.0)
    parser.add_argument("--reset-tolerance-deg", type=float, default=0.5)
    parser.add_argument("--log-csv", type=Path, default=None)
    parser.add_argument("--auto-start", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--check-only", action="store_true")
    return parser


def main() -> int:
    args = _parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.rate <= 0 or args.max_step_deg <= 0 or args.max_seconds <= 0:
        raise ValueError("rate, max-step-deg, and max-seconds must be positive")
    if args.reset_max_seconds <= 0 or args.reset_tolerance_deg < 0:
        raise ValueError("reset-max-seconds must be positive and reset-tolerance-deg non-negative")
    if args.execute and args.check_only:
        raise ValueError("--execute and --check-only are mutually exclusive")

    device = torch.device(args.device)
    model, checkpoint = load_policy_checkpoint(args.checkpoint, device)
    if checkpoint["variant"] != "B0":
        raise ValueError(f"expected a B0 checkpoint, got {checkpoint['variant']}")
    model.eval()
    inference = TacOInference(checkpoint, device)
    stats = checkpoint["normalization_stats"]
    print(
        {
            "checkpoint": str(args.checkpoint),
            "variant": checkpoint["variant"],
            "device": str(device),
            "visual_input": ["wrist", "front"],
            "tactile_input": [],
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
    cameras: dict[str, cv2.VideoCapture] = {}
    initial_state = None
    active = bool(args.auto_start)
    episode_started_at = time.monotonic() if active else None
    last_q_command = None
    rollout_log = RolloutCsvLogger(args.log_csv, "B0") if args.log_csv else None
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
        print("Ready. Press s to start, r to reset, e to stop the episode, q to return and quit.")
        if args.auto_start:
            print("Auto-start enabled.")

        with KeyPoller() as key_poller:
            while True:
                key = key_poller.poll()
                if key in {"r", "R"}:
                    active = False
                    episode_started_at = None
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
                if time.monotonic() - episode_started_at >= args.max_seconds:
                    active = False
                    episode_started_at = None
                    print("\nMaximum episode time reached.")
                    continue

                loop_start = time.monotonic()
                state_raw = _read_piper_state(piper)
                visual, state = inference.prepare_vision(
                    state_raw,
                    _capture_rgb(cameras["front"], "front"),
                    _capture_rgb(cameras["wrist"], "wrist"),
                )
                policy_action = inference.predict_first_action(model, visual, None, state)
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
        for camera in cameras.values():
            safe_release_cv2_cap(camera, what="releasing rollout camera")
        if piper is not None:
            disable = getattr(piper, "DisablePiper", None)
            try:
                if callable(disable):
                    disable()
                else:
                    piper.DisableArm(7, 0x01)
            except Exception:
                LOGGER.exception("failed to disable Piper during cleanup")
        if rollout_log is not None:
            rollout_log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
