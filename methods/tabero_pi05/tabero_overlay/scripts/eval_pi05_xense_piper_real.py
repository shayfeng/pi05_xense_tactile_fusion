#!/usr/bin/env python3
"""Safe interactive Piper rollout client for a dual-Xense OpenPI policy server."""

from __future__ import annotations

import argparse
import csv
import faulthandler
import logging
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np


LEROBOT_TACTILE_ROOT = Path("/home/shay/lerobot_0/tactile")
TRAINING_ROOT = LEROBOT_TACTILE_ROOT / "training"
XENSE_SYSTEM_ROOT = LEROBOT_TACTILE_ROOT / "icra/data_record_system_xensesdk"
for module_root in (TRAINING_ROOT, XENSE_SYSTEM_ROOT):
    if str(module_root) not in sys.path:
        sys.path.insert(0, str(module_root))

from piper_inference_utils import (  # noqa: E402
    KeyPoller,
    connect_piper,
    open_ext_cameras,
    safe_release_cv2_cap,
    send_action_direct,
)
from xense_tactile_pair import (  # noqa: E402
    DEFAULT_LEFT_SERIAL,
    DEFAULT_RIGHT_SERIAL,
    DEFAULT_SDK_DIR,
    XenseTactilePair,
)


LOGGER = logging.getLogger(__name__)
faulthandler.enable()

# Median measured joint state over the 30 retained training episodes.  Starting
# close to this pose is important because joint 4, in particular, barely moves
# in the demonstrations and is therefore represented by a very narrow state
# distribution.
DEFAULT_TRAINING_START_DEG = (-0.831, 0.316, -0.511, 0.349, 33.010, -0.201)
DEFAULT_TRAINING_START_GRIPPER_MM = 69.58


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive pi0.5 rollout on Piper with front, wrist, and dual-Xense RGB inputs."
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--can-interface", default="can0")
    parser.add_argument("--front-camera", default=None)
    parser.add_argument("--wrist-camera", default=None)
    parser.add_argument("--xense-left-serial", default=DEFAULT_LEFT_SERIAL)
    parser.add_argument("--xense-right-serial", default=DEFAULT_RIGHT_SERIAL)
    parser.add_argument("--xense-sdk-dir", type=Path, default=DEFAULT_SDK_DIR)
    parser.add_argument("--xense-max-age", type=float, default=0.5, metavar="SEC")
    parser.add_argument("--task", default="pick up the cup")
    parser.add_argument("--fps", type=float, default=20.0)
    parser.add_argument(
        "--action-horizon",
        type=int,
        default=1,
        help="Number of predicted steps to execute before obtaining a fresh observation.",
    )
    parser.add_argument(
        "--max-step-deg",
        type=float,
        default=1.0,
        help="Maximum change of each arm joint in one control tick.",
    )
    parser.add_argument(
        "--max-gripper-step-mm",
        type=float,
        default=2.0,
        help="Maximum gripper-width change in one control tick.",
    )
    parser.add_argument(
        "--training-start-deg",
        type=float,
        nargs=6,
        default=DEFAULT_TRAINING_START_DEG,
        metavar=("Q1", "Q2", "Q3", "Q4", "Q5", "Q6"),
        help="Fixed training-start joint pose in degrees.",
    )
    parser.add_argument(
        "--training-start-gripper-mm",
        type=float,
        default=DEFAULT_TRAINING_START_GRIPPER_MM,
        help="Gripper command used at the fixed training-start pose.",
    )
    parser.add_argument(
        "--home-max-step-deg",
        type=float,
        default=0.5,
        help="Maximum joint change per control tick during automatic homing and r return.",
    )
    parser.add_argument(
        "--start-pose-tolerance-deg",
        type=float,
        default=2.0,
        help="Maximum joint error from the fixed training start allowed when s is pressed.",
    )
    parser.add_argument("--record-rollout", type=Path, default=None)
    args = parser.parse_args()

    if args.fps <= 0:
        parser.error("--fps must be positive")
    if args.action_horizon <= 0:
        parser.error("--action-horizon must be positive")
    if args.max_step_deg <= 0:
        parser.error("--max-step-deg must be positive")
    if args.max_gripper_step_mm <= 0:
        parser.error("--max-gripper-step-mm must be positive")
    if args.home_max_step_deg <= 0:
        parser.error("--home-max-step-deg must be positive")
    if args.start_pose_tolerance_deg <= 0:
        parser.error("--start-pose-tolerance-deg must be positive")
    if not 8.0 <= args.training_start_gripper_mm <= 100.0:
        parser.error("--training-start-gripper-mm must be within [8, 100]")
    if args.xense_max_age <= 0:
        parser.error("--xense-max-age must be positive")
    return args


def read_piper_state(piper) -> np.ndarray:
    joints = piper.GetArmJointMsgs().joint_state
    q_deg = (
        np.asarray(
            [
                joints.joint_1,
                joints.joint_2,
                joints.joint_3,
                joints.joint_4,
                joints.joint_5,
                joints.joint_6,
            ],
            dtype=np.float32,
        )
        / 1000.0
    )
    grip_mm = float(piper.GetArmGripperMsgs().gripper_state.grippers_angle) / 1000.0
    return np.concatenate([np.deg2rad(q_deg), np.asarray([grip_mm], dtype=np.float32)])


def read_rgb_camera(cap: cv2.VideoCapture, name: str) -> np.ndarray:
    ok, bgr = cap.read()
    if not ok or bgr is None:
        raise RuntimeError(f"Unable to read the required {name} camera")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def read_xense_rgb(pair: XenseTactilePair, max_age_s: float) -> dict[str, np.ndarray]:
    packets = pair.latest_packets()
    now_ns = time.monotonic_ns()
    images: dict[str, np.ndarray] = {}
    for name in ("tactile_left", "tactile_right"):
        packet = packets[name]
        age_s = (now_ns - packet.host_monotonic_ns) / 1e9
        if age_s > max_age_s:
            raise RuntimeError(
                f"{name} Xense frame is stale ({age_s:.3f}s > {max_age_s:.3f}s)"
            )
        images[name] = cv2.cvtColor(packet.image, cv2.COLOR_BGR2RGB)
    return images


def build_observation(
    piper,
    cameras: dict[str, cv2.VideoCapture],
    tactile_pair: XenseTactilePair,
    task: str,
    xense_max_age: float,
) -> tuple[dict[str, np.ndarray | str], np.ndarray]:
    state = read_piper_state(piper)
    tactile = read_xense_rgb(tactile_pair, xense_max_age)
    observation: dict[str, np.ndarray | str] = {
        "observation/state": state,
        "observation/image": read_rgb_camera(cameras["front"], "front"),
        "observation/wrist_image": read_rgb_camera(cameras["wrist"], "wrist"),
        "observation/tactile_left_image": tactile["tactile_left"],
        "observation/tactile_right_image": tactile["tactile_right"],
        "prompt": task,
    }
    return observation, state


def open_rollout_csv(path: Path | None):
    if path is None:
        return None, None
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("w", newline="", encoding="utf-8")
    fields = [
        "episode",
        "frame",
        "timestamp",
        "inference_ms",
        "q1_cmd_deg",
        "q2_cmd_deg",
        "q3_cmd_deg",
        "q4_cmd_deg",
        "q5_cmd_deg",
        "q6_cmd_deg",
        "gripper_cmd_mm",
        "q1_actual_deg",
        "q2_actual_deg",
        "q3_actual_deg",
        "q4_actual_deg",
        "q5_actual_deg",
        "q6_actual_deg",
        "gripper_actual_mm",
    ]
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    stream.flush()
    return stream, writer


def disable_piper(piper) -> None:
    if piper is None:
        return
    disable = getattr(piper, "DisablePiper", None)
    if callable(disable):
        try:
            disable()
            LOGGER.info("Piper disabled.")
        except Exception as error:
            LOGGER.warning("Unable to disable Piper automatically: %s", error)


def _restore_abort_requested(keys) -> str | None:
    key = keys.poll()
    if key in ("e", "E"):
        return "hold"
    if key in ("x", "X"):
        return "disable"
    return None


def make_training_start_state(args: argparse.Namespace) -> np.ndarray:
    """Return the configured fixed start as [six joints in rad, gripper in mm]."""
    return np.concatenate(
        [
            np.deg2rad(np.asarray(args.training_start_deg, dtype=np.float32)),
            np.asarray([args.training_start_gripper_mm], dtype=np.float32),
        ]
    )


def joint_pose_error_deg(state: np.ndarray, target: np.ndarray) -> np.ndarray:
    return np.abs(np.rad2deg(np.asarray(state[:6]) - np.asarray(target[:6])))


def move_to_training_start(
    piper,
    keys,
    target_state: np.ndarray,
    *,
    max_step_rad: float,
    max_gripper_step_mm: float,
    tick_period: float,
) -> str:
    """Move to the fixed training start with bounded joint and gripper steps.

    Returns ``reached``, ``hold``, or ``disabled``.  The robot remains enabled
    in both the reached and hold cases.
    """
    target_state = np.asarray(target_state, dtype=np.float32)
    current_state = read_piper_state(piper)
    last_q_cmd = current_state[:6].copy()
    gripper_cmd = float(current_state[6])
    step_index = 0
    settle_deadline: float | None = None

    print(
        "\nMoving automatically to the fixed training-start pose. "
        "Press e to abort and hold; x to emergency-disable."
    )
    print(
        "  target grip="
        f"{float(target_state[6]):.1f}mm q="
        + " ".join(f"{value:+5.1f}" for value in np.rad2deg(target_state[:6])),
        flush=True,
    )

    while True:
        abort = _restore_abort_requested(keys)
        if abort == "hold":
            print(
                "\nTraining-start motion aborted; Piper remains enabled and holds position."
            )
            return "hold"
        if abort == "disable":
            disable_piper(piper)
            print("\nEmergency disable requested during training-start motion.")
            return "disabled"

        tick_start = time.monotonic()
        gripper_cmd += float(
            np.clip(
                float(target_state[6]) - gripper_cmd,
                -max_gripper_step_mm,
                max_gripper_step_mm,
            )
        )
        target_action = np.concatenate(
            [target_state[:6], np.asarray([gripper_cmd], dtype=np.float32)]
        )
        last_q_cmd = send_action_direct(
            piper,
            target_action,
            max_step_rad=max_step_rad,
            last_q_cmd=last_q_cmd,
        )
        step_index += 1
        actual = read_piper_state(piper)
        command_at_target = bool(
            np.max(np.abs(last_q_cmd - target_state[:6])) < math.radians(0.05)
            and abs(gripper_cmd - float(target_state[6])) < 0.05
        )
        measured_at_target = bool(
            np.max(joint_pose_error_deg(actual, target_state)) < 1.5
            and abs(float(actual[6]) - float(target_state[6])) < 3.0
        )
        print(
            f"\rTraining start {step_index:04d} "
            f"grip={gripper_cmd:5.1f}mm q="
            + " ".join(f"{value:+5.1f}" for value in np.rad2deg(last_q_cmd)),
            end="",
            flush=True,
        )

        if command_at_target and measured_at_target:
            print("\nTraining-start pose reached; Piper remains enabled.")
            return "reached"
        if command_at_target and settle_deadline is None:
            settle_deadline = time.monotonic() + 5.0
        if settle_deadline is not None and time.monotonic() >= settle_deadline:
            joint_error_deg = float(np.max(joint_pose_error_deg(actual, target_state)))
            gripper_error_mm = abs(float(actual[6]) - float(target_state[6]))
            print(
                "\nTraining-start command was sent but did not settle within 5 s "
                f"(joint error={joint_error_deg:.2f} deg, "
                f"gripper error={gripper_error_mm:.2f} mm). "
                "Piper remains enabled and holds position; press r to retry."
            )
            return "hold"

        remaining = tick_period - (time.monotonic() - tick_start)
        if remaining > 0:
            time.sleep(remaining)


def restore_to_episode_start(
    piper,
    keys,
    start_state: np.ndarray,
    command_history: list[np.ndarray],
    *,
    max_step_rad: float,
    max_gripper_step_mm: float,
    tick_period: float,
) -> str:
    """Retrace commanded arm positions to the state captured when ``s`` was pressed.

    The arm follows its recorded outbound joint path in reverse. The gripper does
    not replay its old close/open sequence; it moves monotonically toward its
    starting width. This avoids commanding a second grasp during recovery.

    Returns ``restored``, ``hold``, or ``disabled``.
    """
    start_state = np.asarray(start_state, dtype=np.float32)
    current_state = read_piper_state(piper)
    last_q_cmd = current_state[:6].copy()
    gripper_cmd = float(current_state[6])

    # Skip the latest command because it should already be active. Always end at
    # the measured state captured at episode start, including zero-motion runs.
    arm_waypoints = [state[:6].copy() for state in reversed(command_history[:-1])]
    arm_waypoints.append(start_state[:6].copy())
    total_steps = len(arm_waypoints)
    print(
        f"\nRestoring to the pose captured at s ({total_steps} reverse-path steps). "
        "Press e to abort and hold; x to emergency-disable."
    )

    for step_index, target_q in enumerate(arm_waypoints, start=1):
        abort = _restore_abort_requested(keys)
        if abort == "hold":
            print(
                "\nRecovery aborted; Piper is holding the current command and remains enabled."
            )
            return "hold"
        if abort == "disable":
            disable_piper(piper)
            print("\nEmergency disable requested during recovery.")
            return "disabled"

        tick_start = time.monotonic()
        gripper_cmd += float(
            np.clip(
                float(start_state[6]) - gripper_cmd,
                -max_gripper_step_mm,
                max_gripper_step_mm,
            )
        )
        restore_action = np.concatenate(
            [
                np.asarray(target_q, dtype=np.float32),
                np.asarray([gripper_cmd], dtype=np.float32),
            ]
        )
        last_q_cmd = send_action_direct(
            piper,
            restore_action,
            max_step_rad=max_step_rad,
            last_q_cmd=last_q_cmd,
        )
        print(
            f"\rRecovery {step_index:04d}/{total_steps:04d} "
            f"grip={gripper_cmd:5.1f}mm q="
            + " ".join(f"{value:+5.1f}" for value in np.rad2deg(last_q_cmd)),
            end="",
            flush=True,
        )
        remaining = tick_period - (time.monotonic() - tick_start)
        if remaining > 0:
            time.sleep(remaining)

    # The reverse history can be empty or end slightly away from the measured
    # starting state. Continue bounded commands until the exact start command is
    # reached and the measured joints have settled close to it.
    settle_deadline = time.monotonic() + 5.0
    while True:
        abort = _restore_abort_requested(keys)
        if abort == "hold":
            print(
                "\nRecovery settle aborted; Piper remains enabled and holds position."
            )
            return "hold"
        if abort == "disable":
            disable_piper(piper)
            print("\nEmergency disable requested during recovery settle.")
            return "disabled"

        tick_start = time.monotonic()
        gripper_cmd += float(
            np.clip(
                float(start_state[6]) - gripper_cmd,
                -max_gripper_step_mm,
                max_gripper_step_mm,
            )
        )
        restore_action = np.concatenate(
            [start_state[:6], np.asarray([gripper_cmd], dtype=np.float32)]
        )
        last_q_cmd = send_action_direct(
            piper,
            restore_action,
            max_step_rad=max_step_rad,
            last_q_cmd=last_q_cmd,
        )
        actual = read_piper_state(piper)
        command_at_start = bool(
            np.max(np.abs(last_q_cmd - start_state[:6])) < math.radians(0.05)
            and abs(gripper_cmd - float(start_state[6])) < 0.05
        )
        measured_at_start = bool(
            np.max(np.abs(actual[:6] - start_state[:6])) < math.radians(1.5)
            and abs(float(actual[6]) - float(start_state[6])) < 3.0
        )
        if command_at_start and measured_at_start:
            print(
                "\nRecovery complete. Piper is at the s-start pose and remains enabled."
            )
            return "restored"
        if time.monotonic() >= settle_deadline:
            joint_error_deg = float(
                np.degrees(np.max(np.abs(actual[:6] - start_state[:6])))
            )
            gripper_error_mm = abs(float(actual[6]) - float(start_state[6]))
            print(
                "\nRecovery did not settle within 5 s "
                f"(joint error={joint_error_deg:.2f} deg, gripper error={gripper_error_mm:.2f} mm). "
                "Piper remains enabled and holds position; inspect it before retrying q."
            )
            return "hold"
        remaining = tick_period - (time.monotonic() - tick_start)
        if remaining > 0:
            time.sleep(remaining)


def main() -> None:
    args = parse_args()
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s"
    )

    from openpi_client import websocket_client_policy

    cameras: dict[str, cv2.VideoCapture] = {}
    tactile_pair: XenseTactilePair | None = None
    piper = None
    csv_stream = None
    emergency_disabled = False

    try:
        LOGGER.info("Connecting to OpenPI policy server at %s:%d", args.host, args.port)
        client = websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
        metadata = client.get_server_metadata()
        LOGGER.info("Policy server connected: %s", metadata)

        cameras = open_ext_cameras(
            front_dev=args.front_camera,
            wrist_dev=args.wrist_camera,
        )
        missing = sorted({"front", "wrist"} - cameras.keys())
        if missing:
            raise RuntimeError(
                "Required camera streams are unavailable: " + ", ".join(missing)
            )

        tactile_pair = XenseTactilePair(
            left_serial=args.xense_left_serial,
            right_serial=args.xense_right_serial,
            sdk_dir=args.xense_sdk_dir,
        )
        tactile_pair.start()
        read_xense_rgb(tactile_pair, args.xense_max_age)
        LOGGER.info("All four image streams are ready; connecting and enabling Piper.")
        piper = connect_piper(args.can_interface)

        csv_stream, csv_writer = open_rollout_csv(args.record_rollout)
        max_step_rad = math.radians(args.max_step_deg)
        home_max_step_rad = math.radians(args.home_max_step_deg)
        tick_period = 1.0 / args.fps
        training_start_state = make_training_start_state(args)
        episode = 0
        frame = 0
        active = False
        action_queue: np.ndarray | None = None
        action_index = 0
        latest_inference_ms = float("nan")
        episode_start_state: np.ndarray | None = None
        command_history: list[np.ndarray] = []

        with KeyPoller() as keys:
            home_status = move_to_training_start(
                piper,
                keys,
                training_start_state,
                max_step_rad=home_max_step_rad,
                max_gripper_step_mm=args.max_gripper_step_mm,
                tick_period=tick_period,
            )
            if home_status == "disabled":
                emergency_disabled = True
                return
            if home_status == "hold":
                LOGGER.warning(
                    "Automatic initialization did not reach the training start. "
                    "Press r before starting a rollout."
                )

            state = read_piper_state(piper)
            last_q_cmd = state[:6].copy()
            last_gripper_cmd = float(state[6])

            print(
                "\nReady. The robot is enabled but no policy action is sent until you press s.",
                flush=True,
            )
            print(
                "  s = start from the fixed training pose   e = stop/hold", flush=True
            )
            print(
                "  r = return to the fixed training pose and KEEP Piper enabled",
                flush=True,
            )
            print(
                "  q = restore to s-start pose, quit, and KEEP Piper enabled",
                flush=True,
            )
            print("  x = EMERGENCY software disable and quit", flush=True)
            print(
                f"  safety: horizon={args.action_horizon}, "
                f"max_joint_step={args.max_step_deg:.2f} deg, "
                f"home_step={args.home_max_step_deg:.2f} deg, "
                f"max_gripper_step={args.max_gripper_step_mm:.2f} mm",
                flush=True,
            )

            while True:
                key = keys.poll()
                if key in ("q", "Q"):
                    active = False
                    action_queue = None
                    if episode_start_state is None:
                        print(
                            "\nNo s-start pose has been captured. Exiting while holding the current "
                            "pose; Piper remains enabled."
                        )
                        break
                    restore_status = restore_to_episode_start(
                        piper,
                        keys,
                        episode_start_state,
                        command_history,
                        max_step_rad=max_step_rad,
                        max_gripper_step_mm=args.max_gripper_step_mm,
                        tick_period=tick_period,
                    )
                    if restore_status == "restored":
                        break
                    if restore_status == "disabled":
                        emergency_disabled = True
                        break
                    continue
                if key in ("r", "R"):
                    active = False
                    action_queue = None
                    action_index = 0
                    if episode_start_state is not None and command_history:
                        restore_status = restore_to_episode_start(
                            piper,
                            keys,
                            episode_start_state,
                            command_history,
                            max_step_rad=max_step_rad,
                            max_gripper_step_mm=args.max_gripper_step_mm,
                            tick_period=tick_period,
                        )
                        if restore_status == "disabled":
                            emergency_disabled = True
                            break
                        if restore_status == "hold":
                            continue
                    home_status = move_to_training_start(
                        piper,
                        keys,
                        training_start_state,
                        max_step_rad=home_max_step_rad,
                        max_gripper_step_mm=args.max_gripper_step_mm,
                        tick_period=tick_period,
                    )
                    if home_status == "disabled":
                        emergency_disabled = True
                        break
                    if home_status == "hold":
                        continue
                    state = read_piper_state(piper)
                    last_q_cmd = state[:6].copy()
                    last_gripper_cmd = float(state[6])
                    episode_start_state = None
                    command_history = []
                    print(
                        "Training-start return complete. Press s to start a new episode."
                    )
                    continue
                if key in ("x", "X"):
                    active = False
                    action_queue = None
                    disable_piper(piper)
                    emergency_disabled = True
                    print("\nEmergency software disable requested; exiting.")
                    break
                if key in ("e", "E"):
                    active = False
                    action_queue = None
                    print(
                        "\nPolicy stopped; Piper is holding its last command. "
                        "Press r to return to training start, or q to restore and exit."
                    )
                elif key in ("s", "S"):
                    state = read_piper_state(piper)
                    pose_error_deg = joint_pose_error_deg(state, training_start_state)
                    if float(np.max(pose_error_deg)) > args.start_pose_tolerance_deg:
                        print(
                            "\nStart rejected: current pose is outside the fixed training-start "
                            f"tolerance ({args.start_pose_tolerance_deg:.1f} deg)."
                        )
                        print(
                            "  joint errors (deg): "
                            + " ".join(f"{value:.2f}" for value in pose_error_deg)
                            + "  Press r to return first."
                        )
                        active = False
                        action_queue = None
                        continue
                    episode += 1
                    frame = 0
                    active = True
                    action_queue = None
                    action_index = 0
                    last_q_cmd = state[:6].copy()
                    last_gripper_cmd = float(state[6])
                    episode_start_state = state.copy()
                    command_history = [state.copy()]
                    print(f"\nEpisode {episode} started; return pose captured.")

                if not active:
                    time.sleep(0.05)
                    continue

                tick_start = time.monotonic()
                if action_queue is None or action_index >= len(action_queue):
                    observation, _ = build_observation(
                        piper,
                        cameras,
                        tactile_pair,
                        args.task,
                        args.xense_max_age,
                    )
                    inference_start = time.monotonic()
                    result = client.infer(observation)
                    latest_inference_ms = (time.monotonic() - inference_start) * 1000.0
                    predicted = np.asarray(result["actions"], dtype=np.float32)
                    if predicted.ndim != 2 or predicted.shape[1] < 7:
                        raise RuntimeError(
                            f"Policy returned invalid action shape {predicted.shape}"
                        )
                    if not np.all(np.isfinite(predicted[:, :7])):
                        raise RuntimeError(
                            "Policy returned NaN or infinite action values"
                        )
                    action_queue = predicted[: args.action_horizon, :7].copy()
                    action_index = 0

                action = action_queue[action_index].copy()
                action_index += 1
                action[6] = np.clip(
                    action[6],
                    last_gripper_cmd - args.max_gripper_step_mm,
                    last_gripper_cmd + args.max_gripper_step_mm,
                )
                last_q_cmd = send_action_direct(
                    piper,
                    action,
                    max_step_rad=max_step_rad,
                    last_q_cmd=last_q_cmd,
                )
                last_gripper_cmd = float(action[6])
                command_history.append(
                    np.concatenate(
                        [
                            last_q_cmd.copy(),
                            np.asarray([last_gripper_cmd], dtype=np.float32),
                        ]
                    )
                )

                actual = read_piper_state(piper)
                q_cmd_deg = np.rad2deg(last_q_cmd)
                q_actual_deg = np.rad2deg(actual[:6])
                if csv_writer is not None:
                    row = {
                        "episode": episode,
                        "frame": frame,
                        "timestamp": time.time(),
                        "inference_ms": latest_inference_ms,
                        "gripper_cmd_mm": last_gripper_cmd,
                        "gripper_actual_mm": float(actual[6]),
                    }
                    row.update(
                        {f"q{i + 1}_cmd_deg": float(q_cmd_deg[i]) for i in range(6)}
                    )
                    row.update(
                        {
                            f"q{i + 1}_actual_deg": float(q_actual_deg[i])
                            for i in range(6)
                        }
                    )
                    csv_writer.writerow(row)
                    csv_stream.flush()

                frame += 1
                print(
                    f"\rEpisode {episode} frame={frame:04d} infer={latest_inference_ms:6.1f}ms "
                    f"grip={last_gripper_cmd:5.1f}mm q="
                    + " ".join(f"{value:+5.1f}" for value in q_cmd_deg),
                    end="",
                    flush=True,
                )
                remaining = tick_period - (time.monotonic() - tick_start)
                if remaining > 0:
                    time.sleep(remaining)
    except KeyboardInterrupt:
        print("\nInterrupted. Piper remains enabled and holds its last command.")
    finally:
        if csv_stream is not None:
            csv_stream.close()
        if piper is not None and not emergency_disabled:
            LOGGER.warning(
                "Piper is intentionally left ENABLED and holding its last command. "
                "Use the hardware emergency stop or explicit x command when disable is required."
            )
        if tactile_pair is not None:
            tactile_pair.stop()
        for name, cap in cameras.items():
            safe_release_cv2_cap(cap, what=f"releasing {name} camera", timeout_s=0.8)


if __name__ == "__main__":
    main()
