#!/usr/bin/env python3
"""Offline open-loop replay for the Tabero Piper + dual-Xense pi0.5 policy."""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
import time

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np

from openpi.policies import policy_config
from openpi.training import config as training_config

ACTION_NAMES = ("q1", "q2", "q3", "q4", "q5", "q6", "gripper")
ACTION_UNITS = ("deg", "deg", "deg", "deg", "deg", "deg", "mm")
DEFAULT_CHECKPOINT = Path(
    "/media/shay/LENOVO_USB_HDD/policy/openpi/checkpoints/pi05_tabero_xense_lora/xense_cup_lora_v1/9999"
)
DEFAULT_DATASET = Path("/home/shay/Tabero/benchmarks/datasets/piper_xense_cup_pi05")
DEFAULT_OUTPUT = Path("/media/shay/LENOVO_USB_HDD/policy/openpi/open_loop/xense_cup_lora_v1_step9999")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--config-name", default="pi05_tabero_xense_lora")
    parser.add_argument("--episode", type=int, default=29, help="Dense training-view episode ID")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def _policy_observation(item: dict) -> dict:
    return {
        "observation/image": _as_numpy(item["observation.images.front"]),
        "observation/wrist_image": _as_numpy(item["observation.images.wrist"]),
        "observation/tactile_left_image": _as_numpy(item["observation.images.tactile_left"]),
        "observation/tactile_right_image": _as_numpy(item["observation.images.tactile_right"]),
        "observation/state": _as_numpy(item["observation.state"]).astype(np.float32),
        "prompt": item["task"],
    }


def _to_plot_units(actions: np.ndarray) -> np.ndarray:
    result = np.asarray(actions, dtype=np.float64).copy()
    result[..., :6] = np.degrees(result[..., :6])
    return result


def _save_plots(
    predictions: np.ndarray,
    targets: np.ndarray,
    frame_indices: np.ndarray,
    fps: float,
    output_dir: Path,
) -> tuple[Path, Path]:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt

    pred_plot = _to_plot_units(predictions)
    target_plot = _to_plot_units(targets)
    time_axis = frame_indices / fps

    comparison_path = output_dir / "first_action_gt_vs_pred.png"
    figure, axes = plt.subplots(4, 2, figsize=(15, 12), sharex=True)
    axes_flat = axes.ravel()
    for index, (name, unit) in enumerate(zip(ACTION_NAMES, ACTION_UNITS, strict=True)):
        axis = axes_flat[index]
        axis.plot(time_axis, target_plot[:, index], color="#1f77b4", linewidth=1.7, label="Ground truth")
        axis.plot(
            time_axis,
            pred_plot[:, index],
            color="#d62728",
            linestyle="--",
            linewidth=1.3,
            label="pi0.5 LoRA",
        )
        axis.set_title(f"{name} ({unit})")
        axis.grid(visible=True, alpha=0.25)
        if index == 0:
            axis.legend()
    axes_flat[-1].axis("off")
    figure.suptitle("Tabero pi0.5 dual-Xense open-loop: first action")
    figure.supxlabel("Episode time (s)")
    figure.tight_layout()
    figure.savefig(comparison_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    error_path = output_dir / "first_action_abs_error.png"
    absolute_error = np.abs(pred_plot - target_plot)
    error_figure, error_axes = plt.subplots(4, 2, figsize=(15, 12), sharex=True)
    error_axes_flat = error_axes.ravel()
    for index, (name, unit) in enumerate(zip(ACTION_NAMES, ACTION_UNITS, strict=True)):
        axis = error_axes_flat[index]
        axis.plot(time_axis, absolute_error[:, index], color="#9467bd", linewidth=1.3)
        axis.set_title(f"|error| {name} ({unit})")
        axis.grid(visible=True, alpha=0.25)
    error_axes_flat[-1].axis("off")
    error_figure.suptitle("Tabero pi0.5 dual-Xense open-loop: absolute error")
    error_figure.supxlabel("Episode time (s)")
    error_figure.tight_layout()
    error_figure.savefig(error_path, dpi=180, bbox_inches="tight")
    plt.close(error_figure)
    return comparison_path, error_path


def _metrics(predictions: np.ndarray, targets: np.ndarray) -> dict:
    error = np.asarray(predictions, dtype=np.float64) - np.asarray(targets, dtype=np.float64)
    mae = np.mean(np.abs(error), axis=0)
    rmse = np.sqrt(np.mean(np.square(error), axis=0))
    mae_plot_units = _to_plot_units(mae[None])[0]
    rmse_plot_units = _to_plot_units(rmse[None])[0]
    return {
        "mae_native_units": dict(zip(ACTION_NAMES, mae.tolist(), strict=True)),
        "rmse_native_units": dict(zip(ACTION_NAMES, rmse.tolist(), strict=True)),
        "mae_plot_units": dict(zip(ACTION_NAMES, mae_plot_units.tolist(), strict=True)),
        "rmse_plot_units": dict(zip(ACTION_NAMES, rmse_plot_units.tolist(), strict=True)),
        "plot_units": dict(zip(ACTION_NAMES, ACTION_UNITS, strict=True)),
    }


def main() -> int:
    args = _parser().parse_args()
    if args.episode < 0 or args.start_frame < 0:
        raise ValueError("episode and start-frame must be non-negative")
    if args.max_frames <= 0 or args.stride <= 0:
        raise ValueError("max-frames and stride must be positive")
    if not args.checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint does not exist: {args.checkpoint}")
    if not args.dataset.is_dir():
        raise FileNotFoundError(f"Dataset does not exist: {args.dataset}")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = training_config.get_config(args.config_name)
    dataset = LeRobotDataset(
        "tabero_piper_xense_cup",
        root=args.dataset,
        delta_timestamps={"action": [step / 20.0 for step in range(config.model.action_horizon)]},
        video_backend="pyav",
    )
    if args.episode >= dataset.num_episodes:
        raise ValueError(f"episode {args.episode} is outside [0, {dataset.num_episodes - 1}]")

    episode_start = int(dataset.episode_data_index["from"][args.episode])
    episode_stop = int(dataset.episode_data_index["to"][args.episode])
    episode_length = episode_stop - episode_start
    if args.start_frame >= episode_length:
        raise ValueError(f"start-frame {args.start_frame} is outside episode length {episode_length}")
    local_frames = list(range(args.start_frame, min(episode_length, args.start_frame + args.max_frames), args.stride))

    logging.info("Loading checkpoint: %s", args.checkpoint)
    policy = policy_config.create_trained_policy(config, args.checkpoint)
    noise_rng = np.random.default_rng(args.seed)
    first_predictions: list[np.ndarray] = []
    first_targets: list[np.ndarray] = []
    chunk_predictions: list[np.ndarray] = []
    chunk_targets: list[np.ndarray] = []
    latencies_ms: list[float] = []
    csv_path = args.output_dir / "first_action_predictions.csv"

    with csv_path.open("w", newline="", encoding="utf-8") as output_stream:
        fieldnames = ["episode", "frame", "latency_ms"]
        fieldnames += [f"pred_{name}" for name in ACTION_NAMES]
        fieldnames += [f"target_{name}" for name in ACTION_NAMES]
        fieldnames += [f"abs_error_{name}" for name in ACTION_NAMES]
        writer = csv.DictWriter(output_stream, fieldnames=fieldnames)
        writer.writeheader()
        for result_index, local_frame in enumerate(local_frames):
            item = dataset[episode_start + local_frame]
            target_chunk = _as_numpy(item["action"]).astype(np.float32)
            padding = _as_numpy(item.get("action_is_pad", np.zeros(len(target_chunk), dtype=bool))).astype(bool)
            noise = noise_rng.standard_normal((config.model.action_horizon, config.model.action_dim), dtype=np.float32)
            started = time.perf_counter()
            result = policy.infer(_policy_observation(item), noise=noise)
            wall_latency_ms = (time.perf_counter() - started) * 1000.0
            prediction_chunk = np.asarray(result["actions"], dtype=np.float32)
            latency_ms = float(result.get("policy_timing", {}).get("infer_ms", wall_latency_ms))

            valid = ~padding
            chunk_predictions.append(prediction_chunk[valid])
            chunk_targets.append(target_chunk[valid])
            prediction = prediction_chunk[0]
            target = target_chunk[0]
            first_predictions.append(prediction)
            first_targets.append(target)
            latencies_ms.append(latency_ms)
            row = {"episode": args.episode, "frame": local_frame, "latency_ms": latency_ms}
            row.update({f"pred_{name}": float(value) for name, value in zip(ACTION_NAMES, prediction, strict=True)})
            row.update({f"target_{name}": float(value) for name, value in zip(ACTION_NAMES, target, strict=True)})
            row.update(
                {
                    f"abs_error_{name}": float(value)
                    for name, value in zip(ACTION_NAMES, np.abs(prediction - target), strict=True)
                }
            )
            writer.writerow(row)
            if result_index == 0 or (result_index + 1) % 10 == 0 or result_index + 1 == len(local_frames):
                logging.info("Evaluated %d/%d frames", result_index + 1, len(local_frames))

    first_prediction_array = np.asarray(first_predictions)
    first_target_array = np.asarray(first_targets)
    chunk_prediction_array = np.concatenate(chunk_predictions, axis=0)
    chunk_target_array = np.concatenate(chunk_targets, axis=0)
    frame_array = np.asarray(local_frames)
    comparison_path, error_path = _save_plots(
        first_prediction_array,
        first_target_array,
        frame_array,
        dataset.fps,
        args.output_dir,
    )

    source_episode = args.episode
    view_manifest_path = args.dataset / "meta" / "tabero_training_view.json"
    if view_manifest_path.is_file():
        manifest = json.loads(view_manifest_path.read_text(encoding="utf-8"))
        inverse_map = {int(target): int(source) for source, target in manifest["episode_index_map"].items()}
        source_episode = inverse_map[args.episode]

    summary = {
        "mode": "offline_open_loop_observation_replay",
        "evaluation_scope": "training_set_sanity_check_no_held_out_split",
        "checkpoint": str(args.checkpoint.resolve()),
        "dataset": str(args.dataset.resolve()),
        "training_view_episode": args.episode,
        "source_episode": source_episode,
        "task": dataset.meta.tasks[0],
        "start_frame": args.start_frame,
        "stride": args.stride,
        "frames": len(local_frames),
        "first_action_metrics": _metrics(first_prediction_array, first_target_array),
        "valid_action_chunk_metrics": _metrics(chunk_prediction_array, chunk_target_array),
        "mean_model_inference_latency_ms": float(np.mean(latencies_ms)),
        "p95_model_inference_latency_ms": float(np.percentile(latencies_ms, 95)),
        "csv": str(csv_path),
        "gt_vs_pred_plot": str(comparison_path),
        "absolute_error_plot": str(error_path),
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
