#!/usr/bin/env python3
"""Replay cached Xense observations through TacO B1 without robot motion."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from paper1_taco.datasets import decode_cached_image
from paper1_taco.train import load_policy_checkpoint
from taco_inference import TacOInference


ACTION_NAMES = ("q1", "q2", "q3", "q4", "q5", "q6", "gripper")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="TacO B1 offline open-loop replay")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=PROJECT_ROOT / "checkpoints/B1_xense_daimon_act_best.pt",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=PROJECT_ROOT / "artifacts/xense_daimon_act/cache",
    )
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=300)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "results/open_loop/B1_xense_daimon_act")
    parser.add_argument("--plot", action="store_true", help="save GT-versus-prediction PNG plots")
    return parser


def _read_frame(handle: h5py.File, timestep: int) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    state = np.asarray(handle["observation.state"][timestep], dtype=np.float32)
    action = np.asarray(handle["action"][timestep], dtype=np.float32)
    wrist = decode_cached_image(handle["observation.image.cam0"][timestep])
    front = decode_cached_image(handle["observation.image.cam1"][timestep])
    tactile_left = decode_cached_image(handle["observation.image.tac0"][timestep])
    tactile_right = decode_cached_image(handle["observation.image.tac1"][timestep])
    return state, action, wrist, front, tactile_left, tactile_right


def _plot_comparison(
    prediction_array: np.ndarray,
    target_array: np.ndarray,
    frame_start: int,
    output_base: Path,
) -> tuple[Path, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frame_axis = np.arange(frame_start, frame_start + len(prediction_array))
    plot_prediction = prediction_array.copy()
    plot_target = target_array.copy()
    plot_prediction[:, :6] = np.degrees(plot_prediction[:, :6])
    plot_target[:, :6] = np.degrees(plot_target[:, :6])
    units = ("deg", "deg", "deg", "deg", "deg", "deg", "mm")

    figure, axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    axes_flat = axes.ravel()
    for index, (name, unit) in enumerate(zip(ACTION_NAMES, units)):
        axis = axes_flat[index]
        axis.plot(frame_axis, plot_target[:, index], color="#1f77b4", linewidth=1.8, label="GT")
        axis.plot(frame_axis, plot_prediction[:, index], color="#d62728", linestyle="--", linewidth=1.5, label="Pred")
        axis.set_title(f"{name} ({unit})")
        axis.grid(True, alpha=0.25)
        if index == 0:
            axis.legend()
    axes_flat[-1].axis("off")
    figure.suptitle("TacO B1 open-loop GT vs prediction")
    figure.supxlabel("Recorded frame")
    figure.tight_layout()
    comparison_path = output_base.with_name(f"{output_base.name}_gt_vs_pred.png")
    figure.savefig(comparison_path, dpi=180, bbox_inches="tight")
    plt.close(figure)

    error = np.abs(plot_prediction - plot_target)
    error_figure, error_axes = plt.subplots(4, 2, figsize=(14, 12), sharex=True)
    error_axes_flat = error_axes.ravel()
    for index, (name, unit) in enumerate(zip(ACTION_NAMES, units)):
        axis = error_axes_flat[index]
        axis.plot(frame_axis, error[:, index], color="#9467bd", linewidth=1.5)
        axis.set_title(f"|error| {name} ({unit})")
        axis.grid(True, alpha=0.25)
    error_axes_flat[-1].axis("off")
    error_figure.suptitle("TacO B1 open-loop absolute action error")
    error_figure.supxlabel("Recorded frame")
    error_figure.tight_layout()
    error_path = output_base.with_name(f"{output_base.name}_error.png")
    error_figure.savefig(error_path, dpi=180, bbox_inches="tight")
    plt.close(error_figure)
    return comparison_path, error_path


def main() -> int:
    args = _parser().parse_args()
    if args.start_frame < 0 or args.max_frames <= 0:
        raise ValueError("start-frame must be non-negative and max-frames must be positive")
    device = torch.device(args.device)
    model, checkpoint = load_policy_checkpoint(args.checkpoint, device)
    if checkpoint["variant"] != "B1":
        raise ValueError(f"expected a B1 checkpoint, got {checkpoint['variant']}")
    model.eval()
    inference = TacOInference(checkpoint, device)
    episode_path = args.cache_dir / f"episode_{args.episode:06d}.h5"
    if not episode_path.is_file():
        raise FileNotFoundError(f"episode cache does not exist: {episode_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / f"episode_{args.episode:06d}_frames.csv"
    summary_path = args.output_dir / f"episode_{args.episode:06d}_summary.json"
    predictions: list[np.ndarray] = []
    targets: list[np.ndarray] = []
    latencies_ms: list[float] = []
    with h5py.File(episode_path, "r") as handle:
        frame_count = len(handle["action"])
        if args.start_frame >= frame_count:
            raise ValueError(f"start-frame {args.start_frame} is outside episode length {frame_count}")
        stop_frame = min(frame_count, args.start_frame + args.max_frames)
        with csv_path.open("w", newline="", encoding="utf-8") as output_stream:
            fieldnames = ["episode", "frame", "latency_ms"]
            fieldnames += [f"pred_{name}" for name in ACTION_NAMES]
            fieldnames += [f"target_{name}" for name in ACTION_NAMES]
            fieldnames += [f"abs_error_{name}" for name in ACTION_NAMES]
            writer = csv.DictWriter(output_stream, fieldnames=fieldnames)
            writer.writeheader()
            for timestep in range(args.start_frame, stop_frame):
                state, target, wrist, front, tactile_left, tactile_right = _read_frame(handle, timestep)
                tactile_left_bgr = tactile_left[:, :, ::-1].copy()
                tactile_right_bgr = tactile_right[:, :, ::-1].copy()
                visual, tactile, normalized_state = inference.prepare(
                    state,
                    front,
                    wrist,
                    tactile_left_bgr,
                    tactile_right_bgr,
                )
                started = time.perf_counter()
                prediction = inference.predict_first_action(
                    model,
                    visual,
                    tactile,
                    normalized_state,
                )
                latency_ms = (time.perf_counter() - started) * 1000.0
                error = np.abs(prediction - target)
                predictions.append(prediction)
                targets.append(target)
                latencies_ms.append(latency_ms)
                row = {"episode": args.episode, "frame": timestep, "latency_ms": latency_ms}
                row.update({f"pred_{name}": float(value) for name, value in zip(ACTION_NAMES, prediction)})
                row.update({f"target_{name}": float(value) for name, value in zip(ACTION_NAMES, target)})
                row.update({f"abs_error_{name}": float(value) for name, value in zip(ACTION_NAMES, error)})
                writer.writerow(row)

    prediction_array = np.asarray(predictions, dtype=np.float64)
    target_array = np.asarray(targets, dtype=np.float64)
    action_std = np.asarray(checkpoint["normalization_stats"]["action_std"], dtype=np.float64)
    absolute_error = np.abs(prediction_array - target_array)
    plot_path = None
    error_plot_path = None
    if args.plot:
        plot_path, error_plot_path = _plot_comparison(
            prediction_array,
            target_array,
            args.start_frame,
            csv_path.with_suffix(""),
        )
    summary = {
        "checkpoint": str(args.checkpoint.resolve()),
        "variant": checkpoint["variant"],
        "episode": args.episode,
        "start_frame": args.start_frame,
        "frames": len(predictions),
        "mode": "offline_open_loop_observation_replay",
        "task": "place the red rubber-bulb dropper into the plastic cup",
        "mean_absolute_error": absolute_error.mean(axis=0).tolist(),
        "mean_normalized_l1": float((absolute_error / action_std).mean()),
        "mean_inference_latency_ms": float(np.mean(latencies_ms)),
        "p95_inference_latency_ms": float(np.percentile(latencies_ms, 95)),
        "csv": str(csv_path),
        "gt_vs_pred_plot": str(plot_path) if plot_path is not None else None,
        "error_plot": str(error_plot_path) if error_plot_path is not None else None,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
