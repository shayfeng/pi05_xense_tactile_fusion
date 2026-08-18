from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .common import read_json, write_json
from .config import DEFAULT_ACQUISITION_KEYS, DEFAULT_STREAMS

_SYNTHETIC_OWNER_SENTINEL = ".paper1_taco_synthetic_owner.json"
_SYNTHETIC_SCHEMA = "paper1_taco_synthetic_fixture_v1"
_SYNTHETIC_OWNER_RECORD = {
    "schema_version": _SYNTHETIC_SCHEMA,
    "created_by": "paper1_taco.make_synthetic",
}


def _encode_video(path: Path, frames: np.ndarray, fps: int) -> None:
    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
        raise ValueError("frames must be an NxHxWx3 uint8 array")
    height, width = frames.shape[1:3]
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    completed = subprocess.run(command, input=frames.tobytes(), check=False, capture_output=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.decode("utf-8", errors="replace").strip())


def _make_frames(
    episode: int,
    length: int,
    height: int,
    width: int,
    stream_index: int,
    seed: int,
) -> np.ndarray:
    y, x = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
    output = np.empty((length, height, width, 3), dtype=np.uint8)
    seed_phase = seed % 251
    for timestep in range(length):
        phase = (7 * timestep + 17 * episode + 29 * stream_index + seed_phase) % 251
        output[timestep, :, :, 0] = (x + 2 * y + phase) % 251
        output[timestep, :, :, 1] = (3 * x + y + 2 * phase) % 253
        radius = 3 + (timestep + episode + stream_index) % max(4, min(height, width) // 4)
        center_x = width // 2 + int(0.1 * width * np.sin(0.17 * timestep + stream_index))
        center_y = height // 2 + int(0.1 * height * np.cos(0.13 * timestep + episode))
        contact = (x - center_x) ** 2 + (y - center_y) ** 2 < radius**2
        background = (x + y + 3 * phase) % 197
        output[timestep, :, :, 2] = np.where(
            contact,
            235 - 11 * stream_index,
            background,
        )
    return output


def _make_episode_arrays(
    episode: int,
    length: int,
    fps: int,
    global_index: int,
    seed: int,
) -> dict[str, np.ndarray]:
    step = np.arange(length, dtype=np.float64)
    phase = step * 0.11 + episode * 0.37 + seed * 0.001
    state = np.stack(
        [0.35 * np.sin(phase + dimension * 0.29) + 0.01 * dimension for dimension in range(6)]
        + [24.0 + 5.0 * np.sin(phase * 0.43 + episode * 0.2)],
        axis=1,
    ).astype(np.float32)
    # The label is a commanded target after mapping/limits/arbiter, not state_t.
    action = np.stack(
        [
            0.35 * np.sin(phase + 0.18 + dimension * 0.29)
            + 0.01 * dimension
            + 0.006 * np.cos(step * 0.07 + dimension)
            for dimension in range(6)
        ]
        + [25.5 + 5.2 * np.sin((phase + 0.18) * 0.43 + episode * 0.2)],
        axis=1,
    ).astype(np.float32)
    nominal = (step / fps).astype(np.float32)
    # All clocks share one monotonic domain, but each records its actual event.
    base = 10_000.0 + episode * 100.0 + seed * 0.01
    drift = step / fps + 0.00015 * np.sin(step * 0.31 + episode)
    offsets = {
        "state": 0.0010,
        "cam0": 0.0035,
        "cam1": 0.0060,
        "tac0": 0.0085,
        "tac1": 0.0110,
        "action": 0.0180,
    }
    acquisition = {
        DEFAULT_ACQUISITION_KEYS[name]: (base + drift + offset).astype(np.float64)
        for name, offset in offsets.items()
    }
    return {
        "observation.state": state,
        "action": action,
        "timestamp": nominal,
        "frame_index": np.arange(length, dtype=np.int64),
        "episode_index": np.full(length, episode, dtype=np.int64),
        "index": np.arange(global_index, global_index + length, dtype=np.int64),
        "task_index": np.zeros(length, dtype=np.int64),
        **acquisition,
    }


def _arrow_table(arrays: dict[str, np.ndarray]) -> pa.Table:
    columns: dict[str, pa.Array] = {}
    for key, values in arrays.items():
        if key in {"observation.state", "action"}:
            width = int(values.shape[1])
            columns[key] = pa.array(values.tolist(), type=pa.list_(pa.float32(), width))
        elif key == "timestamp":
            columns[key] = pa.array(values, type=pa.float32())
        elif key.endswith(".timestamp"):
            columns[key] = pa.array(values, type=pa.float64())
        else:
            columns[key] = pa.array(values, type=pa.int64())
    return pa.table(columns)


def _write_dataset(
    root: Path,
    *,
    episodes: int,
    frames_per_episode: int,
    height: int,
    width: int,
    fps: int,
    seed: int,
) -> None:
    write_json(root / _SYNTHETIC_OWNER_SENTINEL, _SYNTHETIC_OWNER_RECORD)
    (root / "meta").mkdir(parents=True, exist_ok=True)
    (root / "data" / "chunk-000").mkdir(parents=True, exist_ok=True)
    episode_records: list[dict[str, object]] = []
    global_index = 0
    total_videos = 0
    for episode in range(episodes):
        length = frames_per_episode + episode % 3
        arrays = _make_episode_arrays(episode, length, fps, global_index, seed)
        pq.write_table(
            _arrow_table(arrays),
            root / "data" / "chunk-000" / f"episode_{episode:06d}.parquet",
        )
        for stream_index, feature_key in enumerate(DEFAULT_STREAMS.values()):
            frames = _make_frames(episode, length, height, width, stream_index, seed)
            _encode_video(
                root
                / "videos"
                / "chunk-000"
                / feature_key
                / f"episode_{episode:06d}.mp4",
                frames,
                fps,
            )
            total_videos += 1
        episode_records.append(
            {
                "episode_index": episode,
                "tasks": ["synthetic tactile pick and place"],
                "length": length,
                "split_group_id": f"synthetic_object_instance_{episode:03d}",
            }
        )
        global_index += length

    features: dict[str, object] = {
        "observation.state": {"dtype": "float32", "shape": [7]},
        "action": {"dtype": "float32", "shape": [7]},
        "timestamp": {"dtype": "float32", "shape": [1]},
        "frame_index": {"dtype": "int64", "shape": [1]},
        "episode_index": {"dtype": "int64", "shape": [1]},
        "index": {"dtype": "int64", "shape": [1]},
        "task_index": {"dtype": "int64", "shape": [1]},
    }
    for key in DEFAULT_ACQUISITION_KEYS.values():
        features[key] = {"dtype": "float64", "shape": [1]}
    for feature_key in DEFAULT_STREAMS.values():
        features[feature_key] = {
            "dtype": "video",
            "shape": [height, width, 3],
            "info": {
                "video.height": height,
                "video.width": width,
                "video.codec": "h264",
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "video.fps": fps,
                "video.channels": 3,
                "has_audio": False,
            },
        }
    write_json(
        root / "meta" / "info.json",
        {
            "paper1_taco_fixture_schema_version": _SYNTHETIC_SCHEMA,
            "codebase_version": "v2.1",
            "robot_type": "paper1_smoke_piper",
            "total_episodes": episodes,
            "total_frames": global_index,
            "total_tasks": 1,
            "total_videos": total_videos,
            "total_chunks": 1,
            "chunks_size": 1000,
            "fps": fps,
            "splits": {"train": f"0:{episodes}"},
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
            "features": features,
        },
    )
    with (root / "meta" / "episodes.jsonl").open("w", encoding="utf-8") as stream:
        for record in episode_records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    with (root / "meta" / "tasks.jsonl").open("w", encoding="utf-8") as stream:
        stream.write(
            json.dumps({"task_index": 0, "task": "synthetic tactile pick and place"}) + "\n"
        )
    write_json(
        root / "meta" / "policy_action_contract.json",
        {
            "schema_version": 1,
            "state_key": "observation.state",
            "action_key": "action",
            "action_dimension": 7,
            "action_semantics": "absolute_joint_position_command",
            "action_source": "post_mapping_post_limit_post_arbiter_robot_command",
            "recording_order": "observe_t_then_issue_command_t",
            "action_offset_steps": 0,
            "state_units": ["rad", "rad", "rad", "rad", "rad", "rad", "mm"],
            "action_units": ["rad", "rad", "rad", "rad", "rad", "rad", "mm"],
            "coordinate_frame": "paper1_robot_native_joint_space",
            "recorder_fallback_allowed": False,
            "schema_only": True,
            "timestamp_contract": {
                "lerobot_timestamp_source": "nominal_frame_index_over_fps",
                "acquisition_timestamp_unit": "seconds",
                "acquisition_timestamp_columns": DEFAULT_ACQUISITION_KEYS,
                "maximum_cross_modal_skew_seconds": 0.050,
                "acquisition_timestamps_are_measured": True,
                "clock_domain": "paper1_smoke_monotonic_clock",
            },
            "provenance": {
                "robot": "paper1-smoke-piper-001",
                "recorder_commit": "0123456789abcdef0123456789abcdef01234567",
                "action_adapter": "paper1-smoke-post-limit-command-tap-v1",
                "calibration_id": "paper1-smoke-calibration-2026-08-04",
            },
        },
    )


def _require_owned_synthetic_fixture(root: Path) -> None:
    sentinel_path = root / _SYNTHETIC_OWNER_SENTINEL
    info_path = root / "meta" / "info.json"
    for path, label in ((sentinel_path, "owner sentinel"), (info_path, "fixture schema")):
        if not path.is_file() or path.is_symlink():
            raise RuntimeError(
                f"refusing to replace synthetic dataset: {label} is missing or not a regular file"
            )
    try:
        owner = read_json(sentinel_path)
        info = read_json(info_path)
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(
            f"refusing to replace synthetic dataset: invalid ownership metadata ({exc})"
        ) from exc
    if owner != _SYNTHETIC_OWNER_RECORD:
        raise RuntimeError("refusing to replace synthetic dataset: owner sentinel is invalid")
    if (
        not isinstance(info, dict)
        or info.get("paper1_taco_fixture_schema_version") != _SYNTHETIC_SCHEMA
        or info.get("codebase_version") != "v2.1"
    ):
        raise RuntimeError("refusing to replace synthetic dataset: fixture schema is invalid")
    episode_count = info.get("total_episodes")
    if isinstance(episode_count, bool) or not isinstance(episode_count, int) or episode_count < 3:
        raise RuntimeError("refusing to replace synthetic dataset: episode inventory is invalid")
    features = info.get("features")
    if not isinstance(features, dict) or any(key not in features for key in DEFAULT_STREAMS.values()):
        raise RuntimeError("refusing to replace synthetic dataset: stream schema is invalid")

    expected_files = {
        _SYNTHETIC_OWNER_SENTINEL,
        "meta/info.json",
        "meta/episodes.jsonl",
        "meta/tasks.jsonl",
        "meta/policy_action_contract.json",
    }
    for episode in range(episode_count):
        expected_files.add(f"data/chunk-000/episode_{episode:06d}.parquet")
        for feature_key in DEFAULT_STREAMS.values():
            expected_files.add(
                f"videos/chunk-000/{feature_key}/episode_{episode:06d}.mp4"
            )
    actual_files: set[str] = set()
    for path in root.rglob("*"):
        if path.is_symlink():
            raise RuntimeError(
                f"refusing to replace synthetic dataset: fixture contains symlink {path}"
            )
        if path.is_file():
            actual_files.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise RuntimeError(
                f"refusing to replace synthetic dataset: fixture contains special file {path}"
            )
    if actual_files != expected_files:
        raise RuntimeError(
            "refusing to replace synthetic dataset: files do not match the owned fixture inventory"
        )


def create_synthetic_lerobot_dataset(
    output_root: str | Path,
    *,
    episodes: int = 6,
    frames_per_episode: int = 72,
    height: int = 64,
    width: int = 80,
    fps: int = 20,
    seed: int = 42,
    overwrite: bool = False,
) -> Path:
    """Create a complete four-video/six-clock fixture for end-to-end smoke tests."""

    for name, value, minimum in (
        ("episodes", episodes, 3),
        ("frames_per_episode", frames_per_episode, 2),
        ("height", height, 16),
        ("width", width, 16),
        ("fps", fps, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    root = Path(output_root).resolve()
    if root in {Path(root.anchor), Path.home().resolve(), Path.cwd().resolve()}:
        raise ValueError(f"refusing to replace unsafe synthetic dataset target: {root}")
    if root.exists():
        if not root.is_dir():
            raise RuntimeError(f"synthetic dataset target is not a directory: {root}")
        if any(root.iterdir()):
            if not overwrite:
                raise FileExistsError(f"synthetic dataset target is not empty: {root}")
            _require_owned_synthetic_fixture(root)
    root.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{root.name}.stage-", dir=root.parent))
    try:
        _write_dataset(
            stage,
            episodes=episodes,
            frames_per_episode=frames_per_episode,
            height=height,
            width=width,
            fps=fps,
            seed=seed,
        )
        if root.exists() and any(root.iterdir()):
            _require_owned_synthetic_fixture(root)
        if root.exists():
            backup = Path(tempfile.mkdtemp(prefix=f".{root.name}.backup-", dir=root.parent))
            backup.rmdir()
            os.replace(root, backup)
            try:
                os.replace(stage, root)
            except BaseException:
                os.replace(backup, root)
                raise
            shutil.rmtree(backup)
        else:
            os.replace(stage, root)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return root
