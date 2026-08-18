from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq

from .common import read_json, read_jsonl


@dataclass(frozen=True)
class VideoSpec:
    logical_name: str
    feature_key: str
    height: int
    width: int
    channels: int
    fps: float
    codec: str | None
    pixel_format: str | None


class LeRobotV21Source:
    """Explicit reader for the subset of LeRobot v2.1 accepted by Paper1."""

    CORE_META_FILES = ("info.json", "episodes.jsonl", "tasks.jsonl")

    def __init__(self, root: str | Path, config: dict[str, Any]):
        self.root = Path(root).resolve()
        self.config = config
        self.meta_dir = self.root / "meta"
        self.info = read_json(self.meta_dir / "info.json")
        if not isinstance(self.info, dict):
            raise TypeError("meta/info.json must contain a JSON object")
        self.episodes = read_jsonl(self.meta_dir / "episodes.jsonl")
        task_records = read_jsonl(self.meta_dir / "tasks.jsonl")
        self.tasks: dict[int, str] = {}
        for record in task_records:
            if "task_index" not in record or "task" not in record:
                raise ValueError("every tasks.jsonl record requires task_index and task")
            task_index = int(record["task_index"])
            if task_index in self.tasks:
                raise ValueError(f"duplicate task_index {task_index}")
            self.tasks[task_index] = str(record["task"])
        self.features = self.info.get("features", {})
        if not isinstance(self.features, dict):
            raise TypeError("meta/info.json features must be an object")
        self.chunk_size = int(self.info.get("chunks_size", self.info.get("chunk_size", 1000)))
        if self.chunk_size <= 0:
            raise ValueError("meta/info.json chunks_size must be positive")
        self.data_template = str(self.info.get("data_path", ""))
        self.video_template = str(self.info.get("video_path", ""))
        if not self.data_template or not self.video_template:
            raise ValueError("meta/info.json requires non-empty data_path and video_path")
        self._episode_records: dict[int, dict[str, Any]] = {}
        for record in self.episodes:
            if "episode_index" not in record:
                raise ValueError("every episodes.jsonl record requires episode_index")
            episode_index = int(record["episode_index"])
            if episode_index in self._episode_records:
                raise ValueError(f"duplicate episode_index {episode_index}")
            self._episode_records[episode_index] = record

    @classmethod
    def preflight(cls, root: str | Path, config: dict[str, Any] | None = None) -> list[str]:
        """Return missing structural metadata without hiding other audit failures.

        The action contract is deliberately audited separately. A legacy dataset
        missing that file must still be inspected for state-copy labels and clocks.
        """

        del config
        root_path = Path(root)
        required = [root_path / "meta" / name for name in cls.CORE_META_FILES]
        return [str(path) for path in required if not path.is_file()]

    @property
    def action_contract_path(self) -> Path:
        return self.meta_dir / str(self.config["dataset"]["contract_filename"])

    def selected_episodes(self) -> list[dict[str, Any]]:
        task_filter = self.config["dataset"].get("task_filter")
        if not task_filter:
            return list(self.episodes)
        accepted = (
            {str(task_filter).strip().casefold()}
            if isinstance(task_filter, str)
            else {str(task).strip().casefold() for task in task_filter}
        )
        return [
            record
            for record in self.episodes
            if accepted.intersection(str(task).strip().casefold() for task in record.get("tasks", []))
        ]

    def episode_record(self, episode_index: int) -> dict[str, Any]:
        try:
            return self._episode_records[int(episode_index)]
        except KeyError as exc:
            raise KeyError(f"unknown episode_index {episode_index}") from exc

    def episode_chunk(self, episode_index: int) -> int:
        return int(episode_index) // self.chunk_size

    def _resolve_template(self, template: str, *, episode_index: int, video_key: str | None = None) -> Path:
        values: dict[str, Any] = {
            "episode_chunk": self.episode_chunk(episode_index),
            "episode_index": int(episode_index),
        }
        if video_key is not None:
            values["video_key"] = video_key
        try:
            relative = Path(template.format(**values))
        except (KeyError, IndexError, ValueError) as exc:
            raise ValueError(f"invalid LeRobot path template {template!r}: {exc}") from exc
        if relative.is_absolute():
            raise ValueError(f"dataset template resolved to an absolute path: {relative}")
        resolved = (self.root / relative).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"dataset template escapes its root: {relative}") from exc
        return resolved

    def parquet_path(self, episode_index: int) -> Path:
        return self._resolve_template(self.data_template, episode_index=episode_index)

    def video_path(self, episode_index: int, feature_key: str) -> Path:
        return self._resolve_template(
            self.video_template,
            episode_index=episode_index,
            video_key=feature_key,
        )

    def stream_video_path(self, episode_index: int, spec: VideoSpec) -> Path:
        """Resolve the configured source for one logical stream.

        Visual streams normally use LeRobot's standard MP4 template. Xense
        tactile streams may instead point at their lossless FFV1 sidecars.
        """

        override = self.config["dataset"].get("stream_overrides", {}).get(
            spec.logical_name, {}
        )
        template = override.get("video_path")
        if template is None:
            return self.video_path(episode_index, spec.feature_key)
        return self._resolve_template(str(template), episode_index=episode_index)

    def video_spec(self, logical_name: str, feature_key: str) -> VideoSpec:
        if feature_key not in self.features:
            raise KeyError(f"video feature {feature_key!r} is absent from meta/info.json")
        feature = self.features[feature_key]
        shape = feature.get("shape")
        if feature.get("dtype") != "video" or not isinstance(shape, list) or len(shape) != 3:
            raise ValueError(f"feature {feature_key!r} is not an HxWxC video feature")
        if any(isinstance(value, bool) or int(value) <= 0 for value in shape):
            raise ValueError(f"feature {feature_key!r} has an invalid shape {shape!r}")
        info = feature.get("info", {})
        height = int(info.get("video.height", shape[0]))
        width = int(info.get("video.width", shape[1]))
        channels = int(info.get("video.channels", shape[2]))
        if [height, width, channels] != [int(value) for value in shape]:
            raise ValueError(f"feature {feature_key!r} shape disagrees with its video info")
        if channels != 3:
            raise ValueError(f"feature {feature_key!r} must contain three RGB channels")
        fps = float(info.get("video.fps", self.info.get("fps", 0.0)))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError(f"feature {feature_key!r} has invalid fps {fps!r}")
        override = self.config["dataset"].get("stream_overrides", {}).get(
            logical_name, {}
        )
        return VideoSpec(
            logical_name=logical_name,
            feature_key=feature_key,
            height=height,
            width=width,
            channels=channels,
            fps=fps,
            codec=(
                str(override["codec"])
                if override.get("codec")
                else str(info["video.codec"])
                if info.get("video.codec")
                else None
            ),
            pixel_format=(
                str(override["pixel_format"])
                if override.get("pixel_format")
                else str(info["video.pix_fmt"])
                if info.get("video.pix_fmt")
                else None
            ),
        )

    def stream_specs(self) -> list[VideoSpec]:
        return [
            self.video_spec(logical_name, feature_key)
            for logical_name, feature_key in self.config["dataset"]["streams"].items()
        ]

    def visual_specs(self) -> list[VideoSpec]:
        return [
            self.video_spec(logical_name, feature_key)
            for logical_name, feature_key in self.config["dataset"]["visual_streams"].items()
        ]

    def tactile_specs(self) -> list[VideoSpec]:
        return [
            self.video_spec(logical_name, feature_key)
            for logical_name, feature_key in self.config["dataset"]["tactile_streams"].items()
        ]

    def parquet_schema_names(self, episode_index: int) -> set[str]:
        return set(pq.read_schema(self.parquet_path(episode_index)).names)

    def read_episode_arrays(self, episode_index: int) -> dict[str, np.ndarray]:
        dataset = self.config["dataset"]
        requested = [
            dataset["state_key"],
            dataset["action_key"],
            "timestamp",
            "frame_index",
            "episode_index",
            "index",
            "task_index",
            *dataset["timestamps"]["acquisition_keys"].values(),
        ]
        schema_names = self.parquet_schema_names(episode_index)
        columns = [name for name in dict.fromkeys(requested) if name in schema_names]
        table = pq.read_table(self.parquet_path(episode_index), columns=columns)
        output: dict[str, np.ndarray] = {}
        for name in columns:
            values = table[name].to_pylist()
            output[name] = np.asarray(values)
        return output

    def selected_source_files(self, episodes: Iterable[dict[str, Any]] | None = None) -> list[Path]:
        """Return every byte-level source artifact that defines the selected data."""

        selected = list(self.selected_episodes() if episodes is None else episodes)
        paths = [self.meta_dir / name for name in self.CORE_META_FILES]
        if self.action_contract_path.is_file() or not bool(
            self.config["dataset"].get("sample_debug_mode", False)
        ):
            paths.append(self.action_contract_path)
        for episode in selected:
            episode_index = int(episode["episode_index"])
            paths.append(self.parquet_path(episode_index))
            paths.extend(
                self.stream_video_path(episode_index, spec)
                for spec in self.stream_specs()
            )
        unique = {path.resolve(): path.resolve() for path in paths}
        return sorted(unique.values(), key=lambda path: path.relative_to(self.root).as_posix())
