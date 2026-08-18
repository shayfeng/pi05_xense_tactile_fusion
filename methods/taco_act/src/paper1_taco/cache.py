from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cv2
import h5py
import numpy as np
from tqdm import tqdm

from .audit import AUDIT_SCHEMA_VERSION, audit_dataset, require_audit_pass
from .common import (
    CACHE_SCHEMA_VERSION,
    canonical_json_bytes,
    digest_parts,
    package_code_fingerprint,
    read_json,
    sha256_path,
    write_json,
)
from .config import config_fingerprint
from .source import LeRobotV21Source, VideoSpec

_VERIFIED_SOURCE_CACHE: dict[
    tuple[str, tuple[tuple[str, int, int, int, int, int], ...]],
    str,
] = {}
_VERIFIED_EPISODE_CACHE: dict[tuple[str, int, int, int, int, int], str] = {}

_CACHE_OWNER_SENTINEL = ".paper1_taco_cache_owner.json"
_CACHE_OWNER_SCHEMA = "paper1_taco_cache_owner_v1"
_CACHE_OWNER_RECORD = {
    "schema_version": _CACHE_OWNER_SCHEMA,
    "created_by": "paper1_taco.prepare_cache",
}
_CACHE_METADATA_NAMES = {
    _CACHE_OWNER_SENTINEL,
    "cache_manifest.json",
    "split_manifest.json",
    "stats.json",
    "data_audit.json",
}
_FORMAL_SPLIT_SCHEMA = "paper1_taco_group_split_v1"
_DEBUG_SPLIT_SCHEMA = "paper1_taco_debug_overlap_split_v1"


def _resolved_source_root(config: dict[str, Any]) -> Path:
    root = config["dataset"].get("root")
    if not root:
        raise ValueError("dataset.root is required to prepare or load a cache")
    return Path(root).resolve()


def _cache_conflict_message(reasons: list[str]) -> str:
    return (
        f"cache belongs to a different dataset/config ({'; '.join(reasons)}); "
        "pass --overwrite or use a new --artifacts-root"
    )


def _paths_overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def _validate_cache_destination(config: dict[str, Any], cache_dir: Path) -> None:
    dataset_root = _resolved_source_root(config)
    runs_dir = Path(config["paths"]["runs_dir"]).resolve()
    for label, protected in (("dataset.root", dataset_root), ("paths.runs_dir", runs_dir)):
        if _paths_overlap(cache_dir, protected):
            raise ValueError(
                f"unsafe cache destination {cache_dir}: it overlaps {label} {protected}"
            )

    unsafe_exact = {
        Path(cache_dir.anchor).resolve(),
        Path.home().resolve(),
        Path.cwd().resolve(),
    }
    if cache_dir in unsafe_exact:
        raise ValueError(f"refusing unsafe cache destination: {cache_dir}")

    package_file = Path(__file__).resolve()
    protected_files = [("current package code", package_file)]
    config_path = config.get("_config_path")
    if config_path is not None:
        protected_files.append(("configuration file", Path(config_path).resolve()))
    for label, protected_file in protected_files:
        if cache_dir == protected_file or cache_dir in protected_file.parents:
            raise ValueError(
                f"unsafe cache destination {cache_dir}: it contains {label} {protected_file}"
            )


def _read_owned_cache_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file() or path.is_symlink():
        raise RuntimeError(f"refusing to replace cache: {label} is missing or is not a regular file")
    try:
        value = read_json(path)
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError(f"refusing to replace cache: cannot read {label} ({exc})") from exc
    if not isinstance(value, dict):
        raise TypeError(f"refusing to replace cache: {label} must contain a JSON object")
    return value


def _require_owned_cache_for_replacement(cache_dir: Path) -> None:
    """Prove a non-empty replacement target is a complete cache owned by this tool."""

    owner = _read_owned_cache_json(
        cache_dir / _CACHE_OWNER_SENTINEL,
        "the Paper1 TacO cache owner sentinel",
    )
    if owner != _CACHE_OWNER_RECORD:
        raise RuntimeError("refusing to replace cache: owner sentinel is invalid")

    manifest = _read_owned_cache_json(cache_dir / "cache_manifest.json", "cache manifest")
    split = _read_owned_cache_json(cache_dir / "split_manifest.json", "split manifest")
    stats = _read_owned_cache_json(cache_dir / "stats.json", "normalization statistics")
    audit = _read_owned_cache_json(cache_dir / "data_audit.json", "data audit")
    reasons: list[str] = []
    if manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
        reasons.append("cache manifest schema differs")
    split_schema = split.get("schema_version")
    if split_schema not in {_FORMAL_SPLIT_SCHEMA, _DEBUG_SPLIT_SCHEMA}:
        reasons.append("split manifest schema differs")
    if stats.get("schema_version") != "paper1_taco_train_statistics_v1":
        reasons.append("normalization statistics schema differs")
    if audit.get("schema_version") != AUDIT_SCHEMA_VERSION:
        reasons.append("data audit schema differs")
    if audit.get("status") != "PASS" or audit.get("errors") != []:
        reasons.append("data audit is not PASS")
    for key, filename in (
        ("split_manifest_sha256", "split_manifest.json"),
        ("normalization_stats_sha256", "stats.json"),
        ("data_audit_sha256", "data_audit.json"),
    ):
        if manifest.get(key) != sha256_path(cache_dir / filename):
            reasons.append(f"{key} differs")

    episode_ids, inventory = _episode_inventory(cache_dir, manifest, reasons)
    expected_names = _CACHE_METADATA_NAMES | {
        f"episode_{episode_id:06d}.h5" for episode_id in episode_ids
    }
    actual_names = {path.name for path in cache_dir.iterdir()}
    if actual_names != expected_names:
        reasons.append("cache directory contains files outside its owned manifest inventory")
    for episode_id, path, expected_sha256 in inventory:
        if not path.is_file() or path.is_symlink():
            reasons.append(f"missing regular cache episode file {path.name!r}")
            continue
        if sha256_path(path) != expected_sha256:
            reasons.append(f"cache episode file {path.name!r} sha256 differs")
            continue
        try:
            with h5py.File(path, "r") as handle:
                if handle.attrs.get("schema_version") != CACHE_SCHEMA_VERSION:
                    reasons.append(f"{path.name}: H5 schema_version differs")
                if handle.attrs.get("source_episode_index") != episode_id:
                    reasons.append(f"{path.name}: H5 source_episode_index differs")
        except OSError as exc:
            reasons.append(f"{path.name}: cannot open H5 file ({exc})")

    split_episode_ids: set[int] = set()
    debug_overlap = split_schema == _DEBUG_SPLIT_SCHEMA
    for name in ("train", "val", "test"):
        values = split.get(name)
        if not isinstance(values, list) or any(
            isinstance(value, bool) or not isinstance(value, int) or value < 0
            for value in values or []
        ):
            reasons.append(f"split {name!r} is not a list of non-negative episode IDs")
            continue
        if len(values) != len(set(values)):
            reasons.append(f"split {name!r} contains duplicate episode IDs")
        if not debug_overlap and split_episode_ids.intersection(values):
            reasons.append("split episodes overlap")
        split_episode_ids.update(values)
    if split_episode_ids != set(episode_ids):
        reasons.append("split episodes do not match cache manifest")
    if stats.get("computed_from_episode_ids") != split.get("train"):
        reasons.append("normalization statistics are not identified as train-only")
    if reasons:
        raise RuntimeError(
            f"refusing to replace cache: existing owned cache is invalid ({'; '.join(reasons)})"
        )


def _allocate_split_counts(total: int, ratios: list[float]) -> list[int]:
    if total <= 0:
        return [0] * len(ratios)
    normalized = np.asarray(ratios, dtype=np.float64)
    normalized /= normalized.sum()
    exact = normalized * total
    counts = np.floor(exact).astype(np.int64)
    remainder = total - int(counts.sum())
    fractional_order = np.argsort(-(exact - counts), kind="stable")
    for index in fractional_order[:remainder]:
        counts[index] += 1
    if total >= len(ratios):
        for index, ratio in enumerate(normalized):
            if ratio > 0 and counts[index] == 0:
                donors = [candidate for candidate, count in enumerate(counts) if count > 1]
                if not donors:
                    raise RuntimeError("cannot construct non-empty train/val/test group split")
                donor = max(donors, key=lambda candidate: counts[candidate])
                counts[donor] -= 1
                counts[index] += 1
    return counts.astype(int).tolist()


def build_split_manifest(
    episodes: list[dict[str, Any]],
    config: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically split whole acquisition groups, never individual frames."""

    split_cfg = config["dataset"]["split"]
    if bool(config["dataset"].get("sample_debug_mode", False)):
        episode_ids = sorted(int(episode["episode_index"]) for episode in episodes)
        if not episode_ids:
            raise ValueError("sample_debug_mode selected zero episodes")
        return {
            "schema_version": _DEBUG_SPLIT_SCHEMA,
            "debug_only": True,
            "overlap_reason": "single/few-episode pipeline validation only",
            "seed": int(split_cfg["seed"]),
            "group_key": str(split_cfg["group_key"]),
            "ratios": {name: float(split_cfg[name]) for name in ("train", "val", "test")},
            "groups": {name: ["DEBUG_REUSE_ALL"] for name in ("train", "val", "test")},
            "train": episode_ids,
            "val": episode_ids,
            "test": episode_ids,
        }
    group_key = str(split_cfg["group_key"])
    grouped: dict[str, list[int]] = {}
    for episode in episodes:
        if group_key not in episode:
            raise ValueError(
                f"episode {episode.get('episode_index')} lacks split group key {group_key!r}"
            )
        group = str(episode[group_key])
        grouped.setdefault(group, []).append(int(episode["episode_index"]))
    if len(grouped) < 3:
        raise ValueError("at least three split groups are required")
    group_names = np.asarray(sorted(grouped), dtype=object)
    rng = np.random.default_rng(int(split_cfg["seed"]))
    rng.shuffle(group_names)
    names = ("train", "val", "test")
    counts = _allocate_split_counts(
        len(group_names), [float(split_cfg[name]) for name in names]
    )
    split_groups: dict[str, list[str]] = {}
    split_episodes: dict[str, list[int]] = {}
    start = 0
    for name, count in zip(names, counts, strict=True):
        groups = [str(value) for value in group_names[start : start + count].tolist()]
        start += count
        split_groups[name] = groups
        split_episodes[name] = sorted(
            episode_id for group in groups for episode_id in grouped[group]
        )
    return {
        "schema_version": _FORMAL_SPLIT_SCHEMA,
        "seed": int(split_cfg["seed"]),
        "group_key": group_key,
        "ratios": {name: float(split_cfg[name]) for name in names},
        "groups": split_groups,
        **split_episodes,
    }


def _video_frames(path: Path, spec: VideoSpec) -> Iterator[np.ndarray]:
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(path),
        "-map",
        "0:v:0",
        "-vsync",
        "0",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert process.stdout is not None
    frame_bytes = spec.height * spec.width * 3
    try:
        while True:
            chunks: list[bytes] = []
            remaining = frame_bytes
            while remaining:
                payload = process.stdout.read(remaining)
                if not payload:
                    break
                chunks.append(payload)
                remaining -= len(payload)
            payload = b"".join(chunks)
            if not payload:
                break
            if len(payload) != frame_bytes:
                raise RuntimeError(
                    f"partial decoded frame from {path}: {len(payload)}/{frame_bytes} bytes"
                )
            yield np.frombuffer(payload, dtype=np.uint8).reshape(spec.height, spec.width, 3).copy()
    finally:
        process.stdout.close()
        return_code = process.wait()
    if return_code != 0:
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        raise RuntimeError(f"ffmpeg failed while caching {path}: {stderr.strip()}")


def _compression_kwargs(config: dict[str, Any]) -> dict[str, Any]:
    cache_cfg = config["dataset"]["cache"]
    compression = cache_cfg["compression"]
    if compression is None:
        return {}
    output: dict[str, Any] = {"compression": compression}
    if compression == "gzip":
        output["compression_opts"] = int(cache_cfg["compression_level"])
    return output


def _stream_cache_settings(
    config: dict[str, Any], logical_name: str
) -> tuple[int, int, str, int, str]:
    cache_cfg = config["dataset"]["cache"]
    override = cache_cfg.get("stream_settings", {}).get(logical_name, {})
    height, width = (
        int(value) for value in override.get("image_size", cache_cfg["image_size"])
    )
    storage = str(override.get("image_storage", cache_cfg["image_storage"]))
    jpeg_quality = int(override.get("jpeg_quality", cache_cfg["jpeg_quality"]))
    resize_mode = str(override.get("resize_mode", "stretch"))
    return height, width, storage, jpeg_quality, resize_mode


def _resize_frame(
    rgb: np.ndarray,
    target_height: int,
    target_width: int,
    resize_mode: str,
) -> np.ndarray:
    if rgb.shape[:2] == (target_height, target_width):
        return rgb
    if resize_mode == "stretch":
        interpolation = (
            cv2.INTER_AREA
            if rgb.shape[0] >= target_height and rgb.shape[1] >= target_width
            else cv2.INTER_LINEAR
        )
        return cv2.resize(rgb, (target_width, target_height), interpolation=interpolation)
    if resize_mode != "letterbox":
        raise ValueError(f"unsupported resize mode {resize_mode!r}")
    scale = min(target_width / rgb.shape[1], target_height / rgb.shape[0])
    resized_width = max(1, min(target_width, int(round(rgb.shape[1] * scale))))
    resized_height = max(1, min(target_height, int(round(rgb.shape[0] * scale))))
    interpolation = cv2.INTER_AREA if scale <= 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (resized_width, resized_height), interpolation=interpolation)
    output = np.zeros((target_height, target_width, 3), dtype=np.uint8)
    top = (target_height - resized_height) // 2
    left = (target_width - resized_width) // 2
    output[top : top + resized_height, left : left + resized_width] = resized
    return output


def _write_image_stream(
    handle: h5py.File,
    source: LeRobotV21Source,
    episode_index: int,
    spec: VideoSpec,
    frame_count: int,
    config: dict[str, Any],
) -> None:
    target_height, target_width, storage, jpeg_quality, resize_mode = (
        _stream_cache_settings(config, spec.logical_name)
    )
    key = f"observation.image.{spec.logical_name}"
    if storage in {"jpeg", "png"}:
        dataset = handle.create_dataset(key, shape=(frame_count,), dtype=h5py.vlen_dtype(np.uint8))
    else:
        dataset = handle.create_dataset(
            key,
            shape=(frame_count, target_height, target_width, 3),
            dtype=np.uint8,
            chunks=(1, target_height, target_width, 3),
            **_compression_kwargs(config),
        )
    decoded = 0
    for decoded, rgb in enumerate(
        _video_frames(source.stream_video_path(episode_index, spec), spec), start=1
    ):
        if decoded > frame_count:
            raise RuntimeError(
                f"episode {episode_index} {spec.logical_name} produced more than {frame_count} frames"
            )
        rgb = _resize_frame(rgb, target_height, target_width, resize_mode)
        if storage in {"jpeg", "png"}:
            extension = ".jpg" if storage == "jpeg" else ".png"
            parameters = (
                [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
                if storage == "jpeg"
                else [cv2.IMWRITE_PNG_COMPRESSION, 3]
            )
            success, encoded = cv2.imencode(
                extension,
                cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                parameters,
            )
            if not success:
                raise RuntimeError(
                    f"episode {episode_index} {spec.logical_name}: {storage.upper()} encoding failed"
                )
            dataset[decoded - 1] = encoded.reshape(-1)
        else:
            dataset[decoded - 1] = rgb
    if decoded != frame_count:
        raise RuntimeError(
            f"episode {episode_index} {spec.logical_name}: decoded {decoded} frames, expected {frame_count}"
        )
    dataset.attrs["logical_name"] = spec.logical_name
    dataset.attrs["source_feature_key"] = spec.feature_key
    dataset.attrs["color_space"] = "RGB"
    dataset.attrs["storage"] = storage
    dataset.attrs["height"] = target_height
    dataset.attrs["width"] = target_width
    dataset.attrs["resize_mode"] = resize_mode


def _convert_episode(
    source: LeRobotV21Source,
    episode: dict[str, Any],
    target: Path,
    config: dict[str, Any],
) -> None:
    episode_index = int(episode["episode_index"])
    arrays = source.read_episode_arrays(episode_index)
    dataset_cfg = config["dataset"]
    state = np.asarray(arrays[dataset_cfg["state_key"]], dtype=np.float32)[
        :, dataset_cfg["state_indices"]
    ]
    action = np.asarray(arrays[dataset_cfg["action_key"]], dtype=np.float32)[
        :, dataset_cfg["action_indices"]
    ]
    frame_count = int(episode["length"])
    if state.shape != (frame_count, len(dataset_cfg["state_indices"])):
        raise RuntimeError(f"episode {episode_index}: selected state has unexpected shape {state.shape}")
    if action.shape != (frame_count, len(dataset_cfg["action_indices"])):
        raise RuntimeError(f"episode {episode_index}: selected action has unexpected shape {action.shape}")
    temporary = target.with_suffix(".h5.tmp")
    temporary.unlink(missing_ok=True)
    try:
        with h5py.File(temporary, "w") as handle:
            handle.attrs["schema_version"] = CACHE_SCHEMA_VERSION
            handle.attrs["source_episode_index"] = episode_index
            handle.attrs["source_dataset"] = str(source.root)
            handle.attrs["action_semantics"] = dataset_cfg["action_semantics"]
            handle.attrs["action_source"] = dataset_cfg["action_source"]
            handle.attrs["recording_order"] = dataset_cfg["recording_order"]
            handle.attrs["action_offset_steps"] = int(dataset_cfg["action_offset_steps"])
            compression = _compression_kwargs(config)
            handle.create_dataset("observation.state", data=state, **compression)
            handle.create_dataset("action", data=action, **compression)
            for key in (
                "timestamp",
                "frame_index",
                "episode_index",
                "index",
                "task_index",
                *dataset_cfg["timestamps"]["acquisition_keys"].values(),
            ):
                if key in arrays:
                    handle.create_dataset(key, data=np.asarray(arrays[key]), **compression)
            for spec in source.stream_specs():
                _write_image_stream(handle, source, episode_index, spec, frame_count, config)
            handle.flush()
        os.replace(temporary, target)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _compute_stats(cache_dir: Path, split: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    state_parts: list[np.ndarray] = []
    action_parts: list[np.ndarray] = []
    episode_frame_counts: dict[str, int] = {}
    for episode_id in split["train"]:
        with h5py.File(cache_dir / f"episode_{episode_id:06d}.h5", "r") as handle:
            state_parts.append(np.asarray(handle["observation.state"][:], dtype=np.float64))
            action_parts.append(np.asarray(handle["action"][:], dtype=np.float64))
            episode_frame_counts[str(episode_id)] = len(handle["action"])
    if not state_parts:
        raise RuntimeError("training split is empty; cannot compute normalization statistics")
    state = np.concatenate(state_parts, axis=0)
    action = np.concatenate(action_parts, axis=0)
    floor = float(config["dataset"]["statistics"]["std_floor"])
    return {
        "schema_version": "paper1_taco_train_statistics_v1",
        "computed_from_split": "train",
        "computed_from_episode_ids": [int(value) for value in split["train"]],
        "episode_frame_counts": episode_frame_counts,
        "frames": len(state),
        "state_mean": state.mean(axis=0).tolist(),
        "state_std": np.maximum(state.std(axis=0), floor).tolist(),
        "state_min": state.min(axis=0).tolist(),
        "state_max": state.max(axis=0).tolist(),
        "action_mean": action.mean(axis=0).tolist(),
        "action_std": np.maximum(action.std(axis=0), floor).tolist(),
        "action_min": action.min(axis=0).tolist(),
        "action_max": action.max(axis=0).tolist(),
        "std_floor": floor,
    }


def _stage_cache(config: dict[str, Any], stage: Path, report: dict[str, Any]) -> dict[str, Any]:
    source = LeRobotV21Source(config["dataset"]["root"], config)
    episodes = source.selected_episodes()
    split = build_split_manifest(episodes, config)
    write_json(stage / _CACHE_OWNER_SENTINEL, _CACHE_OWNER_RECORD)
    write_json(stage / "data_audit.json", report)
    write_json(stage / "split_manifest.json", split)
    for episode in tqdm(episodes, desc="cache episodes"):
        episode_id = int(episode["episode_index"])
        _convert_episode(source, episode, stage / f"episode_{episode_id:06d}.h5", config)
    stats = _compute_stats(stage, split, config)
    write_json(stage / "stats.json", stats)
    episode_files = [
        {
            "episode_index": int(episode["episode_index"]),
            "path": f"episode_{int(episode['episode_index']):06d}.h5",
            "sha256": sha256_path(stage / f"episode_{int(episode['episode_index']):06d}.h5"),
        }
        for episode in episodes
    ]
    manifest = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "source_dataset": str(source.root),
        "source_content_sha256": report["source_content_sha256"],
        "source_files": report["source_files"],
        "source_info_sha256": sha256_path(source.meta_dir / "info.json"),
        "config_fingerprint": config_fingerprint(config),
        "package_code_sha256": package_code_fingerprint(),
        "episodes": [int(episode["episode_index"]) for episode in episodes],
        "episode_files": episode_files,
        "streams": config["dataset"]["streams"],
        "visual_streams": config["dataset"]["visual_streams"],
        "tactile_streams": config["dataset"]["tactile_streams"],
        "state_indices": config["dataset"]["state_indices"],
        "action_indices": config["dataset"]["action_indices"],
        "state_units": config["dataset"]["state_units"],
        "action_units": config["dataset"]["action_units"],
        "action_semantics": config["dataset"]["action_semantics"],
        "action_source": config["dataset"]["action_source"],
        "recording_order": config["dataset"]["recording_order"],
        "action_offset_steps": int(config["dataset"]["action_offset_steps"]),
        "sample_debug_mode": bool(config["dataset"].get("sample_debug_mode", False)),
        "data_audit_sha256": sha256_path(stage / "data_audit.json"),
        "split_manifest_sha256": sha256_path(stage / "split_manifest.json"),
        "normalization_stats_sha256": sha256_path(stage / "stats.json"),
    }
    write_json(stage / "cache_manifest.json", manifest)
    return manifest


def _install_staged_cache(stage: Path, cache_dir: Path) -> None:
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    if not cache_dir.exists():
        os.replace(stage, cache_dir)
        return
    backup = Path(tempfile.mkdtemp(prefix=f".{cache_dir.name}.backup-", dir=cache_dir.parent))
    backup.rmdir()
    os.replace(cache_dir, backup)
    try:
        os.replace(stage, cache_dir)
    except BaseException:
        os.replace(backup, cache_dir)
        raise
    shutil.rmtree(backup)


def prepare_cache(config: dict[str, Any], overwrite: bool = False) -> dict[str, Any]:
    cache_dir = Path(config["paths"]["cache_dir"]).resolve()
    _validate_cache_destination(config, cache_dir)
    overwrite = bool(overwrite or config["dataset"]["cache"].get("overwrite", False))
    manifest_path = cache_dir / "cache_manifest.json"
    if manifest_path.is_file() and not overwrite:
        _, manifest, _, _ = load_cache_metadata(config)
        return manifest
    if cache_dir.exists():
        if not cache_dir.is_dir():
            raise RuntimeError(f"cache destination exists but is not a directory: {cache_dir}")
        if any(cache_dir.iterdir()):
            if not overwrite:
                raise RuntimeError(
                    _cache_conflict_message(
                        ["cache directory is non-empty but has no reusable manifest"]
                    )
                )
            _require_owned_cache_for_replacement(cache_dir)
    report = audit_dataset(config)
    require_audit_pass(report)
    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{cache_dir.name}.stage-", dir=cache_dir.parent))
    try:
        manifest = _stage_cache(config, stage, report)
        if cache_dir.exists() and any(cache_dir.iterdir()):
            _require_owned_cache_for_replacement(cache_dir)
        _install_staged_cache(stage, cache_dir)
    except BaseException:
        shutil.rmtree(stage, ignore_errors=True)
        raise
    return manifest


def _source_signature(
    root: Path,
    entries: list[dict[str, Any]],
) -> tuple[tuple[str, int, int, int, int, int], ...]:
    signature: list[tuple[str, int, int, int, int, int]] = []
    for entry in entries:
        path = (root / str(entry["path"])).resolve()
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise RuntimeError(f"cache source inventory path escapes dataset root: {entry['path']!r}") from exc
        if not path.is_file():
            raise RuntimeError(f"cached source file is missing: {path}")
        stat = path.stat()
        signature.append(
            (
                str(entry["path"]),
                int(stat.st_dev),
                int(stat.st_ino),
                int(stat.st_size),
                int(stat.st_mtime_ns),
                int(stat.st_ctime_ns),
            )
        )
    return tuple(signature)


def _verify_source_content(root: Path, manifest: dict[str, Any]) -> None:
    entries = manifest.get("source_files")
    if not isinstance(entries, list) or not entries:
        raise RuntimeError("cache manifest lacks a source content inventory")
    signature = _source_signature(root, entries)
    cache_key = (str(root), signature)
    current_aggregate = _VERIFIED_SOURCE_CACHE.get(cache_key)
    if current_aggregate is None:
        current_entries: list[dict[str, Any]] = []
        for expected in entries:
            path = (root / str(expected["path"])).resolve()
            current_entries.append(
                {
                    "path": str(expected["path"]),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_path(path),
                }
            )
        current_aggregate = digest_parts(
            part
            for entry in current_entries
            for part in (entry["path"], str(entry["size_bytes"]), entry["sha256"])
        )
        for expected, current in zip(entries, current_entries, strict=True):
            if expected != current:
                raise RuntimeError(
                    f"source content changed for {expected.get('path')!r}; rebuild the cache"
                )
        _VERIFIED_SOURCE_CACHE[cache_key] = current_aggregate
    if current_aggregate != manifest.get("source_content_sha256"):
        raise RuntimeError("source content hash changed; rebuild the cache")


def _episode_file_identity(path: Path) -> tuple[str, int, int, int, int, int]:
    stat = path.stat()
    return (
        str(path),
        int(stat.st_dev),
        int(stat.st_ino),
        int(stat.st_size),
        int(stat.st_mtime_ns),
        int(stat.st_ctime_ns),
    )


def _episode_file_sha256(path: Path) -> str:
    """Hash an episode once for each observable on-disk file identity."""

    identity = _episode_file_identity(path)
    cached = _VERIFIED_EPISODE_CACHE.get(identity)
    if cached is not None:
        return cached
    digest = sha256_path(path)
    if _episode_file_identity(path) != identity:
        raise RuntimeError(f"cache episode file changed while being verified: {path.name!r}")
    _VERIFIED_EPISODE_CACHE[identity] = digest
    return digest


def _manifest_episode_ids(manifest: dict[str, Any], reasons: list[str]) -> list[int]:
    raw_episodes = manifest.get("episodes")
    if not isinstance(raw_episodes, list):
        reasons.append("episodes must be a list")
        return []
    episode_ids: list[int] = []
    for position, value in enumerate(raw_episodes):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            reasons.append(f"episodes[{position}] is not a non-negative integer")
            continue
        episode_ids.append(value)
    if len(episode_ids) != len(set(episode_ids)):
        reasons.append("episodes contains duplicate IDs")
    return episode_ids


def _episode_inventory(
    cache_dir: Path,
    manifest: dict[str, Any],
    reasons: list[str],
) -> tuple[list[int], list[tuple[int, Path, str]]]:
    episode_ids = _manifest_episode_ids(manifest, reasons)
    raw_entries = manifest.get("episode_files")
    if not isinstance(raw_entries, list):
        reasons.append("episode_files must be a list")
        return episode_ids, []

    inventory: list[tuple[int, Path, str]] = []
    entry_ids: list[int] = []
    resolved_paths: list[str] = []
    for position, entry in enumerate(raw_entries):
        label = f"episode_files[{position}]"
        if not isinstance(entry, dict):
            reasons.append(f"{label} must be an object")
            continue
        episode_id = entry.get("episode_index")
        if isinstance(episode_id, bool) or not isinstance(episode_id, int) or episode_id < 0:
            reasons.append(f"{label}.episode_index is not a non-negative integer")
            continue
        entry_ids.append(episode_id)

        raw_path = entry.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            reasons.append(f"{label}.path must be a non-empty string")
            continue
        relative_path = Path(raw_path)
        resolved_path = (cache_dir / relative_path).resolve()
        try:
            resolved_path.relative_to(cache_dir)
        except ValueError:
            reasons.append(f"{label}.path escapes cache directory: {raw_path!r}")
            continue
        resolved_paths.append(str(resolved_path))

        expected_path = f"episode_{episode_id:06d}.h5"
        if raw_path != expected_path:
            reasons.append(
                f"{label}.path {raw_path!r} does not match episode ID {episode_id}; "
                f"expected {expected_path!r}"
            )

        expected_sha256 = entry.get("sha256")
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(character not in "0123456789abcdef" for character in expected_sha256)
        ):
            reasons.append(f"{label}.sha256 is not a lowercase SHA-256 digest")
            continue
        inventory.append((episode_id, resolved_path, expected_sha256))

    if len(entry_ids) != len(set(entry_ids)):
        reasons.append("episode_files contains duplicate episode IDs")
    if len(resolved_paths) != len(set(resolved_paths)):
        reasons.append("episode_files contains duplicate paths")
    if len(raw_entries) != len(episode_ids) or set(entry_ids) != set(episode_ids):
        reasons.append("episode_files does not contain exactly one entry for every episode")

    expected_names = {f"episode_{episode_id:06d}.h5" for episode_id in episode_ids}
    actual_names = {path.name for path in cache_dir.glob("episode_*.h5")}
    if actual_names != expected_names:
        reasons.append("episode H5 files on disk do not match the manifest episodes")
    return episode_ids, inventory


def _validate_episode_h5(
    path: Path,
    episode_id: int,
    config: dict[str, Any],
) -> list[str]:
    reasons: list[str] = []
    try:
        with h5py.File(path, "r") as handle:
            if handle.attrs.get("schema_version") != CACHE_SCHEMA_VERSION:
                reasons.append(f"{path.name}: H5 schema_version differs")
            if handle.attrs.get("source_episode_index") != episode_id:
                reasons.append(f"{path.name}: H5 source_episode_index differs")
            expected_attrs = {
                "action_semantics": config["dataset"]["action_semantics"],
                "action_source": config["dataset"]["action_source"],
                "recording_order": config["dataset"]["recording_order"],
                "action_offset_steps": int(config["dataset"]["action_offset_steps"]),
            }
            for key, expected in expected_attrs.items():
                if handle.attrs.get(key) != expected:
                    reasons.append(f"{path.name}: H5 attribute {key!r} differs")

            datasets: dict[str, h5py.Dataset] = {}
            for key in ("observation.state", "action"):
                value = handle.get(key)
                if not isinstance(value, h5py.Dataset):
                    reasons.append(f"{path.name}: H5 dataset {key!r} is missing")
                else:
                    datasets[key] = value
            state = datasets.get("observation.state")
            action = datasets.get("action")
            state_dim = len(config["dataset"]["state_indices"])
            action_dim = len(config["dataset"]["action_indices"])
            if state is not None and (state.ndim != 2 or state.shape[1] != state_dim):
                reasons.append(
                    f"{path.name}: observation.state shape {state.shape} is not (*, {state_dim})"
                )
            if action is not None and (action.ndim != 2 or action.shape[1] != action_dim):
                reasons.append(f"{path.name}: action shape {action.shape} is not (*, {action_dim})")
            if state is not None and action is not None and state.shape[0] != action.shape[0]:
                reasons.append(f"{path.name}: state/action frame counts differ")

            frame_count = state.shape[0] if state is not None and state.ndim == 2 else None
            for logical_name in config["dataset"]["streams"]:
                expected_height, expected_width, expected_storage, _, expected_resize = (
                    _stream_cache_settings(config, logical_name)
                )
                key = f"observation.image.{logical_name}"
                image = handle.get(key)
                if not isinstance(image, h5py.Dataset):
                    reasons.append(f"{path.name}: H5 dataset {key!r} is missing")
                    continue
                if frame_count is not None and image.shape[0] != frame_count:
                    reasons.append(f"{path.name}: {key} frame count differs from state")
                if expected_storage in {"jpeg", "png"}:
                    if image.ndim != 1 or h5py.check_vlen_dtype(image.dtype) != np.dtype(np.uint8):
                        reasons.append(
                            f"{path.name}: {key} is not uint8 variable-length {expected_storage} storage"
                        )
                elif image.dtype != np.uint8 or image.shape != (
                    frame_count,
                    expected_height,
                    expected_width,
                    3,
                ):
                    reasons.append(
                        f"{path.name}: {key} shape {image.shape} is not "
                        f"({frame_count}, {expected_height}, {expected_width}, 3)"
                    )
                if image.attrs.get("logical_name") != logical_name:
                    reasons.append(f"{path.name}: {key} logical_name attribute differs")
                if image.attrs.get("storage") != expected_storage:
                    reasons.append(f"{path.name}: {key} storage attribute differs")
                if image.attrs.get("resize_mode") != expected_resize:
                    reasons.append(f"{path.name}: {key} resize_mode attribute differs")
    except OSError as exc:
        reasons.append(f"{path.name}: cannot open H5 file ({exc})")
    return reasons


def _verify_episode_files(
    inventory: list[tuple[int, Path, str]],
    config: dict[str, Any],
    reasons: list[str],
) -> None:
    for episode_id, path, expected_sha256 in inventory:
        if not path.is_file():
            reasons.append(f"missing cache episode file {path.name!r}")
            continue
        try:
            current_sha256 = _episode_file_sha256(path)
        except OSError as exc:
            reasons.append(f"cannot hash cache episode file {path.name!r} ({exc})")
            continue
        except RuntimeError as exc:
            reasons.append(str(exc))
            continue
        if current_sha256 != expected_sha256:
            reasons.append(f"cache episode file {path.name!r} sha256 differs")
            continue
        reasons.extend(_validate_episode_h5(path, episode_id, config))


def _exact_json_equal(left: Any, right: Any) -> bool:
    """Compare JSON evidence without Python's int/float or bool/int coercions."""

    try:
        return canonical_json_bytes(left) == canonical_json_bytes(right)
    except (TypeError, ValueError):
        return False


def _require_json_object(value: Any, *, label: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError(_cache_conflict_message([f"{label} must contain a JSON object"]))
    return value


def _validate_manifest_contract(
    manifest: dict[str, Any],
    config: dict[str, Any],
    reasons: list[str],
) -> None:
    expected_fields: dict[str, Any] = {
        "streams": config["dataset"]["streams"],
        "visual_streams": config["dataset"]["visual_streams"],
        "tactile_streams": config["dataset"]["tactile_streams"],
        "state_indices": config["dataset"]["state_indices"],
        "action_indices": config["dataset"]["action_indices"],
        "state_units": config["dataset"]["state_units"],
        "action_units": config["dataset"]["action_units"],
        "action_semantics": config["dataset"]["action_semantics"],
        "action_source": config["dataset"]["action_source"],
        "recording_order": config["dataset"]["recording_order"],
        "action_offset_steps": int(config["dataset"]["action_offset_steps"]),
        "sample_debug_mode": bool(config["dataset"].get("sample_debug_mode", False)),
    }
    for key, expected in expected_fields.items():
        if not _exact_json_equal(manifest.get(key), expected):
            reasons.append(f"cache manifest {key} differs from the current config")

    current_code = package_code_fingerprint()
    if manifest.get("package_code_sha256") != current_code:
        reasons.append(
            "cache preparation code differs from the current package; rebuild the cache"
        )


def _validate_audit_evidence(
    audit: dict[str, Any],
    manifest: dict[str, Any],
    source_root: Path,
    episode_ids: list[int],
    reasons: list[str],
) -> None:
    if audit.get("schema_version") != AUDIT_SCHEMA_VERSION:
        reasons.append("cached data audit schema differs")
    if audit.get("status") != "PASS":
        reasons.append("cached data audit is not PASS")
    if audit.get("errors") != []:
        reasons.append("cached PASS data audit contains errors")

    audit_source = audit.get("source_dataset")
    try:
        source_matches = audit_source is not None and Path(audit_source).resolve() == source_root
    except (OSError, TypeError, ValueError):
        source_matches = False
    if not source_matches:
        reasons.append("cached data audit source_dataset differs from the current source")
    if audit.get("source_content_sha256") != manifest.get("source_content_sha256"):
        reasons.append("cached data audit source content hash differs from the cache manifest")
    if not _exact_json_equal(audit.get("source_files"), manifest.get("source_files")):
        reasons.append("cached data audit source inventory differs from the cache manifest")

    audit_episodes = audit.get("episodes")
    audited_ids: list[int] = []
    valid_episode_records = isinstance(audit_episodes, list)
    if valid_episode_records:
        for record in audit_episodes:
            episode_id = record.get("episode_index") if isinstance(record, dict) else None
            if isinstance(episode_id, bool) or not isinstance(episode_id, int) or episode_id < 0:
                valid_episode_records = False
                break
            audited_ids.append(episode_id)
    if not valid_episode_records or audited_ids != episode_ids:
        reasons.append("cached data audit episodes differ from the cache manifest")


def _rebuild_source_evidence(
    config: dict[str, Any],
    manifest: dict[str, Any],
    episode_ids: list[int],
    reasons: list[str],
) -> tuple[dict[str, Any] | None, list[dict[str, Any]] | None]:
    """Rebuild split and source inventory from current source metadata."""

    source_root = _resolved_source_root(config)
    try:
        source = LeRobotV21Source(source_root, config)
        selected = source.selected_episodes()
        expected_ids = [int(episode["episode_index"]) for episode in selected]
        if expected_ids != episode_ids:
            reasons.append("cache episodes differ from the currently selected source episodes")

        expected_split = build_split_manifest(selected, config)

        expected_source_paths = [
            path.relative_to(source.root).as_posix()
            for path in source.selected_source_files(selected)
        ]
        raw_entries = manifest.get("source_files")
        recorded_source_paths: list[str] = []
        valid_entries = isinstance(raw_entries, list)
        if valid_entries:
            for entry in raw_entries:
                raw_path = entry.get("path") if isinstance(entry, dict) else None
                if not isinstance(raw_path, str):
                    valid_entries = False
                    break
                recorded_source_paths.append(raw_path)
        if not valid_entries or recorded_source_paths != expected_source_paths:
            reasons.append("cache source inventory does not cover exactly the selected source files")

        current_info_sha256 = sha256_path(source.meta_dir / "info.json")
        if manifest.get("source_info_sha256") != current_info_sha256:
            reasons.append("source info.json hash differs from the cache manifest")
        return expected_split, selected
    except Exception as exc:  # noqa: BLE001 - malformed source evidence is a cache conflict.
        reasons.append(f"cannot rebuild cache evidence from the current source: {exc}")
        return None, None


def _validate_source_episode_lengths(
    cache_dir: Path,
    selected: list[dict[str, Any]],
    reasons: list[str],
) -> None:
    for episode in selected:
        episode_id = int(episode["episode_index"])
        try:
            expected_length = int(episode["length"])
            with h5py.File(cache_dir / f"episode_{episode_id:06d}.h5", "r") as handle:
                state = handle.get("observation.state")
                action = handle.get("action")
                if not isinstance(state, h5py.Dataset) or not isinstance(action, h5py.Dataset):
                    continue
                if state.shape[0] != expected_length or action.shape[0] != expected_length:
                    reasons.append(
                        f"episode_{episode_id:06d}.h5 frame count differs from source episode length"
                    )
        except (KeyError, OSError, TypeError, ValueError) as exc:
            reasons.append(f"cannot validate source length for episode {episode_id}: {exc}")


def load_cache_metadata(
    config: dict[str, Any],
) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    cache_dir = Path(config["paths"]["cache_dir"]).resolve()
    paths = {
        "owner": cache_dir / _CACHE_OWNER_SENTINEL,
        "manifest": cache_dir / "cache_manifest.json",
        "split": cache_dir / "split_manifest.json",
        "stats": cache_dir / "stats.json",
        "audit": cache_dir / "data_audit.json",
    }
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"cache is not prepared; missing {missing}. Run prepare first.")
    owner = _require_json_object(read_json(paths["owner"]), label="cache owner sentinel")
    manifest = _require_json_object(read_json(paths["manifest"]), label="cache manifest")
    split = _require_json_object(read_json(paths["split"]), label="split manifest")
    stats = _require_json_object(read_json(paths["stats"]), label="normalization statistics")
    audit = _require_json_object(read_json(paths["audit"]), label="data audit")
    reasons: list[str] = []
    if owner != _CACHE_OWNER_RECORD:
        reasons.append("cache owner sentinel is invalid")
    if manifest.get("schema_version") != CACHE_SCHEMA_VERSION:
        reasons.append(f"schema={manifest.get('schema_version')!r}")
    source_root = _resolved_source_root(config)
    manifest_source = manifest.get("source_dataset")
    if manifest_source is None or Path(manifest_source).resolve() != source_root:
        reasons.append(f"source={manifest_source!r}, requested={str(source_root)!r}")
    if manifest.get("config_fingerprint") != config_fingerprint(config):
        reasons.append("config fingerprint differs")
    _validate_manifest_contract(manifest, config, reasons)
    artifact_hashes = {
        "split_manifest_sha256": sha256_path(paths["split"]),
        "normalization_stats_sha256": sha256_path(paths["stats"]),
        "data_audit_sha256": sha256_path(paths["audit"]),
    }
    reasons.extend(
        f"{key} differs" for key, value in artifact_hashes.items() if manifest.get(key) != value
    )
    episode_ids, episode_inventory = _episode_inventory(cache_dir, manifest, reasons)
    _validate_audit_evidence(audit, manifest, source_root, episode_ids, reasons)

    h5_reason_count = len(reasons)
    _verify_episode_files(episode_inventory, config, reasons)
    h5_files_valid = len(reasons) == h5_reason_count

    expected_split, selected = _rebuild_source_evidence(config, manifest, episode_ids, reasons)
    if expected_split is not None:
        if not _exact_json_equal(split, expected_split):
            reasons.append("deterministic split manifest differs from the current source/config")
        if h5_files_valid:
            try:
                expected_stats = _compute_stats(cache_dir, expected_split, config)
                if not _exact_json_equal(stats, expected_stats):
                    reasons.append(
                        "normalization statistics differ from recomputed train-only statistics"
                    )
            except Exception as exc:  # noqa: BLE001 - malformed H5/statistics are cache conflicts.
                reasons.append(f"cannot recompute train-only normalization statistics: {exc}")
    if selected is not None and h5_files_valid:
        _validate_source_episode_lengths(cache_dir, selected, reasons)

    if bool(config["dataset"]["cache"].get("verify_source_on_load", True)):
        try:
            _verify_source_content(source_root, manifest)
        except (KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
            reasons.append(str(exc))
    if reasons:
        raise RuntimeError(_cache_conflict_message(reasons))
    return cache_dir, manifest, split, stats
