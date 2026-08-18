from __future__ import annotations

import hashlib
import json
import re
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from .common import digest_parts, ensure_ffmpeg, read_json, sha256_path, write_json
from .source import LeRobotV21Source, VideoSpec

AUDIT_SCHEMA_VERSION = "paper1_taco_data_audit_v1"
_PLACEHOLDER_TOKENS = (
    "replace_with",
    "placeholder",
    "change_me",
    "changeme",
    "unknown",
    "unset",
    "todo",
    "tbd",
    "n/a",
    "none",
    "null",
)


def _is_placeholder(value: Any) -> bool:
    if not isinstance(value, str) or not value.strip():
        return True
    normalized = value.strip().casefold().replace("-", "_").replace(" ", "_")
    return any(token in normalized for token in _PLACEHOLDER_TOKENS)


def _ffprobe(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,codec_name,pix_fmt,avg_frame_rate,duration",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(command, check=False, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or f"ffprobe failed for {path}")
    streams = json.loads(completed.stdout).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected one video stream in {path}, found {len(streams)}")
    stream = streams[0]
    return {
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
        "avg_frame_rate": stream.get("avg_frame_rate"),
        "duration": stream.get("duration"),
    }


def _read_exact(stream: BinaryIO, size: int) -> bytes:
    chunks: list[bytes] = []
    remaining = size
    while remaining:
        chunk = stream.read(remaining)
        if not chunk:
            break
        chunks.append(chunk)
        remaining -= len(chunk)
    return b"".join(chunks)


def _decode_video_quality(
    path: Path,
    *,
    width: int,
    height: int,
    quality_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Decode every frame once, producing exact count, quality and RGB digest."""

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
    frame_bytes = int(height) * int(width) * 3
    stride = int(quality_cfg["frame_stride"])
    black_frames = 0
    frozen_transitions = 0
    sampled_frames = 0
    decoded_frames = 0
    current_run = 0
    max_frozen_run = 0
    previous_gray: np.ndarray | None = None
    digest = hashlib.sha256()
    short_payload = 0
    try:
        while True:
            payload = _read_exact(process.stdout, frame_bytes)
            if not payload:
                break
            if len(payload) != frame_bytes:
                short_payload = len(payload)
                break
            digest.update(payload)
            frame_index = decoded_frames
            decoded_frames += 1
            if frame_index % stride:
                continue
            rgb = np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3)
            # BT.601 luma is sufficient for deterministic corruption checks.
            gray = (
                rgb[:, :, 0].astype(np.float32) * 0.299
                + rgb[:, :, 1].astype(np.float32) * 0.587
                + rgb[:, :, 2].astype(np.float32) * 0.114
            )
            sampled_frames += 1
            mean = float(gray.mean())
            std = float(gray.std())
            if mean <= float(quality_cfg["black_mean_threshold"]) and std <= float(
                quality_cfg["black_std_threshold"]
            ):
                black_frames += 1
            if previous_gray is None:
                current_run = 1
            else:
                mean_difference = float(np.abs(gray - previous_gray).mean())
                if mean_difference <= float(quality_cfg["frozen_difference_threshold"]):
                    frozen_transitions += 1
                    current_run += 1
                else:
                    current_run = 1
            max_frozen_run = max(max_frozen_run, current_run)
            previous_gray = gray
    finally:
        process.stdout.close()
        return_code = process.wait()
    stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
    if return_code != 0:
        raise RuntimeError(f"ffmpeg decode failed for {path}: {stderr.strip()}")
    if short_payload:
        raise RuntimeError(
            f"video ended with a partial RGB frame ({short_payload}/{frame_bytes} bytes): {path}"
        )
    transition_count = max(sampled_frames - 1, 0)
    # Convert a sampled run back to an upper bound in source-frame units.
    source_run = 0 if max_frozen_run == 0 else 1 + (max_frozen_run - 1) * stride
    return {
        "decoded_frames": decoded_frames,
        "decoded_rgb_sha256": digest.hexdigest(),
        "sampled_frames": sampled_frames,
        "frame_stride": stride,
        "black_frames": black_frames,
        "black_frame_fraction": black_frames / max(sampled_frames, 1),
        "frozen_transitions": frozen_transitions,
        "frozen_frame_fraction": frozen_transitions / max(transition_count, 1),
        "max_frozen_run_frames": source_run,
    }


def _audit_video(
    source: LeRobotV21Source,
    episode_index: int,
    expected_frames: int,
    spec: VideoSpec,
    quality_cfg: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    path = source.stream_video_path(episode_index, spec)
    errors: list[str] = []
    result: dict[str, Any] = {
        "path": str(path),
        "logical_name": spec.logical_name,
        "feature_key": spec.feature_key,
    }
    if not path.is_file():
        return result, [f"episode {episode_index}: missing video {path}"]
    try:
        probe = _ffprobe(path)
        result.update(probe)
        if (probe["width"], probe["height"]) != (spec.width, spec.height):
            errors.append(
                f"episode {episode_index} {spec.logical_name}: meta resolution "
                f"{spec.width}x{spec.height} != video {probe['width']}x{probe['height']}"
            )
        if spec.codec and probe["codec"] != spec.codec:
            errors.append(
                f"episode {episode_index} {spec.logical_name}: meta codec "
                f"{spec.codec!r} != video {probe['codec']!r}"
            )
        if spec.pixel_format and probe["pixel_format"] != spec.pixel_format:
            errors.append(
                f"episode {episode_index} {spec.logical_name}: meta pixel format "
                f"{spec.pixel_format!r} != video {probe['pixel_format']!r}"
            )
        try:
            decoded_fps = float(Fraction(str(probe["avg_frame_rate"])))
        except (ValueError, ZeroDivisionError, TypeError):
            decoded_fps = 0.0
        result["decoded_fps"] = decoded_fps
        if abs(decoded_fps - spec.fps) > 1.0e-3:
            errors.append(
                f"episode {episode_index} {spec.logical_name}: meta fps "
                f"{spec.fps:g} != video {decoded_fps:g}"
            )
        quality = _decode_video_quality(
            path,
            width=int(probe["width"]),
            height=int(probe["height"]),
            quality_cfg=quality_cfg,
        )
        result["quality"] = quality
        if quality["decoded_frames"] != expected_frames:
            errors.append(
                f"episode {episode_index} {spec.logical_name}: "
                f"{quality['decoded_frames']} decoded video frames != {expected_frames} parquet rows"
            )
        if bool(quality_cfg["enabled"]):
            if quality["black_frame_fraction"] > float(quality_cfg["max_black_frame_fraction"]):
                errors.append(
                    f"episode {episode_index} {spec.logical_name}: black frame fraction "
                    f"{quality['black_frame_fraction']:.6f} exceeds "
                    f"{float(quality_cfg['max_black_frame_fraction']):.6f}"
                )
            if quality["frozen_frame_fraction"] > float(quality_cfg["max_frozen_frame_fraction"]):
                errors.append(
                    f"episode {episode_index} {spec.logical_name}: frozen frame fraction "
                    f"{quality['frozen_frame_fraction']:.6f} exceeds "
                    f"{float(quality_cfg['max_frozen_frame_fraction']):.6f}"
                )
            if quality["max_frozen_run_frames"] > int(quality_cfg["max_frozen_run_frames"]):
                errors.append(
                    f"episode {episode_index} {spec.logical_name}: frozen run "
                    f"{quality['max_frozen_run_frames']} frames exceeds "
                    f"{int(quality_cfg['max_frozen_run_frames'])}"
                )
    except Exception as exc:  # noqa: BLE001 - one bad video must not hide the remaining audit.
        errors.append(f"episode {episode_index} {spec.logical_name}: {exc}")
    return result, errors


def _audit_action_contract(
    source: LeRobotV21Source,
    dataset_cfg: dict[str, Any],
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    errors: list[str] = []
    warnings: list[str] = []
    path = source.action_contract_path
    if not path.is_file():
        if bool(dataset_cfg.get("sample_debug_mode", False)):
            warnings.append(
                f"sample_debug_mode: missing action contract {path}; cache is not formal evidence"
            )
            return None, errors, warnings
        return None, [f"missing action contract: {path}"], warnings
    try:
        contract = read_json(path)
    except Exception as exc:  # noqa: BLE001 - malformed user JSON belongs in the report.
        return None, [f"cannot read {path.name}: {exc}"], warnings
    if not isinstance(contract, dict):
        return None, [f"{path.name} must contain a JSON object"], warnings

    required = {
        "schema_version",
        "state_key",
        "action_key",
        "action_dimension",
        "action_semantics",
        "action_source",
        "recording_order",
        "action_offset_steps",
        "state_units",
        "action_units",
        "coordinate_frame",
        "recorder_fallback_allowed",
        "schema_only",
        "timestamp_contract",
        "provenance",
    }
    missing = sorted(required.difference(contract))
    if missing:
        errors.append(f"policy_action_contract is missing required fields {missing}")
    exact = {
        "schema_version": int(dataset_cfg["contract_schema_version"]),
        "state_key": dataset_cfg["state_key"],
        "action_key": dataset_cfg["action_key"],
        "action_dimension": len(dataset_cfg["action_indices"]),
        "action_semantics": dataset_cfg["action_semantics"],
        "action_source": dataset_cfg["action_source"],
        "recording_order": dataset_cfg["recording_order"],
        "action_offset_steps": int(dataset_cfg["action_offset_steps"]),
        "coordinate_frame": dataset_cfg["coordinate_frame"],
        "state_units": dataset_cfg["state_units"],
        "action_units": dataset_cfg["action_units"],
        "recorder_fallback_allowed": False,
    }
    for field, expected in exact.items():
        if contract.get(field) != expected:
            errors.append(
                f"policy_action_contract {field}={contract.get(field)!r} does not match {expected!r}"
            )
    action_source = str(contract.get("action_source", "")).casefold().replace("-", "_")
    if "state_copy" in action_source or "observation_copy" in action_source:
        errors.append("policy_action_contract declares a forbidden state-copy action source")

    schema_only = contract.get("schema_only")
    if not isinstance(schema_only, bool):
        errors.append("policy_action_contract schema_only must be boolean")
    elif schema_only:
        message = "policy_action_contract marks this dataset schema_only; it is not paper evidence"
        if bool(dataset_cfg.get("allow_schema_only", False)):
            warnings.append(message)
        else:
            errors.append(message)

    timestamp_contract = contract.get("timestamp_contract")
    if not isinstance(timestamp_contract, dict):
        errors.append("policy_action_contract timestamp_contract must be an object")
    else:
        timestamp_cfg = dataset_cfg["timestamps"]
        timestamp_exact = {
            "lerobot_timestamp_source": timestamp_cfg["lerobot_timestamp_source"],
            "acquisition_timestamp_unit": timestamp_cfg["acquisition_timestamp_unit"],
            "acquisition_timestamp_columns": timestamp_cfg["acquisition_keys"],
            "acquisition_timestamps_are_measured": True,
        }
        for field, expected in timestamp_exact.items():
            if timestamp_contract.get(field) != expected:
                errors.append(
                    f"policy_action_contract timestamp_contract.{field}="
                    f"{timestamp_contract.get(field)!r} does not match {expected!r}"
                )
        declared_skew = timestamp_contract.get("maximum_cross_modal_skew_seconds")
        try:
            if not np.isclose(
                float(declared_skew),
                float(timestamp_cfg["max_acquisition_skew_s"]),
                rtol=0.0,
                atol=1.0e-12,
            ):
                errors.append(
                    "policy_action_contract maximum_cross_modal_skew_seconds does not match config"
                )
        except (TypeError, ValueError):
            errors.append(
                "policy_action_contract maximum_cross_modal_skew_seconds must be numeric"
            )
        if _is_placeholder(timestamp_contract.get("clock_domain")):
            errors.append("policy_action_contract timestamp_contract.clock_domain is missing or placeholder")

    provenance = contract.get("provenance")
    if not isinstance(provenance, dict):
        errors.append("policy_action_contract provenance must be an object")
    else:
        for field in dataset_cfg["required_provenance_fields"]:
            value = provenance.get(field)
            if _is_placeholder(value):
                errors.append(f"policy_action_contract provenance.{field} is missing or placeholder")
        recorder_commit = str(provenance.get("recorder_commit", "")).strip()
        if recorder_commit and not re.fullmatch(r"[0-9a-fA-F]{7,64}", recorder_commit):
            errors.append("policy_action_contract provenance.recorder_commit must be a git commit SHA")
    return contract, errors, warnings


def _feature_width(feature: Any) -> int | None:
    if not isinstance(feature, dict):
        return None
    shape = feature.get("shape")
    if not isinstance(shape, list) or len(shape) != 1:
        return None
    try:
        return int(shape[0])
    except (TypeError, ValueError):
        return None


def _audit_feature_schema(
    source: LeRobotV21Source,
    dataset_cfg: dict[str, Any],
) -> tuple[list[VideoSpec], list[str]]:
    errors: list[str] = []
    for key, indices in (
        (dataset_cfg["state_key"], dataset_cfg["state_indices"]),
        (dataset_cfg["action_key"], dataset_cfg["action_indices"]),
    ):
        feature = source.features.get(key)
        width = _feature_width(feature)
        if width is None or not isinstance(feature, dict) or feature.get("dtype") not in {
            "float32",
            "float64",
        }:
            errors.append(f"meta feature {key!r} must be a one-dimensional float vector")
        elif max(indices) >= width:
            errors.append(
                f"meta feature {key!r} width {width} does not cover selected index {max(indices)}"
            )
    integer_scalar_keys = {"frame_index", "episode_index", "index", "task_index"}
    scalar_keys = {"timestamp", *integer_scalar_keys}
    if not bool(dataset_cfg.get("sample_debug_mode", False)):
        scalar_keys.update(dataset_cfg["timestamps"]["acquisition_keys"].values())
    for key in sorted(scalar_keys):
        feature = source.features.get(key)
        if not isinstance(feature, dict):
            errors.append(f"meta/info.json is missing required feature declaration {key!r}")
            continue
        expected_dtypes = {"int32", "int64"} if key in integer_scalar_keys else {"float32", "float64"}
        if feature.get("dtype") not in expected_dtypes or feature.get("shape") != [1]:
            kind = "integer" if key in integer_scalar_keys else "floating-point"
            errors.append(
                f"meta feature {key!r} must be a scalar {kind} with shape [1], "
                f"got dtype={feature.get('dtype')!r}, shape={feature.get('shape')!r}"
            )
    specs: list[VideoSpec] = []
    try:
        specs = source.stream_specs()
    except Exception as exc:  # noqa: BLE001 - collect all malformed feature diagnostics.
        errors.append(str(exc))
    return specs, errors


def _one_dimensional(values: np.ndarray, key: str, length: int) -> tuple[np.ndarray | None, str | None]:
    array = np.asarray(values)
    if array.ndim == 2 and array.shape[1] == 1:
        array = array[:, 0]
    if array.ndim != 1:
        return None, f"column {key!r} must be scalar per row, got shape {array.shape}"
    if len(array) != length:
        return None, f"column {key!r} has {len(array)} rows, expected {length}"
    return array, None


def _strict_int64(values: np.ndarray, key: str) -> tuple[np.ndarray | None, str | None]:
    """Reject non-integer index storage instead of silently truncating it."""

    array = np.asarray(values)
    if not np.issubdtype(array.dtype, np.integer):
        return None, f"column {key!r} must contain integer values, got dtype {array.dtype}"
    if (
        np.issubdtype(array.dtype, np.unsignedinteger)
        and array.size
        and int(array.max()) > np.iinfo(np.int64).max
    ):
        return None, f"column {key!r} contains a value outside the int64 range"
    return array.astype(np.int64, copy=False), None


def _audit_timestamps(
    arrays: dict[str, np.ndarray],
    *,
    episode_index: int,
    expected_length: int,
    fps: float,
    timestamp_cfg: dict[str, Any],
    sample_debug_mode: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray], list[str]]:
    errors: list[str] = []
    result: dict[str, Any] = {"valid": False}
    parsed: dict[str, np.ndarray] = {}
    timestamp = arrays.get("timestamp")
    frame_index = arrays.get("frame_index")
    if timestamp is None or frame_index is None:
        missing = [key for key, value in (("timestamp", timestamp), ("frame_index", frame_index)) if value is None]
        errors.append(f"episode {episode_index}: missing LeRobot timing columns {missing}")
        return result, parsed, errors
    timestamp_1d, error = _one_dimensional(timestamp, "timestamp", expected_length)
    if error:
        errors.append(f"episode {episode_index}: {error}")
    frame_1d, error = _one_dimensional(frame_index, "frame_index", expected_length)
    if error:
        errors.append(f"episode {episode_index}: {error}")
    if timestamp_1d is None or frame_1d is None:
        return result, parsed, errors
    try:
        timestamp_values = timestamp_1d.astype(np.float64)
    except (TypeError, ValueError) as exc:
        errors.append(f"episode {episode_index}: invalid LeRobot timestamp values: {exc}")
        return result, parsed, errors
    frame_values, frame_error = _strict_int64(frame_1d, "frame_index")
    if frame_error:
        errors.append(f"episode {episode_index}: {frame_error}")
        return result, parsed, errors
    if frame_values is None:
        return result, parsed, errors
    if not np.isfinite(timestamp_values).all():
        errors.append(f"episode {episode_index}: timestamp contains NaN or Inf")
    if not np.array_equal(frame_values, np.arange(expected_length, dtype=np.int64)):
        errors.append(f"episode {episode_index}: frame_index must be contiguous 0..length-1")
    if len(timestamp_values) > 1 and np.any(np.diff(timestamp_values) <= 0):
        errors.append(f"episode {episode_index}: timestamp is not strictly increasing")
    nominal = frame_values.astype(np.float64) / float(fps)
    tolerance = float(timestamp_cfg["synthetic_detection_tolerance_s"])
    if timestamp_cfg["lerobot_timestamp_source"] == "nominal_frame_index_over_fps" and not np.allclose(
        timestamp_values, nominal, rtol=0.0, atol=max(tolerance, 1.0e-7)
    ):
        errors.append(f"episode {episode_index}: timestamp does not equal frame_index/fps as declared")

    acquisition_keys = timestamp_cfg["acquisition_keys"]
    missing = {name: key for name, key in acquisition_keys.items() if key not in arrays}
    if missing:
        if sample_debug_mode:
            result["missing_columns"] = missing
            result["debug_only"] = True
            return result, parsed, errors
        errors.append(f"episode {episode_index}: missing acquisition timestamp columns {missing}")
        result["missing_columns"] = missing
        return result, parsed, errors
    nominal_clones: list[str] = []
    for logical_name, key in acquisition_keys.items():
        values, error = _one_dimensional(arrays[key], key, expected_length)
        if error:
            errors.append(f"episode {episode_index}: acquisition {logical_name}: {error}")
            continue
        assert values is not None
        try:
            numeric = values.astype(np.float64)
        except (TypeError, ValueError) as exc:
            errors.append(f"episode {episode_index}: acquisition {logical_name} is not numeric: {exc}")
            continue
        parsed[logical_name] = numeric
        if not np.isfinite(numeric).all():
            errors.append(f"episode {episode_index}: acquisition {logical_name} contains NaN or Inf")
        if len(numeric) > 1 and np.any(np.diff(numeric) <= 0):
            errors.append(
                f"episode {episode_index}: acquisition {logical_name} is not strictly increasing"
            )
        if np.allclose(numeric, timestamp_values, rtol=0.0, atol=tolerance):
            nominal_clones.append(logical_name)
    if nominal_clones:
        errors.append(
            f"episode {episode_index}: acquisition clocks {nominal_clones} are copies of the "
            "LeRobot timestamp instead of measured acquisition times"
        )
    if len(parsed) != len(acquisition_keys):
        return result, parsed, errors
    stacked = np.stack([parsed[name] for name in acquisition_keys], axis=0)
    per_frame_skew = stacked.max(axis=0) - stacked.min(axis=0)
    max_skew = float(per_frame_skew.max()) if per_frame_skew.size else 0.0
    result["max_skew_s"] = max_skew
    result["mean_skew_s"] = float(per_frame_skew.mean()) if per_frame_skew.size else 0.0
    if max_skew > float(timestamp_cfg["max_acquisition_skew_s"]) + 1.0e-12:
        errors.append(
            f"episode {episode_index}: acquisition timestamp skew {max_skew:.6f}s exceeds "
            f"{float(timestamp_cfg['max_acquisition_skew_s']):.6f}s"
        )
    if np.max(np.ptp(stacked, axis=0), initial=0.0) <= tolerance:
        errors.append(
            f"episode {episode_index}: all six acquisition clocks are identical; "
            "independent measured acquisition times are not proven"
        )
    if bool(timestamp_cfg["require_observe_before_action"]):
        observation_names = [name for name in acquisition_keys if name != "action"]
        latest_observation = np.stack([parsed[name] for name in observation_names], axis=0).max(axis=0)
        violations = int(np.count_nonzero(parsed["action"] + 1.0e-12 < latest_observation))
        result["observe_before_action_violations"] = violations
        if violations:
            errors.append(
                f"episode {episode_index}: {violations}/{expected_length} frames issue action "
                "before the latest observation acquisition"
            )
    result["valid"] = not errors
    return result, parsed, errors


def build_source_inventory(
    source: LeRobotV21Source,
    episodes: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], str]:
    entries: list[dict[str, Any]] = []
    for path in source.selected_source_files(episodes):
        if not path.is_file():
            raise FileNotFoundError(f"source content file disappeared during audit: {path}")
        relative = path.relative_to(source.root).as_posix()
        entries.append(
            {
                "path": relative,
                "size_bytes": path.stat().st_size,
                "sha256": sha256_path(path),
            }
        )
    aggregate = digest_parts(
        part
        for entry in entries
        for part in (entry["path"], str(entry["size_bytes"]), entry["sha256"])
    )
    return entries, aggregate


def audit_dataset(config: dict[str, Any], report_path: str | Path | None = None) -> dict[str, Any]:
    dataset_root = Path(config["dataset"]["root"]).resolve()
    report: dict[str, Any] = {
        "schema_version": AUDIT_SCHEMA_VERSION,
        "status": "FAIL",
        "source_dataset": str(dataset_root),
        "errors": [],
        "warnings": [],
        "episodes": [],
    }
    errors: list[str] = report["errors"]
    warnings: list[str] = report["warnings"]
    sample_debug_mode = bool(config["dataset"].get("sample_debug_mode", False))
    report["sample_debug_mode"] = sample_debug_mode
    report["evidence_eligible"] = not sample_debug_mode
    if sample_debug_mode:
        warnings.append(
            "sample_debug_mode is enabled: PASS only proves a debug training path, not formal evidence"
        )
    missing = LeRobotV21Source.preflight(dataset_root, config)
    if missing:
        errors.extend(f"missing required metadata file: {path}" for path in missing)
        if report_path:
            write_json(report_path, report)
        return report
    try:
        source = LeRobotV21Source(dataset_root, config)
    except Exception as exc:  # noqa: BLE001 - metadata failures are data audit results.
        errors.append(f"cannot parse LeRobot metadata: {exc}")
        if report_path:
            write_json(report_path, report)
        return report

    dataset_cfg = config["dataset"]
    contract, contract_errors, contract_warnings = _audit_action_contract(source, dataset_cfg)
    errors.extend(contract_errors)
    warnings.extend(contract_warnings)
    report["action_contract"] = contract

    if source.info.get("codebase_version") != "v2.1":
        errors.append(
            f"unsupported LeRobot codebase_version={source.info.get('codebase_version')!r}; expected 'v2.1'"
        )
    if int(source.info.get("total_episodes", -1)) != len(source.episodes):
        errors.append(
            f"meta/info.json total_episodes={source.info.get('total_episodes')!r} "
            f"!= episodes.jsonl records={len(source.episodes)}"
        )
    if int(source.info.get("total_tasks", -1)) != len(source.tasks):
        errors.append(
            f"meta/info.json total_tasks={source.info.get('total_tasks')!r} "
            f"!= tasks.jsonl records={len(source.tasks)}"
        )
    fps = float(source.info.get("fps", 0.0))
    if not np.isfinite(fps) or fps <= 0:
        errors.append(f"meta/info.json fps must be positive, got {source.info.get('fps')!r}")
        fps = 1.0
    specs, schema_errors = _audit_feature_schema(source, dataset_cfg)
    errors.extend(schema_errors)
    selected = source.selected_episodes()
    if not selected:
        errors.append("task_filter selected zero episodes")

    forbidden = {
        str(task).strip().casefold()
        for task in dataset_cfg["forbidden_tasks"]
        if str(task).strip()
    }
    for episode in source.episodes:
        labels = [str(task) for task in episode.get("tasks", [])]
        rejected = [task for task in labels if task.strip().casefold() in forbidden]
        if rejected:
            errors.append(
                f"episode {int(episode['episode_index'])}: forbidden task label(s) {rejected}"
            )

    state_indices = np.asarray(dataset_cfg["state_indices"], dtype=np.int64)
    action_indices = np.asarray(dataset_cfg["action_indices"], dtype=np.int64)
    required_columns = {
        dataset_cfg["state_key"],
        dataset_cfg["action_key"],
        "timestamp",
        "frame_index",
        "episode_index",
        "index",
        "task_index",
    }
    if not sample_debug_mode:
        required_columns.update(dataset_cfg["timestamps"]["acquisition_keys"].values())
    all_state: list[np.ndarray] = []
    all_action: list[np.ndarray] = []
    all_global_indices: list[np.ndarray] = []
    numeric_digests: dict[int, str] = {}
    identical_frames = 0
    total_frames = 0
    maximum_skew = 0.0
    group_key = str(dataset_cfg["split"]["group_key"])
    split_groups: set[str] = set()

    for episode in selected:
        episode_index = int(episode["episode_index"])
        current: dict[str, Any] = {
            "episode_index": episode_index,
            "declared_length": episode.get("length"),
            "tasks": episode.get("tasks", []),
            "parquet": str(source.parquet_path(episode_index)),
            "videos": [],
        }
        report["episodes"].append(current)
        episode_errors: list[str] = []
        tasks = episode.get("tasks")
        if not isinstance(tasks, list) or not tasks or any(not str(task).strip() for task in tasks):
            episode_errors.append(f"episode {episode_index}: tasks must be a non-empty string list")
            tasks = []
        if bool(dataset_cfg["require_single_task"]) and len(tasks) != 1:
            episode_errors.append(
                f"episode {episode_index}: expected exactly one task label, found {len(tasks)}"
            )
        for field in dataset_cfg["required_episode_metadata"]:
            if field not in episode or _is_placeholder(episode.get(field)):
                message = (
                    f"episode {episode_index}: required metadata {field!r} is missing or placeholder"
                )
                if sample_debug_mode:
                    warnings.append(f"sample_debug_mode: {message}")
                else:
                    episode_errors.append(message)
        if group_key in episode and not _is_placeholder(episode.get(group_key)):
            split_groups.add(str(episode[group_key]))
        try:
            expected_length = int(episode["length"])
        except (KeyError, TypeError, ValueError):
            expected_length = -1
            episode_errors.append(f"episode {episode_index}: length must be an integer")
        if expected_length < int(dataset_cfg["min_episode_frames"]):
            episode_errors.append(
                f"episode {episode_index}: length {expected_length} is below "
                f"dataset.min_episode_frames={int(dataset_cfg['min_episode_frames'])}"
            )
        parquet_path = source.parquet_path(episode_index)
        if not parquet_path.is_file():
            episode_errors.append(f"episode {episode_index}: missing parquet {parquet_path}")
            errors.extend(episode_errors)
            current["errors"] = episode_errors
            continue
        try:
            schema_names = source.parquet_schema_names(episode_index)
            missing_columns = sorted(required_columns.difference(schema_names))
            if missing_columns:
                episode_errors.append(
                    f"episode {episode_index}: parquet is missing required columns {missing_columns}"
                )
            arrays = source.read_episode_arrays(episode_index)
        except Exception as exc:  # noqa: BLE001 - continue auditing later episodes.
            episode_errors.append(f"episode {episode_index}: cannot read parquet: {exc}")
            errors.extend(episode_errors)
            current["errors"] = episode_errors
            continue
        row_lengths = {key: len(value) for key, value in arrays.items()}
        current["parquet_rows"] = row_lengths.get(dataset_cfg["state_key"], 0)
        wrong_lengths = {key: value for key, value in row_lengths.items() if value != expected_length}
        if wrong_lengths:
            episode_errors.append(
                f"episode {episode_index}: parquet column lengths disagree with metadata: {wrong_lengths}"
            )
        state_raw = arrays.get(dataset_cfg["state_key"])
        action_raw = arrays.get(dataset_cfg["action_key"])
        selected_state: np.ndarray | None = None
        selected_action: np.ndarray | None = None
        if state_raw is None or action_raw is None:
            episode_errors.append(f"episode {episode_index}: state/action columns are absent")
        else:
            try:
                state = np.asarray(state_raw, dtype=np.float64)
                action = np.asarray(action_raw, dtype=np.float64)
                if state.ndim != 2 or action.ndim != 2:
                    raise ValueError(f"state/action must be matrices, got {state.shape} and {action.shape}")
                if state.shape[0] != expected_length or action.shape[0] != expected_length:
                    raise ValueError("state/action row count does not equal episode length")
                if state.shape[1] <= int(state_indices.max()) or action.shape[1] <= int(action_indices.max()):
                    raise ValueError(
                        f"state/action widths {state.shape[1]}/{action.shape[1]} do not cover configured indices"
                    )
                selected_state = np.ascontiguousarray(state[:, state_indices])
                selected_action = np.ascontiguousarray(action[:, action_indices])
                if not np.isfinite(selected_state).all() or not np.isfinite(selected_action).all():
                    raise ValueError("selected state/action contains NaN or Inf")
                identical = np.all(
                    np.abs(selected_state - selected_action) <= float(dataset_cfg["identity_tolerance"]),
                    axis=1,
                )
                identical_count = int(identical.sum())
                identical_frames += identical_count
                total_frames += expected_length
                current["state_action_identical_frames"] = identical_count
                current["state_action_identity_fraction"] = identical_count / max(expected_length, 1)
                all_state.append(selected_state)
                all_action.append(selected_action)
            except (TypeError, ValueError, IndexError) as exc:
                episode_errors.append(f"episode {episode_index}: invalid state/action: {exc}")

        for scalar_key in ("episode_index", "index", "task_index"):
            if scalar_key not in arrays:
                continue
            values, error = _one_dimensional(arrays[scalar_key], scalar_key, expected_length)
            if error:
                episode_errors.append(f"episode {episode_index}: {error}")
                continue
            assert values is not None
            integers, integer_error = _strict_int64(values, scalar_key)
            if integer_error:
                episode_errors.append(f"episode {episode_index}: {integer_error}")
                continue
            if integers is None:
                continue
            if scalar_key == "episode_index" and not np.all(integers == episode_index):
                episode_errors.append(
                    f"episode {episode_index}: parquet episode_index contains another episode id"
                )
            elif scalar_key == "index":
                if len(integers) > 1 and np.any(np.diff(integers) <= 0):
                    episode_errors.append(
                        f"episode {episode_index}: global index must be strictly increasing"
                    )
                all_global_indices.append(integers)
            elif scalar_key == "task_index":
                unknown = sorted(set(integers.tolist()).difference(source.tasks))
                if unknown:
                    episode_errors.append(
                        f"episode {episode_index}: task_index contains unknown values {unknown}"
                    )
                row_tasks = {source.tasks[index] for index in set(integers.tolist()) if index in source.tasks}
                if tasks and row_tasks != {str(task) for task in tasks}:
                    episode_errors.append(
                        f"episode {episode_index}: parquet task labels {sorted(row_tasks)} "
                        f"!= episodes.jsonl labels {sorted(str(task) for task in tasks)}"
                    )

        timestamp_result, _acquisition, timestamp_errors = _audit_timestamps(
            arrays,
            episode_index=episode_index,
            expected_length=expected_length,
            fps=fps,
            timestamp_cfg=dataset_cfg["timestamps"],
            sample_debug_mode=sample_debug_mode,
        )
        current["timestamps"] = timestamp_result
        episode_errors.extend(timestamp_errors)
        if sample_debug_mode and timestamp_result.get("missing_columns"):
            warnings.append(
                f"sample_debug_mode: episode {episode_index} lacks measured six-stream acquisition clocks; "
                "timestamps are omitted from the training cache"
            )
        maximum_skew = max(maximum_skew, float(timestamp_result.get("max_skew_s", 0.0)))
        if selected_state is not None and selected_action is not None:
            # Acquisition clocks prove synchronization, but they must not make an
            # otherwise duplicated trajectory look unique.
            numeric_digests[episode_index] = digest_parts(
                [selected_state.tobytes(), selected_action.tobytes()]
            )
        errors.extend(episode_errors)
        current["errors"] = episode_errors

    if len(split_groups) < 3:
        message = (
            f"dataset has {len(split_groups)} distinct {group_key!r} values; at least 3 are required "
            "for non-empty train/val/test splits"
        )
        if sample_debug_mode:
            warnings.append(
                f"sample_debug_mode: {message}; selected episodes will be reused across debug splits"
            )
        else:
            errors.append(message)
    declared_total_frames = source.info.get("total_frames")
    try:
        metadata_total_frames = sum(int(record["length"]) for record in source.episodes)
        if int(declared_total_frames) != metadata_total_frames:
            errors.append(
                f"meta/info.json total_frames={declared_total_frames!r} "
                f"!= episodes.jsonl total={metadata_total_frames}"
            )
    except (KeyError, TypeError, ValueError):
        errors.append("episode lengths or meta/info.json total_frames are invalid")
    if all_global_indices:
        indices = np.concatenate(all_global_indices)
        if len(np.unique(indices)) != len(indices):
            errors.append("global index values are duplicated across selected episodes")

    identity_fraction = identical_frames / max(total_frames, 1)
    report["state_action_identity_fraction"] = identity_fraction
    report["identical_frames"] = identical_frames
    report["selected_frames"] = total_frames
    if total_frames and identity_fraction >= float(dataset_cfg["max_state_action_identity_fraction"]):
        errors.append(
            f"state/action identity fraction {identity_fraction:.6f} must be < "
            f"{float(dataset_cfg['max_state_action_identity_fraction']):.6f}; labels look like state copies"
        )
    if all_action:
        concatenated_action = np.concatenate(all_action, axis=0)
        action_std = concatenated_action.std(axis=0)
        report["action_std"] = action_std.tolist()
        fixed = {int(index) for index in dataset_cfg["fixed_action_dimensions"]}
        insufficient = [
            index
            for index, std in enumerate(action_std)
            if index not in fixed and std < float(dataset_cfg["min_action_std"])
        ]
        if insufficient:
            errors.append(
                f"selected action dimensions {insufficient} have std below "
                f"dataset.min_action_std={float(dataset_cfg['min_action_std']):g}"
            )
    report["timestamp_summary"] = {"maximum_acquisition_skew_s": maximum_skew}

    # Avoid decoding a large known-invalid legacy dataset. Numeric and clock
    # failures remain fully reported; a passing candidate always receives the
    # expensive exact frame/quality/content audit below.
    pre_video_errors = len(errors)
    episode_video_hashes: dict[int, list[str]] = {}
    if pre_video_errors == 0:
        ensure_ffmpeg()
        for current, episode in zip(report["episodes"], selected, strict=True):
            episode_index = int(episode["episode_index"])
            expected_length = int(episode["length"])
            stream_hashes: list[str] = []
            for spec in specs:
                video_result, video_errors = _audit_video(
                    source,
                    episode_index,
                    expected_length,
                    spec,
                    dataset_cfg["video_quality"],
                )
                current["videos"].append(video_result)
                errors.extend(video_errors)
                decoded_hash = video_result.get("quality", {}).get("decoded_rgb_sha256")
                if decoded_hash:
                    stream_hashes.extend((spec.logical_name, decoded_hash))
            episode_video_hashes[episode_index] = stream_hashes
    else:
        report["video_audit_skipped"] = True
        warnings.append(
            "video decode/content audit was skipped because structural, action, or timestamp hard failures already exist"
        )

    if pre_video_errors == 0 and not errors:
        fingerprints: dict[str, int] = {}
        for episode in selected:
            episode_index = int(episode["episode_index"])
            fingerprint = digest_parts(
                [numeric_digests[episode_index], *episode_video_hashes[episode_index]]
            )
            if fingerprint in fingerprints:
                errors.append(
                    f"episode {episode_index} duplicates episode {fingerprints[fingerprint]} "
                    "in selected state/action/timestamps and decoded videos"
                )
            else:
                fingerprints[fingerprint] = episode_index
            for current in report["episodes"]:
                if current["episode_index"] == episode_index:
                    current["semantic_content_sha256"] = fingerprint
                    break

    if not errors:
        try:
            inventory, content_hash = build_source_inventory(source, selected)
            report["source_files"] = inventory
            report["source_content_sha256"] = content_hash
        except Exception as exc:  # noqa: BLE001 - preserve a serializable failure report.
            errors.append(f"cannot fingerprint source content: {exc}")
    report["summary"] = {
        "selected_episodes": len(selected),
        "selected_frames": total_frames,
        "split_groups": len(split_groups),
        "streams": len(specs),
    }
    report["status"] = "PASS" if not errors else "FAIL"
    if report_path:
        write_json(report_path, report)
    return report


def require_audit_pass(report: dict[str, Any]) -> None:
    if report.get("status") == "PASS":
        return
    errors = [str(error) for error in report.get("errors", [])]
    preview = "; ".join(errors[:8])
    if len(errors) > 8:
        preview += f"; ... ({len(errors) - 8} more)"
    raise RuntimeError(f"dataset audit failed: {preview or 'unknown audit failure'}")
