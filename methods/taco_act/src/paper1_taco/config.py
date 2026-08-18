from __future__ import annotations

import copy
import json
import math
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml

from .common import object_sha256


class ConfigError(ValueError):
    pass


DEFAULT_STREAMS = {
    "cam0": "observation.images.wrist",
    "cam1": "observation.images.front",
    "tac0": "observation.images.tactile_left",
    "tac1": "observation.images.tactile_right",
}

DEFAULT_ACQUISITION_KEYS = {
    "state": "observation.state.timestamp",
    "action": "action.timestamp",
    "cam0": "observation.images.wrist.timestamp",
    "cam1": "observation.images.front.timestamp",
    "tac0": "observation.images.tactile_left.timestamp",
    "tac1": "observation.images.tactile_right.timestamp",
}

FORMAL_PROFILE_NAME = "paper1_formal_v1"
FORMAL_STATE_ACTION_INDICES = list(range(7))
FORMAL_STATE_ACTION_UNITS = ["rad", "rad", "rad", "rad", "rad", "rad", "mm"]
FORMAL_MAX_ACQUISITION_SKEW_S = 0.050
FORMAL_MIN_EPISODE_FRAMES = 64
FORMAL_MAX_STATE_ACTION_IDENTITY_FRACTION = 0.98
FORMAL_IDENTITY_TOLERANCE = 1.0e-7
FORMAL_MIN_ACTION_STD = 1.0e-5
FORMAL_FIXED_ACTION_DIMENSIONS = [3]
FORMAL_VIDEO_QUALITY = {
    "enabled": True,
    "frame_stride": 1,
    "black_mean_threshold": 2.0,
    "black_std_threshold": 2.0,
    "max_black_frame_fraction": 0.0,
    "frozen_difference_threshold": 0.0,
    "max_frozen_frame_fraction": 0.10,
    "max_frozen_run_frames": 4,
}
FORMAL_ACTION_CONTRACT = {
    "state_key": "observation.state",
    "action_key": "action",
    "action_semantics": "absolute_joint_position_command",
    "action_source": "post_mapping_post_limit_post_arbiter_robot_command",
    "recording_order": "observe_t_then_issue_command_t",
    "coordinate_frame": "paper1_robot_native_joint_space",
    "action_offset_steps": 0,
    "contract_filename": "policy_action_contract.json",
    "contract_schema_version": 1,
}
FORMAL_REQUIRED_PROVENANCE_FIELDS = {
    "robot",
    "recorder_commit",
    "action_adapter",
    "calibration_id",
}

DEFAULTS: dict[str, Any] = {
    "project": {
        "name": "paper1_taco",
        "dataset_id": "paper1_visuotactile_v1",
        "adapter_schema": "paper1_taco_cache_v1",
    },
    "paths": {
        "cache_dir": "../artifacts/taco_cache",
        "runs_dir": "../artifacts/runs",
    },
    "dataset": {
        "root": None,
        "state_key": "observation.state",
        "action_key": "action",
        "state_indices": list(range(7)),
        "action_indices": list(range(7)),
        "state_units": ["rad", "rad", "rad", "rad", "rad", "rad", "mm"],
        "action_units": ["rad", "rad", "rad", "rad", "rad", "rad", "mm"],
        "action_semantics": "absolute_joint_position_command",
        "action_source": "post_mapping_post_limit_post_arbiter_robot_command",
        "recording_order": "observe_t_then_issue_command_t",
        "coordinate_frame": "paper1_robot_native_joint_space",
        "action_offset_steps": 0,
        "streams": copy.deepcopy(DEFAULT_STREAMS),
        "visual_streams": {key: DEFAULT_STREAMS[key] for key in ("cam0", "cam1")},
        "tactile_streams": {key: DEFAULT_STREAMS[key] for key in ("tac0", "tac1")},
        "task_filter": None,
        "forbidden_tasks": ["demo"],
        "require_single_task": True,
        "required_episode_metadata": ["split_group_id"],
        "min_episode_frames": 64,
        "contract_filename": "policy_action_contract.json",
        "contract_schema_version": 1,
        "allow_schema_only": False,
        "sample_debug_mode": False,
        "required_provenance_fields": [
            "robot",
            "recorder_commit",
            "action_adapter",
            "calibration_id",
        ],
        "timestamps": {
            "acquisition_keys": copy.deepcopy(DEFAULT_ACQUISITION_KEYS),
            "lerobot_timestamp_source": "nominal_frame_index_over_fps",
            "acquisition_timestamp_unit": "seconds",
            "max_acquisition_skew_s": 0.050,
            "synthetic_detection_tolerance_s": 1.0e-6,
            "require_observe_before_action": True,
        },
        "identity_tolerance": 1.0e-7,
        "max_state_action_identity_fraction": 0.98,
        "min_action_std": 1.0e-5,
        "fixed_action_dimensions": copy.deepcopy(FORMAL_FIXED_ACTION_DIMENSIONS),
        "stream_overrides": {},
        "video_quality": {
            "enabled": True,
            "frame_stride": 1,
            "black_mean_threshold": 2.0,
            "black_std_threshold": 2.0,
            "max_black_frame_fraction": 0.0,
            "frozen_difference_threshold": 0.0,
            "max_frozen_frame_fraction": 0.10,
            "max_frozen_run_frames": 4,
        },
        "split": {
            "train": 0.70,
            "val": 0.15,
            "test": 0.15,
            "seed": 42,
            "group_key": "split_group_id",
        },
        "cache": {
            "image_size": [240, 320],
            "image_storage": "jpeg",
            "jpeg_quality": 95,
            "compression": "gzip",
            "compression_level": 1,
            "overwrite": False,
            "verify_source_on_load": True,
            "stream_settings": {},
        },
        "statistics": {"std_floor": 1.0e-4},
    },
    "model": {
        "backbone": "resnet18",
        "image_size": [240, 320],
        "imagenet_visual_init": True,
        "imagenet_tactile_init": False,
        "group_norm_features_per_group": 16,
        "hidden_dim": 256,
        "nheads": 8,
        "dim_feedforward": 1024,
        "action_encoder_layers": 4,
        "observation_encoder_layers": 4,
        "decoder_layers": 7,
        "dropout": 0.1,
        "latent_dim": 32,
        "chunk_size": 20,
        "kl_weight": 10.0,
    },
    "training": {
        "seed": 42,
        "steps": 100000,
        "batch_size": 8,
        "num_workers": 4,
        "gradient_accumulation_steps": 1,
        "learning_rate": 1.0e-4,
        "backbone_learning_rate": 1.0e-5,
        "tactile_backbone_learning_rate": 1.0e-5,
        "weight_decay": 1.0e-4,
        "loss": "l1",
        "gradient_clip_norm": 1.0,
        "validation_interval_steps": 1000,
        "save_interval_steps": 5000,
        "output_names": {"B0": "B0_vision", "B1": "B1_visuotactile"},
        "augmentation": {
            "enabled": True,
            "crop_scale": 0.95,
            "rotation_degrees": 5.0,
            "color_jitter": 0.3,
        },
    },
    "runtime": {"amp": True, "device": "auto"},
}


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(result.get(key), Mapping):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _resolve_path(value: str | Path | None, base_dir: Path) -> str | None:
    if value in (None, ""):
        return None
    expanded = Path(os.path.expandvars(os.path.expanduser(str(value))))
    if not expanded.is_absolute():
        expanded = base_dir / expanded
    return str(expanded.resolve())


def _validate_indices(name: str, indices: Any) -> list[int]:
    if not isinstance(indices, list) or not indices:
        raise ConfigError(f"dataset.{name} must be a non-empty list")
    if any(isinstance(index, bool) or not isinstance(index, int) or index < 0 for index in indices):
        raise ConfigError(f"dataset.{name} must contain non-negative integers")
    if len(indices) != len(set(indices)):
        raise ConfigError(f"dataset.{name} must not contain duplicate indices")
    return indices


def validate_config(config: dict[str, Any], *, require_dataset: bool = True) -> None:
    required_sections = {"project", "paths", "dataset", "model", "training", "runtime"}
    missing_sections = sorted(required_sections.difference(config))
    if missing_sections:
        raise ConfigError(f"config is missing required sections {missing_sections}")
    for path_name in ("cache_dir", "runs_dir"):
        if not str(config["paths"].get(path_name, "")).strip():
            raise ConfigError(f"paths.{path_name} must be non-empty")
    dataset = config["dataset"]
    if require_dataset and not dataset.get("root"):
        raise ConfigError("dataset.root is required")

    state_indices = _validate_indices("state_indices", dataset.get("state_indices"))
    action_indices = _validate_indices("action_indices", dataset.get("action_indices"))
    if len(state_indices) != len(action_indices):
        raise ConfigError("state_indices and action_indices must have the same length")
    for unit_key, indices in (("state_units", state_indices), ("action_units", action_indices)):
        units = dataset.get(unit_key)
        if not isinstance(units, list) or len(units) != len(indices) or any(not str(unit).strip() for unit in units):
            raise ConfigError(f"dataset.{unit_key} must contain one non-empty unit per selected dimension")

    expected_streams = DEFAULT_STREAMS
    streams = dataset.get("streams")
    if streams != expected_streams:
        raise ConfigError(
            "dataset.streams must exactly map cam0=wrist, cam1=front, tac0=left, and tac1=right"
        )
    if dataset.get("visual_streams") != {key: expected_streams[key] for key in ("cam0", "cam1")}:
        raise ConfigError("dataset.visual_streams must contain exactly cam0=wrist and cam1=front")
    if dataset.get("tactile_streams") != {key: expected_streams[key] for key in ("tac0", "tac1")}:
        raise ConfigError("dataset.tactile_streams must contain exactly tac0=left and tac1=right")

    sample_debug_mode = bool(dataset.get("sample_debug_mode", False))
    exact_contract_values = {
        "action_semantics": "absolute_joint_position_command",
        "action_source": "post_mapping_post_limit_post_arbiter_robot_command",
        "coordinate_frame": "paper1_robot_native_joint_space",
    }
    for key, expected in exact_contract_values.items():
        if dataset.get(key) != expected:
            raise ConfigError(f"dataset.{key} must equal {expected!r}")
    allowed_recording_orders = (
        {"observe_t_then_issue_command_t", "issue_command_t_then_observe_t"}
        if sample_debug_mode
        else {"observe_t_then_issue_command_t"}
    )
    if dataset.get("recording_order") not in allowed_recording_orders:
        raise ConfigError(
            "dataset.recording_order must describe the actual supported sampling order"
        )
    if isinstance(dataset.get("contract_schema_version"), bool) or int(
        dataset.get("contract_schema_version", -1)
    ) != 1:
        raise ConfigError("dataset.contract_schema_version must be 1")
    if not isinstance(dataset.get("allow_schema_only"), bool):
        raise ConfigError("dataset.allow_schema_only must be boolean")
    if not isinstance(dataset.get("sample_debug_mode"), bool):
        raise ConfigError("dataset.sample_debug_mode must be boolean")

    stream_overrides = dataset.get("stream_overrides")
    if not isinstance(stream_overrides, dict):
        raise ConfigError("dataset.stream_overrides must be an object")
    unknown_overrides = sorted(set(stream_overrides).difference(streams))
    if unknown_overrides:
        raise ConfigError(f"dataset.stream_overrides contains unknown streams {unknown_overrides}")
    for logical_name, override in stream_overrides.items():
        if not isinstance(override, dict):
            raise ConfigError(f"dataset.stream_overrides.{logical_name} must be an object")
        unknown_fields = sorted(set(override).difference({"video_path", "codec", "pixel_format"}))
        if unknown_fields:
            raise ConfigError(
                f"dataset.stream_overrides.{logical_name} contains unknown fields {unknown_fields}"
            )
        video_path = override.get("video_path")
        if not isinstance(video_path, str) or not video_path.strip():
            raise ConfigError(f"dataset.stream_overrides.{logical_name}.video_path must be non-empty")
        if Path(video_path).is_absolute():
            raise ConfigError(f"dataset.stream_overrides.{logical_name}.video_path must be relative")
        for field in ("codec", "pixel_format"):
            value = override.get(field)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ConfigError(
                    f"dataset.stream_overrides.{logical_name}.{field} must be null or non-empty"
                )

    timestamps = dataset.get("timestamps", {})
    if timestamps.get("acquisition_keys") != DEFAULT_ACQUISITION_KEYS:
        raise ConfigError("dataset.timestamps.acquisition_keys must exactly match the six Paper1 clocks")
    if timestamps.get("lerobot_timestamp_source") not in {
        "nominal_frame_index_over_fps",
        "measured_monotonic_seconds",
    }:
        raise ConfigError("unsupported dataset.timestamps.lerobot_timestamp_source")
    if timestamps.get("acquisition_timestamp_unit") != "seconds":
        raise ConfigError("acquisition timestamp unit must be seconds")
    max_skew = float(timestamps.get("max_acquisition_skew_s", -1.0))
    if not math.isfinite(max_skew) or max_skew < 0:
        raise ConfigError("max_acquisition_skew_s must be finite and non-negative")
    tolerance = float(timestamps.get("synthetic_detection_tolerance_s", -1.0))
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ConfigError("synthetic_detection_tolerance_s must be finite and non-negative")
    if not isinstance(timestamps.get("require_observe_before_action"), bool):
        raise ConfigError("dataset.timestamps.require_observe_before_action must be boolean")

    if int(dataset.get("action_offset_steps", -1)) != 0:
        raise ConfigError("Paper1 TacO requires action_offset_steps=0")
    if int(dataset.get("min_episode_frames", 0)) <= 0:
        raise ConfigError("dataset.min_episode_frames must be positive")
    if not isinstance(dataset.get("forbidden_tasks"), list):
        raise ConfigError("dataset.forbidden_tasks must be a list")
    required_metadata = dataset.get("required_episode_metadata")
    if not isinstance(required_metadata, list) or any(not str(field).strip() for field in required_metadata):
        raise ConfigError("dataset.required_episode_metadata must be a list of non-empty names")
    provenance = dataset.get("required_provenance_fields")
    if not isinstance(provenance, list) or not provenance or any(not str(field).strip() for field in provenance):
        raise ConfigError("dataset.required_provenance_fields must be a non-empty list")

    identity_threshold = float(dataset.get("max_state_action_identity_fraction", -1.0))
    if not 0.0 <= identity_threshold <= 1.0:
        raise ConfigError("max_state_action_identity_fraction must be in [0, 1]")
    if float(dataset.get("identity_tolerance", -1.0)) < 0:
        raise ConfigError("identity_tolerance must be non-negative")
    if float(dataset.get("min_action_std", -1.0)) < 0:
        raise ConfigError("min_action_std must be non-negative")
    fixed_dimensions = dataset.get("fixed_action_dimensions")
    if not isinstance(fixed_dimensions, list) or any(
        isinstance(index, bool) or not isinstance(index, int) or index < 0 or index >= len(action_indices)
        for index in fixed_dimensions
    ):
        raise ConfigError("fixed_action_dimensions contains an invalid selected-dimension index")
    if len(fixed_dimensions) != len(set(fixed_dimensions)):
        raise ConfigError("fixed_action_dimensions must not contain duplicates")

    video_quality = dataset.get("video_quality", {})
    if not isinstance(video_quality.get("enabled"), bool):
        raise ConfigError("video_quality.enabled must be boolean")
    if (
        isinstance(video_quality.get("frame_stride"), bool)
        or not isinstance(video_quality.get("frame_stride"), int)
        or int(video_quality["frame_stride"]) <= 0
    ):
        raise ConfigError("video_quality.frame_stride must be a positive integer")
    for key in ("black_mean_threshold", "black_std_threshold", "frozen_difference_threshold"):
        value = float(video_quality.get(key, -1.0))
        if not math.isfinite(value) or value < 0:
            raise ConfigError(f"video_quality.{key} must be finite and non-negative")
    for key in ("max_black_frame_fraction", "max_frozen_frame_fraction"):
        value = float(video_quality.get(key, -1.0))
        if not 0.0 <= value <= 1.0:
            raise ConfigError(f"video_quality.{key} must be in [0, 1]")
    if int(video_quality.get("max_frozen_run_frames", 0)) <= 0:
        raise ConfigError("video_quality.max_frozen_run_frames must be positive")

    split = dataset.get("split", {})
    ratios = [float(split.get(name, -1.0)) for name in ("train", "val", "test")]
    if any(not math.isfinite(value) or value <= 0 for value in ratios):
        raise ConfigError("train/val/test split ratios must be finite and positive")
    if not str(split.get("group_key", "")).strip():
        raise ConfigError("dataset.split.group_key must be non-empty")
    if isinstance(split.get("seed"), bool) or not isinstance(split.get("seed"), int):
        raise ConfigError("dataset.split.seed must be an integer")

    cache = dataset.get("cache", {})
    image_size = cache.get("image_size")
    if (
        not isinstance(image_size, (list, tuple))
        or len(image_size) != 2
        or any(isinstance(value, bool) or int(value) <= 0 for value in image_size)
    ):
        raise ConfigError("dataset.cache.image_size must be [positive_height, positive_width]")
    if cache.get("compression") not in {None, "gzip", "lzf"}:
        raise ConfigError("dataset.cache.compression must be null, gzip, or lzf")
    level = int(cache.get("compression_level", 1))
    if cache.get("compression") == "gzip" and not 0 <= level <= 9:
        raise ConfigError("gzip compression_level must be in [0, 9]")
    if cache.get("image_storage") not in {"jpeg", "png", "raw"}:
        raise ConfigError("dataset.cache.image_storage must be jpeg, png, or raw")
    jpeg_quality = int(cache.get("jpeg_quality", 0))
    if not 1 <= jpeg_quality <= 100:
        raise ConfigError("dataset.cache.jpeg_quality must be in [1, 100]")
    for key in ("overwrite", "verify_source_on_load"):
        if not isinstance(cache.get(key), bool):
            raise ConfigError(f"dataset.cache.{key} must be boolean")
    stream_settings = cache.get("stream_settings")
    if not isinstance(stream_settings, dict):
        raise ConfigError("dataset.cache.stream_settings must be an object")
    unknown_settings = sorted(set(stream_settings).difference(streams))
    if unknown_settings:
        raise ConfigError(f"dataset.cache.stream_settings contains unknown streams {unknown_settings}")
    for logical_name, settings in stream_settings.items():
        if not isinstance(settings, dict):
            raise ConfigError(f"dataset.cache.stream_settings.{logical_name} must be an object")
        unknown_fields = sorted(
            set(settings).difference({"image_size", "image_storage", "jpeg_quality", "resize_mode"})
        )
        if unknown_fields:
            raise ConfigError(
                f"dataset.cache.stream_settings.{logical_name} contains unknown fields {unknown_fields}"
            )
        stream_size = settings.get("image_size", image_size)
        if (
            not isinstance(stream_size, (list, tuple))
            or len(stream_size) != 2
            or any(isinstance(value, bool) or int(value) <= 0 for value in stream_size)
        ):
            raise ConfigError(
                f"dataset.cache.stream_settings.{logical_name}.image_size must be [height, width]"
            )
        stream_storage = settings.get("image_storage", cache["image_storage"])
        if stream_storage not in {"jpeg", "png", "raw"}:
            raise ConfigError(
                f"dataset.cache.stream_settings.{logical_name}.image_storage is unsupported"
            )
        stream_quality = int(settings.get("jpeg_quality", jpeg_quality))
        if not 1 <= stream_quality <= 100:
            raise ConfigError(
                f"dataset.cache.stream_settings.{logical_name}.jpeg_quality must be in [1, 100]"
            )
        if settings.get("resize_mode", "stretch") not in {"stretch", "letterbox"}:
            raise ConfigError(
                f"dataset.cache.stream_settings.{logical_name}.resize_mode must be stretch or letterbox"
            )
    floor = float(dataset.get("statistics", {}).get("std_floor", -1.0))
    if not math.isfinite(floor) or floor <= 0:
        raise ConfigError("dataset.statistics.std_floor must be finite and positive")

    model = config["model"]
    if model.get("backbone") not in {"resnet18", "tiny"}:
        raise ConfigError("model.backbone must be resnet18 or tiny")
    for size_key in ("image_size", "visual_image_size", "tactile_image_size"):
        model_image_size = model.get(size_key)
        if model_image_size is None and size_key != "image_size":
            continue
        if (
            not isinstance(model_image_size, (list, tuple))
            or len(model_image_size) != 2
            or any(
                isinstance(value, bool) or not isinstance(value, int) or value <= 0
                for value in model_image_size
            )
        ):
            raise ConfigError(f"model.{size_key} must be [positive_height, positive_width]")
    hidden_dim = int(model.get("hidden_dim", 0))
    nheads = int(model.get("nheads", 0))
    if hidden_dim <= 0 or nheads <= 0 or hidden_dim % nheads:
        raise ConfigError("model.hidden_dim must be positive and divisible by model.nheads")
    if hidden_dim % 4:
        raise ConfigError("model.hidden_dim must be divisible by 4 for 2-D positional encoding")
    for key in (
        "group_norm_features_per_group",
        "dim_feedforward",
        "action_encoder_layers",
        "observation_encoder_layers",
        "decoder_layers",
        "latent_dim",
        "chunk_size",
    ):
        value = model.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigError(f"model.{key} must be a positive integer")
    for key in ("imagenet_visual_init", "imagenet_tactile_init"):
        if not isinstance(model.get(key), bool):
            raise ConfigError(f"model.{key} must be boolean")
    dropout = float(model.get("dropout", -1.0))
    if not 0.0 <= dropout < 1.0:
        raise ConfigError("model.dropout must be in [0, 1)")
    if not math.isfinite(float(model.get("kl_weight", -1.0))) or float(model["kl_weight"]) < 0:
        raise ConfigError("model.kl_weight must be finite and non-negative")

    training = config["training"]
    integer_positive = (
        "steps",
        "batch_size",
        "gradient_accumulation_steps",
        "validation_interval_steps",
    )
    for key in integer_positive:
        value = training.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ConfigError(f"training.{key} must be a positive integer")
    for key in ("num_workers", "save_interval_steps"):
        value = training.get(key)
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ConfigError(f"training.{key} must be a non-negative integer")
    if isinstance(training.get("seed"), bool) or not isinstance(training.get("seed"), int):
        raise ConfigError("training.seed must be an integer")
    for key in (
        "learning_rate",
        "backbone_learning_rate",
        "tactile_backbone_learning_rate",
        "gradient_clip_norm",
    ):
        value = float(training.get(key, -1.0))
        if not math.isfinite(value) or value <= 0:
            raise ConfigError(f"training.{key} must be finite and positive")
    weight_decay = float(training.get("weight_decay", -1.0))
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ConfigError("training.weight_decay must be finite and non-negative")
    if training.get("loss") not in {"l1", "l2"}:
        raise ConfigError("training.loss must be l1 or l2")
    output_names = training.get("output_names")
    if not isinstance(output_names, dict) or set(output_names) != {"B0", "B1"}:
        raise ConfigError("training.output_names must contain exactly B0 and B1")
    for variant, value in output_names.items():
        if (
            not isinstance(value, str)
            or not value
            or value != value.strip()
            or value in {".", ".."}
            or "/" in value
            or "\\" in value
            or "\x00" in value
            or Path(value).name != value
        ):
            raise ConfigError(
                f"training.output_names.{variant} must be a safe single basename"
            )
    if output_names["B0"] == output_names["B1"]:
        raise ConfigError("training.output_names values must be distinct")
    augmentation = training.get("augmentation", {})
    if not isinstance(augmentation.get("enabled"), bool):
        raise ConfigError("training.augmentation.enabled must be boolean")
    crop_scale = float(augmentation.get("crop_scale", -1.0))
    if not 0.0 < crop_scale <= 1.0:
        raise ConfigError("training.augmentation.crop_scale must be in (0, 1]")
    for key in ("rotation_degrees", "color_jitter"):
        value = float(augmentation.get(key, -1.0))
        if not math.isfinite(value) or value < 0:
            raise ConfigError(f"training.augmentation.{key} must be finite and non-negative")
    for modality in ("visual", "tactile"):
        override = augmentation.get(modality, {})
        if not isinstance(override, dict):
            raise ConfigError(f"training.augmentation.{modality} must be an object")
        unknown = sorted(
            set(override).difference(
                {"enabled", "crop_scale", "rotation_degrees", "color_jitter"}
            )
        )
        if unknown:
            raise ConfigError(
                f"training.augmentation.{modality} contains unknown fields {unknown}"
            )
        if "enabled" in override and not isinstance(override["enabled"], bool):
            raise ConfigError(f"training.augmentation.{modality}.enabled must be boolean")
        if "crop_scale" in override:
            modality_crop = float(override["crop_scale"])
            if not 0.0 < modality_crop <= 1.0:
                raise ConfigError(
                    f"training.augmentation.{modality}.crop_scale must be in (0, 1]"
                )
        for key in ("rotation_degrees", "color_jitter"):
            if key in override:
                value = float(override[key])
                if not math.isfinite(value) or value < 0:
                    raise ConfigError(
                        f"training.augmentation.{modality}.{key} must be finite and non-negative"
                    )
    if not isinstance(config["runtime"].get("amp"), bool):
        raise ConfigError("runtime.amp must be boolean")
    if not str(config["runtime"].get("device", "")).strip():
        raise ConfigError("runtime.device must be non-empty")


def validate_formal_config(config: dict[str, Any], *, require_dataset: bool = True) -> None:
    """Reject any configuration that weakens the Paper1 evidence gates.

    The general validator intentionally permits small synthetic fixtures and
    schema-only diagnostics.  This validator is the explicit boundary for
    paper-eligible audit, cache, training, and evaluation runs.
    """

    validate_config(config, require_dataset=require_dataset)
    dataset = config["dataset"]
    violations: list[str] = []

    def require(condition: bool, message: str) -> None:
        if not condition:
            violations.append(message)

    require(
        dataset.get("allow_schema_only") is False,
        "dataset.allow_schema_only must be false",
    )
    require(
        dataset.get("sample_debug_mode") is False,
        "dataset.sample_debug_mode must be false",
    )
    require(
        dataset.get("state_indices") == FORMAL_STATE_ACTION_INDICES,
        "dataset.state_indices must equal [0, 1, 2, 3, 4, 5, 6]",
    )
    require(
        dataset.get("action_indices") == FORMAL_STATE_ACTION_INDICES,
        "dataset.action_indices must equal [0, 1, 2, 3, 4, 5, 6]",
    )
    require(
        dataset.get("state_units") == FORMAL_STATE_ACTION_UNITS,
        "dataset.state_units must equal [rad, rad, rad, rad, rad, rad, mm]",
    )
    require(
        dataset.get("action_units") == FORMAL_STATE_ACTION_UNITS,
        "dataset.action_units must equal [rad, rad, rad, rad, rad, rad, mm]",
    )

    for key, expected in FORMAL_ACTION_CONTRACT.items():
        value = dataset.get(key)
        if key == "action_offset_steps":
            matches = type(value) is int and value == expected
        else:
            matches = value == expected
        require(
            matches,
            f"dataset.{key} must equal {expected!r}",
        )

    min_episode_frames = dataset.get("min_episode_frames")
    require(
        not isinstance(min_episode_frames, bool)
        and isinstance(min_episode_frames, int)
        and min_episode_frames >= FORMAL_MIN_EPISODE_FRAMES,
        f"dataset.min_episode_frames must be >= {FORMAL_MIN_EPISODE_FRAMES}",
    )
    require(
        dataset.get("require_single_task") is True,
        "dataset.require_single_task must be true",
    )
    forbidden_tasks = {
        str(task).strip().casefold() for task in dataset.get("forbidden_tasks", [])
    }
    require("demo" in forbidden_tasks, "dataset.forbidden_tasks must include 'demo'")
    required_metadata = {
        str(field).strip() for field in dataset.get("required_episode_metadata", [])
    }
    require(
        "split_group_id" in required_metadata,
        "dataset.required_episode_metadata must include 'split_group_id'",
    )
    require(
        dataset.get("split", {}).get("group_key") == "split_group_id",
        "dataset.split.group_key must equal 'split_group_id'",
    )
    provenance_fields = {
        str(field).strip() for field in dataset.get("required_provenance_fields", [])
    }
    require(
        FORMAL_REQUIRED_PROVENANCE_FIELDS.issubset(provenance_fields),
        "dataset.required_provenance_fields must include robot, recorder_commit, "
        "action_adapter, and calibration_id",
    )

    timestamp_config = dataset["timestamps"]
    max_skew = float(timestamp_config["max_acquisition_skew_s"])
    require(
        math.isclose(
            max_skew,
            FORMAL_MAX_ACQUISITION_SKEW_S,
            rel_tol=0.0,
            abs_tol=1.0e-12,
        ),
        "dataset.timestamps.max_acquisition_skew_s must equal 0.050",
    )
    require(
        timestamp_config.get("require_observe_before_action") is True,
        "dataset.timestamps.require_observe_before_action must be true",
    )

    identity_threshold = float(dataset["max_state_action_identity_fraction"])
    require(
        identity_threshold <= FORMAL_MAX_STATE_ACTION_IDENTITY_FRACTION,
        "dataset.max_state_action_identity_fraction must be <= 0.98",
    )
    identity_tolerance = float(dataset["identity_tolerance"])
    require(
        math.isfinite(identity_tolerance)
        and identity_tolerance >= FORMAL_IDENTITY_TOLERANCE,
        "dataset.identity_tolerance must be >= 1e-7",
    )
    min_action_std = float(dataset["min_action_std"])
    require(
        math.isfinite(min_action_std) and min_action_std >= FORMAL_MIN_ACTION_STD,
        "dataset.min_action_std must be >= 1e-5",
    )
    require(
        dataset.get("fixed_action_dimensions") == FORMAL_FIXED_ACTION_DIMENSIONS,
        "dataset.fixed_action_dimensions must equal [3] for Piper's locked q4",
    )
    require(
        dataset.get("cache", {}).get("verify_source_on_load") is True,
        "dataset.cache.verify_source_on_load must be true",
    )

    quality = dataset["video_quality"]
    require(quality.get("enabled") is True, "dataset.video_quality.enabled must be true")
    require(
        quality.get("frame_stride") == FORMAL_VIDEO_QUALITY["frame_stride"],
        "dataset.video_quality.frame_stride must equal 1",
    )
    for key in (
        "black_mean_threshold",
        "black_std_threshold",
        "frozen_difference_threshold",
    ):
        require(
            float(quality[key]) >= float(FORMAL_VIDEO_QUALITY[key]),
            f"dataset.video_quality.{key} must be >= {FORMAL_VIDEO_QUALITY[key]!r}",
        )
    for key in ("max_black_frame_fraction", "max_frozen_frame_fraction"):
        require(
            float(quality[key]) <= float(FORMAL_VIDEO_QUALITY[key]),
            f"dataset.video_quality.{key} must be <= {FORMAL_VIDEO_QUALITY[key]!r}",
        )
    max_frozen_run = quality["max_frozen_run_frames"]
    require(
        type(max_frozen_run) is int
        and max_frozen_run <= int(FORMAL_VIDEO_QUALITY["max_frozen_run_frames"]),
        "dataset.video_quality.max_frozen_run_frames must be <= 4",
    )

    if violations:
        details = "\n".join(f"- {message}" for message in violations)
        raise ConfigError(
            f"configuration does not satisfy formal profile {FORMAL_PROFILE_NAME!r}:\n{details}"
        )


def load_config(
    path: str | Path | None = None,
    *,
    dataset_root: str | Path | None = None,
    artifacts_root: str | Path | None = None,
    require_dataset: bool = True,
    formal: bool = False,
) -> dict[str, Any]:
    if path is None:
        loaded: dict[str, Any] = {}
        base_dir = Path.cwd()
        config_path: Path | None = None
    else:
        config_path = Path(path).resolve()
        with config_path.open("r", encoding="utf-8") as stream:
            parsed = yaml.safe_load(stream) or {}
        if not isinstance(parsed, dict):
            raise ConfigError("configuration file must contain a mapping")
        loaded = parsed
        base_dir = config_path.parent

    config = _deep_merge(DEFAULTS, loaded)
    if dataset_root is not None:
        config["dataset"]["root"] = str(dataset_root)
    config["dataset"]["root"] = _resolve_path(config["dataset"].get("root"), base_dir)
    if artifacts_root is not None:
        config["paths"]["cache_dir"] = str(Path(artifacts_root).resolve() / "cache")
        config["paths"]["runs_dir"] = str(Path(artifacts_root).resolve() / "runs")
    else:
        config["paths"]["cache_dir"] = _resolve_path(config["paths"].get("cache_dir"), base_dir)
        config["paths"]["runs_dir"] = _resolve_path(config["paths"].get("runs_dir"), base_dir)
    if config_path is not None:
        config["_config_path"] = str(config_path)
    if formal:
        validate_formal_config(config, require_dataset=require_dataset)
    else:
        validate_config(config, require_dataset=require_dataset)
    return config


def config_fingerprint(config: dict[str, Any]) -> str:
    relevant = copy.deepcopy(config)
    relevant.pop("_config_path", None)
    relevant.pop("paths", None)
    relevant["dataset"].pop("root", None)
    relevant["dataset"]["cache"].pop("overwrite", None)
    relevant["dataset"]["cache"].pop("verify_source_on_load", None)
    # Round-trip through JSON rejects hidden non-serializable runtime values.
    json.loads(json.dumps(relevant, ensure_ascii=False, allow_nan=False))
    return object_sha256(relevant)


def save_resolved_config(config: dict[str, Any], path: str | Path) -> None:
    """Atomically persist the exact resolved configuration used by a run."""

    from .common import atomic_write_bytes

    serializable = copy.deepcopy(config)
    payload = yaml.safe_dump(
        serializable,
        allow_unicode=True,
        sort_keys=True,
    ).encode("utf-8")
    atomic_write_bytes(path, payload)
