from __future__ import annotations

from typing import Any

import cv2
import h5py
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from .cache import load_cache_metadata

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)


def decode_cached_image(value: np.ndarray) -> np.ndarray:
    """Decode one cached RGB frame from either JPEG-vlen or raw HWC storage."""

    array = np.asarray(value)
    if array.ndim == 1:
        if array.dtype != np.uint8:
            raise ValueError(f"cached JPEG byte array must be uint8, got {array.dtype}")
        bgr = cv2.imdecode(array.astype(np.uint8, copy=False), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError("failed to decode cached JPEG frame")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if array.ndim == 3 and array.shape[-1] == 3:
        if array.dtype != np.uint8:
            raise ValueError(f"cached raw RGB frame must be uint8, got {array.dtype}")
        return array
    raise ValueError(f"cached image must be JPEG bytes or HxWx3 uint8, got {array.shape}")


def _image_dataset(handle: h5py.File, logical_name: str) -> h5py.Dataset:
    key = f"observation.image.{logical_name}"
    if key in handle:
        return handle[key]
    # Backward-compatible internal layout for early development caches.
    group = "tactile" if logical_name.startswith("tac") else "visual"
    fallback = f"images/{group}/{logical_name}"
    if fallback in handle:
        return handle[fallback]
    raise KeyError(f"cache is missing image stream {key!r}")


def _state_dataset(handle: h5py.File) -> h5py.Dataset:
    if "observation.state" in handle:
        return handle["observation.state"]
    if "qpos" in handle:
        return handle["qpos"]
    raise KeyError("cache is missing observation.state")


def _to_tensor(images: list[np.ndarray]) -> torch.Tensor:
    if not images:
        return torch.empty(0, dtype=torch.float32)
    shapes = {tuple(image.shape) for image in images}
    if len(shapes) != 1:
        raise ValueError(f"cached image streams must have one common shape, got {sorted(shapes)}")
    array = np.stack(images, axis=0)
    return torch.from_numpy(array.copy()).permute(0, 3, 1, 2)


def _normalization_vector(
    stats: dict[str, Any],
    key: str,
    expected_dim: int,
    *,
    positive: bool = False,
) -> np.ndarray:
    if key not in stats:
        raise ValueError(f"normalization statistics are missing {key!r}")
    value = np.asarray(stats[key], dtype=np.float32)
    if value.shape != (expected_dim,):
        raise ValueError(
            f"normalization statistic {key!r} must have shape ({expected_dim},), got {value.shape}"
        )
    if not np.isfinite(value).all():
        raise ValueError(f"normalization statistic {key!r} contains non-finite values")
    if positive and np.any(value <= 0):
        raise ValueError(f"normalization statistic {key!r} must be strictly positive")
    return value


class _TacOImageTransform:
    def __init__(self, config: dict[str, Any], *, training: bool, modality: str):
        if modality not in {"visual", "tactile"}:
            raise ValueError(f"unknown image modality {modality!r}")
        augmentation = dict(config["training"].get("augmentation", {}))
        modality_augmentation = augmentation.pop(modality, {})
        if modality_augmentation:
            augmentation.update(modality_augmentation)
        self.enabled = training and bool(augmentation.get("enabled", True))
        image_size = config["model"].get(f"{modality}_image_size") or config["model"].get(
            "image_size"
        )
        self.image_size = tuple(int(value) for value in image_size) if image_size else None
        crop_scale = float(augmentation.get("crop_scale", 0.95))
        rotation_degrees = float(augmentation.get("rotation_degrees", 5.0))
        jitter = float(augmentation.get("color_jitter", 0.3))
        transforms: list[torch.nn.Module] = []
        if self.image_size is not None:
            if self.enabled:
                transforms.append(
                    v2.RandomResizedCrop(
                        self.image_size,
                        scale=(max(0.01, crop_scale * crop_scale), 1.0),
                        ratio=(0.95, 1.05),
                        antialias=True,
                    )
                )
            else:
                transforms.append(v2.Resize(self.image_size, antialias=True))
        if self.enabled and rotation_degrees > 0:
            transforms.append(v2.RandomRotation(rotation_degrees))
        if self.enabled and jitter > 0:
            transforms.append(v2.ColorJitter(jitter, jitter, jitter, 0.0))
        self.transform = v2.Compose(transforms)

    def __call__(self, images: torch.Tensor) -> torch.Tensor:
        if images.numel() == 0:
            return images
        images = self.transform(images)
        images = images.to(torch.float32).div_(255.0)
        return (images - IMAGENET_MEAN) / IMAGENET_STD


class TacOFrameDataset(Dataset):
    """Finite episode-frame view over the audited TacO HDF5 cache.

    Every item contains the current observation and a padded future action chunk.
    Episode membership and normalization are loaded from the prepared cache, so
    validation and test data never fit their own statistics.
    """

    def __init__(
        self,
        config: dict[str, Any],
        split_name: str,
        *,
        include_tactile: bool,
        normalization_stats: dict[str, Any] | None = None,
        augment: bool | None = None,
    ):
        if split_name not in {"train", "val", "test"}:
            raise ValueError(f"unknown split {split_name!r}")
        self.config = config
        self.split_name = split_name
        self.cache_dir, self.manifest, split, prepared_stats = load_cache_metadata(config)
        self.stats = normalization_stats if normalization_stats is not None else prepared_stats
        self.episode_ids = [int(value) for value in split[split_name]]
        if not self.episode_ids:
            raise ValueError(f"{split_name} split is empty")
        self.include_tactile = include_tactile
        self.chunk_size = int(config["model"]["chunk_size"])
        self.action_offset = int(config["dataset"].get("action_offset_steps", 0))
        self.visual_names = list(config["dataset"]["visual_streams"].keys())
        self.tactile_names = list(config["dataset"]["tactile_streams"].keys())
        if self.visual_names != ["cam0", "cam1"]:
            raise ValueError("Paper1 TacO cache must expose visual streams in cam0, cam1 order")
        if self.tactile_names != ["tac0", "tac1"]:
            raise ValueError("Paper1 TacO cache must expose tactile streams in tac0, tac1 order")
        state_dim = len(config["dataset"]["state_indices"])
        action_dim = len(config["dataset"]["action_indices"])
        if state_dim != action_dim:
            raise ValueError("TacO joint-position policy requires equal state and action dimensions")
        self.state_mean = _normalization_vector(self.stats, "state_mean", state_dim)
        self.state_std = _normalization_vector(
            self.stats,
            "state_std",
            state_dim,
            positive=True,
        )
        self.action_mean = _normalization_vector(self.stats, "action_mean", action_dim)
        self.action_std = _normalization_vector(
            self.stats,
            "action_std",
            action_dim,
            positive=True,
        )
        if augment is None:
            augment = split_name == "train"
        self.visual_transform = _TacOImageTransform(
            config, training=bool(augment), modality="visual"
        )
        self.tactile_transform = _TacOImageTransform(
            config, training=bool(augment), modality="tactile"
        )
        self.samples: list[tuple[int, int]] = []
        for episode_id in self.episode_ids:
            path = self.cache_dir / f"episode_{episode_id:06d}.h5"
            with h5py.File(path, "r") as handle:
                length = len(_state_dataset(handle))
            self.samples.extend((episode_id, timestep) for timestep in range(length))
        if not self.samples:
            raise ValueError(f"{split_name} split contains no frames")

    @property
    def state_dim(self) -> int:
        return int(self.state_mean.size)

    @property
    def action_dim(self) -> int:
        return int(self.action_mean.size)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        episode_id, timestep = self.samples[index]
        path = self.cache_dir / f"episode_{episode_id:06d}.h5"
        with h5py.File(path, "r") as handle:
            state_dataset = _state_dataset(handle)
            raw_state = state_dataset[timestep].astype(np.float32)
            state = (raw_state - self.state_mean) / self.state_std

            raw_visual = [
                decode_cached_image(_image_dataset(handle, name)[timestep]) for name in self.visual_names
            ]
            raw_tactile: list[np.ndarray] = []
            if self.include_tactile:
                raw_tactile = [
                    decode_cached_image(_image_dataset(handle, name)[timestep]) for name in self.tactile_names
                ]

            visual = self.visual_transform(_to_tensor(raw_visual))
            tactile = (
                self.tactile_transform(_to_tensor(raw_tactile))
                if self.include_tactile
                else visual.new_empty((0, *visual.shape[1:]))
            )

            action_start = timestep + self.action_offset
            action_end = min(len(handle["action"]), action_start + self.chunk_size)
            if action_start < 0 or action_start >= len(handle["action"]):
                raw_actions = np.empty((0, self.action_dim), dtype=np.float32)
            else:
                raw_actions = handle["action"][action_start:action_end].astype(np.float32)
            normalized = (raw_actions - self.action_mean) / self.action_std
            actions = np.zeros((self.chunk_size, self.action_dim), dtype=np.float32)
            valid_count = len(normalized)
            actions[:valid_count] = normalized
            padding = np.ones(self.chunk_size, dtype=bool)
            padding[:valid_count] = False

        return {
            "visual": visual,
            "tactile": tactile,
            "state": torch.from_numpy(state),
            "actions": torch.from_numpy(actions),
            "action_is_pad": torch.from_numpy(padding),
            "episode_id": torch.tensor(episode_id, dtype=torch.int64),
            "timestep": torch.tensor(timestep, dtype=torch.int64),
        }
