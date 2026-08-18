from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import tempfile
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from .cache import load_cache_metadata
from .common import (
    environment_snapshot,
    package_code_fingerprint,
    seed_everything,
    seed_worker,
    write_json,
)
from .config import config_fingerprint, save_resolved_config
from .datasets import TacOFrameDataset
from .models import build_policy, optimizer_parameter_groups, policy_loss

CHECKPOINT_KIND = "paper1_taco_act_v1"
TRAINING_PROGRESS_KIND = "paper1_taco_training_progress_v1"
DATA_ORDER_KIND = "paper1_taco_stateless_batch_order_v1"
RESUME_CONTRACT_KIND = "paper1_taco_resume_contract_v1"
SELECTION_METRIC = "validation_prior_action_l1"
SELECTION_SCOPE = "full_validation_split"


def _json_hash(payload: Any) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _training_contract(config: dict[str, Any]) -> dict[str, Any]:
    training = config["training"]
    return {
        "seed": int(training["seed"]),
        "steps": int(training["steps"]),
        "batch_size": int(training["batch_size"]),
        "gradient_accumulation_steps": int(training["gradient_accumulation_steps"]),
        "learning_rate": float(training["learning_rate"]),
        "backbone_learning_rate": float(training["backbone_learning_rate"]),
        "tactile_backbone_learning_rate": float(training["tactile_backbone_learning_rate"]),
        "weight_decay": float(training["weight_decay"]),
        "loss": str(training["loss"]),
        "chunk_size": int(config["model"]["chunk_size"]),
        "kl_weight": float(config["model"]["kl_weight"]),
    }


def _training_progress(
    config: dict[str, Any],
    *,
    effective_total_steps: int,
    completed_steps: int,
) -> dict[str, Any]:
    configured_steps = int(config["training"]["steps"])
    truncated = effective_total_steps < configured_steps
    complete = not truncated and completed_steps == configured_steps
    return {
        "kind": TRAINING_PROGRESS_KIND,
        "configured_steps": configured_steps,
        "effective_total_steps": int(effective_total_steps),
        "completed_steps": int(completed_steps),
        "truncated_debug_run": truncated,
        "run_complete": complete,
    }


def _validated_training_progress(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise TypeError("checkpoint training_progress must be a mapping")
    if value.get("kind") != TRAINING_PROGRESS_KIND:
        raise ValueError(
            f"checkpoint training_progress kind must be {TRAINING_PROGRESS_KIND!r}"
        )
    integer_fields = ("configured_steps", "effective_total_steps", "completed_steps")
    for key in integer_fields:
        field = value.get(key)
        if isinstance(field, bool) or not isinstance(field, int) or field <= 0:
            raise ValueError(f"checkpoint training_progress.{key} must be a positive integer")
    configured = int(value["configured_steps"])
    effective = int(value["effective_total_steps"])
    completed = int(value["completed_steps"])
    if effective > configured:
        raise ValueError("checkpoint effective_total_steps exceeds configured_steps")
    if completed > effective:
        raise ValueError("checkpoint completed_steps exceeds effective_total_steps")
    expected_truncated = effective < configured
    expected_complete = not expected_truncated and completed == configured
    if value.get("truncated_debug_run") is not expected_truncated:
        raise ValueError("checkpoint truncated_debug_run is inconsistent with its step horizon")
    if value.get("run_complete") is not expected_complete:
        raise ValueError("checkpoint run_complete is inconsistent with its completed steps")
    return copy.deepcopy(value)


def _validate_sha256(value: Any, *, name: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"checkpoint {name} must be a 64-character SHA-256 digest")
    try:
        int(value, 16)
    except ValueError as exc:
        raise ValueError(f"checkpoint {name} is not hexadecimal") from exc
    return value.lower()


def _checkpoint_identity(
    config: dict[str, Any],
    cache_manifest: dict[str, Any],
    split_manifest: dict[str, Any],
    normalization_stats: dict[str, Any],
    *,
    training_code_sha256: str | None = None,
    training_progress: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if training_code_sha256 is None:
        training_code_sha256 = package_code_fingerprint()
    training_code_sha256 = _validate_sha256(
        training_code_sha256,
        name="training_code_sha256",
    )
    if training_progress is None:
        configured_steps = int(config["training"]["steps"])
        training_progress = _training_progress(
            config,
            effective_total_steps=configured_steps,
            completed_steps=configured_steps,
        )
    training_progress = _validated_training_progress(training_progress)
    return {
        "config_fingerprint": config_fingerprint(config),
        "cache_manifest_hash": _json_hash(cache_manifest),
        "split_manifest_hash": _json_hash(split_manifest),
        "normalization_stats_hash": _json_hash(normalization_stats),
        "source_dataset": cache_manifest.get("source_dataset"),
        "source_content_sha256": cache_manifest.get("source_content_sha256"),
        "training_contract": _training_contract(config),
        "training_code_sha256": training_code_sha256,
        "training_progress": training_progress,
    }


def _identity_without_progress(identity: dict[str, Any]) -> dict[str, Any]:
    comparable = copy.deepcopy(identity)
    comparable.pop("training_progress", None)
    return comparable


def _checkpoint_config_for_loading(checkpoint: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(checkpoint["config"])
    # Loading a self-contained checkpoint must never download ImageNet weights.
    config["model"]["imagenet_visual_init"] = False
    config["model"]["imagenet_tactile_init"] = False
    return config


def _atomic_torch_save(value: Any, destination: str | Path) -> None:
    """Write a checkpoint without exposing a partially written target file."""

    path = Path(destination)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(value, temporary)
        with temporary.open("rb") as stream:
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def _load_checkpoint_payload(
    checkpoint_path: str | Path,
    map_location: torch.device,
) -> dict[str, Any]:
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"checkpoint {path} must contain a mapping")
    if checkpoint.get("kind") != CHECKPOINT_KIND:
        raise ValueError(
            f"checkpoint {path} has kind={checkpoint.get('kind')!r}; expected {CHECKPOINT_KIND!r}"
        )
    variant = checkpoint.get("variant")
    if variant not in {"B0", "B1"}:
        raise ValueError(f"checkpoint has invalid variant {variant!r}")
    required = {
        "model",
        "config",
        "cache_manifest",
        "split_manifest",
        "normalization_stats",
        "identity",
        "step",
        "selection_metric",
        "selection_scope",
        "best_validation_prior_action_l1",
        "training_code_sha256",
        "training_progress",
    }
    missing = sorted(required.difference(checkpoint))
    if missing:
        raise ValueError(f"checkpoint is not self-contained; missing {missing}")
    training_code_sha256 = _validate_sha256(
        checkpoint["training_code_sha256"],
        name="training_code_sha256",
    )
    progress = _validated_training_progress(checkpoint["training_progress"])
    if int(progress["configured_steps"]) != int(checkpoint["config"]["training"]["steps"]):
        raise ValueError("checkpoint training_progress does not match embedded training.steps")
    reconstructed_identity = _checkpoint_identity(
        checkpoint["config"],
        checkpoint["cache_manifest"],
        checkpoint["split_manifest"],
        checkpoint["normalization_stats"],
        training_code_sha256=training_code_sha256,
        training_progress=progress,
    )
    if reconstructed_identity != checkpoint["identity"]:
        raise RuntimeError("checkpoint embedded config/data do not match its recorded identity")
    if isinstance(checkpoint["step"], bool) or int(checkpoint["step"]) <= 0:
        raise ValueError("checkpoint step must be a positive integer")
    if int(checkpoint["step"]) > int(progress["completed_steps"]):
        raise ValueError("checkpoint model step exceeds the recorded completed training steps")
    if checkpoint["selection_metric"] != SELECTION_METRIC:
        raise ValueError(f"checkpoint selection_metric must be {SELECTION_METRIC!r}")
    if checkpoint["selection_scope"] != SELECTION_SCOPE:
        raise ValueError(f"checkpoint selection_scope must be {SELECTION_SCOPE!r}")
    best_prior_action_l1 = checkpoint["best_validation_prior_action_l1"]
    if isinstance(best_prior_action_l1, bool):
        raise TypeError("checkpoint best_validation_prior_action_l1 must be numeric")
    try:
        best_prior_action_l1 = float(best_prior_action_l1)
    except (TypeError, ValueError) as error:
        raise TypeError(
            "checkpoint best_validation_prior_action_l1 must be numeric"
        ) from error
    if best_prior_action_l1 < 0.0 or math.isnan(best_prior_action_l1):
        raise ValueError(
            "checkpoint best_validation_prior_action_l1 must be non-negative or +inf"
        )
    return checkpoint


def load_policy_checkpoint(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    checkpoint = _load_checkpoint_payload(checkpoint_path, device)
    variant = checkpoint["variant"]
    model = build_policy(_checkpoint_config_for_loading(checkpoint), variant).to(device)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, checkpoint


def _validate_current_data_contract(config: dict[str, Any], checkpoint: dict[str, Any]) -> None:
    _, cache_manifest, split_manifest, normalization_stats = load_cache_metadata(config)
    current = _checkpoint_identity(
        config,
        cache_manifest,
        split_manifest,
        normalization_stats,
        training_code_sha256=checkpoint["training_code_sha256"],
        training_progress=checkpoint["training_progress"],
    )
    recorded = checkpoint["identity"]
    mismatches = [key for key in current if current[key] != recorded.get(key)]
    if mismatches:
        raise RuntimeError(
            "checkpoint does not belong to the current dataset/config: " + ", ".join(sorted(mismatches))
        )


def _validate_formal_evaluation_contract(checkpoint: dict[str, Any]) -> None:
    progress = _validated_training_progress(checkpoint["training_progress"])
    if bool(progress["truncated_debug_run"]) or not bool(progress["run_complete"]):
        raise RuntimeError(
            "formal evaluation requires a complete training run; this checkpoint is incomplete "
            "or was produced by truncated --max-steps debugging"
        )
    if not math.isfinite(float(checkpoint["best_validation_prior_action_l1"])):
        raise RuntimeError(
            "formal evaluation requires a finite full-split prior validation metric"
        )
    recorded_code = _validate_sha256(
        checkpoint["training_code_sha256"],
        name="training_code_sha256",
    )
    current_code = package_code_fingerprint()
    if recorded_code != current_code:
        raise RuntimeError(
            "checkpoint training code differs from the current evaluation package: "
            f"recorded={recorded_code}, current={current_code}"
        )


def _validate_evaluation_contract(
    config: dict[str, Any],
    checkpoint: dict[str, Any],
) -> bool:
    """Validate an evaluation and return whether it is debug-only.

    A sample-debug run may deliberately use ``--max-steps`` to exercise the
    complete data/model path.  It still has to be internally well formed and
    come from the exact package code being used for evaluation, but it is not
    required to satisfy the completed-training gate reserved for formal
    evidence.
    """

    configured_debug = bool(config["dataset"].get("sample_debug_mode", False))
    checkpoint_debug = bool(
        checkpoint["config"]["dataset"].get("sample_debug_mode", False)
    )
    sample_debug_mode = configured_debug and checkpoint_debug
    if not sample_debug_mode:
        _validate_formal_evaluation_contract(checkpoint)
        return False

    _validated_training_progress(checkpoint["training_progress"])
    recorded_code = _validate_sha256(
        checkpoint["training_code_sha256"],
        name="training_code_sha256",
    )
    current_code = package_code_fingerprint()
    if recorded_code != current_code:
        raise RuntimeError(
            "checkpoint training code differs from the current evaluation package: "
            f"recorded={recorded_code}, current={current_code}"
        )
    return True


class _ResumableBatchSampler(Sampler[list[int]]):
    """Infinite, stateless epoch permutations addressable by batch cursor."""

    def __init__(self, dataset_size: int, batch_size: int, seed: int, start_batch: int = 0):
        if dataset_size <= 0 or batch_size <= 0 or start_batch < 0:
            raise ValueError("invalid resumable batch sampler dimensions")
        self.dataset_size = int(dataset_size)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.start_batch = int(start_batch)
        self.batches_per_epoch = math.ceil(self.dataset_size / self.batch_size)

    def _permutation(self, epoch: int) -> list[int]:
        generator = torch.Generator()
        # A large odd stride avoids adjacent epochs sharing nearby RNG seeds.
        epoch_seed = (self.seed + epoch * 0x9E3779B97F4A7C15) % (2**63 - 1)
        generator.manual_seed(epoch_seed)
        return torch.randperm(self.dataset_size, generator=generator).tolist()

    def __iter__(self):
        cursor = self.start_batch
        while True:
            epoch, batch_in_epoch = divmod(cursor, self.batches_per_epoch)
            permutation = self._permutation(epoch)
            for local_batch in range(batch_in_epoch, self.batches_per_epoch):
                start = local_batch * self.batch_size
                yield permutation[start : start + self.batch_size]
                cursor += 1
            batch_in_epoch = 0

    def __len__(self) -> int:
        # The training loop, not the sampler, defines termination.
        return 2**31 - 1


def _data_order_contract(config: dict[str, Any], *, batches_consumed: int) -> dict[str, Any]:
    return {
        "kind": DATA_ORDER_KIND,
        "seed": int(config["training"]["seed"]),
        "batch_size": int(config["training"]["batch_size"]),
        "batches_consumed": int(batches_consumed),
    }


def _validate_data_order_contract(value: Any, config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(value, dict) or value.get("kind") != DATA_ORDER_KIND:
        raise ValueError(f"checkpoint data_order must use kind {DATA_ORDER_KIND!r}")
    expected = {
        "seed": int(config["training"]["seed"]),
        "batch_size": int(config["training"]["batch_size"]),
    }
    for key, expected_value in expected.items():
        if value.get(key) != expected_value:
            raise RuntimeError(f"checkpoint data_order.{key} does not match current training config")
    consumed = value.get("batches_consumed")
    if isinstance(consumed, bool) or not isinstance(consumed, int) or consumed < 0:
        raise ValueError("checkpoint data_order.batches_consumed must be a non-negative integer")
    return copy.deepcopy(value)


def _resume_contract(config: dict[str, Any]) -> dict[str, Any]:
    workers = int(config["training"]["num_workers"])
    return {
        "kind": RESUME_CONTRACT_KIND,
        "model_optimizer_scheduler_scaler_rng_restored": True,
        "sample_index_order_restored": True,
        "bit_exact": False,
        "limitation": (
            "CUDA/kernel nondeterminism may remain."
            if workers == 0
            else "DataLoader worker prefetch and augmentation RNG state are not bit-exact when num_workers > 0."
        ),
    }


def _capture_rng_state() -> dict[str, Any]:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def _restore_rng_state(value: Any) -> None:
    if not isinstance(value, dict):
        raise TypeError("checkpoint rng_state must be a mapping")
    required = {"python", "numpy", "torch_cpu", "torch_cuda"}
    missing = sorted(required.difference(value))
    if missing:
        raise ValueError(f"checkpoint rng_state is missing {missing}")
    random.setstate(value["python"])
    np.random.set_state(value["numpy"])
    torch.set_rng_state(value["torch_cpu"].cpu())
    cuda_states = value["torch_cuda"]
    if cuda_states:
        if not torch.cuda.is_available():
            raise RuntimeError("checkpoint contains CUDA RNG state but CUDA is unavailable")
        if len(cuda_states) != torch.cuda.device_count():
            raise RuntimeError("checkpoint CUDA RNG state does not match current device count")
        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])


def _loader(
    dataset: TacOFrameDataset,
    config: dict[str, Any],
    device: torch.device,
    *,
    shuffle: bool,
) -> DataLoader:
    workers = int(config["training"]["num_workers"])
    generator = torch.Generator().manual_seed(int(config["training"]["seed"]))
    return DataLoader(
        dataset,
        batch_size=int(config["training"]["batch_size"]),
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=generator,
        persistent_workers=workers > 0,
    )


def _training_loader(
    dataset: TacOFrameDataset,
    config: dict[str, Any],
    device: torch.device,
    *,
    start_batch: int,
) -> DataLoader:
    workers = int(config["training"]["num_workers"])
    seed = int(config["training"]["seed"])
    sampler = _ResumableBatchSampler(
        len(dataset),
        int(config["training"]["batch_size"]),
        seed,
        start_batch=start_batch,
    )
    worker_generator = torch.Generator().manual_seed(seed + 1_000_003)
    return DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=worker_generator,
        persistent_workers=workers > 0,
    )


def _next_batch(loader: DataLoader, iterator: Iterator[dict[str, torch.Tensor]]) -> tuple[dict[str, torch.Tensor], Iterator]:
    try:
        return next(iterator), iterator
    except StopIteration:
        iterator = iter(loader)
        return next(iterator), iterator


def _move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


@torch.no_grad()
def _validation_loss(
    model: torch.nn.Module,
    loader: DataLoader,
    config: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """Measure deployment-mode action error without exposing validation targets.

    ACT's CVAE posterior consumes the target action chunk during training.  Model
    selection must instead use the same zero-latent prior path as evaluation and
    deployment, so actions and padding are used only after the forward pass to
    compute a masked metric.
    """

    model.eval()
    absolute_error_sum = torch.zeros((), device=device, dtype=torch.float64)
    valid_element_count = torch.zeros((), device=device, dtype=torch.int64)
    variant = model.variant
    amp = bool(config["runtime"]["amp"]) and device.type == "cuda"
    for batch in loader:
        batch = _move_batch(batch, device)
        tactile = batch["tactile"] if variant == "B1" else None
        with torch.autocast(device_type=device.type, enabled=amp):
            prediction, mean, log_variance = model(
                batch["visual"], tactile, batch["state"]
            )
        if mean is not None or log_variance is not None:
            raise RuntimeError("prior validation unexpectedly returned posterior statistics")
        if prediction.shape != batch["actions"].shape:
            raise RuntimeError(
                "prior validation prediction/target shape mismatch: "
                f"{tuple(prediction.shape)} != {tuple(batch['actions'].shape)}"
            )
        valid = (~batch["action_is_pad"]).unsqueeze(-1).expand_as(prediction)
        absolute_error_sum += torch.abs(prediction - batch["actions"])[valid].double().sum()
        valid_element_count += valid.sum()
    if not bool(valid_element_count):
        raise RuntimeError("validation loader produced no valid action targets")
    return {
        "prior_action_l1": float(
            (absolute_error_sum / valid_element_count).detach().cpu()
        )
    }


def _make_scheduler(optimizer: torch.optim.Optimizer, total_steps: int) -> torch.optim.lr_scheduler.LRScheduler:
    if total_steps < 2:
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    max_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=max_lrs,
        total_steps=total_steps,
        pct_start=0.1,
        anneal_strategy="cos",
    )


def _require_finite_metrics(metrics: dict[str, float], *, context: str) -> None:
    invalid = {key: value for key, value in metrics.items() if not math.isfinite(float(value))}
    if invalid:
        raise FloatingPointError(f"{context} produced non-finite metrics: {invalid}")


def _finalize_best_checkpoint(
    best_path: Path,
    *,
    variant: str,
    training_code_sha256: str,
    final_progress: dict[str, Any],
    final_data_order: dict[str, Any],
    final_rng_state: dict[str, Any],
    final_scaler_state: dict[str, Any],
    resume_contract: dict[str, Any],
    expected_identity: dict[str, Any],
) -> None:
    """Attach completed-run evidence to the selected best model weights."""

    best = _load_checkpoint_payload(best_path, torch.device("cpu"))
    if best["variant"] != variant:
        raise RuntimeError("best.pt variant changed before run finalization")
    if _identity_without_progress(best["identity"]) != _identity_without_progress(
        expected_identity
    ):
        raise RuntimeError("best.pt does not belong to the run being finalized")
    best["training_code_sha256"] = training_code_sha256
    best["training_progress"] = copy.deepcopy(final_progress)
    best["data_order"] = copy.deepcopy(final_data_order)
    best["rng_state"] = copy.deepcopy(final_rng_state)
    best["scaler"] = copy.deepcopy(final_scaler_state)
    best["resume_contract"] = copy.deepcopy(resume_contract)
    best["identity"] = _checkpoint_identity(
        best["config"],
        best["cache_manifest"],
        best["split_manifest"],
        best["normalization_stats"],
        training_code_sha256=training_code_sha256,
        training_progress=final_progress,
    )
    _atomic_torch_save(best, best_path)


def run_policy_training(
    config: dict[str, Any],
    *,
    variant: str,
    device: torch.device,
    max_steps: int | None = None,
    resume: str | Path | None = None,
) -> Path:
    variant = variant.upper()
    if variant not in {"B0", "B1"}:
        raise ValueError(f"variant must be B0 or B1, got {variant!r}")
    if resume is not None and max_steps is not None:
        raise ValueError("--resume and --max-steps cannot be combined")
    seed = int(config["training"]["seed"])
    seed_everything(seed)
    training_code_sha256 = package_code_fingerprint()
    output_name = config["training"]["output_names"][variant]
    runs_dir = Path(config["paths"]["runs_dir"]).resolve()
    output_dir = (runs_dir / output_name).resolve()
    try:
        relative_output = output_dir.relative_to(runs_dir)
    except ValueError as exc:
        raise ValueError(
            f"training output path escapes paths.runs_dir: {output_dir}"
        ) from exc
    if len(relative_output.parts) != 1:
        raise ValueError(
            f"training output must be one directory directly below paths.runs_dir: {output_dir}"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    best_path = output_dir / "best.pt"
    last_path = output_dir / "last.pt"
    if resume is None:
        conflicting = [path for path in (metrics_path, best_path, last_path) if path.exists()]
        conflicting.extend(output_dir.glob("step_*.pt"))
        if conflicting:
            names = ", ".join(sorted(path.name for path in conflicting))
            raise FileExistsError(
                f"refusing to mix a fresh {variant} run with existing artifacts in {output_dir}: {names}; "
                "use --resume or a new artifacts root"
            )
    save_resolved_config(config, output_dir / "resolved_config.yaml")
    write_json(output_dir / "environment.json", environment_snapshot())

    _, cache_manifest, split_manifest, normalization_stats = load_cache_metadata(config)
    include_tactile = variant == "B1"
    train_dataset = TacOFrameDataset(config, "train", include_tactile=include_tactile, augment=True)
    val_dataset = TacOFrameDataset(config, "val", include_tactile=include_tactile, augment=False)
    val_loader = _loader(val_dataset, config, device, shuffle=False)

    configured_steps = int(config["training"]["steps"])
    total_steps = min(configured_steps, int(max_steps)) if max_steps is not None else configured_steps
    if total_steps <= 0:
        raise ValueError("training steps must be positive")
    model = build_policy(config, variant).to(device)
    optimizer = torch.optim.AdamW(
        optimizer_parameter_groups(model, config),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )
    scheduler = _make_scheduler(optimizer, total_steps)
    start_step = 0
    best_prior_action_l1 = float("inf")
    accumulation = int(config["training"]["gradient_accumulation_steps"])
    resume_rng_state: dict[str, Any] | None = None
    resume_scaler_state: dict[str, Any] | None = None
    if resume is not None:
        resumed = _load_checkpoint_payload(resume, device)
        if resumed["variant"] != variant:
            raise ValueError("resume checkpoint kind/variant mismatch")
        if resumed["training_code_sha256"] != training_code_sha256:
            raise RuntimeError("resume checkpoint training code differs from the current package")
        expected_resume_identity = _checkpoint_identity(
            config,
            cache_manifest,
            split_manifest,
            normalization_stats,
            training_code_sha256=training_code_sha256,
            training_progress=resumed["training_progress"],
        )
        if resumed["identity"] != expected_resume_identity:
            raise RuntimeError("resume checkpoint dataset/config identity mismatch")
        required_resume_keys = {
            "optimizer",
            "scheduler",
            "selection_metric",
            "selection_scope",
            "best_validation_prior_action_l1",
            "training_progress",
            "data_order",
            "rng_state",
            "scaler",
            "resume_contract",
        }
        missing_resume_keys = sorted(required_resume_keys.difference(resumed))
        if missing_resume_keys:
            raise ValueError(f"checkpoint cannot resume training; missing {missing_resume_keys}")
        progress = _validated_training_progress(resumed["training_progress"])
        if bool(progress.get("truncated_debug_run")):
            raise ValueError("a --max-steps debug checkpoint cannot resume formal training")
        if bool(progress["run_complete"]):
            raise ValueError("resume checkpoint already records a complete training run")
        if int(progress.get("effective_total_steps", -1)) != configured_steps:
            raise RuntimeError("resume checkpoint scheduler horizon does not match training.steps")
        model.load_state_dict(resumed["model"], strict=True)
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        start_step = int(resumed["step"])
        data_order = _validate_data_order_contract(resumed["data_order"], config)
        expected_batches = start_step * accumulation
        if int(data_order["batches_consumed"]) != expected_batches:
            raise RuntimeError(
                "resume checkpoint data-order cursor does not match its optimizer step"
            )
        resume_contract = resumed["resume_contract"]
        if not isinstance(resume_contract, dict) or resume_contract.get("kind") != RESUME_CONTRACT_KIND:
            raise ValueError(f"checkpoint resume_contract must use kind {RESUME_CONTRACT_KIND!r}")
        resume_rng_state = resumed["rng_state"]
        resume_scaler_state = resumed["scaler"]
        if resumed["selection_metric"] != SELECTION_METRIC:
            raise ValueError(
                f"resume checkpoint selection_metric must be {SELECTION_METRIC!r}"
            )
        if resumed["selection_scope"] != SELECTION_SCOPE:
            raise ValueError(
                f"resume checkpoint selection_scope must be {SELECTION_SCOPE!r}"
            )
        best_prior_action_l1 = float(resumed["best_validation_prior_action_l1"])
        if best_prior_action_l1 < 0.0 or math.isnan(best_prior_action_l1):
            raise ValueError(
                "resume checkpoint best_validation_prior_action_l1 must be "
                "non-negative or +inf"
            )
        if start_step >= total_steps:
            raise ValueError(
                f"resume checkpoint is already at step {start_step}, but training ends at {total_steps}"
            )
        if best_path.is_file():
            recorded_best = _load_checkpoint_payload(best_path, torch.device("cpu"))
            if recorded_best["variant"] != variant or _identity_without_progress(
                recorded_best["identity"]
            ) != _identity_without_progress(expected_resume_identity):
                raise RuntimeError("existing best.pt does not belong to the resumed run")
            if (
                float(recorded_best["best_validation_prior_action_l1"])
                != best_prior_action_l1
            ):
                raise RuntimeError(
                    "existing best.pt selection metric does not match the resume checkpoint"
                )
        else:
            # The current model remains usable, but selection restarts because
            # the historical best weights are unavailable in this run folder.
            best_prior_action_l1 = float("inf")

    start_batch = start_step * accumulation
    train_loader = _training_loader(
        train_dataset,
        config,
        device,
        start_batch=start_batch,
    )
    amp = bool(config["runtime"]["amp"]) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if resume_scaler_state is not None:
        scaler.load_state_dict(resume_scaler_state)
    validation_interval = int(config["training"]["validation_interval_steps"])
    save_interval = int(config["training"]["save_interval_steps"])
    iterator = iter(train_loader)
    if resume_rng_state is not None:
        _restore_rng_state(resume_rng_state)
        if int(config["training"]["num_workers"]) > 0:
            warnings.warn(
                "resume restores model RNG and exact sample-index order, but DataLoader worker "
                "augmentation RNG/prefetch is not bit-exact with num_workers > 0",
                stacklevel=2,
            )

    for zero_based_step in tqdm(range(start_step, total_steps), desc=f"train {variant}"):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        train_totals = {"loss": 0.0, "l1": 0.0, "kl": 0.0}
        for _ in range(accumulation):
            batch, iterator = _next_batch(train_loader, iterator)
            batch = _move_batch(batch, device)
            tactile = batch["tactile"] if include_tactile else None
            with torch.autocast(device_type=device.type, enabled=amp):
                prediction, mu, logvar = model(
                    batch["visual"], tactile, batch["state"], batch["actions"], batch["action_is_pad"]
                )
                losses = policy_loss(
                    prediction,
                    batch["actions"],
                    batch["action_is_pad"],
                    mu,
                    logvar,
                    kl_weight=float(config["model"]["kl_weight"]),
                    loss_kind=str(config["training"]["loss"]),
                )
                scaled_loss = losses["loss"] / accumulation
            scaler.scale(scaled_loss).backward()
            for key in train_totals:
                train_totals[key] += float(losses[key].detach().cpu()) / accumulation
        _require_finite_metrics(train_totals, context=f"{variant} step {zero_based_step + 1}")
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["training"]["gradient_clip_norm"]))
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        step = zero_based_step + 1
        should_validate = step == total_steps or step % validation_interval == 0
        val_metrics = _validation_loss(model, val_loader, config, device) if should_validate else None
        if val_metrics is not None:
            _require_finite_metrics(val_metrics, context=f"{variant} validation at step {step}")
        record: dict[str, Any] = {
            "step": step,
            "train": {
                "posterior_elbo": train_totals["loss"],
                "posterior_action_l1": train_totals["l1"],
                "posterior_kl": train_totals["kl"],
            },
            "learning_rates": [float(group["lr"]) for group in optimizer.param_groups],
        }
        if val_metrics is not None:
            record["val"] = val_metrics
            record["checkpoint_selection"] = {
                "metric": SELECTION_METRIC,
                "scope": SELECTION_SCOPE,
                "value": val_metrics["prior_action_l1"],
            }
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")

        progress = _training_progress(
            config,
            effective_total_steps=total_steps,
            completed_steps=step,
        )
        identity = _checkpoint_identity(
            config,
            cache_manifest,
            split_manifest,
            normalization_stats,
            training_code_sha256=training_code_sha256,
            training_progress=progress,
        )
        data_order = _data_order_contract(
            config,
            batches_consumed=step * accumulation,
        )
        rng_state = _capture_rng_state()
        resume_contract = _resume_contract(config)
        state = {
            "kind": CHECKPOINT_KIND,
            "variant": variant,
            "step": step,
            "selection_metric": SELECTION_METRIC,
            "selection_scope": SELECTION_SCOPE,
            "best_validation_prior_action_l1": best_prior_action_l1,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "config": config,
            "cache_manifest": cache_manifest,
            "split_manifest": split_manifest,
            "normalization_stats": normalization_stats,
            "identity": identity,
            "training_code_sha256": training_code_sha256,
            "training_progress": progress,
            "data_order": data_order,
            "rng_state": rng_state,
            "scaler": scaler.state_dict(),
            "resume_contract": resume_contract,
        }
        if (
            val_metrics is not None
            and val_metrics["prior_action_l1"] < best_prior_action_l1
        ):
            best_prior_action_l1 = val_metrics["prior_action_l1"]
            state["best_validation_prior_action_l1"] = best_prior_action_l1
            _atomic_torch_save(state, best_path)
        if step == total_steps or (save_interval > 0 and step % save_interval == 0):
            state["best_validation_prior_action_l1"] = best_prior_action_l1
            _atomic_torch_save(state, last_path)
            if save_interval > 0 and step % save_interval == 0:
                _atomic_torch_save(state, output_dir / f"step_{step:07d}.pt")

    if not best_path.is_file():
        raise RuntimeError(f"training {variant} did not produce best.pt")
    final_progress = _training_progress(
        config,
        effective_total_steps=total_steps,
        completed_steps=total_steps,
    )
    final_identity = _checkpoint_identity(
        config,
        cache_manifest,
        split_manifest,
        normalization_stats,
        training_code_sha256=training_code_sha256,
        training_progress=final_progress,
    )
    final_data_order = _data_order_contract(
        config,
        batches_consumed=total_steps * accumulation,
    )
    final_rng_state = _capture_rng_state()
    final_scaler_state = scaler.state_dict()
    resume_contract = _resume_contract(config)
    if bool(final_progress["run_complete"]):
        _finalize_best_checkpoint(
            best_path,
            variant=variant,
            training_code_sha256=training_code_sha256,
            final_progress=final_progress,
            final_data_order=final_data_order,
            final_rng_state=final_rng_state,
            final_scaler_state=final_scaler_state,
            resume_contract=resume_contract,
            expected_identity=final_identity,
        )
    # Prove that best.pt can reconstruct the complete model without external weights.
    loaded, finalized_checkpoint = load_policy_checkpoint(best_path, torch.device("cpu"))
    del loaded
    write_json(
        output_dir / "summary.json",
        {
            "variant": variant,
            "selection_metric": SELECTION_METRIC,
            "selection_scope": SELECTION_SCOPE,
            "best_validation_prior_action_l1": best_prior_action_l1,
            "checkpoint": str(best_path),
            "training_code_sha256": training_code_sha256,
            "training_progress": finalized_checkpoint["training_progress"],
        },
    )
    return best_path


class _TactileAblationDataset(Dataset):
    """Apply zero or deterministic cross-sample tactile ablation over a full split."""

    def __init__(self, dataset: TacOFrameDataset, mode: str, *, seed: int):
        if mode not in {"zero", "shuffle"}:
            raise ValueError(f"unsupported tactile ablation dataset mode {mode!r}")
        self.dataset = dataset
        self.mode = mode
        self.action_std = dataset.action_std
        self.action_dim = dataset.action_dim
        count = len(dataset)
        self.donor_indices: list[int] | None = None
        if mode == "shuffle" and count > 1:
            generator = torch.Generator().manual_seed(int(seed))
            cycle = torch.randperm(count, generator=generator)
            donors = torch.empty(count, dtype=torch.int64)
            donors[cycle] = torch.roll(cycle, shifts=1)
            self.donor_indices = donors.tolist()

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        sample = self.dataset[index]
        if self.mode == "zero" or self.donor_indices is None:
            sample["tactile"] = torch.zeros_like(sample["tactile"])
        else:
            donor = self.dataset[self.donor_indices[index]]
            sample["tactile"] = donor["tactile"]
        return sample


@torch.no_grad()
def evaluate_checkpoint(
    config: dict[str, Any],
    checkpoint_path: str | Path,
    split_name: str,
    device: torch.device,
    *,
    tactile_mode: str = "normal",
) -> dict[str, Any]:
    model, checkpoint = load_policy_checkpoint(checkpoint_path, device)
    sample_debug_mode = _validate_evaluation_contract(config, checkpoint)
    _validate_current_data_contract(config, checkpoint)
    variant = checkpoint["variant"]
    if variant == "B0" and tactile_mode != "normal":
        raise ValueError("tactile ablations are only valid for B1")
    model.eval()
    base_dataset = TacOFrameDataset(
        config,
        split_name,
        include_tactile=variant == "B1",
        normalization_stats=checkpoint["normalization_stats"],
        augment=False,
    )
    dataset: TacOFrameDataset | _TactileAblationDataset = base_dataset
    if variant == "B1" and tactile_mode != "normal":
        dataset = _TactileAblationDataset(
            base_dataset,
            tactile_mode,
            seed=int(config["training"]["seed"]) + 2_000_003,
        )
    loader = _loader(dataset, config, device, shuffle=False)
    action_std = torch.tensor(dataset.action_std, device=device)
    absolute_error = torch.zeros_like(action_std)
    first_absolute_error = torch.zeros_like(action_std)
    normalized_error = torch.zeros((), device=device)
    valid_frames = torch.zeros((), device=device)
    first_count = torch.zeros((), device=device)
    amp = bool(config["runtime"]["amp"]) and device.type == "cuda"
    for batch in loader:
        batch = _move_batch(batch, device)
        tactile = batch["tactile"] if variant == "B1" else None
        with torch.autocast(device_type=device.type, enabled=amp):
            prediction, _, _ = model(batch["visual"], tactile, batch["state"])
        valid = (~batch["action_is_pad"]).unsqueeze(-1)
        difference = torch.abs(prediction - batch["actions"])
        normalized_error += (difference * valid).sum()
        absolute_error += (difference * action_std * valid).sum(dim=(0, 1))
        valid_frames += valid.sum()
        first_valid = ~batch["action_is_pad"][:, 0]
        if first_valid.any():
            first_absolute_error += (difference[:, 0] * action_std)[first_valid].sum(dim=0)
            first_count += first_valid.sum()
    denominator = valid_frames.clamp_min(1)
    result = {
        "checkpoint": str(Path(checkpoint_path).resolve()),
        "variant": variant,
        "split": split_name,
        "tactile_mode": tactile_mode,
        "effective_device": str(device),
        "amp_enabled": amp,
        "samples": len(dataset),
        "valid_action_frames": int(valid_frames.cpu()),
        "normalized_l1": float((normalized_error / (denominator * dataset.action_dim)).cpu()),
        "action_mae_per_dim": (absolute_error / denominator).cpu().tolist(),
        "first_action_mae_per_dim": (first_absolute_error / first_count.clamp_min(1)).cpu().tolist(),
        "identity": checkpoint["identity"],
        "training_code_sha256": checkpoint["training_code_sha256"],
        "training_progress": checkpoint["training_progress"],
        "sample_debug_mode": sample_debug_mode,
        "evidence_eligible": not sample_debug_mode,
    }
    return result


def compare_checkpoints(
    config: dict[str, Any],
    b0_checkpoint: str | Path,
    b1_checkpoint: str | Path,
    split_name: str,
    device: torch.device,
) -> dict[str, Any]:
    # Validate metadata before allocating either model on the evaluation device.
    b0 = _load_checkpoint_payload(b0_checkpoint, torch.device("cpu"))
    b1 = _load_checkpoint_payload(b1_checkpoint, torch.device("cpu"))
    if b0["variant"] != "B0" or b1["variant"] != "B1":
        raise ValueError("compare requires a B0 checkpoint followed by a B1 checkpoint")
    b0_debug = _validate_evaluation_contract(config, b0)
    b1_debug = _validate_evaluation_contract(config, b1)
    if b0_debug != b1_debug:
        raise RuntimeError("B0/B1 comparison mixes formal and sample-debug checkpoints")
    if b0["identity"] != b1["identity"]:
        differing = sorted(
            key for key in set(b0["identity"]) | set(b1["identity"]) if b0["identity"].get(key) != b1["identity"].get(key)
        )
        raise RuntimeError("B0/B1 comparison is invalid; identities differ in " + ", ".join(differing))
    b0_result = evaluate_checkpoint(config, b0_checkpoint, split_name, device)
    b1_result = evaluate_checkpoint(config, b1_checkpoint, split_name, device)
    b1_zero = evaluate_checkpoint(config, b1_checkpoint, split_name, device, tactile_mode="zero")
    b1_shuffle = evaluate_checkpoint(config, b1_checkpoint, split_name, device, tactile_mode="shuffle")
    return {
        "kind": "paper1_taco_b0_b1_offline_comparison_v1",
        "split": split_name,
        "identity": b0["identity"],
        "sample_debug_mode": b0_debug,
        "evidence_eligible": not b0_debug,
        "B0": b0_result,
        "B1": b1_result,
        "B1_zero_tactile": b1_zero,
        "B1_shuffled_tactile": b1_shuffle,
        "normalized_l1_delta_B1_minus_B0": b1_result["normalized_l1"] - b0_result["normalized_l1"],
        "normal_minus_zero_tactile": b1_result["normalized_l1"] - b1_zero["normalized_l1"],
        "normal_minus_shuffled_tactile": b1_result["normalized_l1"] - b1_shuffle["normalized_l1"],
        "warning": "Offline action error is not a real-robot success rate.",
    }
