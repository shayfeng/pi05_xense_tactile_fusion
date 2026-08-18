from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import sys
import tempfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

CACHE_SCHEMA_VERSION = "paper1_taco_cache_v1"


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")


def object_sha256(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_path(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while payload := stream.read(chunk_size):
            digest.update(payload)
    return digest.hexdigest()


def digest_parts(parts: Iterable[bytes | str]) -> str:
    digest = hashlib.sha256()
    for part in parts:
        payload = part.encode("utf-8") if isinstance(part, str) else part
        digest.update(len(payload).to_bytes(8, byteorder="big", signed=False))
        digest.update(payload)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    with Path(path).open("r", encoding="utf-8") as stream:
        return json.load(stream)


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise TypeError(f"{path}:{line_number} must contain a JSON object")
            records.append(value)
    return records


def _fsync_directory(path: Path) -> None:
    try:
        descriptor = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def atomic_write_bytes(path: str | Path, payload: bytes) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
        _fsync_directory(destination.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_json(path: str | Path, value: Any) -> None:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    ).encode("utf-8") + b"\n"
    atomic_write_bytes(path, payload)


def write_jsonl(path: str | Path, records: Iterable[dict[str, Any]]) -> None:
    payload = b"".join(canonical_json_bytes(record) + b"\n" for record in records)
    atomic_write_bytes(path, payload)


def require_executable(name: str) -> str:
    executable = shutil.which(name)
    if executable is None:
        raise RuntimeError(f"required executable {name!r} was not found on PATH")
    return executable


def ensure_ffmpeg() -> tuple[str, str]:
    """Return the ffmpeg executables required by audit/cache conversion."""

    return require_executable("ffmpeg"), require_executable("ffprobe")


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and Torch without silently changing model semantics."""

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader worker initializer derived from Torch's per-worker seed."""

    del worker_id
    import numpy as np
    import torch

    worker_seed = int(torch.initial_seed() % (2**32))
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def resolve_device(requested: str | None = "auto"):
    """Resolve a user device string and fail early for unavailable CUDA devices."""

    import torch

    name = "auto" if requested is None else str(requested).strip().lower()
    if name in {"", "auto"}:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device index {device.index} is unavailable; "
                f"device_count={torch.cuda.device_count()}"
            )
    return device


def environment_snapshot() -> dict[str, Any]:
    """Small, non-secret environment record stored beside every training run."""

    import cv2
    import h5py
    import numpy as np
    import pyarrow
    import torch

    cuda_devices = []
    if torch.cuda.is_available():
        cuda_devices = [torch.cuda.get_device_name(index) for index in range(torch.cuda.device_count())]
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "executable": sys.executable,
        "package_code_sha256": package_code_fingerprint(),
        "versions": {
            "torch": torch.__version__,
            "numpy": np.__version__,
            "pyarrow": pyarrow.__version__,
            "opencv": cv2.__version__,
            "h5py": h5py.__version__,
        },
        "cuda": {
            "available": bool(torch.cuda.is_available()),
            "torch_runtime": torch.version.cuda,
            "devices": cuda_devices,
        },
    }


def package_code_fingerprint() -> str:
    package_dir = Path(__file__).resolve().parent
    parts: list[bytes | str] = [CACHE_SCHEMA_VERSION]
    for path in sorted(package_dir.glob("*.py")):
        parts.extend((path.name, path.read_bytes()))
    return digest_parts(parts)
