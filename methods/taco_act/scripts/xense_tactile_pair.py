#!/usr/bin/env python3
"""Threaded access to a calibrated pair of Xense visual-tactile sensors."""

from __future__ import annotations

import importlib
import logging
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2  # Import the active environment's OpenCV before adding SDK packages.
import numpy as np


logger = logging.getLogger(__name__)

DEFAULT_LEFT_SERIAL = "OG000692"
DEFAULT_RIGHT_SERIAL = "OG000691"
DEFAULT_SDK_DIR = Path(__file__).resolve().parent.parent / "xensesdk"


def _load_sensor_class(sdk_dir: Path):
    """Load xensesdk without replacing NumPy/OpenCV from the LeRobot env."""
    try:
        from xensesdk import Sensor

        return Sensor
    except ImportError as first_error:
        py_version = f"python{sys.version_info.major}.{sys.version_info.minor}"
        site_packages = sdk_dir / ".venv" / "lib" / py_version / "site-packages"
        if not site_packages.is_dir():
            raise RuntimeError(
                f"Xense SDK site-packages not found: {site_packages}. "
                "Run this program with Python 3.10 and keep xensesdk/.venv installed."
            ) from first_error

        # Append, rather than prepend: LeRobot keeps its tested NumPy/Torch stack,
        # while modules that only exist in the Xense venv remain importable.
        sys.path.append(str(site_packages))
        # ``tactile/icra/xensesdk`` is also a source directory without an
        # __init__.py.  A first import can therefore cache it as a namespace
        # package; discard that placeholder before importing the installed SDK.
        sys.modules.pop("xensesdk", None)
        importlib.invalidate_caches()
        try:
            from xensesdk import Sensor

            return Sensor
        except ImportError as error:
            raise RuntimeError(
                f"Unable to import xensesdk from {site_packages}: {error}"
            ) from error


@dataclass(frozen=True)
class TactileFrame:
    image: np.ndarray
    sdk_timestamp: float
    host_monotonic_ns: int
    sequence: int


class XenseTactilePair:
    """Continuously acquire the latest calibrated BGR image from two sensors.

    A single background thread reads both SDK devices. Published arrays are never
    mutated after publication, so callers may use the returned image references as
    read-only arrays without an additional full-frame copy.
    """

    def __init__(
        self,
        left_serial: str = DEFAULT_LEFT_SERIAL,
        right_serial: str = DEFAULT_RIGHT_SERIAL,
        sdk_dir: str | Path = DEFAULT_SDK_DIR,
    ) -> None:
        if not left_serial or not right_serial:
            raise ValueError("Both Xense serial numbers are required")
        if left_serial == right_serial:
            raise ValueError("Left and right Xense serial numbers must be different")

        self.left_serial = left_serial
        self.right_serial = right_serial
        self.sdk_dir = Path(sdk_dir).expanduser().resolve()
        self._sensor_class: Any = None
        self._sensors: dict[str, Any] = {}
        self._frames: dict[str, TactileFrame | None] = {
            "tactile_left": None,
            "tactile_right": None,
        }
        self._expected_shapes: dict[str, tuple[int, int, int]] = {}
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._failure: BaseException | None = None

    @property
    def serials(self) -> dict[str, str]:
        return {
            "tactile_left": self.left_serial,
            "tactile_right": self.right_serial,
        }

    @property
    def shapes(self) -> dict[str, tuple[int, int, int]]:
        if not self._expected_shapes:
            raise RuntimeError("XenseTactilePair has not been started")
        return dict(self._expected_shapes)

    def start(
        self,
        runtime_export_dir: str | Path | None = None,
        timeout_s: float = 60.0,
    ) -> None:
        """Start both sensors and optionally export their runtime profiles.

        All SDK lifecycle calls execute on the capture thread.  This matters for
        Xense's native device handles and also prevents runtime export from racing
        with ``selectSensorInfo``.
        """
        if self._thread is not None:
            raise RuntimeError("XenseTactilePair is already started")
        self._sensor_class = _load_sensor_class(self.sdk_dir)
        self._stop_event.clear()
        self._ready_event.clear()
        self._failure = None
        export_dir = (
            None
            if runtime_export_dir is None
            else Path(runtime_export_dir).expanduser().resolve()
        )
        self._thread = threading.Thread(
            target=self._capture_loop,
            args=(export_dir,),
            name="xense-tactile-pair",
            daemon=True,
        )
        self._thread.start()
        if not self._ready_event.wait(timeout_s):
            self.stop()
            raise TimeoutError(f"Xense sensors were not ready within {timeout_s:.1f}s")
        with self._lock:
            failure = self._failure
        if failure is not None:
            self.stop()
            raise RuntimeError(f"Unable to start Xense sensors: {failure}") from failure
        shape_text = ", ".join(
            f"{name}={shape}" for name, shape in self._expected_shapes.items()
        )
        logger.info("Xense calibrated streams ready: %s", shape_text)

    def _read_and_publish(self, name: str) -> None:
        sensor = self._sensors[name]
        image, sdk_timestamp = sensor.selectSensorInfo(
            self._sensor_class.OutputType.Rectify,
            self._sensor_class.OutputType.TimeStamp,
        )
        if image is None:
            raise RuntimeError(f"{name} ({self.serials[name]}): SDK returned no image")
        if not isinstance(image, np.ndarray):
            image = np.asarray(image)
        if image.ndim != 3 or image.shape[2] != 3:
            raise RuntimeError(
                f"{name} ({self.serials[name]}): expected HxWx3 image, got {image.shape}"
            )
        if image.dtype != np.uint8:
            image = np.clip(image, 0, 255).astype(np.uint8)
        if not image.flags.c_contiguous:
            image = np.ascontiguousarray(image)
        else:
            image = image.copy()  # SDK may reuse its internal output buffer.

        shape = tuple(int(v) for v in image.shape)
        expected = self._expected_shapes.setdefault(name, shape)
        if shape != expected:
            raise RuntimeError(
                f"{name} ({self.serials[name]}): frame shape changed "
                f"from {expected} to {shape}"
            )

        with self._lock:
            previous = self._frames[name]
            sequence = 1 if previous is None else previous.sequence + 1
            self._frames[name] = TactileFrame(
                image=image,
                sdk_timestamp=float(sdk_timestamp),
                host_monotonic_ns=time.monotonic_ns(),
                sequence=sequence,
            )

    def _capture_loop(self, runtime_export_dir: Path | None) -> None:
        opened: list[Any] = []
        try:
            for name, serial in self.serials.items():
                logger.info("Opening Xense %s sensor %s ...", name, serial)
                sensor = self._sensor_class.create(
                    serial, overrides={"dev.disable_infer": True}
                )
                self._sensors[name] = sensor
                opened.append(sensor)

            if runtime_export_dir is not None:
                runtime_export_dir.mkdir(parents=True, exist_ok=True)
                for name, sensor in self._sensors.items():
                    logger.info(
                        "Exporting Xense runtime %s to %s",
                        self.serials[name],
                        runtime_export_dir,
                    )
                    sensor.exportRuntimeConfig(save_dir=str(runtime_export_dir))

            # Fail before READY if either calibrated stream is invalid.
            for name in self.serials:
                self._read_and_publish(name)
            self._ready_event.set()
            while not self._stop_event.is_set():
                for name in self.serials:
                    if self._stop_event.is_set():
                        break
                    self._read_and_publish(name)
        except BaseException as error:
            with self._lock:
                self._failure = error
            self._stop_event.set()
            self._ready_event.set()
            logger.exception("Xense capture thread stopped: %s", error)
        finally:
            for sensor in reversed(opened):
                try:
                    sensor.release()
                except Exception as error:
                    logger.warning("Failed to release Xense sensor: %s", error)
            self._sensors.clear()

    def latest_packets(self) -> dict[str, TactileFrame]:
        """Return one atomic snapshot containing images and SDK timestamps."""
        self.raise_if_unhealthy()
        with self._lock:
            packets = dict(self._frames)
        if any(packet is None for packet in packets.values()):
            raise RuntimeError("One or more Xense streams have not produced a frame")
        return {name: packet for name, packet in packets.items() if packet is not None}

    def latest_frames(self) -> dict[str, np.ndarray]:
        """Return latest BGR images. Treat returned arrays as read-only."""
        return {name: packet.image for name, packet in self.latest_packets().items()}

    def collect_baseline(
        self,
        frame_count: int,
        timeout_s: float,
    ) -> dict[str, list[TactileFrame]]:
        """Collect unique, increasing frames from both sensors without inference."""
        if frame_count <= 0:
            raise ValueError("frame_count must be positive")
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        collected: dict[str, list[TactileFrame]] = {
            name: [] for name in self.serials
        }
        last_sequence = {name: 0 for name in self.serials}
        # The SDK may publish the same source-frame timestamp during a few
        # consecutive polls even though its worker sequence advances.  Keep
        # baseline samples unique in the SDK clock as well as in the worker
        # sequence; otherwise save_episode_baseline() would reject an
        # otherwise healthy sensor stream as "non-increasing".
        last_sdk_timestamp = {name: float("-inf") for name in self.serials}
        deadline = time.monotonic() + timeout_s
        while any(len(frames) < frame_count for frames in collected.values()):
            self.raise_if_unhealthy()
            packets = self.latest_packets()
            for name, packet in packets.items():
                if (
                    len(collected[name]) < frame_count
                    and packet.sequence > last_sequence[name]
                    and packet.sdk_timestamp > last_sdk_timestamp[name]
                ):
                    collected[name].append(
                        TactileFrame(
                            image=packet.image.copy(),
                            sdk_timestamp=np.float64(packet.sdk_timestamp).item(),
                            host_monotonic_ns=packet.host_monotonic_ns,
                            sequence=packet.sequence,
                        )
                    )
                    last_sequence[name] = packet.sequence
                    last_sdk_timestamp[name] = packet.sdk_timestamp
            if time.monotonic() >= deadline:
                counts = {name: len(frames) for name, frames in collected.items()}
                raise TimeoutError(
                    f"Timed out collecting {frame_count} Xense baseline frames: {counts}"
                )
            time.sleep(0.001)
        return collected

    def telemetry(self) -> dict[str, float | int]:
        with self._lock:
            packets = dict(self._frames)
        now_ns = time.monotonic_ns()
        result: dict[str, float | int] = {}
        capture_times: list[int] = []
        for name, packet in packets.items():
            if packet is None:
                continue
            result[f"{name}_age_ms"] = (now_ns - packet.host_monotonic_ns) / 1e6
            result[f"{name}_sequence"] = packet.sequence
            result[f"{name}_sdk_timestamp"] = packet.sdk_timestamp
            capture_times.append(packet.host_monotonic_ns)
        if len(capture_times) == 2:
            result["pair_skew_ms"] = abs(capture_times[0] - capture_times[1]) / 1e6
        return result

    def raise_if_unhealthy(self, max_age_s: float | None = None) -> None:
        with self._lock:
            failure = self._failure
            packets = dict(self._frames)
        if failure is not None:
            raise RuntimeError(f"Xense capture failed: {failure}") from failure
        if self._thread is not None and not self._thread.is_alive():
            raise RuntimeError("Xense capture thread exited unexpectedly")
        if max_age_s is not None:
            now_ns = time.monotonic_ns()
            stale = [
                name
                for name, packet in packets.items()
                if packet is None
                or (now_ns - packet.host_monotonic_ns) / 1e9 > max_age_s
            ]
            if stale:
                raise RuntimeError(
                    f"Stale Xense stream(s): {', '.join(stale)} "
                    f"(maximum age {max_age_s:.2f}s)"
                )

    def stop(self) -> None:
        self._stop_event.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=3.0)
            if thread.is_alive():
                logger.warning("Xense capture thread did not stop within 3 seconds")
        self._thread = None
        self._ready_event.clear()

    def __enter__(self) -> "XenseTactilePair":
        self.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.stop()


__all__ = [
    "DEFAULT_LEFT_SERIAL",
    "DEFAULT_RIGHT_SERIAL",
    "DEFAULT_SDK_DIR",
    "TactileFrame",
    "XenseTactilePair",
]
