from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np


class RolloutCsvLogger:
    def __init__(self, path: Path, variant: str) -> None:
        self.path = path.expanduser().resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("w", newline="", encoding="utf-8")
        fieldnames = ["timestamp", "elapsed_s", "event", "variant", "latency_ms"]
        fieldnames += [f"state_q{i}_deg" for i in range(1, 7)] + ["state_gripper_mm"]
        fieldnames += [f"policy_q{i}_deg" for i in range(1, 7)] + ["policy_gripper_mm"]
        fieldnames += [f"command_q{i}_deg" for i in range(1, 7)] + ["command_gripper_mm"]
        self.writer = csv.DictWriter(self.stream, fieldnames=fieldnames)
        self.writer.writeheader()
        self.started_at = time.monotonic()
        self.variant = variant

    @staticmethod
    def _values(values: np.ndarray | None, *, degrees: bool) -> list[float | str]:
        if values is None:
            return [""] * 7
        array = np.asarray(values, dtype=np.float32).reshape(-1)
        if array.size != 7:
            raise ValueError(f"expected 7 values for rollout logging, got {array.size}")
        converted = array.copy()
        if degrees:
            converted[:6] = np.degrees(converted[:6])
        return [float(value) for value in converted]

    def record(
        self,
        *,
        event: str,
        state: np.ndarray | None = None,
        policy_action: np.ndarray | None = None,
        command_action: np.ndarray | None = None,
        latency_ms: float | None = None,
    ) -> None:
        row: dict[str, float | str] = {
            "timestamp": time.time(),
            "elapsed_s": time.monotonic() - self.started_at,
            "event": event,
            "variant": self.variant,
            "latency_ms": "" if latency_ms is None else float(latency_ms),
        }
        for prefix, values in (
            ("state", self._values(state, degrees=False)),
            ("policy", self._values(policy_action, degrees=False)),
            ("command", self._values(command_action, degrees=False)),
        ):
            names = [f"{prefix}_q{i}_deg" for i in range(1, 7)] + [f"{prefix}_gripper_mm"]
            converted = values
            if values != [""] * 7 and prefix != "state":
                converted = self._values(
                    np.asarray(values, dtype=np.float32),
                    degrees=True,
                )
            elif prefix == "state" and values != [""] * 7:
                converted = self._values(state, degrees=True)
            row.update(dict(zip(names, converted)))
        self.writer.writerow(row)
        self.stream.flush()

    def close(self) -> None:
        self.stream.close()
