import asyncio
import dataclasses
import http
import logging
import socket
import time
import traceback

import numpy as np
import tyro
import websockets.asyncio.server as _server
import websockets.frames

from openpi.policies import policy as _policy
from openpi_client import msgpack_numpy
from openpi.training import config as _config

import serve_policy as _serve_policy


logger = logging.getLogger(__name__)


def schedule_weights(kind: str, overlap: int) -> np.ndarray:
    if overlap <= 0:
        return np.zeros((0,), dtype=np.float32)
    if overlap == 1:
        return np.ones((1,), dtype=np.float32)
    x = np.linspace(0.0, 1.0, overlap, dtype=np.float32)
    if kind == "constant":
        w = np.ones_like(x)
    elif kind == "linear":
        w = 1.0 - x
    elif kind == "exp":
        w = np.exp(-3.0 * x)
    else:
        raise ValueError(f"Unsupported rtc schedule: {kind}")
    return np.clip(w, 0.0, 1.0)


def merge_rtc_actions(
    prev_chunk_left_over,
    new_chunk,
    *,
    delay_steps: int,
    execution_horizon: int,
    max_guidance_weight: float,
    schedule: str,
):
    prev = np.asarray(prev_chunk_left_over, dtype=np.float32)
    new = np.asarray(new_chunk, dtype=np.float32)
    if prev.ndim == 1 and prev.size == 0:
        prev = np.zeros((0, new.shape[-1]), dtype=np.float32)
    if prev.size == 0:
        prev = np.zeros((0, new.shape[-1]), dtype=np.float32)

    delay_steps = max(0, int(delay_steps))
    trimmed = new[delay_steps:]
    if len(trimmed) == 0:
        return prev.copy()
    if prev.size == 0:
        return trimmed.copy()

    overlap = min(len(prev), len(trimmed), max(0, int(execution_horizon)))
    if overlap <= 0:
        return trimmed.copy()

    merged = trimmed.copy()
    max_old_weight = min(0.995, max(0.0, float(max_guidance_weight)) / (1.0 + max(0.0, float(max_guidance_weight))))
    weights = schedule_weights(schedule, overlap) * max_old_weight
    for idx in range(overlap):
        old_w = float(weights[idx])
        merged[idx] = old_w * prev[idx] + (1.0 - old_w) * trimmed[idx]

    if len(trimmed) < len(prev):
        merged = np.concatenate([merged, prev[len(trimmed):]], axis=0)
    return merged


def parse_delay_steps(rtc_cfg: dict, *, chunk_len: int, control_dt_s: float | None) -> int:
    if "delay_steps" in rtc_cfg and rtc_cfg["delay_steps"] is not None:
        return max(0, int(rtc_cfg["delay_steps"]))
    inference_delay_s = rtc_cfg.get("inference_delay_s")
    if inference_delay_s is None:
        return 0
    if not control_dt_s or control_dt_s <= 0:
        return 0
    return max(0, min(chunk_len, int(np.ceil(float(inference_delay_s) / control_dt_s))))


class RTCWebsocketPolicyServer:
    def __init__(self, policy: _policy.BasePolicy, host: str, port: int | None, metadata: dict | None = None) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with _server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=_health_check,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection):
        logger.info("Connection from %s opened", websocket.remote_address)
        packer = msgpack_numpy.Packer()
        await websocket.send(packer.pack(self._metadata))

        prev_total_time = None
        while True:
            try:
                start_time = time.monotonic()
                payload = msgpack_numpy.unpackb(await websocket.recv())
                rtc_cfg = None
                if isinstance(payload, dict) and "obs" in payload:
                    obs = payload["obs"]
                    noise = payload.get("noise")
                    rtc_cfg = payload.get("rtc")
                else:
                    obs = payload
                    noise = None

                infer_t0 = time.monotonic()
                result = self._policy.infer(obs, noise=noise)
                infer_time = time.monotonic() - infer_t0

                rtc_info = {"applied": False}
                if rtc_cfg:
                    raw_actions = np.asarray(result["actions"], dtype=np.float32)
                    prev_left = rtc_cfg.get("prev_chunk_left_over", [])
                    control_dt_s = rtc_cfg.get("control_dt_s")
                    delay_steps = parse_delay_steps(rtc_cfg, chunk_len=len(raw_actions), control_dt_s=control_dt_s)
                    merged = merge_rtc_actions(
                        prev_left,
                        raw_actions,
                        delay_steps=delay_steps,
                        execution_horizon=int(rtc_cfg.get("execution_horizon", len(raw_actions))),
                        max_guidance_weight=float(rtc_cfg.get("max_guidance_weight", 10.0)),
                        schedule=str(rtc_cfg.get("schedule", "exp")),
                    )
                    result["actions_raw"] = raw_actions
                    result["actions"] = merged
                    rtc_info = {
                        "applied": True,
                        "delay_steps": delay_steps,
                        "raw_chunk_len": int(len(raw_actions)),
                        "merged_chunk_len": int(len(merged)),
                    }

                result["server_timing"] = {"infer_ms": infer_time * 1000}
                result["rtc_info"] = rtc_info
                if prev_total_time is not None:
                    result["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                await websocket.send(packer.pack(result))
                prev_total_time = time.monotonic() - start_time
            except websockets.ConnectionClosed:
                logger.info("Connection from %s closed", websocket.remote_address)
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason="Internal server error. Traceback included in previous frame.",
                )
                raise


def _health_check(connection: _server.ServerConnection, request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    return None


@dataclasses.dataclass
class Args(_serve_policy.Args):
    """Arguments for the RTC-aware serve_policy variant."""


def main(args: Args) -> None:
    train_config = _serve_policy.get_train_config(args)
    policy = _serve_policy.create_policy(args)
    policy_metadata = dict(policy.metadata)
    policy_metadata["model_action_dim"] = train_config.model.action_dim
    policy_metadata["model_action_horizon"] = train_config.model.action_horizon
    policy_metadata["rtc_server_mode"] = True
    policy_metadata["rtc_note"] = "server-side merge only; not model-side inpainting"

    if args.record:
        policy = _policy.PolicyRecorder(policy, "policy_records")

    hostname = socket.gethostname()
    local_ip = socket.gethostbyname(hostname)
    logging.info("Creating RTC server (host: %s, ip: %s)", hostname, local_ip)

    server = RTCWebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=args.port,
        metadata=policy_metadata,
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
