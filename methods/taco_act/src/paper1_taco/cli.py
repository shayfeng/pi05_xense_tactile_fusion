from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from .audit import audit_dataset
from .cache import prepare_cache
from .common import resolve_device, write_json
from .config import FORMAL_PROFILE_NAME, ConfigError, config_fingerprint, load_config
from .synthetic import create_synthetic_lerobot_dataset
from .train import compare_checkpoints, evaluate_checkpoint, run_policy_training


def _add_config_arguments(
    parser: argparse.ArgumentParser,
    *,
    expose_formal_flag: bool = True,
) -> None:
    parser.add_argument("--config", required=True, type=Path, help="YAML configuration file")
    parser.add_argument("--dataset-root", type=Path, default=None, help="override dataset.root")
    parser.add_argument(
        "--artifacts-root",
        type=Path,
        default=None,
        help="override both cache and run output roots",
    )
    if expose_formal_flag:
        parser.add_argument(
            "--formal",
            action="store_true",
            help=f"enforce the non-relaxable {FORMAL_PROFILE_NAME} evidence gates",
        )


def _add_device_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--device",
        default=None,
        help="override runtime.device (auto, cpu, cuda, or cuda:N)",
    )


def _load_config(
    args: argparse.Namespace,
    *,
    force_formal: bool = False,
) -> dict[str, Any]:
    return load_config(
        args.config,
        dataset_root=args.dataset_root,
        artifacts_root=args.artifacts_root,
        require_dataset=True,
        formal=force_formal or bool(getattr(args, "formal", False)),
    )


def _resolve_command_device(args: argparse.Namespace, config: dict[str, Any]):
    requested = args.device if args.device is not None else config["runtime"]["device"]
    return resolve_device(str(requested))


def _emit_json(value: dict[str, Any], output: Path | None = None) -> None:
    if output is not None:
        write_json(output, value)
    print(json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="paper1-taco",
        description="Independent TacO-style B0/B1 tactile ACT training platform for Paper1",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    synthetic = subparsers.add_parser("make-synthetic", help="create a tiny valid LeRobot v2.1 fixture")
    synthetic.add_argument("--output", required=True, type=Path)
    synthetic.add_argument("--episodes", type=int, default=9)
    synthetic.add_argument("--frames", type=int, default=12)
    synthetic.add_argument("--fps", type=int, default=20)
    synthetic.add_argument("--seed", type=int, default=7)
    synthetic.add_argument("--overwrite", action="store_true")

    formal_check = subparsers.add_parser(
        "formal-check",
        help="validate that a config cannot weaken the Paper1 evidence gates",
    )
    _add_config_arguments(formal_check, expose_formal_flag=False)

    audit = subparsers.add_parser("audit", help="hard-audit schema, actions, clocks, provenance, and videos")
    _add_config_arguments(audit)
    audit.add_argument("--report", type=Path, default=None)

    prepare = subparsers.add_parser("prepare", help="audit and build the deterministic TacO HDF5 cache")
    _add_config_arguments(prepare)
    prepare.add_argument("--overwrite", action="store_true")

    train = subparsers.add_parser("train", help="train the B0 vision or B1 visuo-tactile ACT policy")
    _add_config_arguments(train)
    _add_device_argument(train)
    train.add_argument("--variant", required=True, type=str.upper, choices=["B0", "B1"])
    train.add_argument("--max-steps", type=int, default=None, help="bounded smoke/debug run")
    train.add_argument("--resume", type=Path, default=None)

    evaluate = subparsers.add_parser("evaluate", help="offline action-chunk evaluation")
    _add_config_arguments(evaluate)
    _add_device_argument(evaluate)
    evaluate.add_argument("--checkpoint", required=True, type=Path)
    evaluate.add_argument("--split", choices=["train", "val", "test"], default="test")
    evaluate.add_argument("--tactile-mode", choices=["normal", "zero", "shuffle"], default="normal")
    evaluate.add_argument("--output", type=Path, default=None)

    compare = subparsers.add_parser("compare", help="compare matching B0/B1 checkpoints and tactile ablations")
    _add_config_arguments(compare)
    _add_device_argument(compare)
    compare.add_argument("--b0-checkpoint", required=True, type=Path)
    compare.add_argument("--b1-checkpoint", required=True, type=Path)
    compare.add_argument("--split", choices=["train", "val", "test"], default="test")
    compare.add_argument("--output", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "make-synthetic":
        root = create_synthetic_lerobot_dataset(
            args.output,
            episodes=args.episodes,
            frames_per_episode=args.frames,
            fps=args.fps,
            seed=args.seed,
            overwrite=args.overwrite,
        )
        print(root)
        return 0

    config = _load_config(args, force_formal=args.command == "formal-check")
    if args.command == "formal-check":
        _emit_json(
            {
                "status": "PASS",
                "formal_profile": FORMAL_PROFILE_NAME,
                "config_fingerprint": config_fingerprint(config),
            }
        )
        return 0
    if args.command == "audit":
        report = audit_dataset(config, report_path=args.report)
        _emit_json(report)
        return 0 if report["status"] == "PASS" else 2
    if args.command == "prepare":
        manifest = prepare_cache(config, overwrite=args.overwrite)
        _emit_json(manifest)
        return 0

    device = _resolve_command_device(args, config)
    if args.command == "train":
        if args.formal and args.max_steps is not None:
            raise ConfigError("--max-steps is debug-only and cannot be used with --formal")
        checkpoint = run_policy_training(
            config,
            variant=args.variant,
            device=device,
            max_steps=args.max_steps,
            resume=args.resume,
        )
        print(checkpoint)
        return 0
    if args.command == "evaluate":
        result = evaluate_checkpoint(
            config,
            args.checkpoint,
            args.split,
            device,
            tactile_mode=args.tactile_mode,
        )
        _emit_json(result, args.output)
        return 0
    if args.command == "compare":
        result = compare_checkpoints(
            config,
            args.b0_checkpoint,
            args.b1_checkpoint,
            args.split,
            device,
        )
        _emit_json(result, args.output)
        return 0
    raise AssertionError(f"unhandled command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
