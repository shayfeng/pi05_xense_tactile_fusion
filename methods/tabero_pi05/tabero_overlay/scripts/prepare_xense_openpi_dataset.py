#!/usr/bin/env python3
"""Create a lightweight, read-only OpenPI training view of an Xense LeRobot dataset.

The recorder stores acquisition timestamp statistics under keys such as
``observation.images.front.timestamp``.  LeRobot 0.1 treats every statistics key
containing ``image`` as image data and rejects those scalar statistics.  This
script copies only metadata, removes non-training timestamp statistics, and
symlinks the large data/video directories so the source dataset is never
rewritten or duplicated.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil

import pyarrow as pa
import pyarrow.parquet as pq

_REQUIRED_META = ("info.json", "episodes.jsonl", "episodes_stats.jsonl", "tasks.jsonl")
_TRAINING_STATS = {
    "observation.state",
    "action",
    "observation.images.front",
    "observation.images.wrist",
    "observation.images.tactile_left",
    "observation.images.tactile_right",
}


def _read_jsonlines(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_jsonlines(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")


def _validate_source(source: Path) -> tuple[dict, list[dict]]:
    if not source.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {source}")
    for name in _REQUIRED_META:
        path = source / "meta" / name
        if not path.is_file():
            raise FileNotFoundError(f"Required metadata file is missing: {path}")

    info = json.loads((source / "meta" / "info.json").read_text(encoding="utf-8"))
    episodes = _read_jsonlines(source / "meta" / "episodes.jsonl")
    episode_ids = [int(record["episode_index"]) for record in episodes]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError("Duplicate episode_index values found in meta/episodes.jsonl")
    if info.get("total_episodes") != len(episodes):
        raise ValueError(
            f"info.json says total_episodes={info.get('total_episodes')}, "
            f"but episodes.jsonl contains {len(episodes)} records"
        )

    video_keys = [key for key, feature in info["features"].items() if feature.get("dtype") == "video"]
    data_path = info["data_path"]
    video_path = info["video_path"]
    missing: list[Path] = []
    for episode_id in episode_ids:
        chunk = episode_id // int(info["chunks_size"])
        parquet = source / data_path.format(episode_chunk=chunk, episode_index=episode_id)
        if not parquet.is_file():
            missing.append(parquet)
        for video_key in video_keys:
            video = source / video_path.format(
                episode_chunk=chunk,
                episode_index=episode_id,
                video_key=video_key,
            )
            if not video.is_file():
                missing.append(video)
    if missing:
        preview = "\n".join(f"  - {path}" for path in missing[:10])
        raise FileNotFoundError(f"Dataset is missing {len(missing)} referenced files:\n{preview}")
    return info, episodes


def prepare(source: Path, output: Path) -> None:
    source = source.expanduser().resolve()
    output = output.expanduser().resolve()
    if source == output:
        raise ValueError("Output must differ from the source dataset")
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}. Remove this generated training view explicitly before rebuilding it."
        )

    info, episodes = _validate_source(source)
    stats_records = _read_jsonlines(source / "meta" / "episodes_stats.jsonl")
    stats_by_episode = {int(record["episode_index"]): record for record in stats_records}
    episode_ids = [int(record["episode_index"]) for record in episodes]
    if set(stats_by_episode) != set(episode_ids):
        raise ValueError("episodes.jsonl and episodes_stats.jsonl contain different episode indices")

    output.mkdir(parents=True)
    try:
        # Xense calibration baselines and SDK runtime blobs are not consumed by
        # OpenPI and can be hundreds of MiB.  Keep their manifest only.
        shutil.copytree(
            source / "meta",
            output / "meta",
            ignore=shutil.ignore_patterns("baselines", "runtime_*"),
        )
        episode_id_map = {source_id: target_id for target_id, source_id in enumerate(episode_ids)}
        remapped_episodes = []
        sanitized_stats = []
        removed_keys: set[str] = set()
        for source_id in episode_ids:
            target_id = episode_id_map[source_id]
            episode_record = dict(next(record for record in episodes if int(record["episode_index"]) == source_id))
            episode_record["episode_index"] = target_id
            remapped_episodes.append(episode_record)

            record = stats_by_episode[source_id]
            raw_stats = record["stats"]
            removed_keys.update(set(raw_stats) - _TRAINING_STATS)
            sanitized_stats.append(
                {
                    "episode_index": target_id,
                    "stats": {key: value for key, value in raw_stats.items() if key in _TRAINING_STATS},
                }
            )
        _write_jsonlines(output / "meta" / "episodes.jsonl", remapped_episodes)
        _write_jsonlines(output / "meta" / "episodes_stats.jsonl", sanitized_stats)

        # LeRobot 0.1 indexes episode boundaries by episode_index, so filtered
        # datasets must be reindexed densely. Parquet is small; videos remain
        # zero-copy symlinks under their remapped names.
        global_index = 0
        for source_id in episode_ids:
            target_id = episode_id_map[source_id]
            source_chunk = source_id // int(info["chunks_size"])
            target_chunk = target_id // int(info["chunks_size"])
            source_parquet = source / info["data_path"].format(episode_chunk=source_chunk, episode_index=source_id)
            target_parquet = output / info["data_path"].format(episode_chunk=target_chunk, episode_index=target_id)
            target_parquet.parent.mkdir(parents=True, exist_ok=True)
            table = pq.read_table(source_parquet)
            row_count = table.num_rows
            table = table.set_column(
                table.schema.get_field_index("episode_index"),
                "episode_index",
                pa.array([target_id] * row_count, type=pa.int64()),
            )
            table = table.set_column(
                table.schema.get_field_index("index"),
                "index",
                pa.array(range(global_index, global_index + row_count), type=pa.int64()),
            )
            pq.write_table(table, target_parquet)
            global_index += row_count

            for video_key in (key for key, feature in info["features"].items() if feature.get("dtype") == "video"):
                source_video = source / info["video_path"].format(
                    episode_chunk=source_chunk,
                    episode_index=source_id,
                    video_key=video_key,
                )
                target_video = output / info["video_path"].format(
                    episode_chunk=target_chunk,
                    episode_index=target_id,
                    video_key=video_key,
                )
                target_video.parent.mkdir(parents=True, exist_ok=True)
                target_video.symlink_to(source_video)

        if global_index != int(info["total_frames"]):
            raise ValueError(
                f"Parquet files contain {global_index} frames, expected {info['total_frames']} from info.json"
            )

        manifest = {
            "schema_version": 1,
            "kind": "tabero_xense_openpi_training_view",
            "source_dataset": str(source),
            "source_data_is_read_only": True,
            "episode_index_map": {str(source_id): episode_id_map[source_id] for source_id in episode_ids},
            "total_episodes": len(episode_ids),
            "total_frames": int(info["total_frames"]),
            "video_keys": [key for key, feature in info["features"].items() if feature.get("dtype") == "video"],
            "retained_stats": sorted(_TRAINING_STATS),
            "removed_stats": sorted(removed_keys),
        }
        (output / "meta" / "tabero_training_view.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    except BaseException:
        shutil.rmtree(output)
        raise

    print(f"Prepared OpenPI training view: {output}")
    print(f"Source remains unchanged: {source}")
    print(f"Episodes: {len(episode_ids)}, frames: {info['total_frames']}, videos: {info['total_videos']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Source LeRobot v2.1 dataset")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the lightweight training view")
    args = parser.parse_args()
    prepare(args.source, args.output)


if __name__ == "__main__":
    main()
