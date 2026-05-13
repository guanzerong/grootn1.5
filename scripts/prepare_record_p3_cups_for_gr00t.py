import json
import shutil
from pathlib import Path

import pandas as pd


SOURCE_ROOT = Path("demo_data/record_p3_cups")
TARGET_ROOT = Path("demo_data/record_p3_cups_gr00t")


def rel_symlink_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    try:
        target.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, target)


def main() -> None:
    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(SOURCE_ROOT)

    TARGET_ROOT.mkdir(parents=True, exist_ok=True)
    (TARGET_ROOT / "meta").mkdir(exist_ok=True)
    (TARGET_ROOT / "data/chunk-000").mkdir(parents=True, exist_ok=True)

    data = pd.read_parquet(SOURCE_ROOT / "data/chunk-000/file-000.parquet")
    episodes = pd.read_parquet(SOURCE_ROOT / "meta/episodes/chunk-000/file-000.parquet")
    tasks = pd.read_parquet(SOURCE_ROOT / "meta/tasks.parquet")
    info = json.loads((SOURCE_ROOT / "meta/info.json").read_text())

    task_rows = []
    for task, row in tasks.iterrows():
        task_rows.append({"task_index": int(row["task_index"]), "task": str(task)})
    with (TARGET_ROOT / "meta/tasks.jsonl").open("w") as f:
        for row in sorted(task_rows, key=lambda x: x["task_index"]):
            f.write(json.dumps(row) + "\n")

    with (TARGET_ROOT / "meta/episodes.jsonl").open("w") as f:
        for _, ep in episodes.iterrows():
            f.write(
                json.dumps(
                    {
                        "episode_index": int(ep["episode_index"]),
                        "tasks": list(ep["tasks"]),
                        "length": int(ep["length"]),
                    }
                )
                + "\n"
            )

    for _, ep in episodes.iterrows():
        episode_index = int(ep["episode_index"])
        start = int(ep["dataset_from_index"])
        end = int(ep["dataset_to_index"])
        ep_data = data.iloc[start:end].copy()
        global_time = float(ep["videos/observation.images.wrist/from_timestamp"])
        ep_data["timestamp"] = ep_data["timestamp"].astype("float64") + global_time
        ep_data["episode_index"] = episode_index
        ep_data["index"] = range(len(ep_data))
        ep_data["next.reward"] = 0.0
        ep_data["next.done"] = False
        ep_data.loc[ep_data.index[-1], "next.done"] = True
        out = TARGET_ROOT / f"data/chunk-000/episode_{episode_index:06d}.parquet"
        ep_data.to_parquet(out, index=False)

    for video_key in ["top", "wrist", "down"]:
        src = (
            SOURCE_ROOT
            / f"videos/observation.images.{video_key}/chunk-000/file-000.mp4"
        )
        dst_dir = TARGET_ROOT / f"videos/chunk-000/observation.images.{video_key}"
        for episode_index in episodes["episode_index"].astype(int):
            rel_symlink_or_copy(src, dst_dir / f"episode_{episode_index:06d}.mp4")

    info_out = dict(info)
    info_out["codebase_version"] = "v2.0"
    info_out["data_path"] = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
    info_out["video_path"] = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    info_out["total_videos"] = int(info["total_episodes"]) * 3
    info_out["total_chunks"] = 1
    info_out["features"]["observation.images.top"]["video_info"] = info_out["features"][
        "observation.images.top"
    ]["info"]
    info_out["features"]["observation.images.wrist"]["video_info"] = info_out["features"][
        "observation.images.wrist"
    ]["info"]
    info_out["features"]["observation.images.down"]["video_info"] = info_out["features"][
        "observation.images.down"
    ]["info"]
    (TARGET_ROOT / "meta/info.json").write_text(json.dumps(info_out, indent=4))

    source_stats = json.loads((SOURCE_ROOT / "meta/stats.json").read_text())
    stat_keys = ["min", "max", "mean", "std", "q01", "q99"]
    stats = {
        key: {stat_key: value[stat_key] for stat_key in stat_keys}
        for key, value in source_stats.items()
        if key in ["action", "observation.state"]
    }
    (TARGET_ROOT / "meta/stats.json").write_text(json.dumps(stats, indent=4))

    modality = {
        "state": {
            "arm": {"start": 0, "end": 6, "dtype": "float32"},
            "gripper": {"start": 6, "end": 7, "dtype": "float32"},
        },
        "action": {
            "arm": {"start": 0, "end": 6, "dtype": "float32"},
            "gripper": {"start": 6, "end": 7, "dtype": "float32"},
        },
        "video": {
            "top": {"original_key": "observation.images.top"},
            "wrist": {"original_key": "observation.images.wrist"},
            "down": {"original_key": "observation.images.down"},
        },
        "annotation": {
            "human.task_description": {"original_key": "task_index"},
        },
    }
    (TARGET_ROOT / "meta/modality.json").write_text(json.dumps(modality, indent=4))

    print(f"Prepared {TARGET_ROOT}")
    print(f"Episodes: {len(episodes)}, frames: {len(data)}")


if __name__ == "__main__":
    main()
