"""Read ViPragBench JSONL files, adapter training rows and eight-frame inputs."""

import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


def read_jsonl(path):
    """Report the offending file and line instead of skipping damaged examples."""
    with Path(path).open(encoding="utf-8-sig") as src:
        for number, line in enumerate(src, 1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{number}: expected a JSON object")
            yield row


def iter_rows(data, name):
    """Accept either the data directory or its parent with a data/ subfolder."""
    root = Path(data)
    path = root / f"{name}.jsonl"
    if not path.is_file():
        path = root / "data" / path.name
    yield from read_jsonl(path)


def read_pool(pool, fold):
    """Keep original row order. Only videos outside the evaluation set have a null fold."""
    if fold not in range(5):
        raise ValueError("fold must be in 0..4")
    seen = set()
    folds = {}
    for row in read_jsonl(pool):
        video, rank, held = row["video_key"], row["selection_rank"], row["fold"]
        if held is not None and held not in range(5):
            raise ValueError(f"Invalid fold for {video}")
        if folds.setdefault(video, held) != held or rank in seen:
            raise ValueError(f"Inconsistent source or duplicate selection rank at {row['sample_id']}")
        seen.add(rank)
        if held != fold:
            yield row


def packet_path(frames, video_key):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", video_key):
        raise ValueError(f"Invalid video key {video_key!r}")
    return Path(frames) / f"{video_key}.mp4"


@lru_cache(maxsize=16)
def load_frames(frames, video_key):
    """Decode an existing model input, without resampling or seeking into the source."""
    from PIL import Image

    path = packet_path(frames, video_key)
    if path.is_file():
        binary = os.environ.get("FFMPEG", "ffmpeg")
        cmd = [
            binary, "-nostdin", "-loglevel", "error", "-threads", "1",
            "-protocol_whitelist", "file,pipe", "-i", str(path),
            "-map", "0:v:0", "-an", "-frames:v", "9", "-fps_mode", "passthrough",
            "-f", "image2pipe", "-vcodec", "ppm", "-pix_fmt", "rgb24", "-",
        ]
        # PPM carries dimensions. Read exactly eight frames and reject uncut videos.
        result = subprocess.run(cmd, capture_output=True, check=True)
        header = b"P6\n384 384\n255\n"
        stride = len(header) + 384 * 384 * 3
        stream = result.stdout
        if len(stream) != 8 * stride or not all(stream.startswith(header, i * stride) for i in range(8)):
            raise ValueError(f"{path}: expected eight 384 x 384 RGB frames")
        return tuple(
            Image.frombytes("RGB", (384, 384), stream[i*stride + len(header):(i+1)*stride])
            for i in range(8)
        )

    folder = path.with_suffix("")
    files = sorted(folder.glob("*.png"))
    if [f.name for f in files] != [f"{i:02d}.png" for i in range(8)]:
        raise FileNotFoundError(f"Expected {path} or {folder}/00.png through 07.png")
    images = []
    for file in files:
        with Image.open(file) as image:
            if image.size != (384, 384):
                raise ValueError(f"Expected 384 x 384 pixels in {file}")
            images.append(image.convert("RGB"))
    return tuple(images)


def _check_turn(row):
    turns = row["discussion"]
    if not turns or turns[-1]["text"] != row["comment"] or len(turns) != row["turn"] + 1:
        raise ValueError(f"Discussion does not end at the annotated turn: {row['sample_id']}")
    if any(t["turn"] != i or not t["speaker"] for i, t in enumerate(turns)):
        raise ValueError(f"Invalid discussion order: {row['sample_id']}")


def validate(data, pool=None, frames=None, decode=False):
    """Check table joins, evaluation boundaries and optional packet hashes."""
    if decode and frames is None:
        raise ValueError("--decode also requires --frames")
    videos = {}
    for v in iter_rows(data, "videos"):
        key = v["video_key"]
        if key in videos or v["fold"] not in range(5) or len(v["frame_times_s"]) != 8:
            raise ValueError(f"Duplicate or invalid video {key}")
        videos[key] = v

    tasks = {}
    for name in ("task1", "task2"):
        ids = {}
        for row in iter_rows(data, name):
            sid = row["sample_id"]
            if sid in ids or row["fold"] != videos[row["video_key"]]["fold"]:
                raise ValueError(f"{sid}: duplicate sample or different video fold")
            _check_turn(row)
            if name == "task2":
                base = tasks["task1"][sid]
                if any(row[k] != base[k] for k in ("discussion", "language", "video_key", "thread_id")):
                    raise ValueError(f"Task inputs disagree at {sid}")
                options, pos = row["candidates"], row["answer_position"]
                if not 1 <= pos <= len(options) or options[pos-1] != row["reference_reply"]:
                    raise ValueError(f"Incorrect reference position at {sid}")
            else:
                from .prl import completion
                for field in ("Intent", "Target", "Mechanism"):
                    completion(row, field)
            ids[sid] = row
        tasks[name] = ids

    pairs = set()
    for pair in iter_rows(data, "adjacent_pairs"):
        left, right = (tasks["task2"][pair[k]] for k in ("earlier_id", "later_id"))
        if (pair["pair_id"] in pairs or left["discussion"] != right["discussion"][:-1]
                or left["answer_position"] == right["answer_position"]
                or any(left[k] != right[k] for k in ("thread_id", "video_key", "goal", "candidates"))):
            raise ValueError(f"Invalid adjacent pair {pair['pair_id']}")
        pairs.add(pair["pair_id"])

    counts = {"videos": len(videos), **{k: len(v) for k, v in tasks.items()}, "pairs": len(pairs)}
    keys = set(videos)
    if pool is not None:
        train = list(read_jsonl(pool))
        for row in train:
            _check_turn(row)
            k = row["video_key"]
            if row["fold"] != videos.get(k, {}).get("fold"):
                raise ValueError(f"Adapter pool disagrees with video split for {k}")
            keys.add(k)
        counts["pool"] = len(train)
        counts["train_by_fold"] = [sum(1 for _ in read_pool(pool, k)) for k in range(5)]
    if frames is not None:
        for k in sorted(keys):
            path = packet_path(frames, k)
            if path.is_file():
                digest = videos.get(k, {}).get("packet_sha256")
                if digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
                    raise ValueError(f"Packet digest mismatch for {k}")
            if decode or not path.is_file():
                load_frames(frames, k)
        counts["packets"] = len(keys)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--decode", action="store_true", help="Also decode every video packet.")
    args = parser.parse_args()
    print(json.dumps(validate(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
