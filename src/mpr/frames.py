"""Extract eight PNGs from complete local videos named by video_key (e.g. V0001.mp4).

This approximates the published inputs. Seeking a complete video can select
different frames than seeking a retrieved clip, and PNGs omit the original
packet's lossy video encoding. Use the original packets for exact replay.
"""

import argparse
import json
import math
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from .data import iter_rows, packet_path


FILTER = "scale=384:384:force_original_aspect_ratio=decrease,pad=384:384:(ow-iw)/2:(oh-ih)/2,setsar=1"
EXTENSIONS = {".mp4", ".m4v", ".mkv", ".webm", ".mov", ".avi"}


def sampling_plan(data):
    """Validate the full manifest before writing anything."""
    plan = {}
    for row in iter_rows(data, "videos"):
        key, times = row.get("video_key"), row.get("frame_times_s")
        if not isinstance(key, str) or not re.fullmatch(r"V[0-9]{4}", key) or key in plan:
            raise ValueError(f"Invalid or duplicate video_key {key!r}")
        if not isinstance(times, list) or len(times) != 8:
            raise ValueError(f"{key} requires eight frame_times_s values")
        if (any(type(t) not in (int, float) or not math.isfinite(t) or t < 0 for t in times)
                or any(a >= b for a, b in zip(times, times[1:]))):
            raise ValueError(f"{key} requires strictly increasing finite nonnegative times")
        duration = row.get("source_duration_s")
        if duration is not None and (type(duration) not in (int, float)
                                     or not math.isfinite(duration) or times[-1] >= duration):
            raise ValueError(f"{key} has an invalid duration or a timestamp outside the video")
        plan[key] = times
    return plan


def _extract(source, times, folder):
    from PIL import Image

    with TemporaryDirectory(dir=folder.parent) as tmp:
        ready = Path(tmp) / "frames"
        ready.mkdir()
        for index, t in enumerate(times):
            cmd = [
                os.environ.get("FFMPEG", "ffmpeg"), "-nostdin", "-v", "error",
                "-threads", "1", "-protocol_whitelist", "file,pipe", "-ss", f"{t:.9f}",
                "-i", str(source), "-map", "0:v:0", "-frames:v", "1", "-an",
                "-vf", FILTER, "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-",
            ]
            result = subprocess.run(cmd, capture_output=True)
            if result.returncode or len(result.stdout) != 384 * 384 * 3:
                message = result.stderr.decode(errors="replace").strip()
                raise ValueError(f"{source.name} has no usable frame at {t} s. {message}")
            image = Image.frombytes("RGB", (384, 384), result.stdout)
            image.save(ready / f"{index:02d}.png")
        ready.rename(folder)


def materialize(data, videos, frames):
    videos, frames = Path(videos).resolve(), Path(frames).resolve()
    if videos == frames:
        raise ValueError("Use separate directories for complete videos and extracted frames")
    plan = sampling_plan(data)
    sources = {}
    for path in videos.iterdir():
        if path.stem in plan and path.suffix.lower() in EXTENSIONS and path.is_file():
            if path.stem in sources:
                raise ValueError(f"Multiple source videos for {path.stem}")
            sources[path.stem] = path
    if not sources:
        raise FileNotFoundError(f"No videos matching videos.jsonl in {videos}")
    frames.mkdir(parents=True, exist_ok=True)
    counts = {"extracted": 0, "existing": 0, "unavailable": 0}
    for key, times in plan.items():
        packet = packet_path(frames, key)
        folder = packet.with_suffix("")
        if any(path.exists() or path.is_symlink() for path in (packet, folder)):
            counts["existing"] += 1
        elif key not in sources:
            counts["unavailable"] += 1
        else:
            _extract(sources[key], times, folder)
            counts["extracted"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing videos.jsonl")
    parser.add_argument("--videos", type=Path, required=True, help="Directory of complete local videos")
    parser.add_argument("--frames", type=Path, required=True, help="Output root. Existing packets and folders are skipped")
    print(json.dumps(materialize(**vars(parser.parse_args()))))


if __name__ == "__main__":
    main()
