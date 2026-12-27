"""Frame extraction tests use no external media."""
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from mpr.data import load_frames
from mpr.frames import materialize, sampling_plan


FFMPEG = os.environ.get("FFMPEG", "ffmpeg")


class TestFrames(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name)
        self.videos = self.data / "videos"
        self.videos.mkdir()
        self.frames = self.data / "frames"
        self.row = {"video_key": "V0001", "frame_times_s": list(range(8))}

    def manifest(self, *rows):
        (self.data / "videos.jsonl").write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

    def test_invalid_keys_and_times(self):
        for change in (
            {"video_key": "../V0001"}, {"video_key": "/absolute"}, {"video_key": None},
            {"frame_times_s": [0] * 8}, {"frame_times_s": list(range(7))},
            {"frame_times_s": list(range(7)) + [float("nan")]},
            {"frame_times_s": [-1] + list(range(7))}, {"source_duration_s": 7},
        ):
            self.manifest({**self.row, **change})
            with self.subTest(change=change), self.assertRaises(ValueError):
                sampling_plan(self.data)

    def test_existing_media_is_untouched(self):
        self.manifest(self.row, dict(self.row, video_key="V0002"))
        self.frames.mkdir()
        (self.frames / "V0001").mkdir()
        protected = [self.frames / "V0001/00.png", self.frames / "V0002.mp4"]
        for path in protected:
            path.write_bytes(b"keep")
        (self.videos / "V0001.mp4").touch()
        self.assertEqual(materialize(self.data, self.videos, self.frames)["existing"], 2)
        self.assertTrue(all(p.read_bytes() == b"keep" for p in protected))

    @unittest.skipUnless(shutil.which(FFMPEG), "requires FFmpeg")
    def test_synthetic_video(self):
        source = self.videos / "V0001.mp4"
        subprocess.run([
            FFMPEG, "-nostdin", "-v", "error", "-f", "lavfi", "-i",
            "color=red:size=64x32:rate=2:duration=4", "-f", "lavfi", "-i",
            "color=blue:size=64x32:rate=2:duration=4", "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0", "-c:v", "mpeg4", "-n", str(source),
        ], check=True)
        original = source.read_bytes()
        self.manifest(dict(self.row, frame_times_s=list(range(7)) + [12]))
        with self.assertRaises(ValueError):
            materialize(self.data, self.videos, self.frames)
        self.assertFalse((self.frames / "V0001").exists())
        self.manifest(self.row, dict(self.row, video_key="V0002"))
        counts = materialize(self.data, self.videos, self.frames)
        self.assertEqual(counts, {"extracted": 1, "unavailable": 1, "existing": 0})
        images = load_frames(self.frames, "V0001")
        self.assertEqual(len(images), 8)
        for i, image in enumerate(images):
            self.assertEqual(image.size, (384, 384))
            self.assertLess(max(image.getpixel((192, 20))), 10)
            self.assertGreater(image.getpixel((192, 192))[0 if i < 4 else 2], 230)
        self.assertEqual(source.read_bytes(), original)
