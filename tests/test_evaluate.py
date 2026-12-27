"""Exercise the five-fold CLI with a tiny synthetic benchmark."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from mpr import evaluate


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class FoldTests(unittest.TestCase):
    def setUp(self):
        context = TemporaryDirectory()
        self.addCleanup(context.cleanup)
        self.root = Path(context.name)
        self.data = self.root / "data"
        self.runs = self.root / "runs"
        task1, task2, pairs = [], [], []
        for fold in range(5):
            video = f"v{fold}"
            prl, cdm = [], []
            for turn, gold in enumerate((1, 3)):
                sid = f"q{fold}-{turn}"
                key = dict(sample_id=sid, fold=fold, video_key=video)
                mechanisms = ["other", "exaggeration"]
                task1.append(dict(**key, mechanisms=mechanisms))
                menu = ["first", "second", "third"]
                task2.append(dict(**key, discussion=["comment", "reply"][:turn + 1],
                                  thread_id=video, goal="agreement", candidates=menu,
                                  answer_position=gold, reference_reply=menu[gold - 1]))
                answers = {c: dict(status="valid", prediction=mechanisms[::-1]) for c in evaluate.CONDITIONS}
                if turn == 0 and fold < 3:
                    condition = ("ordinary_text", "base_video", "specialist_video")[fold]
                    answers[condition] = dict(status="invalid", prediction=None)
                if turn == 0 and fold == 4:
                    answers["specialist_video"]["prediction"] = []
                prl.append(dict(**key, gold=mechanisms, answers=answers))
                ix = [0, 1] if fold == 4 and turn == 1 else [0, 2]
                cdm.append(dict(sample_id=sid, fold=fold, indices=ix, vdi_position=1,
                                prediction_position=gold if fold < 3 else 1))
            pairs.append(dict(pair_id=f"pair{fold}", video_key=video,
                              earlier_id=f"q{fold}-0", later_id=f"q{fold}-1"))
            write(self.runs / f"fold{fold}/prl/predictions.jsonl", prl)
            write(self.runs / f"fold{fold}/cdm/predictions.jsonl", cdm)
        write(self.data / "task1.jsonl", task1)
        write(self.data / "task2.jsonl", task2)
        write(self.data / "adjacent_pairs.jsonl", pairs)

    def test_aggregate_cli(self):
        path = self.root / "metrics.json"
        with redirect_stdout(StringIO()) as output:
            evaluate.main(["--data", str(self.data), "--runs", str(self.runs), "--output", str(path)])
        result = json.loads(output.getvalue())
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result)
        self.assertEqual(result["task1"]["planned"], 10)
        self.assertEqual(result["task1"]["common_valid"], 7)
        self.assertEqual(result["task1"]["metrics"]["specialist_video"]["correct_on_panel"], 6)
        t = result["task2"]
        self.assertEqual(t["metrics"]["top2"]["correct"], 9)
        self.assertEqual(t["metrics"]["mpr"]["accuracy"], 0.8)
        self.assertEqual(t["metrics"]["vdi"]["correct"], 5)
        self.assertEqual(t["adjacent"]["mpr"]["correct"], 3)
        self.assertEqual(t["adjacent"]["mpr"]["repeated_choice"], 2)
        self.assertEqual(t["adjacent"]["vdi"]["correct"], 0)
        self.assertEqual(result["joint"]["common_valid"], 8)
        self.assertEqual(result["joint"]["mpr"]["correct"], 5)

    def test_missing_or_duplicate_sample(self):
        path = self.runs / "fold0/prl/predictions.jsonl"
        rows = list(evaluate.read_jsonl(path))
        for replacement in (rows[:1], rows * 2, [dict(rows[0], fold=2), rows[1]]):
            write(path, replacement)
            with self.assertRaises(ValueError):
                evaluate.evaluate(self.data, self.runs, "task1")
        self.assertEqual(set(evaluate.evaluate(self.data, self.runs, "task2")), {"task2"})

    def test_wrong_labels_or_incomplete_prl_conditions(self):
        path = self.runs / "fold1/prl/predictions.jsonl"
        a, b = evaluate.read_jsonl(path)
        for change in ({"gold": ["other"]}, {"video_key": "wrong"}, {"answers": {}}):
            write(path, [dict(a, **change), b])
            with self.assertRaises(ValueError):
                evaluate.evaluate(self.data, self.runs, "task1")

    def test_position_index_conventions(self):
        path = self.runs / "fold1/cdm/predictions.jsonl"
        a, b = evaluate.read_jsonl(path)
        for change in ({"indices": [1, 3]}, {"indices": [0, 0]}, {"prediction_position": 0},
                       {"prediction_position": 2}, {"vdi_position": None}, {"answer_position": 2}):
            write(path, [dict(a, **change), b])
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate.evaluate(self.data, self.runs, "task2")
        self.assertEqual(set(evaluate.evaluate(self.data, self.runs, "task1")), {"task1"})
