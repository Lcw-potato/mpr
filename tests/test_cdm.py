"""Small CPU tests for quartet construction, readout and cross-fitting."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from mpr import cdm


def question(i, fold=1, video="v1"):
    return dict(sample_id=f"q{i}", fold=fold, video_key=video,
                discussion=[{"text": f"discussion {i}"}], goal="agreement", language="en",
                candidates=[f"reply {j}" for j in range(8)],
                reference_reply=f"reply {i}", answer_position=i + 1)


class MatchingTests(unittest.TestCase):
    def test_partitions_and_exclusions(self):
        rows = {f"q{i}": question(i) for i in range(8)}
        roster = list(cdm.sample_quartets(rows))
        self.assertEqual(len(roster), 2)
        vectors = {s: {"embedding": [i + 1, 1]} for i, s in enumerate(rows)}
        pairs = list(cdm.training_pairs(rows, 0, roster, vectors))
        self.assertEqual(len(pairs), 16)
        self.assertEqual(len({p["pair_id"] for p in pairs}), 16)
        for key in {p["match_id"] for p in pairs}:
            a, b = [p for p in pairs if p["match_id"] == key]
            self.assertEqual(a["indices"], b["indices"])
            self.assertEqual(set(a["indices"]),
                             {rows[p["sample_id"]]["answer_position"] - 1 for p in [a, b]})
        rows.pop("q0")
        self.assertEqual(len(list(cdm.training_pairs(rows, 0, roster, vectors))), 8)

    def test_fold_and_completeness_checks_before_fit(self):
        rows = {f"q{i}": question(i) for i in range(4)}
        roster = [dict(members=list(rows), near=1, cross_order=[0, 2, 1])]
        pairs = list(cdm.training_pairs(rows, 0, roster))
        feat = {p["pair_id"]: dict(margin=0, contrast=[0] * 512) for p in pairs}
        head = cdm.train_head(rows, 0, pairs, feat)
        self.assertEqual(head["choices"], 8)
        self.assertEqual(head["weights"], [0] * 513)
        with self.assertRaises(ValueError):
            cdm.train_head(rows, 0, pairs[:-1], feat)
        with self.assertRaises(ValueError):
            cdm.train_head(rows, 1, pairs, feat)

    def test_cosine(self):
        self.assertEqual(cdm.nearest([[0, 2], [1, 0], [0, 3], [3, 0]]), 1)
        with self.assertRaises(ValueError):
            cdm.nearest([[0, 0]] * 4)

    def test_external_roster(self):
        roster = [dict(members=["q0", "q1", "q2", "q3"], near=1, cross_order=[0, 2, 1])]
        with TemporaryDirectory() as folder:
            data = Path(folder) / "data"
            data.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "--resample --embeddings"):
                cdm.load_roster(folder)
            (data / "cdm_quartets.json").write_text(json.dumps(roster), encoding="utf-8")
            self.assertEqual(cdm.load_roster(folder), roster)
            self.assertEqual(cdm.load_roster(data), roster)

    def test_resample_without_roster(self):
        with TemporaryDirectory() as folder:
            data = Path(folder)
            rows = [question(i) for i in range(4)] + [question(4, 0, "held")]
            cdm._save(data / "task2.jsonl", rows)
            cdm._save(data / "finalists.jsonl", [dict(sample_id="q4", indices=[3, 4])])
            cdm._save(data / "vectors.jsonl", [
                dict(sample_id=f"q{i}", embedding=[i, 1]) for i in range(4)])
            cdm.main(["pairs", "--fold", "0", "--data", folder, "--output", folder,
                      "--finalists", str(data / "finalists.jsonl"), "--resample",
                      "--embeddings", str(data / "vectors.jsonl")])
            self.assertEqual(len(cdm._index(data / "pairs.jsonl", "pair_id")), 9)


class DecisionTests(unittest.TestCase):
    def test_readout_uses_hidden_contrast_and_equal_video_mass(self):
        x = [[0, 1], [0, -1], [0, 1]]
        w, scale = cdm.fit_readout(x, [1, -1, 1], ["a", "a", "b"])
        self.assertGreater(w[1], 0)
        self.assertEqual(w[0], 0)
        self.assertTrue(np.all(scale > 0))
        np.testing.assert_allclose(cdm.video_mass(["a", "a", "b"]), [0.25, 0.25, 0.5])
        np.testing.assert_allclose(cdm.fit_fusion(x, [1, -1, 1], ["a", "a", "b"]),
                                   cdm.fit_fusion([[0, 1]], [1], ["a"]))

    def test_all_held_questions_including_misses_and_missing_scores(self):
        held = {f"q{i}": question(i, 0, f"v{i//4}") for i in range(8)}
        sources = {"v0": "site:0", "v1": "site:1"}
        finalists = {}
        for i, sid in enumerate(held):
            # Three finalists per video include the correct option; one misses.
            base = i // 4 * 4
            ix = [base + 1, base] if i % 4 != 2 else [base + 2, base]
            finalists[sid] = dict(indices=ix, scores=[2, 1], updates=[0, 0])
        pairs = list(cdm.held_pairs(held, 0, finalists))
        features = {p["pair_id"]: dict(margin=1, contrast=[0] * 512) for p in pairs[1:]}
        head = dict(weights=[0] * 513, rms=[1] * 513)
        pred, splits = cdm.crossfit(held, sources, finalists, pairs, features, head)
        self.assertEqual(len(pred), 8)
        self.assertEqual(sorted(r["fit_questions"] for r in splits), [2, 3])
        self.assertEqual(pred[0]["prediction_position"], 2)
        self.assertIsNone(pred[0]["fusion_margin"])
        self.assertEqual(pred[0]["half"], pred[3]["half"])
        self.assertNotEqual(pred[0]["half"], pred[4]["half"])
        self.assertNotEqual(pred[3]["prediction_position"], 4)
        self.assertEqual(cdm._position(0.0, [0, 1], 1), 2)
        self.assertEqual(cdm._differences(finalists["q0"]), [-1, 0])
