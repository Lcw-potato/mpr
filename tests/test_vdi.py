"""Small synthetic VDI checks that run without frames or a language model."""
import json
import unittest

import numpy as np

from mpr import vdi


def question(sid, turns, label=1, video="source", fold=1, replies=("walk", "run")):
    return {
        "sample_id": sid, "video_key": video, "fold": fold, "language": "en", "goal": "tease",
        "discussion": [{"speaker": "A", "text": text} for text in turns],
        "candidates": list(replies), "answer_position": label, "reference_reply": replies[label - 1],
    }


def scores(sid, cut=0):
    return {
        "sample_id": sid, "video": [-2.0, -1.0], "text": [-4.0, -2.0],
        "empty_video": [-3.0, -3.0], "prefix_len": cut,
        "prefix_video": [-1.0, -3.0] if cut else None,
        "prefix_text": [-4.0, -4.0] if cut else None,
    }


class TestVDI(unittest.TestCase):
    def test_tokens_and_feature_boundaries(self):
        self.assertEqual(vdi.terms("The ＷＡＬＫ of 爱运动! 很 好"), {"walk", "爱运", "运动"})
        q = question("q", ["walk", "run"])
        weights = vdi._weights({"documents": 0, "df": {}})
        initial, update = vdi._features(q, scores("q", 1), weights)
        np.testing.assert_allclose(initial, [[1 / 3, 0, -2, 1], [1 / 3, 0.5, -1, 2]])
        np.testing.assert_allclose(update, [[-1, 0, 0, 1], [2, 2, 1, 0]])
        _, fallback = vdi._features(q, scores("q"), weights)
        np.testing.assert_allclose(fallback, [[0, 0, 0, 1], [0, 0, 1, 0]])

    def test_exclusion_and_pairing(self):
        early = question("early", ["slow"])
        late = question("late", ["slow", "fast", "sprint"], 2)
        held = question("held", ["red"], video="other", fold=0, replies=("blue", "green"))
        repeated = question("repeat", ["  RED "], replies=("rose", "ruby"))
        blocked = question("blocked", ["sky"], replies=("ＢＬＵＥ", "navy"))
        questions = [early, late, held, repeated, blocked]
        eligible = vdi.training_questions(questions, 0)
        self.assertEqual(eligible, [early, late])
        likelihoods = {"early": scores("early"), "late": scores("late", 1)}
        menus, pairs = vdi._training_menus(questions, eligible, likelihoods, {})
        self.assertEqual((len(menus), pairs), (2, [(1, 0)]))
        model = vdi.train(questions, likelihoods, 0)
        self.assertEqual(model["idf"]["documents"], 2)
        self.assertEqual(model["idf"]["df"]["slow"], 2)
        self.assertEqual(model["pairs"], 1)
        ranker = vdi.Ranker(json.loads(json.dumps(model)))
        del late["answer_position"], late["reference_reply"]
        prediction = ranker.predict(late, likelihoods["late"])
        self.assertEqual(prediction["indices"], [1, 0])
        self.assertGreater(prediction["updates"][0], prediction["updates"][1])
        self.assertAlmostEqual(sum(prediction["scores"]), 0)

    def test_prune_ineligible_replies(self):
        q = question("q", ["first"])
        blocked = question("second", ["same"], 2)
        held = question("held", ["same"], video="other", fold=0, replies=("blue", "green"))
        rows = [q, blocked, held]
        self.assertEqual(vdi._training_menus(rows, vdi.training_questions(rows, 0), {}, {}), ([], []))

    def test_video_mass_and_chronology(self):
        np.testing.assert_allclose(vdi._video_mass(["x", "x", "y"]), [0.25, 0.25, 0.5])
        menus = [np.array([[0.0], [1.0]])] * 2
        fit = vdi._fit(menus, [0, 1], ["x", "y"])
        self.assertAlmostEqual(fit["coefficients"][0], 0.0)
        fit = vdi._fit(menus, [0, 1], ["x", "y"], pairs=[(1, 0)])
        self.assertGreater(fit["coefficients"][0], 0.0)
        self.assertAlmostEqual(fit["rms"][0], 0.5)

    def test_ties_and_invalid_scores(self):
        fit = {"coefficients": [0.0] * 4}
        ranker = vdi.Ranker({"idf": {"documents": 0, "df": {}}, "initial": fit, "update": fit})
        row = question("x", ["hello"])
        self.assertEqual(ranker.predict(row, scores("x"))["indices"], [0, 1])
        for changes in ({"prefix_len": 1}, {"video": [1.0]}, {"text": [0, float("nan")]}):
            with self.assertRaises(ValueError):
                ranker.predict(row, {**scores("x"), **changes})
