"""Check Task 1 templates, targets and scoring on CPU."""

from importlib.util import find_spec
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from mpr import prl


def example(index=0):
    return {
        "video_key": f"video-{index // 2}",
        "sample_id": f"row-{index}",
        "selection_rank": index,
        "discussion": [
            {"speaker": "User 1", "text": "The race is easy."},
            {"speaker": "User 2", "text": "Sure, effortless!"},
        ],
        "intent_options": {x: f"meaning {x}" for x in "ABCD"},
        "target_options": {x: f"target {x}" for x in "EFGH"},
        "intent_labels": ["C", "A"],
        "target_label": "G",
        "mechanisms": ["polarity_reversal", "contrast_with_context"],
    }


def templates():
    return {"system": "Synthetic test", **{
        field: f"Test {field}\n__TASK_INPUT_JSON__\nEnd\n" for field in prl.FIELDS
    }}


class TestGuidance(unittest.TestCase):
    def test_load_from_dataset_or_parent(self):
        with TemporaryDirectory() as folder:
            data = Path(folder) / "data"
            data.mkdir()
            with self.assertRaisesRegex(FileNotFoundError, "guidance.json"):
                prl.load_guidance(folder)
            (data / "guidance.json").write_text(json.dumps(templates()), encoding="utf-8-sig")
            self.assertEqual(prl.load_guidance(folder), templates())
            self.assertEqual(prl.load_guidance(data), templates())

    def test_invalid_templates(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "guidance.json"
            for payload in ({}, dict(templates(), system=" "), dict(templates(), Intent=None),
                            dict(templates(), Target="missing"), dict(templates(), Mechanism="__TASK_INPUT_JSON__" * 2)):
                path.write_text(json.dumps(payload), encoding="utf-8")
                with self.subTest(payload=payload), self.assertRaisesRegex(ValueError, "guidance.json"):
                    prl.load_guidance(folder)

    def test_train_and_evaluate_use_same_templates(self):
        with TemporaryDirectory() as folder, patch.object(prl, "train") as train, patch.object(prl, "evaluate") as evaluate:
            root = Path(folder)
            (root / "guidance.json").write_text(json.dumps(templates()), encoding="utf-8")
            (root / "task1.jsonl").write_text(json.dumps(dict(example(), fold=0)), encoding="utf-8")
            pool = root / "pool.jsonl"
            pool.write_text(json.dumps(dict(example(2), fold=1)), encoding="utf-8")
            args = ["--data", folder, "--frames", folder, "--model", folder,
                    "--fold", "0", "--output", str(root / "out")]
            prl.main(args + ["--pool", str(pool), "--max-steps", "1", "--evaluate"])
            self.assertEqual(train.call_args.args[1].guidance, templates())
            self.assertEqual(evaluate.call_args.args[1].guidance, templates())
            prl.main(args + ["--evaluate-only"])
            self.assertEqual(evaluate.call_count, 2)
            self.assertEqual(evaluate.call_args.args[1].guidance, templates())


class TestFields(unittest.TestCase):
    def test_visible_inputs(self):
        row = example()
        visible = {k: row[k] for k in ("discussion", "intent_options", "target_options")}
        guidance = templates()
        for field in prl.FIELDS:
            text = prl.prompt(row, field, guidance)
            self.assertEqual(text, prl.prompt(visible, field, guidance))
            self.assertTrue(text.startswith(f"Test {field}\n"))
            self.assertTrue(text.endswith("\nEnd\n"))
            data = json.loads(next(line for line in text.splitlines() if line.startswith("{")))
            self.assertEqual(data["comments"], "Parent comment by User 1: The race is easy.\nReply 1 by User 2: Sure, effortless!")
            self.assertEqual(data["IntentOptions"], row["intent_options"])
            self.assertEqual(data["TargetOptions"], row["target_options"])

    def test_canonical_answers(self):
        row = example()
        self.assertEqual(prl.completion(row, "Intent"), '{"Intent":"AC"}')
        self.assertEqual(prl.completion(row, "Target"), '{"Target":"G"}')
        self.assertEqual(prl.completion(row, "Mechanism"),
                         '{"Mechanism":["contrast_with_context","polarity_reversal"]}')

    def test_strict_mechanism_parser(self):
        self.assertEqual(prl.parse_answer('{"Mechanism":[]}', "Mechanism"), [])
        for response in (
            '{"Mechanism":["other","other"]}', '{"Mechanism":["unrecognized"]}',
            '{"Mechanism":[],"Mechanism":[]}', '{"Mechanism":[],"Target":"G"}',
            '{"Mechanism":["other","understatement","exaggeration","sarcasm_marker"]}',
            'Answer: {"Mechanism":[]}', '{"Mechanism":[{}]}',
        ):
            with self.subTest(response=response), self.assertRaises(ValueError):
                prl.parse_answer(response, "Mechanism")

    @unittest.skipUnless(find_spec("torch"), "requires PyTorch")
    def test_supervised_tokens(self):
        import torch

        class Tokenizer:
            @staticmethod
            def encode(text, add_special_tokens):
                assert text == '{"Target":"G"}<|im_end|>\n'
                assert not add_special_tokens
                return [4, 5, 6]

        prefix = {
            "input_ids": torch.tensor([[1, 2, 3]]),
            "attention_mask": torch.ones(1, 3, dtype=torch.long),
            "mm_token_type_ids": torch.tensor([[0, 2, 0]]),
            "video_grid_thw": torch.tensor([[4, 24, 24]]),
        }
        result = prl.training_batch(prefix, Tokenizer(), prl.completion(example(), "Target"))
        self.assertEqual(result["input_ids"].tolist(), [[1, 2, 3, 4, 5, 6]])
        self.assertEqual(result["labels"].tolist(), [[-100, -100, -100, 4, 5, 6]])
        self.assertEqual(result["mm_token_type_ids"].tolist(), [[0, 2, 0, 0, 0, 0]])
        self.assertEqual(result["attention_mask"].tolist(), [[1, 1, 1, 1, 1, 1]])
        self.assertIs(result["video_grid_thw"], prefix["video_grid_thw"])
        self.assertNotIn("labels", prefix)


class TestSchedule(unittest.TestCase):
    def test_every_field_once_per_pass(self):
        rows = [example(i) for i in range(7)]
        expected = [(row["sample_id"], f) for row in rows for f in prl.FIELDS]
        orders = []
        for phase in prl.PHASES[:2]:
            groups = list(prl.batches(rows, phase))
            self.assertEqual([len(g) for g in groups], [4, 4, 4, 4, 4, 1])
            order = [(row["sample_id"], f) for g in groups for row, f in g]
            self.assertCountEqual(order, expected)
            self.assertEqual(groups[:2], list(prl.batches(rows, phase, 2)))
            orders.append(order)
        self.assertNotEqual(*orders)

    def test_specialist_uses_distinct_comments_and_selection_rank(self):
        rows = [example(i) for i in range(200)]
        phase = prl.PHASES[2]
        groups = list(prl.batches(rows, phase))
        self.assertEqual(len(groups), 128)
        self.assertTrue(all(len(g) == 1 and g[0][1] == "Mechanism" for g in groups))
        self.assertEqual(len({g[0][0]["sample_id"] for g in groups}), 128)
        self.assertEqual(groups, list(prl.batches(rows[::-1], phase)))
        self.assertEqual(groups[:1], list(prl.batches(rows, phase, 1)))

    def test_video_overlap_rejected(self):
        with self.assertRaises(ValueError):
            prl.validate_split([example(0)], [example(1)])
        prl.validate_split([example(0)], [example(2)])


class TestEvaluation(unittest.TestCase):
    def test_common_panel_and_video_weighting(self):
        records = []
        for i in range(4):
            row = example(i)
            a = {"status": "valid", "prediction": row["mechanisms"][::-1]}
            b = {"status": "valid", "prediction": []} if i == 2 else a
            records.append({"video_key": row["video_key"], "gold": row["mechanisms"],
                            "answers": {"base_video": a, "specialist_video": b}})
        records[3]["answers"]["base_video"] = {"status": "non_eos", "prediction": None}
        summary = prl.summarize(records)
        self.assertEqual(summary["common_valid"], 3)
        self.assertEqual(summary["metrics"]["base_video"]["accuracy"], 1.0)
        metrics = summary["metrics"]["specialist_video"]
        self.assertEqual(metrics["valid"], 4)
        self.assertAlmostEqual(metrics["accuracy"], 2 / 3)
        self.assertAlmostEqual(metrics["video_macro_accuracy"], 0.5)
