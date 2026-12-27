"""Aggregate five held-video folds using the references in ViPragBench.

Each fold contributes foldN/prl/predictions.jsonl and/or foldN/cdm/predictions.jsonl.
Accuracies are proportions. Video macro scores give every represented video equal weight.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import fmean

from . import prl
from .data import iter_rows, read_jsonl


CONDITIONS = {f"{model}_{view}" for model in ("base", "ordinary", "specialist")
              for view in ("text", "video")}
POSITIONS = {"vdi": "vdi_position", "native": "native_position", "readout": "readout_position",
             "native_fusion": "native_fusion_position", "mpr": "prediction_position"}


def _load(data, runs, task):
    stage = "prl" if task == "task1" else "cdm"
    questions, predictions, folds = {}, {}, {}
    for row in iter_rows(data, task):
        sid, video, fold = row["sample_id"], row["video_key"], row["fold"]
        if (type(fold) is not int or fold not in range(5) or sid in questions
                or folds.setdefault(video, fold) != fold):
            raise ValueError(f"Duplicate ID or invalid video fold for {sid}")
        questions[sid] = row
    for fold in range(5):
        path = Path(runs) / f"fold{fold}" / stage / "predictions.jsonl"
        expected = {s for s, q in questions.items() if q["fold"] == fold}
        if not expected:
            raise ValueError(f"No held {task} rows in fold {fold}")
        for row in read_jsonl(path):
            sid = row["sample_id"]
            if sid not in expected or type(row.get("fold")) is not int or row["fold"] != fold:
                raise ValueError(f"{path} has a duplicate, unknown or wrong-fold sample {sid}")
            expected.remove(sid)
            predictions[sid] = row
        if expected:
            raise ValueError(f"{path} is missing {len(expected)} samples including {min(expected)}")
    return questions, predictions


def _devices(labels):
    return prl.parse_answer(json.dumps({"Mechanism": labels}), "Mechanism")


def _task1(questions, predictions):
    for sid, q in questions.items():
        row = predictions[sid]
        if (row["video_key"] != q["video_key"] or _devices(row["gold"]) != _devices(q["mechanisms"])
                or set(row["answers"]) != CONDITIONS):
            raise ValueError(f"Incorrect video, gold labels or PRL conditions for {sid}")
        for name, answer in row["answers"].items():
            status, value = answer["status"], answer["prediction"]
            if status == "valid":
                _devices(value)
            elif value is not None or status not in {"invalid", "invalid_parse", "non_eos", "over_length", "error"}:
                raise ValueError(f"Inconsistent PRL status for {sid} in {name}")
    return prl.summarize(list(predictions.values()))


def _rates(items):
    """Pool all observations, then average within each video for the macro score."""
    groups = defaultdict(list)
    for video, hit in items:
        groups[video].append(hit)
    n = sum(map(len, groups.values()))
    correct = sum(map(sum, groups.values()))
    return dict(total=n, correct=correct, videos=len(groups), accuracy=correct / n if n else None,
                video_macro_accuracy=fmean(map(fmean, groups.values())) if n else None)


def _pairs(data, questions):
    pairs, ids = [], set()
    for row in iter_rows(data, "adjacent_pairs"):
        a, b = row["earlier_id"], row["later_id"]
        before, after = questions[a], questions[b]
        if (row["pair_id"] in ids or row["video_key"] != before["video_key"]
                or before["discussion"] != after["discussion"][:-1]
                or before["answer_position"] == after["answer_position"]
                or any(before[k] != after[k] for k in ("video_key", "thread_id", "goal", "candidates"))):
            raise ValueError(f"Invalid adjacent pair {row['pair_id']}")
        ids.add(row["pair_id"])
        pairs.append((a, b))
    if len(set(pairs)) != len(pairs):
        raise ValueError("Repeated adjacent pair")
    return pairs


def _task2(data, questions, predictions):
    methods = {k: field for k, field in POSITIONS.items()
               if k == "mpr" or any(field in row for row in predictions.values())}
    hits = {}
    for sid, q in questions.items():
        row, gold, menu = predictions[sid], q["answer_position"], q["candidates"]
        if (type(gold) is not int or not 1 <= gold <= len(menu) or menu[gold - 1] != q["reference_reply"]
                or any(row[k] != q[k] for k in ("answer_position", "reference_reply", "video_key") if k in row)):
            raise ValueError(f"Incorrect reference position for {sid}")
        ix = row["indices"]
        if (not isinstance(ix, list) or len(ix) != 2 or ix[0] == ix[1]
                or any(type(i) is not int or not 0 <= i < len(menu) for i in ix)):
            raise ValueError(f"Invalid zero-based shortlist for {sid}")
        hits[sid] = {"top2": gold - 1 in ix}
        for name, field in methods.items():
            position = row.get(field)
            if type(position) is not int or position - 1 not in ix:
                raise ValueError(f"Missing or invalid one-based {field} for {sid}")
            hits[sid][name] = position == gold

    pairs = _pairs(data, questions)
    single, adjacent = {}, {}
    for name in ("top2", *methods):
        single[name] = _rates((q["video_key"], hits[sid][name]) for sid, q in questions.items())
        adjacent[name] = _rates((questions[a]["video_key"], hits[a][name] and hits[b][name])
                                for a, b in pairs)
        if name in methods:
            field = methods[name]
            adjacent[name]["repeated_choice"] = sum(predictions[a][field] == predictions[b][field]
                                                    for a, b in pairs)
    return dict(questions=len(questions), metrics=single, adjacent_pairs=len(pairs), adjacent=adjacent), hits


def _joint(prl_rows, questions, hits):
    # Joint recovery uses the two video answers, independent of the four other conditions.
    panel = []
    for sid, q in questions.items():
        row = prl_rows.get(sid)
        if row is None or row["video_key"] != q["video_key"] or row["fold"] != q["fold"]:
            raise ValueError(f"Inconsistent Task 1 and Task 2 identity for {sid}")
        if all(row["answers"][key]["status"] == "valid" for key in ("base_video", "specialist_video")):
            exact = set(row["answers"]["specialist_video"]["prediction"]) == set(row["gold"])
            panel.append((q["video_key"], exact, hits[sid]["mpr"]))
    return dict(planned=len(questions), common_valid=len(panel),
                specialist_video=_rates((v, exact) for v, exact, _ in panel),
                reply=_rates((v, hit) for v, _, hit in panel),
                mpr=_rates((v, exact and hit) for v, exact, hit in panel))


def evaluate(data, runs, task="both"):
    if task not in {"both", "task1", "task2"}:
        raise ValueError("Expected both, task1 or task2")
    result = {}
    if task in ("both", "task1"):
        questions, prl_rows = _load(data, runs, "task1")
        result["task1"] = _task1(questions, prl_rows)
    if task in ("both", "task2"):
        questions, cdm_rows = _load(data, runs, "task2")
        result["task2"], hits = _task2(data, questions, cdm_rows)
    if task == "both":
        result["joint"] = _joint(prl_rows, questions, hits)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--task", choices=("both", "task1", "task2"), default="both")
    parser.add_argument("--output", type=Path, help="Also save the metrics as JSON")
    args = parser.parse_args(argv)
    report = json.dumps(evaluate(args.data, args.runs, args.task), indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
