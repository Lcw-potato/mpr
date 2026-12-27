"""Contextual decision modeling for Task 2.

Each pairs.jsonl row is one discussion with two zero-based menu indices. A
match_id joins the two discussions that share replies. The specialist supplies
one aligned margin and 512-dimensional contrast per pair_id. All training
uses complete quartets. Every held question receives an independent decision,
even when its reference did not make the shortlist.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata

import numpy as np


PARTITIONS = (((0, 1), (2, 3)), ((0, 2), (1, 3)), ((0, 3), (1, 2)))


def load_roster(data):
    """Find the fixed quartet assignments in the benchmark data directory."""
    root = Path(data)
    for folder in (root, root / "data"):
        path = folder / "cdm_quartets.json"
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    raise FileNotFoundError(
        f"Missing cdm_quartets.json in {root} or {root / 'data'}. "
        "Use the benchmark roster or regenerate groups with --resample --embeddings FILE."
    )


def _index(path, key):
    from .data import read_jsonl

    rows = {}
    for row in read_jsonl(path):
        if row[key] in rows:
            raise ValueError(f"Duplicate {key} {row[key]} in {path}")
        rows[row[key]] = row
    return rows


def _save(path, rows):
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            print(json.dumps(row, allow_nan=False, ensure_ascii=False), file=stream)


def _norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def _discussion(row):
    return tuple(_norm(turn["text"]) for turn in row["discussion"])


def _hash(*parts):
    text = json.dumps(parts, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def _compatible(rows):
    replies = {_norm(q["reference_reply"]) for q in rows}
    return (len({(q["video_key"], q["goal"], q["language"]) for q in rows}) == 1
            and len({_discussion(q) for q in rows}) == len(replies) == len(rows)
            and all(replies <= set(map(_norm, q["candidates"])) for q in rows))


def sample_quartets(train):
    """Greedy disjoint, mutually eligible groups with a two-quartet video cap."""
    groups = defaultdict(list)
    by_video = defaultdict(list)
    for sid, q in train.items():
        groups[q["video_key"], q["goal"], q["language"]].append(sid)
    for (video, _, _), members in sorted(groups.items()):
        pool = sorted(members, key=lambda s: _hash("joint-native-quartet-order", s))
        while len(pool) >= 4:
            chosen = [pool.pop(0)]
            for sid in pool:
                if _compatible([train[s] for s in [*chosen, sid]]):
                    chosen.append(sid)
                    if len(chosen) == 4:
                        break
            if len(chosen) == 4:
                pool = [s for s in pool if s not in chosen]
                key = _hash("joint-native-quartet", sorted(chosen))
                by_video[video].append((key, chosen))
    for video in sorted(by_video):
        for key, members in sorted(by_video[video])[:2]:
            order = sorted(range(3), key=lambda j: _hash("joint-native-cross", key, j))
            yield dict(members=members, cross_order=order)


def nearest(embeddings):
    """Select the matching with the largest mean within-pair cosine."""
    x = np.asarray(embeddings, dtype=np.float32)
    if x.ndim != 2 or len(x) != 4 or not np.isfinite(x).all():
        raise ValueError("Expected four finite discussion vectors of equal width")
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if (lengths == 0).any():
        raise ValueError("Zero discussion embedding")
    unit = x / lengths
    similarity = unit @ unit.T
    return int(np.argmax([np.mean([similarity[a, b] for a, b in partition])
                          for partition in PARTITIONS]))


def _choice(fold, panel, sid, indices, quartet_id=None, match_id=None):
    # Bind feature IDs to the fold's adapter and to the actual displayed order.
    pair_id = _hash(fold, panel, sid, indices)
    return dict(pair_id=pair_id, sample_id=sid, indices=indices, panel=panel,
                quartet_id=quartet_id, match_id=match_id)


def training_pairs(train, fold, roster, embeddings=None):
    used = set()
    counts = Counter()
    for block in roster:
        ids = block["members"]
        if any(s not in train for s in ids):
            continue  # One overlap disqualifies the entire quartet.
        rows = [train[s] for s in ids]
        video = rows[0]["video_key"]
        counts[video] += 1
        if (len(ids) != 4 or used.intersection(ids) or counts[video] > 2
                or not _compatible(rows) or any(q["fold"] == fold for q in rows)):
            raise ValueError(f"Invalid training quartet {ids}")
        used.update(ids)
        quartet_id = "+".join(ids)
        near = (block["near"] if embeddings is None else
                nearest([embeddings[s]["embedding"] for s in ids]))
        crossed = next(j for j in block["cross_order"] if j != near)
        for panel, splitting in (("near", near), ("crossed", crossed)):
            for i, (a, b) in enumerate(PARTITIONS[splitting]):
                match = f"{quartet_id}/{panel}/{i}"
                replies = {_norm(rows[j]["reference_reply"]) for j in (a, b)}
                for j in (a, b):
                    indices = [k for k, text in enumerate(rows[j]["candidates"])
                               if _norm(text) in replies]
                    if len(indices) != 2:
                        raise ValueError(f"Ambiguous menu for {ids[j]}")
                    yield _choice(fold, panel, ids[j], indices, quartet_id, match)


def held_pairs(held, fold, finalists):
    if held.keys() != finalists.keys():
        raise ValueError("Finalists must cover exactly the requested fold")
    for sid, q in held.items():
        indices = finalists[sid]["indices"]
        if (len(indices) != 2 or len(set(indices)) != 2 or
                any(type(i) is not int or not 0 <= i < len(q["candidates"]) for i in indices)):
            raise ValueError(f"Invalid finalists for {sid}")
        # VDI gives leader first. Display A and B in the public menu order.
        yield _choice(fold, "held", sid, sorted(indices))


def video_mass(videos):
    counts = Counter(videos)
    if not counts:
        raise ValueError("No eligible training examples")
    return np.array([1.0 / (len(counts) * counts[v]) for v in videos])


def fit_readout(features, signs, videos):
    """Fit a residual margin with full-batch Adam and video-weighted binary CE."""
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(signs, dtype=np.float64)
    mass = video_mass(videos)
    rms = np.sqrt((mass @ np.square(x)).clip(min=1e-12))
    z = x / rms
    weights = np.zeros(x.shape[1])
    first = np.zeros_like(weights)
    second = np.zeros_like(weights)
    for step in range(1, 161):
        margin = y * (x[:, 0] + z @ weights)
        grad = z.T @ (-mass * y * np.exp(-np.logaddexp(0, margin))) + 0.05 * weights
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        weights -= 0.012 * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
    return weights, rms


def fit_fusion(features, signs, videos):
    """Newton fit without intercept, with the training scale absorbed in gamma."""
    x = np.asarray(features, dtype=np.float64)
    mass = video_mass(videos)
    rms = np.maximum(np.sqrt(mass @ np.square(x)), 1e-8)
    z = np.asarray(signs)[:, None] * (x / rms)
    w = np.zeros(x.shape[1])

    def loss(coef):
        return mass @ np.logaddexp(0, -z @ coef) + 0.005 * (coef @ coef)

    for _ in range(60):
        wrong = np.exp(-np.logaddexp(0, z @ w))
        grad = 0.01 * w - (mass * wrong) @ z
        if np.max(np.abs(grad)) < 1e-8:
            return w / rms
        hess = z.T @ ((mass * wrong * (1 - wrong))[:, None] * z) + 0.01 * np.eye(len(w))
        step = np.linalg.solve(hess, grad)
        rate, old = 1.0, loss(w)
        while rate > 1e-8 and loss(w - rate * step) > old:
            rate *= 0.5
        w -= rate * step
    raise RuntimeError("Score fusion failed to converge")


def _feature(row):
    if row is None or row.get("margin") is None or row.get("contrast") is None:
        return None
    x = np.array([row["margin"], *row["contrast"]], dtype=np.float32)
    if x.shape != (513,) or not np.isfinite(x).all():
        raise ValueError(f"Invalid specialist features for {row['pair_id']}")
    return x


def train_head(train, fold, pairs, features):
    """Verify the two complementary choices per match before training."""
    groups = defaultdict(list)
    for p in pairs:
        groups[p["quartet_id"]].append(p)
    roster = []
    for key, group in groups.items():
        # Reconstruct both partitions to reject incomplete or mixed-fold files.
        ids = key.split("+")
        if len(ids) != 4 or not set(ids) <= train.keys():
            raise ValueError(f"Unknown or held training participant in {key}")
        partition = {}
        for panel in ("near", "crossed"):
            first = {ids.index(p["sample_id"]) for p in group
                     if p["match_id"] == f"{key}/{panel}/0"}
            if len(first) != 2 or 0 not in first:
                raise ValueError(f"Incomplete {panel} matching for {key}")
            partition[panel] = max(first) - 1
        if partition["near"] == partition["crossed"]:
            raise ValueError(f"Repeated partition for {key}")
        roster.append(dict(members=ids, near=partition["near"], cross_order=[partition["crossed"]]))
    expected = list(training_pairs(train, fold, roster))
    if sorted(pairs, key=lambda p: p["pair_id"]) != sorted(expected, key=lambda p: p["pair_id"]):
        raise ValueError("Training comparisons do not match the requested fold and menus")
    data, labels, videos = [], [], []
    for p in expected:
        q = train[p["sample_id"]]
        x = _feature(features.get(p["pair_id"]))
        if x is None:
            raise ValueError(f"Missing training feature {p['pair_id']}")
        data.append(x)
        labels.append(1 if q["answer_position"] - 1 == p["indices"][0] else -1)
        videos.append(q["video_key"])
    weights, rms = fit_readout(data, labels, videos)
    return dict(weights=weights.tolist(), rms=rms.tolist(), quartets=len(groups),
                choices=len(data), videos=len(set(videos)))


def _differences(record):
    sign = 1 if record["indices"][0] < record["indices"][1] else -1
    differences = []
    for name in ("scores", "updates"):
        values = record.get(name)
        if values is None or None in values:
            return None
        a, b = values
        if not np.isfinite([a, b]).all() or (name == "scores" and a < b):
            raise ValueError(f"Invalid VDI {name} for {record['sample_id']}")
        differences.append(sign * (a - b))
    return differences


def _position(margin, indices, leader):
    if margin is None or margin == 0:
        return leader + 1
    return indices[int(margin < 0)] + 1


def crossfit(held, sources, finalists, pairs, features, head):
    """Fit on the opposite half of the fold for each scoring video.

    Only shared-text filtering and calibration use held-fold references. A
    missing feature or a tie falls back to the original VDI leader.
    """
    names = {q["video_key"] for q in held.values()}
    ordered = sorted(names, key=lambda v: hashlib.sha256(
        ("turn-finalist-v1/" + sources[v]).encode()).digest())
    halves = {v: i % 2 for i, v in enumerate(ordered)}
    coefficients = np.array(head["weights"]) / np.array(head["rms"])
    predictions, choices, replies, inputs = {}, {}, {}, {}
    for p in pairs:
        sid, ix = p["sample_id"], p["indices"]
        q, f = held[sid], finalists[sid]
        choices[sid] = ix
        replies[sid] = {_norm(q["candidates"][i]) for i in ix}
        x = _feature(features.get(p["pair_id"]))
        native = readout = None
        delta = _differences(f)
        if x is not None:
            native = float(x[0])
            readout = float(np.float32(native + x @ coefficients))
            if delta is not None:
                inputs[sid] = {"native": [native, *delta], "readout": [readout, *delta]}
        leader = f["indices"][0]
        predictions[sid] = dict(sample_id=sid, fold=q["fold"], half=halves[q["video_key"]],
                                indices=ix, vdi_position=leader + 1,
                                native_position=_position(native, ix, leader),
                                readout_position=_position(readout, ix, leader),
                                native_margin=native, readout_margin=readout)

    splits = []
    for half in (0, 1):
        target = {s for s, r in predictions.items() if r["half"] == half}
        bodies = {_discussion(held[s]) for s in target}
        blocked = {_norm(held[s]["reference_reply"]) for s in target}
        for s in target:
            blocked.update(replies[s])
        fit = [s for s, q in held.items()
               if s not in target and s in inputs and q["answer_position"] - 1 in choices[s]
               and _discussion(q) not in bodies and replies[s].isdisjoint(blocked)]
        labels = [1 if held[s]["answer_position"] - 1 == choices[s][0] else -1 for s in fit]
        videos = [held[s]["video_key"] for s in fit]
        if not fit:
            raise ValueError(f"No eligible fusion training questions for scoring half {half}")
        gamma = {name: fit_fusion([inputs[s][name] for s in fit], labels, videos).tolist()
                 for name in ("native", "readout")}
        splits.append(dict(scoring_half=half, fit_questions=len(fit), fit_videos=len(set(videos)),
                           scored_questions=len(target), gamma=gamma))
        for sid in target:
            leader = finalists[sid]["indices"][0]
            for name, field in (("native", "native_fusion"), ("readout", "fusion")):
                margin = float(np.dot(inputs[sid][name], gamma[name])) if sid in inputs else None
                position = _position(margin, choices[sid], leader)
                predictions[sid][field + "_margin"] = margin
                predictions[sid]["prediction_position" if name == "readout"
                                 else "native_fusion_position"] = position
    return list(predictions.values()), splits


def run(args):
    from .data import iter_rows
    from .vdi import training_questions

    rows = list(iter_rows(args.data, "task2"))
    allowed = {q["sample_id"] for q in training_questions(rows, args.fold, data=args.data)}
    train = {q["sample_id"]: q for q in rows if q["sample_id"] in allowed}
    held = {q["sample_id"]: q for q in rows if q["fold"] == args.fold}
    if not held or not train or ({q["video_key"] for q in train.values()} &
                                 {q["video_key"] for q in held.values()}):
        raise ValueError("Expected nonempty, video-disjoint training and evaluation sets")
    finalists = _index(args.finalists, "sample_id")
    evaluation = list(held_pairs(held, args.fold, finalists))
    args.output.mkdir(parents=True, exist_ok=True)

    if args.command == "pairs":
        embeddings = _index(args.embeddings, "sample_id") if args.embeddings else None
        if args.resample and embeddings is None:
            raise ValueError("--resample requires --embeddings")
        roster = sample_quartets(train) if args.resample else load_roster(args.data)
        training = list(training_pairs(train, args.fold, roster, embeddings))
        if not training:
            raise ValueError("No eligible quartets. For new data use --resample with --embeddings.")
        _save(args.output / "pairs.jsonl", training + evaluation)
        print(json.dumps(dict(quartets=len(training) // 8, train=len(training), held=len(held))))
        return

    pairs = _index(args.pairs, "pair_id")
    features = _index(args.features, "pair_id")
    if features.keys() - pairs.keys():
        raise ValueError("Feature file includes unknown comparisons")
    if {k: p for k, p in pairs.items() if p["panel"] == "held"} != {
            p["pair_id"]: p for p in evaluation}:
        raise ValueError("Held comparisons disagree with this fold's VDI finalists")
    training = [p for p in pairs.values() if p["panel"] != "held"]
    head = train_head(train, args.fold, training, features)
    sources = {r["video_key"]: r["platform"] + ":" + r["video_id"]
               for r in iter_rows(args.data, "videos")}
    predictions, splits = crossfit(held, sources, finalists, evaluation, features, head)
    _save(args.output / "predictions.jsonl", predictions)
    result = dict(fold=args.fold, readout=head, fusion=splits)
    (args.output / "weights.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    hits = {k: sum(r[k] == held[r["sample_id"]]["answer_position"] for r in predictions)
            for k in predictions[0] if k.endswith("_position")}
    print(json.dumps(dict(questions=len(predictions), hits=hits)))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    pairs = commands.add_parser("pairs", help="Prepare specialist comparisons")
    pairs.add_argument("--embeddings", type=Path,
                       help="Recompute near pairs from JSONL sample_id and embedding vectors")
    pairs.add_argument("--resample", action="store_true",
                       help="Regenerate quartets with public IDs instead of using the paper roster")
    fit = commands.add_parser("fit", help="Train the readout and cross-fit both fusion variants")
    fit.add_argument("--pairs", type=Path, required=True)
    fit.add_argument("--features", type=Path, required=True,
                     help="JSONL with pair_id, margin and 512-element contrast")
    for cmd in (pairs, fit):
        cmd.add_argument("--data", type=Path, required=True)
        cmd.add_argument("--fold", type=int, choices=range(5), required=True)
        cmd.add_argument("--finalists", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
    run(parser.parse_args(argv))


if __name__ == "__main__":
    main()
