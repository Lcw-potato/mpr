"""Train the two VDI rankers on CPU and export held-fold finalists for CDM.

The optional vdi_splits.json stores the sampling order, duplicate exclusions
and overlap checks from before anonymization. A digest ties it to the ordered
menus and folds. Other datasets use the supplied questions and IDs.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import unicodedata

import numpy as np

_STOP = set("the and for that this with you your but not what are have was they there from just like".split())
_HAN = re.compile(r"[\u3400-\u9fff]")
_WORDS = re.compile(r"[a-z]{3,}|[\u3400-\u9fff]+")


def _norm(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def _body(row):
    return tuple(_norm(t["text"]) for t in row["discussion"])


def _context(row, cut=None):
    turns = tuple((t["speaker"], t["text"]) for t in row["discussion"][:cut])
    return row["video_key"], row["language"], row["goal"], turns


def _group(row):
    ref = _norm(row["reference_reply"])
    script = "han" if _HAN.search(ref) else "latin" if re.search("[a-z]", ref) else "other"
    return row["video_key"], row["language"], row["goal"], script


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _split(questions, data=None):
    if data is None or len(questions) != 9008:
        return {}
    path = Path(data) / "vdi_splits.json"
    if not path.is_file():
        path = Path(data) / "data" / "vdi_splits.json"
    if not path.is_file():
        return {}
    digest = hashlib.sha256()
    for row in sorted(questions, key=lambda r: r["sample_id"]):
        fields = [row[k] for k in ("sample_id", "video_key", "fold", "language", "goal", "candidates")]
        digest.update((_json(fields) + "\n").encode())
    split = json.loads(path.read_text(encoding="utf-8"))
    return split if digest.hexdigest() == split["roster_sha256"] else {}


def training_questions(questions, fold, data=None):
    """Return eligible rows before VDI removes ineligible candidate replies."""
    questions = list(questions)
    return _eligible(questions, fold, _split(questions, data))


def _eligible(questions, fold, split):
    held = [r for r in questions if r["fold"] == fold]
    if not held:
        raise ValueError(f"No questions for fold {fold}")
    videos = {r["video_key"] for r in held}
    bodies = {_body(r) for r in held}
    replies = {_norm(r["reference_reply"]) for r in held}
    exclusions = set(split.get("extra_exclusions", {}).get(str(fold), []))
    return [
        r for r in questions
        if r["video_key"] not in videos and r["sample_id"] not in exclusions
        and _body(r) not in bodies and _norm(r["reference_reply"]) not in replies
    ]


@lru_cache(maxsize=65536)
def terms(text):
    """English words and overlapping Han bigrams, without crossing token boundaries."""
    result = set()
    for token in _WORDS.findall(_norm(text)):
        if _HAN.match(token):
            result.update(token[i:i + 2] for i in range(len(token) - 1))
        elif token not in _STOP:
            result.add(token)
    return frozenset(result)


def _priority(tag, sid):
    return hashlib.sha256(_json([tag, sid]).encode()).hexdigest()


def _sample_idf(rows, split):
    """Sample an even number of distinct discussions per video, goal, language and script."""
    order = {sid: i for i, sid in enumerate(split.get("sampling_order", []))}
    groups = defaultdict(list)
    for row in rows:
        groups[_group(row)].append(row)
    for members in groups.values():
        bodies = {_body(r) for r in members}
        selected, seen_text, seen_reply = [], set(), set()
        for row in sorted(members, key=lambda r: order[r["sample_id"]] if order else
                          _priority("gallery-train-order", r["sample_id"])):
            body, reply = _body(row), _norm(row["reference_reply"])
            if body in seen_text or reply in seen_reply:
                continue
            if any(reply in turn for other in bodies if other != body for turn in other):
                continue
            selected.append(row)
            seen_text.add(body)
            seen_reply.add(reply)
        yield from selected[:len(selected) // 2 * 2]


def _idf(rows, split):
    df = Counter()
    n = 0
    for row in _sample_idf(rows, split):
        df.update(terms(" ".join(_body(row))))
        n += 1
    return {"documents": n, "df": dict(sorted(df.items()))}


def _weights(idf):
    n = idf["documents"]
    return {t: 1 + math.log((n + 1) / (count + 1)) for t, count in idf["df"].items()}, 1 + math.log(n + 1)


def _dice(left, right):
    return 2 * len(left & right) / max(1, len(left) + len(right))


def _features(row, scores, weights):
    """Return uncentered [full, last, video, gain] and [delta V, delta T, new, old]."""
    sid = row["sample_id"]
    replies = row["candidates"]
    turns = [t["text"] for t in row["discussion"]]
    cut = scores["prefix_len"]
    if scores["sample_id"] != sid or type(cut) is not int or not 0 <= cut < len(turns):
        raise ValueError(f"{sid}: invalid score ID or prefix length")
    if len(replies) < 2:
        raise ValueError(f"{sid}: expected at least two candidates")

    def vector(name):
        values = np.asarray(scores[name], dtype=np.float64)
        if values.shape != (len(replies),) or not np.isfinite(values).all():
            raise ValueError(f"{sid}: expected {len(replies)} finite {name} scores")
        return values

    video, text, empty = vector("video"), vector("text"), vector("empty_video")
    if cut:
        delta_video = video - vector("prefix_video")
        delta_text = text - vector("prefix_text")
    else:
        if scores["prefix_video"] is not None or scores["prefix_text"] is not None:
            raise ValueError(f"{sid}: prefix scores must be null for prefix_len=0")
        delta_video = delta_text = np.zeros_like(video)
        cut = len(turns) - 1

    idf, unseen = weights

    def mass(words):
        return sum(idf.get(w, unseen) for w in sorted(words))

    full, last = terms(" ".join(turns)), terms(turns[-1])
    before, after = terms(" ".join(turns[:cut])), terms(" ".join(turns[cut:]))
    new, old = after - before, before - after
    full_mass, last_mass = mass(full), mass(last)
    lexical = []
    for reply in replies:
        words = terms(reply)
        value = mass(words)
        lexical.append((
            mass(full & words) / max(full_mass + value, 1e-12),
            mass(last & words) / max(last_mass + value, 1e-12),
            _dice(new, words), _dice(old, words),
        ))
    a, b, c, d = np.asarray(lexical).T
    initial = np.column_stack((a, b, video, video - empty))
    update = np.column_stack((delta_video, delta_text, c, d))
    return initial, update


def _video_mass(videos):
    counts = Counter(videos)
    return np.array([1 / (len(counts) * counts[v]) for v in videos])


def _fit(menus, labels, videos, *, offsets=None, pairs=()):
    """Newton fit of menu CE and optional pair CE with independent video weighting.

    pairs contains (menu index, earlier reply index) within the pruned menus.
    The auxiliary margin uses only the update, excluding the fixed offsets.
    """
    sizes = np.array([len(m) for m in menus])
    starts = np.cumsum(sizes) - sizes
    gold = starts + labels
    mass = _video_mass(videos)
    row_mass = np.repeat(mass, sizes)
    x = np.concatenate(menus)
    x -= np.repeat(np.add.reduceat(x, starts, axis=0) / sizes[:, None], sizes, axis=0)
    scale = np.sqrt(np.maximum(np.repeat(mass / sizes, sizes) @ (x * x), 1e-12))
    x /= scale
    if offsets is None:
        offsets = np.zeros(len(x))
    if pairs:
        z = np.array([x[gold[i]] - x[starts[i] + j] for i, j in pairs])
        pair_mass = 0.5 * _video_mass([videos[i] for i, _ in pairs])

    def objective(w, derivatives=False):
        logits = offsets + x @ w
        peak = np.maximum.reduceat(logits, starts)
        exp = np.exp(logits - np.repeat(peak, sizes))
        den = np.add.reduceat(exp, starts)
        value = mass @ (peak + np.log(den) - logits[gold]) + 0.005 * (w @ w)
        if pairs:
            gap = z @ w
            value += pair_mass @ np.logaddexp(0.0, -gap)
        if not derivatives:
            return value

        prob = exp / np.repeat(den, sizes)
        mean = np.add.reduceat(prob[:, None] * x, starts, axis=0)
        grad = mass @ (mean - x[gold]) + 0.01 * w
        hess = (x.T @ ((row_mass * prob)[:, None] * x)
                - mean.T @ (mass[:, None] * mean) + 0.01 * np.eye(len(w)))
        if pairs:
            wrong = np.exp(-np.logaddexp(0.0, gap))
            grad -= (pair_mass * wrong) @ z
            hess += z.T @ ((pair_mass * wrong * (1 - wrong))[:, None] * z)
        return value, grad, hess

    w = np.zeros(x.shape[1])
    for _ in range(60):
        loss, grad, hess = objective(w, True)
        if np.max(np.abs(grad)) < 1e-9:
            break
        step = np.linalg.solve(hess, grad)
        fraction = 1.0
        while objective(w - fraction * step) > loss + 1e-13:
            fraction *= 0.5
            if fraction < 1e-9:
                raise RuntimeError("VDI line search failed")
        w -= fraction * step
    loss, grad, _ = objective(w, True)
    if not np.isfinite(loss) or np.max(np.abs(grad)) >= 1e-7:
        raise RuntimeError("VDI optimizer did not converge")
    return {"coefficients": (w / scale).tolist(), "rms": scale.tolist(), "loss": float(loss)}


def _training_menus(questions, rows, scores, split):
    """Prune ineligible owners, then pair nested training contexts where possible."""
    excluded = set(split.get("duplicate_replies", []))
    eligible_ids = {r["sample_id"] for r in rows}
    owners = {}
    for row in sorted(questions, key=lambda r: _priority("gallery-representative", r["sample_id"])):
        if row["sample_id"] not in excluded:
            owners.setdefault((_group(row), _norm(row["reference_reply"])), row["sample_id"])

    menus = []
    for row in rows:
        sid = row["sample_id"]
        reference = row["answer_position"] - 1
        if not 0 <= reference < len(row["candidates"]) or row["candidates"][reference] != row["reference_reply"]:
            raise ValueError(f"{sid}: inconsistent training reference")
        group = _group(row)
        keep = []
        for j, candidate in enumerate(row["candidates"]):
            owner = owners.get((group, _norm(candidate)))
            if j == reference or owner is None or owner in eligible_ids:
                keep.append(j)
        if len(keep) >= 2:
            menus.append((row, keep, keep.index(reference)))

    earlier = defaultdict(list)
    for row, _, _ in menus:
        earlier[_context(row)].append(row)
    pairs = []
    for i, (row, keep, label) in enumerate(menus):
        cut = scores[row["sample_id"]]["prefix_len"]
        if not cut:
            continue
        group = _group(row)
        options = {owners.get((group, _norm(row["candidates"][j]))): k
                   for k, j in enumerate(keep) if k != label}
        for prior in earlier.get(_context(row, cut), []):
            if prior["sample_id"] in options and _norm(prior["reference_reply"]) != _norm(row["reference_reply"]):
                pairs.append((i, options[prior["sample_id"]]))
                break
    return menus, pairs


def train(questions, scores, fold, data=None):
    """Fit a fold from aligned score records. The returned model is JSON serializable."""
    questions = list(questions)
    split = _split(questions, data)
    rows = _eligible(questions, fold, split)
    menus, pairs = _training_menus(questions, rows, scores, split)
    if not menus:
        raise ValueError("No eligible training menus")
    idf = _idf(rows, split)
    weights = _weights(idf)
    base, update, labels, videos = [], [], [], []
    for row, keep, label in menus:
        x, z = _features(row, scores[row["sample_id"]], weights)
        base.append(x[keep])
        update.append(z[keep])
        labels.append(label)
        videos.append(row["video_key"])
    initial = _fit(base, labels, videos)
    offsets = np.concatenate([_centered_scores(x, initial) for x in base])
    residual = _fit(update, labels, videos, offsets=offsets, pairs=pairs)
    return {
        "fold": fold, "menus": len(menus), "pairs": len(pairs),
        "idf": idf, "initial": initial, "update": residual,
    }


def _centered_scores(features, fit):
    return (features - features.mean(axis=0)) @ fit["coefficients"]


class Ranker:
    """Score menus independently using only the discussion, candidates and likelihoods."""

    def __init__(self, model):
        self.weights = _weights(model["idf"])
        self.initial = model["initial"]
        self.update = model["update"]

    def predict(self, question, scores):
        base, update = _features(question, scores, self.weights)
        u = _centered_scores(update, self.update)
        s = _centered_scores(base, self.initial) + u
        indices = np.argsort(-s, kind="stable")[:2]
        return {
            "sample_id": question["sample_id"], "indices": indices.tolist(),
            "scores": s[indices].tolist(), "updates": u[indices].tolist(),
        }


def _read_scores(path):
    result = {}
    with path.open(encoding="utf-8") as file:
        for line in file:
            row = json.loads(line)
            sid = row["sample_id"]
            if sid in result:
                raise ValueError(f"Duplicate likelihood record for {sid}")
            result[sid] = row
    return result


def main():
    from .data import iter_rows

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path, help="Per-menu log probabilities in JSONL")
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="Load a fitted model instead of training")
    args = parser.parse_args()
    questions = list(iter_rows(args.data, "task2"))
    scores = _read_scores(args.scores)
    if args.model:
        model = json.loads(args.model.read_text(encoding="utf-8"))
        if model["fold"] != args.fold:
            parser.error("Model fold does not match --fold")
    else:
        model = train(questions, scores, args.fold, data=args.data)
    ranker = Ranker(model)
    held = [r for r in questions if r["fold"] == args.fold]
    if not held:
        parser.error("No questions in requested fold")
    results = [ranker.predict(row, scores[row["sample_id"]]) for row in held]
    args.output.mkdir(parents=True, exist_ok=True)
    if not args.model:
        (args.output / "model.json").write_text(_json(model) + "\n", encoding="utf-8")
    with (args.output / "finalists.jsonl").open("w", encoding="utf-8") as out:
        for result in results:
            out.write(_json(result) + "\n")
    print(_json({"fold": args.fold, "menus": model["menus"], "pairs": model["pairs"],
                 "idf_documents": model["idf"]["documents"], "predictions": len(results)}))


if __name__ == "__main__":
    main()
