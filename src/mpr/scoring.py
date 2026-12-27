"""Compute frozen-model inputs to the VDI ranker and CDM readout."""

import argparse
from collections import defaultdict
import copy
import json
import math
from pathlib import Path

from .data import iter_rows, load_frames, read_jsonl
from .vlm import encode, load_model, reset_positions


def discussion_text(turns):
    return "\n".join(f"{t['speaker']}: {t['text']}" for t in turns)


def reply_prompt(language, goal, discussion):
    if language == "zh":
        system = "请按给定的交际目标，直接写一条自然的回复，回应讨论中最后发言的人。只写回复本身。"
        return system, f"交际目标\n{goal}\n\n讨论\n{discussion}"
    system = ("Write one natural reply to the last speaker in the discussion, following the stated "
              "conversational goal. Output only the reply.")
    return system, f"Conversational goal\n{goal}\n\nDiscussion\n{discussion}"


def pair_prompt(row, options):
    zh = row["language"] == "zh"
    system = ("为最后一条评论选择最符合指定交际目标的回复。只回答 A 或 B。" if zh else
              "Choose the reply to the final comment that best serves the stated goal. Answer A or B only.")
    goal = ("目标：" if zh else "Goal: ") + row["instruction"]
    body = discussion_text(row["discussion"])
    return system, f"{body}\n\n{goal}\nA. {options[0]}\nB. {options[1]}"


def direct_logp(model, batch, tokens):
    """Independent teacher-forced check of a continuation, including its end marker."""
    import torch

    suffix = batch["input_ids"].new_tensor([tokens])
    inputs = dict(batch)
    inputs["input_ids"] = torch.cat([batch["input_ids"], suffix], 1)
    for name in ("attention_mask", "mm_token_type_ids", "token_type_ids"):
        if name in batch:
            pad = batch[name].new_full(suffix.shape, int(name == "attention_mask"))
            inputs[name] = torch.cat([batch[name], pad], 1)
    n = len(tokens)
    reset_positions(model)
    logits = model(**inputs, use_cache=False, logits_to_keep=n+1).logits[0, -n-1:-1]
    return logits.gather(1, suffix.T).squeeze(1) - logits.logsumexp(1)


def _tails(model, cache, batch, offset, continuations, first):
    """Expand just one batch of continuations from a shared multimodal prefix."""
    import torch

    n = len(continuations)
    width = max(map(len, continuations)) - 1
    ids = batch["input_ids"].new_zeros((n, width+1))
    for i, tokens in enumerate(continuations):
        ids[i, :len(tokens)] = ids.new_tensor(tokens)
    positions = torch.arange(width, device=ids.device)
    lengths = ids.new_tensor([len(t)-1 for t in continuations])
    valid = positions[None, :] < lengths[:, None]
    mask = torch.cat([batch["attention_mask"].expand(n, -1), valid.long()], 1)
    start = batch["input_ids"].shape[1] + offset
    pos = (positions + start).view(1, 1, -1).expand(3, n, -1)
    fork = copy.deepcopy(cache)
    fork.batch_repeat_interleave(n)
    logits = model(input_ids=ids[:, :-1], attention_mask=mask, position_ids=pos,
                   past_key_values=fork, use_cache=True).logits
    tails = logits.gather(-1, ids[:, 1:, None]).squeeze(-1) - logits.logsumexp(-1)
    return torch.cat([first[ids[:, 0], None], tails.masked_fill(~valid, 0)], 1)


def score_menu(model, tokenizer, batch, candidates, batch_size, check=False):
    eos = tokenizer.convert_tokens_to_ids("<|im_end|>")
    if eos != tokenizer.eos_token_id:
        raise ValueError("Qwen assistant end token does not match tokenizer EOS")
    length = batch["input_ids"].size(1)
    ordered = []
    for reply in candidates:
        tokens = tokenizer.encode(reply, add_special_tokens=False)
        if not tokens or set(tokens).intersection(tokenizer.all_special_ids):
            raise ValueError("Expected plain reply text without special tokens")
        if length + len(tokens) + 1 > 8192:
            raise ValueError("Reply would exceed the experiment's 8192-token limit")
        ordered.append((reply, tokens + [eos]))
    ordered.sort(key=lambda item: len(item[1]))
    reset_positions(model)
    prefix = model(**batch, use_cache=True, logits_to_keep=1)
    first = prefix.logits[0, -1].log_softmax(-1)
    delta = prefix.rope_deltas
    if delta is None and "video_grid_thw" in batch:
        raise RuntimeError("Missing visual position offset")
    offset = 0 if delta is None else int(delta.item())
    step = min(batch_size, max(1, 32768 // length))
    result = {}
    for start in range(0, len(ordered), step):
        items = ordered[start:start+step]
        logps = _tails(model, prefix.past_key_values, batch, offset, [t for _, t in items], first)
        sums = logps.sum(dim=1).tolist()
        for i, (text, tokens) in enumerate(items):
            if check and text in (ordered[0][0], ordered[-1][0]):
                value = logps[i, :len(tokens)]
                error = (value - direct_logp(model, batch, tokens)).abs().max().item()
                if not math.isfinite(error) or error > 0.35:
                    raise RuntimeError(f"Cached and full token scores differ by {error}")
            result[text] = sums[i] / len(tokens)
    return result


def context_key(row, length=None):
    turns = tuple((t["speaker"], t["text"]) for t in row["discussion"][:length])
    return row["video_key"], row["language"], row["instruction"], turns


def score_video(rows, predict):
    """Score each distinct context once and look up its longest eligible prefix."""
    demands = defaultdict(dict)
    for row in rows:
        for length in (None, 0):
            demands[context_key(row, length)].update(dict.fromkeys(row["candidates"]))
    scores = {}
    for key, options in demands.items():
        _, lang, goal, turns = key
        history = "\n".join(f"{speaker}: {text}" for speaker, text in turns)
        prompt = reply_prompt(lang, goal, history)
        scores[key, "video"] = predict(prompt, options, True, bool(turns))
        if turns:
            scores[key, "text"] = predict(prompt, options, False, True)

    for row in rows:
        options = row["candidates"]
        cut = next((i for i in range(len(row["discussion"])-1, 0, -1)
                    if set(options).issubset(demands.get(context_key(row, i), {}))), 0)

        def vector(length, mode):
            table = scores[context_key(row, length), mode]
            return [table[text] for text in options]

        yield dict(sample_id=row["sample_id"], prefix_len=cut, video=vector(None, "video"),
                   text=vector(None, "text"), empty_video=vector(0, "video"),
                   prefix_video=vector(cut, "video") if cut else None,
                   prefix_text=vector(cut, "text") if cut else None)


def likelihoods(model, processor, rows, args):
    import torch

    torch.set_float32_matmul_precision("high")
    model.float()
    groups = defaultdict(list)
    for row in rows:
        groups[row["video_key"]].append(row)
    tested = set()
    for key, group in groups.items():
        frames = load_frames(args.frames, key)

        def predict(prompt, options, video, has_context):
            system, body = prompt
            batch = encode(processor, frames if video else None, body, args.device, system=system)
            mode = (video, has_context)
            values = score_menu(model, processor.tokenizer, batch, options, args.batch_size,
                                check=mode not in tested)
            tested.add(mode)
            return values

        yield from score_video(group, predict)


def projection(model, width, seed, device):
    import torch

    rng = torch.Generator(device="cpu").manual_seed(seed)
    size = (model.config.text_config.hidden_size, width)
    bits = torch.randint(0, 2, size, generator=rng, dtype=torch.int8)
    return (2 * bits.float() - 1).to(device)


def project(hidden, signs):
    import torch

    state = torch.nn.functional.normalize(hidden.float() @ signs, dim=0)
    return state.half().float()


def embeddings(model, processor, rows, device):
    """Frozen base representations used only for rematching training discussions."""
    signs = projection(model, 384, 20261130, device)
    for row in rows:
        system = ("结合这段对话理解最后一条评论。" if row["language"] == "zh"
                  else "Interpret the final comment in the context of this discussion.")
        batch = encode(processor, None, discussion_text(row["discussion"]), device,
                       system=system, generate=False)
        reset_positions(model)
        output = model.model(**batch, use_cache=False, return_dict=True)
        vector = project(output.last_hidden_state[0, -1], signs)
        yield dict(sample_id=row["sample_id"], embedding=vector.tolist())


def pair_features(model, processor, rows, args):
    """Align both orders with the lower candidate index before taking differences."""
    from .cdm import _choice

    meta = json.loads((args.adapter.parent / "training.json").read_text(encoding="utf-8"))
    fold = meta["fold"]
    by_id = {r["sample_id"]: r for r in rows}
    letters = [processor.tokenizer.encode(c, add_special_tokens=False) for c in "AB"]
    if any(len(tokens) != 1 for tokens in letters):
        raise ValueError("Expected single-token option letters")
    letter_ids = [tokens[0] for tokens in letters]
    signs = projection(model, 512, 20261201, args.device)
    states = []

    def capture(module, inputs):
        states.append(inputs[0][0, -1].detach())

    def compare(row, options):
        system, body = pair_prompt(row, options)
        batch = encode(processor, load_frames(args.frames, row["video_key"]), body,
                       args.device, system=system)
        if batch["input_ids"].size(1) > 8192:
            return None
        states.clear()
        reset_positions(model)
        logits = model(**batch, use_cache=False, logits_to_keep=1).logits[0, -1, letter_ids].float()
        if len(states) != 1:
            raise RuntimeError("Expected one answer-prefix state at the vocabulary head")
        return (logits[0] - logits[1]).item(), project(states[0], signs)

    handle = model.get_output_embeddings().register_forward_pre_hook(capture)
    try:
        for pair in read_jsonl(args.pairs):
            sid, indices = pair["sample_id"], pair["indices"]
            row = by_id[sid]
            expected = _choice(fold, pair["panel"], sid, indices)
            if pair["pair_id"] != expected["pair_id"] or (row["fold"] == fold) != (pair["panel"] == "held"):
                raise ValueError(f"Adapter and pairs disagree at {sid}")
            if len(indices) != 2 or not 0 <= indices[0] < indices[1] < len(row["candidates"]):
                raise ValueError(f"Invalid ordered candidates at {sid}")
            options = [row["candidates"][i] for i in indices]
            ab, ba = compare(row, options), compare(row, options[::-1])
            result = dict(pair_id=pair["pair_id"], margin=None, contrast=None)
            if ab is not None and ba is not None:
                result["margin"] = (ab[0] - ba[0]) * 0.5
                result["contrast"] = ((ab[1] - ba[1]) * 0.5).tolist()
            yield result
    finally:
        handle.remove()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("scores", help="Teacher-force all reply candidates for VDI")
    score.add_argument("--batch-size", type=int, default=24, help="Maximum replies per cached prefix batch")
    embed = commands.add_parser("embeddings", help="Recompute text representations for optional rematching")
    features = commands.add_parser("features", help="Score both orders of every CDM comparison")
    features.add_argument("--pairs", type=Path, required=True)
    features.add_argument("--adapter", type=Path, required=True, help="PRL specialist directory")
    for sub in (score, embed, features):
        if sub is not embed:
            sub.add_argument("--frames", type=Path, required=True)
        sub.add_argument("--model", type=Path, required=True)
        sub.add_argument("--device", default="cuda")
        sub.add_argument("--data", type=Path, required=True)
        sub.add_argument("--output", type=Path, required=True, help="New JSONL file")
    args = parser.parse_args(argv)
    if args.command == "scores" and args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    temporary = args.output.with_suffix(args.output.suffix + ".partial")
    if temporary.exists():
        parser.error(f"Incomplete or active run at {temporary}. Use a fresh output path.")
    if args.command == "features" and not (args.adapter.parent / "training.json").is_file():
        parser.error("Expected the specialist directory next to its PRL training.json")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = list(iter_rows(args.data, "task2"))
    if not rows:
        parser.error("No Task 2 questions")

    import torch
    model, processor = load_model(args.model, args.device)
    if args.command == "features":
        from .prl import load_adapter
        model = load_adapter(model, args.adapter)
        records = pair_features(model, processor, rows, args)
    elif args.command == "embeddings":
        records = embeddings(model, processor, rows, args.device)
    else:
        records = likelihoods(model, processor, rows, args)
    with torch.inference_mode(), temporary.open("x", encoding="utf-8") as stream:
        for i, row in enumerate(records, 1):
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            if i % 100 == 0:
                print(f"{args.command}: {i} records", flush=True)
                stream.flush()
    temporary.rename(args.output)


if __name__ == "__main__":
    main()
