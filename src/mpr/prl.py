"""Train the Task 1 specialist and score held videos."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
from statistics import fmean

from .vlm import reset_positions


FIELDS = ("Intent", "Target", "Mechanism")
MECHANISMS = {
    "polarity_reversal", "exaggeration", "understatement", "rhetorical_question",
    "contrast_with_context", "sarcasm_marker", "other",
}
INPUT_MARKER = "__TASK_INPUT_JSON__"


def load_guidance(data):
    """Load the system message and three single-field templates once per run."""
    root = Path(data)
    for folder in (root, root / "data"):
        path = folder / "guidance.json"
        if path.is_file():
            break
    else:
        raise FileNotFoundError(f"Missing guidance.json in {root} or {root / 'data'}")
    try:
        templates = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object)
    except ValueError as exc:
        raise ValueError(f"{path}: {exc}") from exc
    if not isinstance(templates, dict) or set(templates) != {"system", *FIELDS}:
        raise ValueError(f"{path}: expected system, Intent, Target and Mechanism")
    for key, text in templates.items():
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"{path}: {key} must be a nonempty string")
        if key != "system" and text.count(INPUT_MARKER) != 1:
            raise ValueError(f"{path}: {key} must contain exactly one {INPUT_MARKER}")
    return templates


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def prompt(row, field, guidance):
    """Present all eight options and no references or identifying metadata."""
    comments = []
    for i, turn in enumerate(row["discussion"]):
        role = "Parent comment" if i == 0 else f"Reply {i}"
        comments.append(f"{role} by {turn['speaker']}: {turn['text']}")
    visible = {
        "comments": "\n".join(comments),
        "IntentOptions": row["intent_options"],
        "TargetOptions": row["target_options"],
    }
    return guidance[field].replace(INPUT_MARKER, canonical(visible))


def _unique_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON keys")
    return result


def parse_answer(raw, field):
    """Accept one field, preserving empty answers and rejecting duplicate labels."""
    obj = json.loads(raw, object_pairs_hook=_unique_object)
    if not isinstance(obj, dict) or set(obj) != {field}:
        raise ValueError(f"Expected exactly one {field} field")
    value = obj[field]
    if field == "Intent" and isinstance(value, str) and set(value) <= set("ABCD"):
        if len(value) == len(set(value)) <= 3:
            return "".join(sorted(value))
    elif field == "Target" and value in ("", "E", "F", "G", "H"):
        return value
    elif field == "Mechanism" and isinstance(value, list) and len(value) <= 3:
        if all(isinstance(x, str) and x in MECHANISMS for x in value) and len(set(value)) == len(value):
            return sorted(value)
    raise ValueError(f"Invalid {field} answer")


def completion(row, field):
    if field == "Mechanism":
        value = row["mechanisms"]
    elif field == "Intent":
        value = "".join(row["intent_labels"])
    else:
        value = row["target_label"]
    answer = parse_answer(canonical({field: value}), field)
    return canonical({field: answer})


@dataclass(frozen=True)
class Phase:
    name: str
    seed: int
    lr: float
    accumulation: int


PHASES = (
    Phase("warmup", 20261020, 2e-5, 4),
    Phase("continuation", 20261021, 1e-5, 4),
    Phase("specialist", 20261115, 5e-6, 1),
)


def batches(rows, phase, max_steps=None):
    """Shuffle each pass independently. Preserve partial final optimizer steps."""
    rng = random.Random(phase.seed)
    if phase.name == "specialist":
        # The original run sorted the training IDs before the specialist shuffle.
        # Public records can carry that ordering separately from the display ID.
        ordered = sorted(rows, key=lambda row: row.get("selection_rank", row["sample_id"]))
        rng.shuffle(ordered)
        if len(ordered) < min(128, max_steps or 128):
            raise ValueError("Too few distinct training comments for the requested specialist steps")
        fields = [(row, "Mechanism") for row in ordered[:128]]
    else:
        fields = [(row, field) for row in rows for field in FIELDS]
        rng.shuffle(fields)
    width = phase.accumulation
    if max_steps is not None:
        fields = fields[:width * max_steps]
    for start in range(0, len(fields), width):
        yield fields[start:start + width]


def validate_split(rows, held):
    if not rows or not held:
        raise ValueError("Both training and held-out rows are required")
    if len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate sample IDs in the training pool")
    if any("selection_rank" in r for r in rows):
        if any(type(r.get("selection_rank")) is not int for r in rows):
            raise ValueError("Selection ranks must be integers on every pool row")
        if len({r["selection_rank"] for r in rows}) != len(rows):
            raise ValueError("Duplicate selection ranks in the training pool")
    if {r["video_key"] for r in rows} & {r["video_key"] for r in held}:
        raise ValueError("Held video appears in training pool")


def new_adapter(model):
    """Initialize LoRA in CPU key order so every fold starts at the same weights."""
    import torch
    from peft import LoraConfig, get_peft_model

    targets = [
        f"model.language_model.layers.{i}.mlp.{projection}_proj"
        for i in range(36) for projection in ("down", "gate", "up")
    ]
    modules = dict(model.named_modules())
    if not all(name in modules for name in targets):
        raise ValueError("Expected 36 Qwen3-VL-8B language MLPs")
    cfg = LoraConfig(
        task_type="CAUSAL_LM", target_modules=targets, r=64,
        lora_alpha=64, lora_dropout=0.0, bias="none",
    )
    tuned = get_peft_model(model.requires_grad_(False), cfg)
    trainable = sorted((name, p) for name, p in tuned.named_parameters() if p.requires_grad)
    if len(trainable) != 216 or sum(p.numel() for _, p in trainable) != 113_246_208:
        raise ValueError("Expected 108 pairs of LoRA matrices")
    generator = torch.Generator(device="cpu").manual_seed(PHASES[0].seed)
    with torch.no_grad():
        for name, param in trainable:
            if param.dtype != torch.float32:
                raise ValueError("PRL trains float32 adapters on the frozen bfloat16 model")
            if ".lora_A." in name:
                value = torch.empty(param.shape, device="cpu", dtype=torch.float32)
                torch.nn.init.kaiming_uniform_(value, a=math.sqrt(5), generator=generator)
                param.copy_(value)
            elif ".lora_B." in name:
                param.zero_()
            else:
                raise ValueError(f"Unexpected trainable parameter {name}")
    return tuned


def load_adapter(model, path):
    """Attach an ordinary or specialist PEFT directory to a fresh base for inference."""
    from peft import PeftModel

    path = Path(path)
    if not (path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError(f"Missing local adapter in {path}")
    fitted = PeftModel.from_pretrained(model, str(path), local_files_only=True, is_trainable=False)
    return fitted.requires_grad_(False).eval()


def training_batch(prefix, tokenizer, answer):
    """Append the Qwen assistant turn including both its end marker and newline."""
    import torch

    token_ids = tokenizer.encode(answer + "<|im_end|>\n", add_special_tokens=False)
    batch = dict(prefix)
    ids = prefix["input_ids"]
    suffix = ids.new_tensor([token_ids])
    if ids.size(1) + suffix.size(1) > 8192:
        raise ValueError("Training example exceeds 8192 tokens")
    batch["input_ids"] = torch.cat((ids, suffix), dim=1)
    batch["labels"] = torch.cat((torch.full_like(ids, -100), suffix), dim=1)
    for key in ("attention_mask", "token_type_ids", "mm_token_type_ids"):
        if key in prefix:
            v = prefix[key]
            extra = v.new_full(suffix.shape, int(key == "attention_mask"))
            batch[key] = torch.cat((v, extra), dim=1)
    return batch


def train_phase(model, processor, rows, args, phase):
    import torch
    from .data import load_frames
    from .vlm import encode

    torch.manual_seed(phase.seed)
    model.train()
    model.get_base_model().model.visual.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=phase.lr, weight_decay=0.01)
    tokens = count = steps = 0
    loss_sum = 0.0
    for steps, group in enumerate(batches(rows, phase, args.max_steps), 1):
        optimizer.zero_grad(set_to_none=True)
        for row, field in group:
            images = load_frames(args.frames, row["video_key"])
            text = prompt(row, field, args.guidance)
            prefix = encode(processor, images, text, args.device, system=args.guidance["system"])
            batch = training_batch(prefix, processor.tokenizer, completion(row, field))
            reset_positions(model)
            with torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16):
                loss = model(**batch, use_cache=False).loss.float()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at {phase.name} step {steps}")
            # Each field contributes its mean token CE, including in a short last group.
            (loss / len(group)).backward()
            loss_sum += loss.detach().item()
            count += 1
            tokens += batch["input_ids"].size(1) - prefix["input_ids"].size(1)
            del loss, prefix, batch
        if any(p.grad is None for p in params):
            raise RuntimeError("Some LoRA weights did not receive gradients")
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if steps % 100 == 0:
            print(f"{phase.name} step {steps}", flush=True)
    optimizer.zero_grad(set_to_none=True)
    return dict(phase=phase.name, steps=steps, fields=count, tokens=tokens,
                learning_rate=phase.lr, mean_field_loss=loss_sum / count)


def train(rows, args):
    import torch
    from .vlm import load_model

    base, processor = load_model(args.model, args.device)
    model = new_adapter(base)
    if any(layer.p != 0 for layer in model.modules() if isinstance(layer, torch.nn.Dropout)):
        raise ValueError("PRL expects zero dropout throughout the model")
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if getattr(base, "_require_grads_hook", None) is not None:
        base.disable_input_require_grads()
    stages = []
    for phase in PHASES:
        stats = train_phase(model, processor, rows, args, phase)
        stages.append(stats)
        print(canonical(stats), flush=True)
        if phase.name in {"continuation", "specialist"}:
            name = "ordinary" if phase.name == "continuation" else "specialist"
            # Keep local model paths out of the portable PEFT metadata.
            model.peft_config["default"].base_model_name_or_path = "Qwen/Qwen3-VL-8B-Instruct"
            model.save_pretrained(args.output / name, safe_serialization=True, save_embedding_layers=False)
    summary = dict(fold=args.fold, training_comments=len(rows), stages=stages, max_steps=args.max_steps)
    (args.output / "training.json").write_text(canonical(summary) + "\n", encoding="utf-8")


def generate(model, processor, row, images, device, guidance):
    """Greedy native Mechanism generation, with strict parsing only after EOS."""
    import torch
    from .vlm import encode

    text = prompt(row, "Mechanism", guidance)
    prefix = encode(processor, images, text, device, system=guidance["system"])
    length = prefix["input_ids"].shape[1]
    if length > 8192:
        return {"status": "over_length", "prediction": None}
    reset_positions(model)
    with torch.inference_mode():
        sequence = model.generate(
            **prefix, do_sample=False, num_beams=1, max_new_tokens=256,
            max_time=120, use_cache=True, repetition_penalty=1.0,
        )
    ids = sequence[0, length:].tolist()
    eos = model.generation_config.eos_token_id
    if isinstance(eos, int):
        eos = [eos]
    if not ids or ids[-1] not in eos:
        return {"status": "non_eos", "prediction": None}
    raw = processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    try:
        value = parse_answer(raw, "Mechanism")
    except ValueError:
        return {"status": "invalid", "prediction": None}
    return {"status": "valid", "prediction": value}


def summarize(results):
    """Use one common-valid panel for all six comparisons."""
    panel = [r for r in results if all(a["status"] == "valid" for a in r["answers"].values())]
    metrics = {}
    for condition in results[0]["answers"]:
        by_video = defaultdict(list)
        for r in panel:
            by_video[r["video_key"]].append(set(r["answers"][condition]["prediction"]) == set(r["gold"]))
        scores = [hit for hits in by_video.values() for hit in hits]
        metrics[condition] = {
            "valid": sum(r["answers"][condition]["status"] == "valid" for r in results),
            "correct_on_panel": sum(scores),
            "accuracy": fmean(scores) if scores else None,
            "video_macro_accuracy": fmean(fmean(hits) for hits in by_video.values()) if scores else None,
        }
    return dict(planned=len(results), common_valid=len(panel), metrics=metrics)


def evaluate(held, args):
    from .data import load_frames
    from .vlm import load_model

    run = json.loads((args.output / "training.json").read_text(encoding="utf-8"))
    if run["fold"] != args.fold:
        raise ValueError("The adapter and evaluation folds differ")
    rows = held[:args.max_eval]
    results = [
        {"sample_id": r["sample_id"], "video_key": r["video_key"], "fold": args.fold,
         "gold": r["mechanisms"], "answers": {}}
        for r in rows
    ]
    for stage in ("base", "ordinary", "specialist"):
        model, processor = load_model(args.model, args.device)
        if stage != "base":
            model = load_adapter(model, args.output / stage)
        model.eval()
        for row, result in zip(rows, results):
            for view in ("text", "video"):
                images = load_frames(args.frames, row["video_key"]) if view == "video" else None
                result["answers"][f"{stage}_{view}"] = generate(
                    model, processor, row, images, args.device, args.guidance
                )
        del model, processor
        print(f"Evaluated {stage} on {len(rows)} comments", flush=True)

    summary = dict(fold=args.fold, max_steps=run["max_steps"], **summarize(results))
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for result in results:
            stream.write(canonical(result) + "\n")
    (args.output / "evaluation.json").write_text(canonical(summary) + "\n", encoding="utf-8")
    print(canonical(summary))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Directory containing task1.jsonl and guidance.json")
    parser.add_argument("--frames", type=Path, required=True)
    parser.add_argument("--pool", type=Path, help="Adapter pool in the original training order")
    parser.add_argument("--model", type=Path, required=True, help="Local Qwen3-VL-8B-Instruct directory")
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--output", type=Path, required=True, help="One directory per held fold")
    parser.add_argument("--device", default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--evaluate", action="store_true", help="Run all six Mechanism conditions after training")
    mode.add_argument("--evaluate-only", action="store_true", help="Evaluate existing ordinary and specialist adapters")
    parser.add_argument("--max-steps", type=int, help="Smoke test with at most this many updates per phase")
    parser.add_argument("--max-eval", type=int, help="Smoke test on the first N held comments")
    args = parser.parse_args(argv)
    if any(n is not None and n < 1 for n in (args.max_steps, args.max_eval)):
        parser.error("Step and evaluation limits must be positive")
    if not args.evaluate_only and args.pool is None:
        parser.error("--pool is required for training")
    if args.evaluate_only and args.max_steps is not None:
        parser.error("--max-steps applies only to training")
    if args.max_eval and not (args.evaluate or args.evaluate_only):
        parser.error("--max-eval requires --evaluate or --evaluate-only")

    from .data import iter_rows, read_pool

    try:
        args.guidance = load_guidance(args.data)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    held = [row for row in iter_rows(args.data, "task1") if row["fold"] == args.fold]
    if not held:
        parser.error("No evaluation rows for this fold")
    if not args.evaluate_only:
        rows = list(read_pool(args.pool, args.fold))
        validate_split(rows, held)
        if len(rows) < min(128, args.max_steps or 128):
            parser.error("Insufficient training comments for the specialist stage. Use --max-steps for a smoke test")
        args.output.mkdir(parents=True, exist_ok=True)
        if any((args.output / name).exists() for name in ("ordinary", "specialist", "training.json")):
            parser.error("Use a fresh output directory for training or --evaluate-only to reuse adapters")
        train(rows, args)
    if args.evaluate or args.evaluate_only:
        evaluate(held, args)


if __name__ == "__main__":
    main()
