"""Run both tasks on one video fold."""

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

from .cdm import load_roster
from .prl import load_guidance


def stages(args):
    """Run each GPU stage in a separate process so model memory is released."""
    fold = args.runs / f"fold{args.fold}"
    prl, vdi, cdm = (fold / name for name in ("prl", "vdi", "cdm"))
    common = ["--data", args.data, "--fold", args.fold]
    vlm = ["--frames", args.frames, "--model", args.model, "--device", args.device]
    decisions = [*common, "--finalists", vdi / "finalists.jsonl", "--output", cdm]
    rematch = ["--resample", "--embeddings", args.embeddings] if args.embeddings else []
    pairs, features = cdm / "pairs.jsonl", cdm / "features.jsonl"

    yield ["mpr.vdi", *common, "--scores", args.scores, "--output", vdi]
    yield ["mpr.cdm", "pairs", *decisions, *rematch]
    if not args.reuse_prl:
        yield ["mpr.prl", *common, *vlm, "--pool", args.pool, "--output", prl, "--evaluate"]
    yield ["mpr.scoring", "features", "--data", args.data, *vlm, "--pairs", pairs,
           "--adapter", prl / "specialist", "--output", features]
    yield ["mpr.cdm", "fit", *decisions, "--pairs", pairs, "--features", features]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--frames", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--scores", required=True, type=Path, help="Shared VDI likelihoods")
    parser.add_argument("--runs", required=True, type=Path, help="Parent of fold0 through fold4")
    parser.add_argument("--fold", required=True, type=int, choices=range(5))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--embeddings", type=Path, help="Rematch training discussions from text vectors")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--pool", type=Path, help="Ordered Task 1 training pool")
    mode.add_argument("--reuse-prl", action="store_true", help="Use an existing foldN/prl directory")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without reading files")
    args = parser.parse_args(argv)
    if not args.dry_run:
        fold = args.runs / f"fold{args.fold}"
        outputs = ("vdi", "cdm") if args.reuse_prl else ("prl", "vdi", "cdm")
        for name in outputs:
            if (fold / name).exists():
                parser.error(f"Output already exists at {fold / name}. Use a fresh runs directory.")
        if args.embeddings is None:
            load_roster(args.data)
        for path in (args.scores, args.pool, args.embeddings):
            if path is not None and not path.is_file():
                parser.error(f"Missing input file {path}")
        if args.reuse_prl and not (fold / "prl" / "training.json").is_file():
            parser.error("Expected a PRL run for this fold")
        if not args.reuse_prl:
            try:
                load_guidance(args.data)
            except (OSError, ValueError) as exc:
                parser.error(str(exc))
    for stage in stages(args):
        command = [sys.executable, "-m", *map(str, stage)]
        print(shlex.join(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
