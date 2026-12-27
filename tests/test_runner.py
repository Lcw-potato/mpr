"""Check fold wiring without starting a model process."""

import pytest

from mpr.__main__ import main
from mpr.scoring import main as score


def test_stage_order_and_adapter_reuse(capsys):
    shared = ["--model", "model", "--data", "dataset", "--frames", "frames",
              "--fold", "3", "--scores", "scores.jsonl", "--runs", "runs", "--dry-run"]
    main(shared + ["--pool", "pool.jsonl"])
    steps = capsys.readouterr().out.splitlines()
    assert len(steps) == 5 and all("fold3" in s for s in steps)
    for step, name in zip(steps, ("vdi", "cdm pairs", "prl", "scoring features", "cdm fit")):
        assert f"-m mpr.{name} " in step
    assert "--evaluate" in steps[2]
    main(shared + ["--reuse-prl", "--embeddings", "vectors.jsonl"])
    commands = capsys.readouterr().out
    assert "-m mpr.prl" not in commands
    assert "--resample --embeddings vectors.jsonl" in commands


def test_partial_output_protected(tmp_path):
    path = tmp_path / "scores.jsonl"
    partial = tmp_path / "scores.jsonl.partial"
    partial.write_bytes(b"keep")
    with pytest.raises(SystemExit):
        score(["scores", "--data", "data", "--model", "model", "--frames", "frames",
               "--output", str(path)])
    assert partial.read_bytes() == b"keep" and not path.exists()
