<p align="center"><img src="mark.svg" width="52" alt="MPR"></p>
<h1 align="center">Reading Between the Lines</h1>
<p align="center"><strong>Multimodal Pragmatics in Video Discussions</strong></p>
<p align="center">
  <a href="https://lcw-potato.github.io/mpr/"><img height="34" src="assets/links/site.svg" alt="Project page"></a>
  <a href="https://lcw-potato.github.io/mpr/papers/ViPragBench_TIP_v13.pdf"><img height="34" src="assets/links/paper.svg" alt="Paper"></a>
  <a href="https://lcw-potato.github.io/mpr/papers/ViPragBench_TIP_v13_supplement.pdf"><img height="34" src="assets/links/supp.svg" alt="Supplement"></a>
  <a href="https://lcw-potato.github.io/mpr/#demo"><img height="34" src="assets/links/demo.svg" alt="Try the demo"></a>
  <a href="https://lcw-potato.github.io/mpr/#results"><img height="34" src="assets/links/results.svg" alt="Results"></a>
</p>
<p align="center"><a href="https://lcw-potato.github.io/mpr/?lang=zh">中文项目主页</a> · <a href="#installation">Installation</a> · <a href="#training-and-evaluation">Training and evaluation</a> · <a href="src/mpr/">Source code</a></p>

**The video stays the same. Why does the right reply change?** One viewer jokes that the tacos must contain lobster at that price. Another jokes that cutlery makes the food truck a fine dining restaurant. Both invite agreement, but a joke about a hand-woven tortilla only answers the first.

<a href="https://lcw-potato.github.io/mpr/#example"><img width="100%" src="figures/motivation.png" alt="Two food truck discussions with identical reply options. The native reader picks the price joke twice. The CDM readout switches to the napkin joke for the comment about cutlery."></a>

**Multimodal Pragmatic Reasoning (MPR)** learns how viewers use a shared scene to make different points. Try the [two-turn racing example](https://lcw-potato.github.io/mpr/#demo) or [choose a reply yourself](https://lcw-potato.github.io/mpr/#example).

## Findings on ViPragBench

| Evaluation | Cases | Base Qwen3-VL-8B | MPR |
| :--- | ---: | ---: | ---: |
| Exact rhetorical device set | 10,456 comments | 9.33% | **41.56%** |
| Reference reply | 9,008 questions | 22.00% | **48.69%** |
| Both adjacent turns correct | 1,932 pairs | 32 pairs | **285 pairs** |

Results pool five video-disjoint development folds. The base model ranks the full reply menu by raw likelihood. On shared shortlists, MPR and GPT-5.4 select the reference reply at similar rates (48.69% and 49.00%). Requiring both the device set and the reply to match on the same turn separates them more clearly (20.84% and 11.15% across 9,005 turns).

## How MPR works

PRL trains a specialist to interpret viewer comments. VDI uses the frozen base model to track how a new turn changes support for each candidate. CDM compares the two finalists with the frozen specialist, then combines the readout margin with the ranking and update margins. Reply selection fits 524 coefficients with both models frozen.

<details>
<summary><strong>View the architecture</strong></summary>
<br>
<img src="figures/mpr.png" width="100%" alt="MPR architecture with PRL, VDI and CDM">
</details>

| Module | Training signal | Output |
| --- | --- | --- |
| [PRL](src/mpr/prl.py) | Intent, Target and Mechanism followed by Mechanism specialization | Two LoRA adapters and Task 1 predictions |
| [VDI](src/mpr/vdi.py) | Full-menu cross-entropy and chronological reply comparisons | Top two replies, total scores and turn updates |
| [CDM](src/mpr/cdm.py) | Matched discussions with different reference replies | Order-balanced choices, readout and fusion weights |
| [Evaluation](src/mpr/evaluate.py) | Five video-disjoint folds | Per-task, adjacent-turn and joint metrics |

## Installation

Use Python 3.10 or later and an FFmpeg executable on `PATH`, or set `FFMPEG` to its path. For model runs, install a CUDA build of PyTorch 2.6.0 and torchvision 0.21.0 compatible with the host. The commands below use a local Qwen3-VL-8B-Instruct checkpoint and a single GPU. Training uses bfloat16 for the backbone. Full-menu scoring casts the model to float32.

```sh
python -m pip install -e '.[model,test]'
python -m pytest -q
```

For CPU ranking, readout fitting and evaluation of saved predictions, use `python -m pip install -e '.[test]'`. Tests that need model libraries or FFmpeg are skipped when unavailable.

## Inputs

**Code release.** ViPragBench data will be distributed separately. The repository includes loaders, training and evaluation scripts, and synthetic tests.

Supply the benchmark, training pool, visual inputs and model separately. All paths below are examples. The code reads local files and does not download media or model weights.

```sh
DATA=/path/to/ViPragBench
POOL=/path/to/pool.jsonl
FRAMES=/path/to/packets
MODEL=/path/to/Qwen3-VL-8B-Instruct
RUNS=runs/main
```

The [loader](src/mpr/data.py) reads UTF-8 JSONL from `$DATA` or `$DATA/data`. Each discussion is an ordered list of turns with `turn`, `speaker` and `text`. It ends at the current comment. Preserve the original turn and candidate order.

| File | Fields used |
| --- | --- |
| `videos.jsonl` | `video_key`, `platform`, `video_id`, `fold`, eight `frame_times_s` and optional `packet_sha256` |
| `task1.jsonl` | `sample_id`, `video_key`, `thread_id`, `fold`, `language`, `discussion`, `turn`, `comment`, `intent_options`, `target_options`, `intent_labels`, `target_label`, `mechanisms` |
| `task2.jsonl` | Shared turn identifiers and discussion, `goal`, `instruction`, `candidates`, `reference_reply`, one-based `answer_position` |
| `adjacent_pairs.jsonl` | `pair_id`, `video_key`, `earlier_id`, `later_id` |
| External training pool | Task 1 records in training order with a unique integer `selection_rank`. A null fold is reserved for training-only sources. |

The pool in the experiments has 2,250 comments. PRL removes every held video before shuffling. Some training-only videos require additional frame packets. Each packet is an eight-frame, 384 × 384 RGB video named `<video_key>.mp4` or a folder `<video_key>/` containing `00.png` through `07.png`.

```sh
python -m mpr.data --data "$DATA" --pool "$POOL" --frames "$FRAMES" --decode
```

For complete local videos named by video key, `python -m mpr.frames --data "$DATA" --videos /path/to/videos --frames "$FRAMES"` samples the timestamps in the video manifest. Seeking and compression can change pixels. The extractor skips existing inputs.

## Training and evaluation

Compute [candidate likelihoods](src/mpr/scoring.py) once with the frozen base model. Reuse the file across folds only while the checkpoint, prompts, frames and candidate lists remain unchanged. Use a fresh directory for a new experiment.

```sh
set -e
python -m mpr.scoring scores --data "$DATA" --model "$MODEL" --frames "$FRAMES" \
    --output "$RUNS/scores.jsonl"

for k in 0 1 2 3 4
do
    python -m mpr --data "$DATA" --pool "$POOL" --model "$MODEL" --frames "$FRAMES" \
        --scores "$RUNS/scores.jsonl" --runs "$RUNS" --fold "$k"
done
python -m mpr.evaluate --data "$DATA" --runs "$RUNS" --output "$RUNS/metrics.json"
```

Add `--dry-run` to the fold command to print the individual commands. Each fold writes to `fold<k>/`. VDI and CDM pair construction run first to check training eligibility before PRL training. The specialist is frozen for Task 2. The two VLMs never have to reside on the GPU together.

The original group assignments use `vdi_splits.json` and `cdm_quartets.json` alongside the questions. Without matching VDI metadata, the ranker recomputes eligibility and sampling from the supplied records. To construct CDM groups without a quartet file, first run

```sh
python -m mpr.scoring embeddings --data "$DATA" --model "$MODEL" \
    --output "$RUNS/embeddings.jsonl"
```

Then add `--embeddings "$RUNS/embeddings.jsonl"` to each fold command. This resamples quartets and matches discussions by cosine similarity. Regrouping and anonymized speaker names can change the predictions relative to the original experiments.

### Task 1 alone

```sh
python -m mpr.prl --data "$DATA" --pool "$POOL" --frames "$FRAMES" --model "$MODEL" \
    --fold 0 --output "$RUNS/fold0/prl" --evaluate
```

PRL trains rank-64 LoRA adapters on the gate, up and down projections of the 36 language MLPs. Two passes over the three fields use learning rates of 2e-5 and 1e-5. A final 128 updates use Mechanism alone at 5e-6. Only answer tokens receive supervision. The adapters are stored in `ordinary/` and `specialist/`. Keep their sibling `training.json` for fold verification.

Use `--evaluate-only` in place of `--evaluate` to score existing adapters. For a short pipeline check, add `--max-steps 1 --max-eval 2` to the training command and use a separate output directory. Partial runs cannot be aggregated into the five-fold report.

### Task 2 with existing PRL adapters

Replace `--pool "$POOL"` with `--reuse-prl` in the fold command. VDI writes `vdi/model.json` and `vdi/finalists.jsonl`. CDM writes `cdm/pairs.jsonl`, `features.jsonl`, `weights.json` and `predictions.jsonl`. Shortlist indices are zero-based. Predicted positions are one-based.

During VDI fitting, the initial ranker uses lexical overlap, video-conditioned likelihood and discussion gain. The update uses changes in likelihood with and without video plus changes in lexical overlap. CDM scores both orders, learns a residual correction using the margin and a 512-dimensional state contrast, and combines that score with two VDI gaps.

Fusion follows the paper's cross-fitting protocol. Within each held fold, it fits on eligible labeled questions from one half of the videos and scores the other half, then swaps the halves. The scored videos are excluded from their own calibration. This step needs labeled calibration data.

## Reading the metrics

Run `python -m mpr.evaluate --data "$DATA" --runs "$RUNS"` with `--task task1` or `--task task2` to report one task. The default also reports joint recovery. Aggregation checks for missing rows, duplicates, inconsistent references and wrong-fold predictions. Accuracies are fractions.

- **Task 1** reports exact Mechanism sets on the common valid panel of the base model, ordinary adapter and specialist, each with and without video. Invalid generations remain in the planned counts.
- **Task 2** reports Top-2 coverage and final recovery over every question, including shortlist misses. Adjacent-pair recovery requires both turns to be correct.
- **Joint recovery** requires both the exact device set and the reference reply on the same turn. Eligibility uses only the base and specialist video outputs. This panel differs from the six-condition Task 1 panel.

## Acknowledgments

The Task 1 instructions include guidance from Huang et al., [*SarcBench: A Bilingual Benchmark for Contextual Sarcasm Understanding, Response, and Generation*](https://huggingface.co/datasets/Devon018/SarcBench). The pragmatic annotations and reference replies also originate from SarcBench. See the [SarcBench research use notice](SarcBench_NOTICE.md) for the dataset terms. Model weights remain subject to their own distribution terms.

The [project page](https://lcw-potato.github.io/mpr/) runs directly from this repository. Serve the root with `python -m http.server 8000` and open `http://localhost:8000/` for a local preview. The demonstrations replay recorded decisions. The animated race illustrates the original video.
