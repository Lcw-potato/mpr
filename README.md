<p align="center"><img src="https://raw.githubusercontent.com/Lcw-potato/mpr/gh-pages/mark.svg" width="42" height="42" alt="MPR"></p>
<h1 align="center">Reading Between the Lines</h1>
<p align="center"><strong>Multimodal Pragmatics in Video Discussions</strong></p>
<p align="center">
  <a href="https://lcw-potato.github.io/mpr/"><img height="34" src="https://raw.githubusercontent.com/Lcw-potato/mpr/gh-pages/assets/links/site.svg" alt="Project page"></a>
  <a href="https://lcw-potato.github.io/mpr/#demo"><img height="34" src="https://raw.githubusercontent.com/Lcw-potato/mpr/gh-pages/assets/links/demo.svg" alt="Try the demo"></a>
  <a href="https://lcw-potato.github.io/mpr/#results"><img height="34" src="https://raw.githubusercontent.com/Lcw-potato/mpr/gh-pages/assets/links/results.svg" alt="Results"></a>
</p>
<p align="center"><a href="https://lcw-potato.github.io/mpr/?lang=zh">中文项目主页</a> · <a href="#installation">Installation</a> · <a href="#training-and-evaluation">Training and evaluation</a> · <a href="src/mpr/">Source code</a></p>

**Same Video, Different Comments. Which Reply Fits?** A viewer jokes that two tacos must contain lobster to cost that much. Another calls a food truck a fine dining restaurant because it offers cutlery. A joke about tortillas woven by angels fits the first comment. A joke about luxury paper napkins fits the second.

<a href="https://lcw-potato.github.io/mpr/#example"><img width="100%" src="https://raw.githubusercontent.com/Lcw-potato/mpr/gh-pages/figures/motivation.png" alt="The native reader picks the price joke twice. The CDM readout switches to the napkin joke when the discussion shifts to cutlery."></a>

[Follow the racing discussion](https://lcw-potato.github.io/mpr/#demo) · [Try the food truck example](https://lcw-potato.github.io/mpr/#example)

## <img src="https://raw.githubusercontent.com/Lcw-potato/mpr/gh-pages/assets/links/findings.svg" width="26" height="26" align="absmiddle" alt=""> Findings on ViPragBench

| Evaluation | Cases | Base Qwen3-VL-8B | MPR |
| :--- | ---: | ---: | ---: |
| Exact rhetorical device set | 10,456 comments | 9.33% | **41.56%** |
| Reference reply | 9,008 questions | 22.00% | **48.69%** |
| Both adjacent turns correct | 1,932 pairs | 32 pairs | **285 pairs** |

Results pool five video-disjoint development folds. The base model ranks the full reply menu by likelihood. With shared shortlists, MPR and GPT-5.4 achieve similar reply accuracy (48.69% and 49.00%). Both the device set and the reply match on **20.84%** of 9,005 shared turns for MPR and **11.15%** for GPT-5.4.

## <img src="https://raw.githubusercontent.com/Lcw-potato/mpr/gh-pages/assets/links/method.svg" width="26" height="26" align="absmiddle" alt=""> How MPR works

**Multimodal Pragmatic Reasoning (MPR)** learns what viewers mean and how each new comment changes which reply fits. The reply selector learns 524 coefficients while both models stay frozen.

<details>
<summary><img src="https://raw.githubusercontent.com/Lcw-potato/mpr/gh-pages/assets/links/architecture.svg" width="20" height="20" align="absmiddle" alt=""> <strong>View the architecture</strong></summary>
<br>
<img src="https://raw.githubusercontent.com/Lcw-potato/mpr/gh-pages/figures/mpr.png" width="100%" alt="The PRL specialist compares two VDI finalists. CDM fuses the resulting readout with two VDI margins.">
</details>

| Module | Role |
| --- | --- |
| [PRL](src/mpr/prl.py) | Train the specialist on intent, target and rhetorical devices, then refine device prediction. |
| [VDI](src/mpr/vdi.py) | Rank replies with the frozen base model and update the shortlist as the discussion evolves. |
| [CDM](src/mpr/cdm.py) | Compare both finalists in both orders with the frozen specialist and combine the three margins. |
| [Evaluation](src/mpr/evaluate.py) | Score each task, adjacent turns and joint recovery. |

## Installation

Use Python 3.10+ and FFmpeg. Set `FFMPEG` if the binary is outside your `PATH`. For GPU runs, install compatible CUDA builds of PyTorch 2.6.0 and torchvision 0.21.0.

```sh
python -m pip install -e '.[model,test]'
python -m pytest -q
```

For CPU fitting and evaluation from saved predictions, run `python -m pip install -e '.[test]'` instead. Tests skip optional dependencies when unavailable.

## Inputs

ViPragBench data, task templates and model weights are supplied separately. Use local paths for all inputs.

```sh
DATA=/path/to/ViPragBench
POOL=/path/to/pool.jsonl
FRAMES=/path/to/packets
MODEL=/path/to/Qwen3-VL-8B-Instruct
RUNS=runs/main
```

PRL reads `guidance.json` from `$DATA` or `$DATA/data`. The four keys are `system`, `Intent`, `Target` and `Mechanism`. Each value is a nonempty string. Each field template contains exactly one `__TASK_INPUT_JSON__` placeholder.

<details>
<summary><strong>Input schema and frame preparation</strong></summary>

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

</details>

## Training and evaluation

Compute [candidate scores](src/mpr/scoring.py) once with the frozen base model. Reuse them across folds with the same checkpoint, prompts, frames and candidates. Scoring uses float32 and training uses bfloat16.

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

<details>
<summary><strong>Sampling groups and optional embeddings</strong></summary>

The original group assignments use `vdi_splits.json` and `cdm_quartets.json` alongside the questions. Without matching VDI metadata, the ranker recomputes eligibility and sampling from the supplied records. To construct CDM groups without a quartet file, first run

```sh
python -m mpr.scoring embeddings --data "$DATA" --model "$MODEL" \
    --output "$RUNS/embeddings.jsonl"
```

Then add `--embeddings "$RUNS/embeddings.jsonl"` to each fold command. This resamples quartets and matches discussions by cosine similarity. Regrouping and anonymized speaker names can change the predictions relative to the original experiments.

</details>

<details>
<summary><strong>Task 1 only</strong></summary>


```sh
python -m mpr.prl --data "$DATA" --pool "$POOL" --frames "$FRAMES" --model "$MODEL" \
    --fold 0 --output "$RUNS/fold0/prl" --evaluate
```

PRL trains rank-64 LoRA adapters on the gate, up and down projections of the 36 language MLPs. Two passes over the three fields use learning rates of 2e-5 and 1e-5. A final 128 updates use Mechanism alone at 5e-6. Only answer tokens receive supervision. The adapters are stored in `ordinary/` and `specialist/`. Keep their sibling `training.json` for fold verification.

Use `--evaluate-only` in place of `--evaluate` to score existing adapters. For a short pipeline check, add `--max-steps 1 --max-eval 2` to the training command and use a separate output directory. Partial runs cannot be aggregated into the five-fold report.

</details>

<details>
<summary><strong>Task 2 with existing PRL adapters</strong></summary>


Replace `--pool "$POOL"` with `--reuse-prl` in the fold command. VDI writes `vdi/model.json` and `vdi/finalists.jsonl`. CDM writes `cdm/pairs.jsonl`, `features.jsonl`, `weights.json` and `predictions.jsonl`. Shortlist indices are zero-based. Predicted positions are one-based.

During VDI fitting, the initial ranker uses lexical overlap, video-conditioned likelihood and discussion gain. The update uses changes in likelihood with and without video plus changes in lexical overlap. CDM scores both orders, learns a residual correction using the margin and a 512-dimensional state contrast, and combines that score with two VDI gaps.

Within each held fold, fusion weights are fit on one half of the videos and applied to the other. The halves then swap roles. The scored videos are excluded from their own calibration. This step needs labeled calibration data.

</details>

## Reading the metrics

Run `python -m mpr.evaluate --data "$DATA" --runs "$RUNS"` with `--task task1` or `--task task2` to report one task. The default also reports joint recovery. Aggregation checks for missing rows, duplicates, inconsistent references and wrong-fold predictions. Accuracies are fractions.

- **Task 1** reports exact Mechanism sets on the common valid panel of the base model, ordinary adapter and specialist, each with and without video. Invalid generations remain in the planned counts.
- **Task 2** reports Top-2 coverage and final recovery over every question, including shortlist misses. Adjacent-pair recovery requires both turns to be correct.
- **Joint recovery** requires both the exact device set and the reference reply on the same turn. Eligibility uses only the base and specialist video outputs. This panel differs from the six-condition Task 1 panel.
