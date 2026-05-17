# Noise-Aware ERV Evaluation

## Overview

This pipeline adds a proof-of-concept evaluation layer on top of the existing ERV repository for noise-aware multimodal emotion reasoning. It does not train a new ERV model. Instead, it:

- scans MER2023, DFEW, and MAFW into a unified manifest format
- prioritizes native noisy samples for the main evaluation track
- keeps reproducible synthetic noise variants as controlled ablations
- estimates visual reliability with a lightweight probe
- can cache probe outputs into reusable sidecar JSONL files
- injects noise and reliability information into a prompt on a per-sample basis
- runs ERV inference
- evaluates recognition, explanation consistency, and visual overclaim behavior
- writes per-run artifacts plus aggregate reports

The goal is to test whether prompt-level visual reliability hints can reduce visual overclaiming and improve explanation consistency under native or degraded visual input, without changing the original emotion labels.

## Data Preparation

Expected dataset roots:

- `MER2023`: `/path/to/MER2023_Train`
- `DFEW`: `/path/to/DFEW`
- `MAFW`: `/path/to/MAFW`

Expected model roots:

- ERV checkpoint: `/path/to/ERV-0.5B`
- Emotion_Verifier checkpoint: `/path/to/Emo_Classifier`

This public repo does not assume any machine-specific absolute paths. Pass dataset and checkpoint locations explicitly when running scripts.

The adapters auto-scan the real directory layout and write cached manifests to:

```text
outputs/dataset_cache/
  MER2023/
  DFEW/
  MAFW/
```

To build or refresh manifests only:

```bash
bash scripts/run_noise_aware_eval.sh --dataset all --scan_only --force_rescan
```

Or per dataset:

```bash
python data/adapters.py --dataset MER2023 --force_rescan
python data/adapters.py --dataset DFEW --force_rescan
python data/adapters.py --dataset MAFW --force_rescan
```

## Evaluation Strategy

This repo now defaults to a **native-noise-first** strategy:

- `DFEW`: use the original in-the-wild test clips as the main evaluation set
- `MER2023` noise split: use `test1/test2/test3` directly as the main evaluation set
- `MAFW`: use the original evaluation clips as the main evaluation set when available
- synthetic noise is retained only as a controlled ablation track

Primary track:

- `N1`: baseline prompt on native input, but still records a predicted `vision_noise_report` for analysis
- `N2`: predicted noise-aware prompt on native input

Controlled synthetic ablation:

- `G1`: synthetic clean control
- `G2`: synthetic noisy baseline
- `G3`: generic synthetic noise-aware prompt
- `G4`: oracle synthetic noise-aware prompt
- `G5`: predicted synthetic noise-aware prompt

## Smoke Test

Run a 10-sample smoke test for one dataset:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MER2023 \
  --data_root /path/to/MER2023_Train \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --smoke_test
```

The smoke test runs:

- manifest loading
- native-noise primary path
- one synthetic-noise ablation path
- visual noise probe
- N1/N2 and synthetic ablation inference wiring
- output parsing
- Emotion_Verifier scoring
- metric aggregation

For DFEW and MAFW:

```bash
bash scripts/run_noise_aware_eval.sh --dataset DFEW --data_root /path/to/DFEW --model_path /path/to/ERV-0.5B --emotion_verifier_path /path/to/Emo_Classifier --smoke_test
bash scripts/run_noise_aware_eval.sh --dataset MAFW --data_root /path/to/MAFW --model_path /path/to/ERV-0.5B --emotion_verifier_path /path/to/Emo_Classifier --smoke_test
```

## Main Experiment Entry

Unified bash entry:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset DFEW \
  --data_root /path/to/DFEW \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --experiment_profile primary_native \
  --output_dir outputs/noise_eval/dfew_native
```

The bash wrapper forwards to:

```bash
python eval/run_noise_experiments.py ...
```

## Experiment Profiles

- `primary_native`:
  - runs `N1,N2`
  - this is the default
- `synthetic_ablation`:
  - runs `G1,G2,G3,G4,G5`
- `full`:
  - runs both tracks
- `manual`:
  - uses `--prompt_mode`, `--tool_mode`, and `--noise_type` directly

Run the default primary track:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MER2023 \
  --data_root /path/to/MER2023_Train \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --experiment_profile primary_native \
  --output_dir outputs/noise_eval/mer2023_native
```

Run synthetic ablations only:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MER2023 \
  --data_root /path/to/MER2023_Train \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --experiment_profile synthetic_ablation \
  --noise_type gaussian_blur,motion_blur \
  --severity medium,high \
  --output_dir outputs/noise_eval/mer2023_synth_ablation
```

Run one or more groups explicitly:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MER2023 \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --groups N1,N2,G4,G5 \
  --noise_type gaussian_blur \
  --severity medium
```

## Prompt Modes

Prompt templates:

- baseline: `prompts/baseline_prompt.txt`
- noise-aware: `prompts/noise_aware_prompt.txt`

Current default:

- `N2` uses the legacy lightweight injection in `prompts/noise_aware_prompt.txt`
- `prompts/noise_aware_prompt_structured_gate.txt` is retained for experimental comparisons and is not the default public baseline

Switch prompt mode manually:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MER2023 \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --prompt_mode baseline \
  --tool_mode none
```

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MER2023 \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --prompt_mode noise_aware \
  --tool_mode predicted
```

Notes:

- the current ERV checkpoint is not retrained for a new output schema
- tool outputs are injected into the prompt and separately logged
- final parsing still expects `<think>...</think>` and `<answer>...</answer>`
- both `N1` and `N2` now append a dataset-specific allowed-label constraint
- `<answer>` is evaluated under strict dataset label space matching; out-of-space labels are treated as invalid, not semantically remapped

## Oracle vs Predicted Noise Labels

`tool_mode` controls how visual reliability information is produced:

- `none`: no tool output is injected
- `oracle`: uses the known synthetic noise type and severity
- `predicted`: uses `tools/visual_noise_probe.py`

Notes:

- `N1` still uses `predicted` internally to attach a `vision_noise_report` for evaluation, but the baseline prompt does not inject the report into the model context
- `N2` injects the predicted report into the prompt
- synthetic oracle runs are for mechanism testing, not for the main dataset conclusion

Examples:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MER2023 \
  --groups G4 \
  --noise_type motion_blur \
  --severity high \
  --tool_mode oracle
```

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MER2023 \
  --groups G5 \
  --noise_type motion_blur \
  --severity high \
  --tool_mode predicted
```

## Noise Types

Implemented in `tools/noise_augment.py`:

- `clean`
- `gaussian_blur`
- `motion_blur`
- `jpeg_compression`
- `downsample_upsample`
- `synthetic_occlusion`

Parameters are controlled from `configs/noise_augment.yaml`.

## Visual Noise Probe

Implemented in `tools/visual_noise_probe.py` with configurable thresholds in `configs/noise_probe.yaml`.

Current outputs include:

- `vision_noise_type`
- `vision_reliability`
- `vision_reliability_score`
- `face_detect_confidence`
- `blur_score`
- `brightness_score`
- `occlusion_proxy`
- `key_frames`

Current signals are heuristic:

- blur: Laplacian variance
- brightness: mean brightness plus under/over exposure ratios
- detail loss: edge density proxy
- face detection: OpenCV Haar cascade
- occlusion proxy: dark-pixel occupancy inside detected face ROI

## Sidecar Noise Annotations

For later SFT preparation, predicted probe outputs can be cached as sidecar JSONL instead of modifying the original emotion labels.

Default reusable sidecar root:

```text
outputs/noise_sidecars/
```

Each sidecar record keeps provenance-oriented fields such as:

- `vision_noise_type`
- `vision_noise_severity`
- `vision_reliability`
- `vision_reliability_score`
- `evidence_source`
- `evidence_text`
- `annotation_source`
- `verified`
- `is_pseudo_label`

Build a reusable native sidecar file:

```bash
conda run -n erv python tools/build_noise_sidecar.py \
  --dataset MER2023 \
  --data_root /path/to/MER2023_Train \
  --split noise \
  --output outputs/noise_sidecars/mer2023/noise/predicted_probe.jsonl
```

By design:

- original emotion labels are never overwritten
- predicted probe fields are treated as pseudo labels
- `annotation_source` distinguishes `predicted_probe`, `synthetic_oracle`, and future `manual_verified`

## Label Mapping

Label mapping utilities live in:

- `utils/label_mapping.py`
- `configs/label_mapping.yaml`

Two spaces are supported:

- dataset-specific label space
- common label space for cross-dataset analysis

Main reporting defaults to dataset-specific space. Mapping decisions are dumped into each run directory for traceability.

## Metrics

Computed in `eval/compute_metrics_noise_aware.py`.

Recognition metrics:

- Accuracy
- WAR
- UAR
- Macro-F1
- Weighted-F1

Explanation consistency metrics:

- `EEA`: explanation emotion agrees with gold label
- `EPC`: explanation emotion agrees with model prediction
- `FCR`: explanation emotion, prediction, and gold all agree

Noise robustness metrics:

- grouped metrics by `noise_type`
- grouped metrics by `severity`
- `NRD`: clean score minus noisy score when comparable clean and noisy subsets exist

Visual hallucination metric:

- `VOR`: visual overclaim rate under low visual reliability

Answer parsing diagnostics:

- `valid_answer_count`
- `invalid_answer_count`
- `truncated_answer_count`
- `invalid_answer_rate`

Low-reliability diagnostics:

- `reports/low_reliability_diagnostic.md`
- `reports/low_reliability_diagnostic.json`
- `reports/gate_assessment.json`

Overclaim keyword configuration:

- `configs/overclaim_keywords.yaml`

## Output Layout

Main output root:

```text
outputs/noise_eval/
```

Per-run artifacts include:

- `results.jsonl`
- `failed_cases.jsonl`
- `overclaim_cases.jsonl`
- `metrics.json`
- `metrics.csv`
- `report.md`
- `experiment_config.json`
- `label_mapping_decisions.yaml`

Aggregate artifacts include:

```text
outputs/noise_eval/reports/
  summary.md
  summary.csv
  summary.json
  low_reliability_diagnostic.md
  low_reliability_diagnostic.json
  gate_assessment.json
  failed_cases.jsonl
  overclaim_cases.jsonl
```

Each result row stores:

```json
{
  "sample_id": "...",
  "dataset": "...",
  "video_path": "...",
  "noise_type": "...",
  "severity": "...",
  "tool_mode": "none/oracle/predicted",
  "vision_noise_report": {},
  "prompt": "...",
  "raw_output": "...",
  "think": "...",
  "answer": "...",
  "label": "...",
  "label_mapped": "...",
  "answer_mapped": "...",
  "answer_parse_status": "valid/truncated/empty/out_of_space",
  "invalid_answer_reason": null,
  "is_correct": true,
  "emotion_verifier_result": {},
  "overclaim": false,
  "error": null
}
```

For native primary runs, `vision_noise_report` is available even in `N1` so that reliability-conditioned metrics and VOR can be compared without changing the baseline prompt.

## Running MER2023, DFEW, and MAFW

MER2023:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MER2023 \
  --data_root /path/to/MER2023_Train \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --experiment_profile primary_native \
  --output_dir outputs/noise_eval
```

DFEW:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset DFEW \
  --data_root /path/to/DFEW \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --experiment_profile primary_native \
  --output_dir outputs/noise_eval
```

MAFW:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MAFW \
  --data_root /path/to/MAFW \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --experiment_profile primary_native \
  --output_dir outputs/noise_eval
```

## Sharded Full Runs

For large-scale native `N1/N2` runs, use one process per GPU with shard filtering:

```bash
bash scripts/run_noise_aware_eval.sh \
  --conda_env erv \
  --cuda_visible_devices 1 \
  --dataset DFEW \
  --experiment_profile primary_native \
  --num_shards 4 \
  --shard_id 0 \
  --output_dir outputs/noise_eval_dfew_full
```

Repeat with `--cuda_visible_devices 2/3/6` and `--shard_id 1/2/3`, then merge:

```bash
bash scripts/run_noise_aware_eval.sh \
  --conda_env erv \
  --cuda_visible_devices 1 \
  --dataset DFEW \
  --experiment_profile primary_native \
  --num_shards 4 \
  --merge_shards_only \
  --output_dir outputs/noise_eval_dfew_full
```

Synthetic ablation example:

```bash
bash scripts/run_noise_aware_eval.sh \
  --dataset MER2023 \
  --data_root /path/to/MER2023_Train \
  --model_path /path/to/ERV-0.5B \
  --emotion_verifier_path /path/to/Emo_Classifier \
  --experiment_profile synthetic_ablation \
  --noise_type gaussian_blur \
  --severity medium \
  --output_dir outputs/noise_eval
```

## Current Limitations

- this stage does not train ERV or modify GRPO training
- the visual noise probe is heuristic and not a learned noise classifier
- native primary evaluation depends on predicted probe outputs rather than human-verified noise annotations
- synthetic ablations remain useful for oracle-gap analysis, but should not be treated as the main external-validity conclusion
- noisy video generation currently prioritizes stable visual degradation over audio preservation, so audio inference falls back to the original clip path when needed
- explanation consistency depends on the local Emotion_Verifier and simple answer parsing, not on direct verification that evidence truly appears in the video
- cross-dataset label alignment is intentionally conservative
- some datasets may not provide text or explanation fields for every sample, and missing fields are kept as `null`

## Key Files

- `data/mer2023_adapter.py`
- `data/dfew_adapter.py`
- `data/mafw_adapter.py`
- `tools/noise_augment.py`
- `tools/build_noise_sidecar.py`
- `tools/visual_noise_probe.py`
- `tools/emotion_verifier.py`
- `eval/noise_aware_inference.py`
- `eval/compute_metrics_noise_aware.py`
- `eval/run_noise_experiments.py`
- `scripts/run_noise_aware_eval.sh`
