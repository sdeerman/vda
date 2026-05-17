#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

CONDA_ENV="erv"
CUDA_DEVICES="1"
DATASET="MER2023"
DATA_ROOT=""
MODEL_PATH="${VDA_MODEL_PATH:-}"
EMOTION_VERIFIER_PATH="${VDA_EMOTION_VERIFIER_PATH:-}"
CONFIG=""
NOISE_TYPE="all"
SEVERITY="all"
PROMPT_MODE="baseline"
TOOL_MODE="none"
EXPERIMENT_GROUPS=""
EXPERIMENT_PROFILE="primary_native"
OUTPUT_DIR="$ROOT_DIR/outputs/noise_eval"
NOISE_SIDECAR_DIR="$ROOT_DIR/outputs/noise_sidecars"
NUM_SAMPLES=""
SPLIT=""
FOLD="5"
MODAL="video_audio"
TEMPERATURE="0.0"
MAX_NEW_TOKENS="64"
USE_TEXT_FIELD="false"
SMOKE_TEST="false"
SCAN_ONLY="false"
FORCE_RESCAN="false"
FORCE_SIDECAR_REFRESH="false"
NUM_SHARDS="1"
SHARD_ID="0"
MERGE_SHARDS_ONLY="false"

usage() {
  cat <<EOF
Usage: bash scripts/run_noise_aware_eval.sh [OPTIONS]

Required-style options:
  --conda_env NAME
  --cuda_visible_devices LIST
  --dataset MER2023|DFEW|MAFW|all
  --data_root PATH
  --model_path PATH
  --emotion_verifier_path PATH
  --noise_type native|clean|gaussian_blur|motion_blur|jpeg_compression|downsample_upsample|synthetic_occlusion|all
  --severity low|medium|high|all
  --prompt_mode baseline|noise_aware
  --tool_mode none|oracle|predicted
  --output_dir PATH

Additional options:
  --config PATH
  --groups N1,N2,G1,G2,G3,G4,G5
  --experiment_profile primary_native|synthetic_ablation|full|manual
  --split SPLIT
  --fold N
  --num_samples N
  --modal video_audio|video|audio
  --temperature FLOAT
  --max_new_tokens N
  --noise_sidecar_dir PATH
  --num_shards N
  --shard_id N
  --merge_shards_only
  --use_text_field
  --smoke_test
  --scan_only
  --force_rescan
  --force_sidecar_refresh
  -h, --help

Examples:
  bash scripts/run_noise_aware_eval.sh --dataset MER2023 --smoke_test

  bash scripts/run_noise_aware_eval.sh \
    --dataset DFEW \
    --experiment_profile primary_native \
    --tool_mode predicted \
    --output_dir outputs/noise_eval/dfew_native

  bash scripts/run_noise_aware_eval.sh \\
    --conda_env erv \\
    --cuda_visible_devices 1 \\
    --dataset MER2023 \\
    --data_root /path/to/MER2023_Train \\
    --model_path /path/to/ERV-0.5B \\
    --emotion_verifier_path /path/to/Emo_Classifier \\
    --noise_type all \\
    --severity all \\
    --prompt_mode noise_aware \\
    --tool_mode predicted \\
    --output_dir outputs/noise_eval/mer2023_predicted
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --conda_env) CONDA_ENV="$2"; shift 2 ;;
    --cuda_visible_devices) CUDA_DEVICES="$2"; shift 2 ;;
    --dataset) DATASET="$2"; shift 2 ;;
    --data_root) DATA_ROOT="$2"; shift 2 ;;
    --model_path) MODEL_PATH="$2"; shift 2 ;;
    --emotion_verifier_path) EMOTION_VERIFIER_PATH="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    --noise_type) NOISE_TYPE="$2"; shift 2 ;;
    --severity) SEVERITY="$2"; shift 2 ;;
    --prompt_mode) PROMPT_MODE="$2"; shift 2 ;;
    --tool_mode) TOOL_MODE="$2"; shift 2 ;;
    --groups) EXPERIMENT_GROUPS="$2"; shift 2 ;;
    --experiment_profile) EXPERIMENT_PROFILE="$2"; shift 2 ;;
    --output_dir) OUTPUT_DIR="$2"; shift 2 ;;
    --noise_sidecar_dir) NOISE_SIDECAR_DIR="$2"; shift 2 ;;
    --split) SPLIT="$2"; shift 2 ;;
    --fold) FOLD="$2"; shift 2 ;;
    --num_samples) NUM_SAMPLES="$2"; shift 2 ;;
    --modal) MODAL="$2"; shift 2 ;;
    --temperature) TEMPERATURE="$2"; shift 2 ;;
    --max_new_tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
    --num_shards) NUM_SHARDS="$2"; shift 2 ;;
    --shard_id) SHARD_ID="$2"; shift 2 ;;
    --merge_shards_only) MERGE_SHARDS_ONLY="true"; shift ;;
    --use_text_field) USE_TEXT_FIELD="true"; shift ;;
    --smoke_test) SMOKE_TEST="true"; shift ;;
    --scan_only) SCAN_ONLY="true"; shift ;;
    --force_rescan) FORCE_RESCAN="true"; shift ;;
    --force_sidecar_refresh) FORCE_SIDECAR_REFRESH="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

if [[ -z "$CONFIG" && "$DATASET" != "all" ]]; then
  CONFIG="$ROOT_DIR/configs/eval/eval_${DATASET}.yaml"
fi

if [[ "$SCAN_ONLY" != "true" && "$MERGE_SHARDS_ONLY" != "true" ]]; then
  if [[ -z "$MODEL_PATH" ]]; then
    echo "Missing model path. Pass --model_path or set VDA_MODEL_PATH." >&2
    exit 1
  fi
  if [[ -z "$EMOTION_VERIFIER_PATH" ]]; then
    echo "Missing emotion verifier path. Pass --emotion_verifier_path or set VDA_EMOTION_VERIFIER_PATH." >&2
    exit 1
  fi
fi

PY_ARGS=(
  eval/run_noise_experiments.py
  --dataset "$DATASET"
  --model_path "$MODEL_PATH"
  --emotion_verifier_path "$EMOTION_VERIFIER_PATH"
  --noise_type "$NOISE_TYPE"
  --severity "$SEVERITY"
  --prompt_mode "$PROMPT_MODE"
  --tool_mode "$TOOL_MODE"
  --experiment_profile "$EXPERIMENT_PROFILE"
  --output_dir "$OUTPUT_DIR"
  --noise_sidecar_dir "$NOISE_SIDECAR_DIR"
  --fold "$FOLD"
  --modal "$MODAL"
  --temperature "$TEMPERATURE"
  --max_new_tokens "$MAX_NEW_TOKENS"
  --num_shards "$NUM_SHARDS"
  --shard_id "$SHARD_ID"
)

if [[ -n "$CONFIG" ]]; then
  PY_ARGS+=(--config "$CONFIG")
fi
if [[ -n "$DATA_ROOT" ]]; then
  PY_ARGS+=(--data_root "$DATA_ROOT")
fi
if [[ -n "$EXPERIMENT_GROUPS" ]]; then
  PY_ARGS+=(--groups "$EXPERIMENT_GROUPS")
fi
if [[ -n "$SPLIT" ]]; then
  PY_ARGS+=(--split "$SPLIT")
fi
if [[ -n "$NUM_SAMPLES" ]]; then
  PY_ARGS+=(--num_samples "$NUM_SAMPLES")
fi
if [[ "$USE_TEXT_FIELD" == "true" ]]; then
  PY_ARGS+=(--use_text_field)
fi
if [[ "$SMOKE_TEST" == "true" ]]; then
  PY_ARGS+=(--smoke_test)
fi
if [[ "$SCAN_ONLY" == "true" ]]; then
  PY_ARGS+=(--scan_only)
fi
if [[ "$FORCE_RESCAN" == "true" ]]; then
  PY_ARGS+=(--force_rescan)
fi
if [[ "$FORCE_SIDECAR_REFRESH" == "true" ]]; then
  PY_ARGS+=(--force_sidecar_refresh)
fi
if [[ "$MERGE_SHARDS_ONLY" == "true" ]]; then
  PY_ARGS+=(--merge_shards_only)
fi

printf 'Running:'
printf ' %q' env "CUDA_VISIBLE_DEVICES=$CUDA_DEVICES" conda run -n "$CONDA_ENV" python -u "${PY_ARGS[@]}"
printf '\n'
env "CUDA_VISIBLE_DEVICES=$CUDA_DEVICES" conda run -n "$CONDA_ENV" python -u "${PY_ARGS[@]}"
