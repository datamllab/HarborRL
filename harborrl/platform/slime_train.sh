#!/usr/bin/env bash
# HarborRL native and text_math launcher for the official Slime v0.3.2 backend.
#
# Required environment (normally provided by `harborrl train --config ...`):
#   SLIME_DIR, ROLLOUT_PROMPT_DATA, HF_CKPT, REF_LOAD, MODEL_ARGS_FILE,
#   RUN_DIR, CKPT_ROOT, NUM_GPUS, ACTOR_GPUS, ROLLOUT_GPUS, TP_SIZE,
#   ROLLOUT_NUM_GPUS_PER_ENGINE, HARBORRL_GPU_LAYOUT,
#   HARBORRL_NATIVE_SLIME_CONTRACT
# Explicit topology: NUM_NODES and GPUS_PER_NODE. Keep all three GPU totals.
# A live multi-node driver additionally requires RAY_ADDRESS in the job environment.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

die() { echo "[ERROR] $*" >&2; exit 1; }

: "${SLIME_DIR:?SLIME_DIR must point to the official Slime v0.3.2 checkout}"
TRAIN_PYTHON="${TRAIN_PYTHON:-python3}"
export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
mapfile -d '' -t CUSTOM_ARGS < <("${TRAIN_PYTHON}" -m harborrl.backends.slime_v032.launcher)
# mapfile does not propagate the exit status of the producer.
wait "$!" || die "Failed to resolve Slime hooks"
((${#CUSTOM_ARGS[@]})) || die "Missing Slime hook arguments"
SLIME_DIR="$(cd "${SLIME_DIR}" && pwd)"
[ -f "${SLIME_DIR}/train.py" ] || die "Slime entrypoint not found: ${SLIME_DIR}/train.py"

MODEL_ARGS_FILE="${MODEL_ARGS_FILE:-qwen3-8B}"
MODEL_ARGS_PATH="${SLIME_DIR}/scripts/models/${MODEL_ARGS_FILE}.sh"
[ -f "${MODEL_ARGS_PATH}" ] || die "MODEL_ARGS_FILE=${MODEL_ARGS_FILE} not found at ${MODEL_ARGS_PATH}"
[[ "${NUM_NODES+x}" == "${GPUS_PER_NODE+x}" ]] || die "Set NUM_NODES and GPUS_PER_NODE together"
NUM_NODES="${NUM_NODES-1}"
GPUS_PER_NODE="${GPUS_PER_NODE-${NUM_GPUS-}}"
# Check before shell arithmetic and keep the model preset from changing placement.
for name in NUM_GPUS ACTOR_GPUS ROLLOUT_GPUS TP_SIZE ROLLOUT_NUM_GPUS_PER_ENGINE NUM_NODES GPUS_PER_NODE; do
  [[ "${!name-}" =~ ^[1-9][0-9]*$ ]] || die "${name} must be a positive integer"
  readonly "${name}"
done
readonly HARBORRL_GPU_LAYOUT HARBORRL_EXECUTION_BACKEND HARBORRL_NATIVE_SLIME_CONTRACT RAY_ADDRESS DRY_RUN
readonly RAY_AUTH_MODE HOME RAY_TMPDIR SLIME_HOST_IP HARBORRL_FINAL_POOL_READBACK HARBORRL_STRICT_UPDATE_CHECK
for name in HARBORRL_FINAL_POOL_READBACK HARBORRL_STRICT_UPDATE_CHECK; do
  [[ "${!name-0}" =~ ^[01]$ ]] || die "${name} must be 0 or 1"
done
# shellcheck disable=SC1090
source "${MODEL_ARGS_PATH}"

RUN_DIR="${RUN_DIR:?RUN_DIR required}"
CKPT_ROOT="${CKPT_ROOT:-${RUN_DIR}/checkpoints}"
ROLLOUT_PROMPT_DATA="${ROLLOUT_PROMPT_DATA:?ROLLOUT_PROMPT_DATA required}"
HF_CKPT="${HF_CKPT:?HF_CKPT required}"
REF_LOAD="${REF_LOAD:?REF_LOAD required}"
mkdir -p "${RUN_DIR}" "${CKPT_ROOT}" "${RUN_DIR}/metrics/wandb"

NUM_ROLLOUT="${NUM_ROLLOUT:-1}"
SAVE_INTERVAL="${SAVE_INTERVAL:-1}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-1}"
N_SAMPLES="${N_SAMPLES:-2}"
ROLLOUT_MAX_RESPONSE_LEN="${ROLLOUT_MAX_RESPONSE_LEN:-8192}"
ROLLOUT_MAX_CONTEXT_LEN="${ROLLOUT_MAX_CONTEXT_LEN:-16384}"
MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-16384}"
LR="${LR:-1e-6}"

CKPT_ARGS=(
  --hf-checkpoint "${HF_CKPT}"
  --ref-load "${REF_LOAD}"
  --rotary-base 1000000
  --megatron-to-hf-mode bridge
  --save "${CKPT_ROOT}/${RUN_ID:-run}"
  --save-interval "${SAVE_INTERVAL}"
)
if [[ -n "${RESUME_LOAD:-}" ]]; then
  CKPT_ARGS+=(--load "${RESUME_LOAD}" --use-checkpoint-opt-param-scheduler)
else
  CKPT_ARGS+=(--load "${HF_CKPT}")
fi
if [[ -n "${SAVE_HF:-}" ]]; then
  CKPT_ARGS+=(--save-hf "${SAVE_HF}")
fi

DATA_ARGS=(
  --prompt-data "${ROLLOUT_PROMPT_DATA}"
  --input-key task
  --rollout-shuffle
  --reward-key score
  --num-rollout "${NUM_ROLLOUT}"
  --rollout-batch-size "${ROLLOUT_BATCH_SIZE}"
  --n-samples-per-prompt "${N_SAMPLES}"
  --rollout-max-response-len "${ROLLOUT_MAX_RESPONSE_LEN}"
  --rollout-max-context-len "${ROLLOUT_MAX_CONTEXT_LEN}"
  --rollout-temperature 1
  --balance-data
  --rollout-generation-max-retries 0
  --rollout-generation-retry-initial-backoff 60
  --rollout-generation-retry-max-backoff 300
  --rollout-generation-retry-backoff-multiplier 2.0
)

OPT_ARGS=(
  --optimizer adam
  --lr "${LR}"
  --lr-decay-style constant
  --weight-decay 0.0
  --adam-beta1 0.9
  --adam-beta2 0.98
  --clip-grad 1.0
  --optimizer-cpu-offload
  --overlap-cpu-optimizer-d2h-h2d
  --use-precision-aware-optimizer
  --advantage-estimator grpo
  --use-rollout-logprobs
  --disable-grpo-std-normalization
  --use-wandb
  --wandb-mode offline
  --wandb-project harborrl
  --wandb-group "${MODEL_ARGS_FILE}_${ACTOR_GPUS}gpu"
  --wandb-dir "${RUN_DIR}/metrics/wandb"
)

PARALLEL_ARGS=(
  --actor-num-nodes "${NUM_NODES}"
  --num-gpus-per-node "${GPUS_PER_NODE}"
  --actor-num-gpus-per-node "$(( ACTOR_GPUS / NUM_NODES ))"
  --rollout-num-gpus "${ROLLOUT_GPUS}"
  --tensor-model-parallel-size "${TP_SIZE}"
  --sequence-parallel
  --pipeline-model-parallel-size 1
  --context-parallel-size 1
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU}"
  --log-probs-chunk-size 1024
  --n-samples-per-eval-prompt 16
  --eval-max-response-len "${ROLLOUT_MAX_CONTEXT_LEN}"
  --eval-top-p 1
  --rollout-num-gpus-per-engine "${ROLLOUT_NUM_GPUS_PER_ENGINE}"
  --sglang-mem-fraction-static 0.6
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --no-gradient-accumulation-fusion
)

if [[ "${HARBORRL_GPU_LAYOUT:-split}" == "colocate" ]]; then
  PARALLEL_ARGS+=(--colocate)
fi

TRAINING_SEED="${HARBORRL_TRAINING_SEED:-${HARBORRL_MATH_SEED:-}}"
if [[ -n "${TRAINING_SEED}" ]]; then
  [[ "${TRAINING_SEED}" =~ ^[0-9]+$ && ${#TRAINING_SEED} -le 10 ]] || die "training seed must be an integer in 0..2147483647"
  (( 10#${TRAINING_SEED} <= 2147483647 )) || die "training seed must be an integer in 0..2147483647"
  DATA_ARGS+=(--seed "${TRAINING_SEED}" --rollout-seed "${TRAINING_SEED}"
              --sglang-enable-deterministic-inference)
fi
if [[ "${HARBORRL_EXECUTION_BACKEND:-harbor_job}" == "text_math" ]]; then
  DATA_ARGS+=(--num-steps-per-rollout "${N_SAMPLES}")
  case "${HARBORRL_MATH_ALGORITHM:-grpo}" in
    dapo)
      : "${HARBORRL_DAPO:?DAPO requires explicit settings}"
      mapfile -t DAPO_CLIP < <("${TRAIN_PYTHON}" -c \
        'import json,os; c=json.loads(os.environ["HARBORRL_DAPO"]); print(c["clip_low"]); print(c["clip_high"])')
      OPT_ARGS+=(--calculate-per-token-loss --eps-clip "${DAPO_CLIP[0]}" --eps-clip-high "${DAPO_CLIP[1]}")
      ;;
    opd)
      : "${HARBORRL_OPD_TEACHER:?OPD requires a frozen teacher manifest}"
      ;;
  esac
else
  # One update over all trajectories from all prompts in the rollout batch.
  DATA_ARGS+=(--num-steps-per-rollout 1)
fi
if [[ -f "${RUN_DIR}/config/rollout_config.yaml" ]]; then
  CUSTOM_ARGS+=(--custom-config-path "${RUN_DIR}/config/rollout_config.yaml")
fi

TRAIN_ARGS=(
  "${MODEL_ARGS[@]}"
  "${CKPT_ARGS[@]}"
  "${DATA_ARGS[@]}"
  "${OPT_ARGS[@]}"
  "${PARALLEL_ARGS[@]}"
  "${CUSTOM_ARGS[@]}"
)

export CUDA_DEVICE_MAX_CONNECTIONS=1
"${TRAIN_PYTHON}" -m harborrl.backends.slime_v032.placement "${TRAIN_ARGS[@]}"
ENTRY=("${SLIME_DIR}/train.py")
if [[ "${HARBORRL_PROFILING_MODE:-off}" != "off" || "${HARBORRL_FINAL_POOL_READBACK:-0}" == 1 || "${HARBORRL_STRICT_UPDATE_CHECK:-0}" == 1 ]]; then
  ENTRY=(-m harborrl.platform.profile_train)
elif [[ "${HARBORRL_CONSISTENCY_MODE:-off}" != "off" ]]; then
  ENTRY=(-m harborrl.consistency.train)
elif [[ "${NUM_NODES}" != 1 || -n "${HARBORRL_HUB_ENV_FILE:-}" || -n "${HARBORRL_HUB_URL:-}" ]]; then
  ENTRY=(-m harborrl.platform.hub_train)
fi
GUARD_ARGS=(
  --checkpoint-root "${CKPT_ROOT}/${RUN_ID:-run}" --keep "${MAX_CKPT_KEEP:-2}"
  --min-free-gb "${CHECKPOINT_MIN_FREE_GB:-128}"
  --expected-gb "${CHECKPOINT_EXPECTED_GB:-0}"
  --margin "${CHECKPOINT_SPACE_MARGIN_RATIO:-1.15}"
)
[[ -z "${RESUME_LOAD:-}" ]] || GUARD_ARGS+=(--resume-root "${RESUME_LOAD}")
[[ -z "${SAVE_HF:-}" ]] || GUARD_ARGS+=(--hf-template "${SAVE_HF}")
COMMAND=("${TRAIN_PYTHON}" -u -m harborrl.platform.checkpoint_guard "${GUARD_ARGS[@]}"
  -- "${TRAIN_PYTHON}" -u "${ENTRY[@]}" "${TRAIN_ARGS[@]}")

"${TRAIN_PYTHON}" -m harborrl.platform.evidence "${RUN_DIR}" "${DRY_RUN:-0}" \
  "${COMMAND[@]}"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf '[dry-run] '
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi

exec "${COMMAND[@]}"
