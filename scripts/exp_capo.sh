#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}" WANDB_MODE=disabled
: "${MODEL_DIR:?Set local Qwen3.5 model directory}" "${RUN_DIR:?Set a unique output directory}"
DATA_DIR="${DATA_DIR:-$PWD/datasets/rebuilt-v1}"
SEED="${SEED:-42}"
case "$SEED" in 42|43|44) ;; *) exit 2 ;; esac
test -f "$MODEL_DIR/config.json"
python3 - "$MODEL_DIR" <<'PYMODEL'
import json,sys
from pathlib import Path
cfg=json.loads((Path(sys.argv[1])/'config.json').read_text())
if cfg['model_type'] not in ('qwen3_5','qwen3_5_text'):
    raise ValueError('unexpected architecture')
PYMODEL
: "${MODEL_SIZE:?Set MODEL_SIZE to 4 or 9}"
python3 scripts/qwen_files.py "$MODEL_SIZE" "$MODEL_DIR"
STATUS=$(python3 scripts/check_split.py "$DATA_DIR")
case "${SMOKE_ONLY:-0}" in
    0) [[ "$STATUS" == verified ]] || { echo "Unverified inputs: smoke tests only"; exit 2; }
       LIMIT=200 ;;
    1) LIMIT=2 ;;
    cycle) LIMIT=9 ;; # one reproduction at step 8, then update the offspring
    *) echo "Invalid SMOKE_ONLY"; exit 2 ;;
esac
python3 -c 'from marti.verifiers.verify_coding import sandbox; sandbox()'
NUM_GPUS=$(python3 -c 'import torch; print(torch.cuda.device_count())')
P=${POPULATION_COUNT:-2}
N=${AGENTS_PER_POPULATION:-3}
case "$P/$N" in 1/1|1/3|2/3|2/4|2/5|2/6|3/3|4/3) ;; *) exit 2 ;; esac
(( NUM_GPUS <= 8 && NUM_GPUS % P == 0 )) || exit 2
GPU_PER_POPULATION=$((NUM_GPUS / P))
case "$GPU_PER_POPULATION" in 1|2|4) ;; *) exit 2 ;; esac
mkdir -p "$(dirname "$RUN_DIR")"
mkdir "$RUN_DIR"
SAVE_PATH="$RUN_DIR/save"
CKPT_PATH="$SAVE_PATH/ckpt"
LOG_PATH="$RUN_DIR/run.log"
PROMPT_DATA="json@$DATA_DIR/blended"
PRETRAIN_POP_A="$MODEL_DIR"
PROMPT_MAX_LEN=28672
GENERATE_MAX_LEN=4096
export VLLM_WORKER_MULTIPROC_METHOD=spawn
if [ "$GPU_PER_POPULATION" -ge 2 ]; then
    VLLM_NUM_ENGINES=1
    VLLM_TP=${GPU_PER_POPULATION}
    ZERO_STAGE=3
    SYNC_BACKEND="nccl"
    VLLM_GPU_MEM=0.4
else
    VLLM_NUM_ENGINES=1
    VLLM_TP=1
    ZERO_STAGE=1
    SYNC_BACKEND="nccl"
    VLLM_GPU_MEM=0.4
fi

MERGE="${MERGE_METHOD:-slerp}"
LAYERS="${MUTATION_LAYERS:-skip_infra}"
SCALE="${MUTATION_SCALE:-approx_fisher}"
case "$MERGE" in slerp|linear|ties) ;; *) exit 2 ;; esac
case "$LAYERS" in all|skip_infra|deep_only|top_k_layers) ;; *) exit 2 ;; esac
case "$SCALE" in approx_fisher|param_std|uniform) ;; *) exit 2 ;; esac
VARIANT="${CAPO_VARIANT:-original}"
DEFAULT_MODE=full
if [[ "$P/$N" == 1/1 ]]; then DEFAULT_MODE=none; fi
MODE="${EVOLUTION_MODE:-$DEFAULT_MODE}"
REPEATS=6
TRAIN_BATCH=64
EVOLVE=True
case "$VARIANT" in
    A|B) [[ "$MODE/$MERGE/$LAYERS/$SCALE" == full/slerp/skip_infra/approx_fisher ]] || exit 2 ;;
    lite) REPEATS=1; TRAIN_BATCH=32 ;;
    original|reinforce|reinforce_baseline|direct|without_l3|local_b|without_l1|local_a|grpo|serial|separate) ;;
    *) echo "Invalid estimator"; exit 2 ;;
esac
case "$MODE" in
    none) EVOLVE=False ;;
    full|random|no_mutation|no_sft|shared_sft) ;;
    *) echo "Invalid evolution mode"; exit 2 ;;
esac
python3 scripts/run_record.py "$RUN_DIR" "$DATA_DIR" "$MODEL_SIZE" "$NUM_GPUS" \
    population_count="$P" agents_per_population="$N" \
    model_merge_method="$MERGE" \
    perturbation_layer_selection="$LAYERS" \
    perturbation_noise_scaling="$SCALE" \
    capo_variant="$VARIANT" \
    evolution_mode="$MODE" \
    evolution_enabled="$EVOLVE" \
    n_samples_per_prompt="$REPEATS" \
    advantage_estimator="CAPO" \
    agent_workflow="parallel" \
    workflow_version=old \
    parallel_loading=True \
    default_agent.is_reasoning_model=False \
    default_agent.ref_num_nodes=1 \
    default_agent.ref_num_gpus_per_node=${GPU_PER_POPULATION} \
    default_agent.actor_num_nodes=1 \
    default_agent.actor_num_gpus_per_node=${GPU_PER_POPULATION} \
    default_agent.vllm_num_engines=${VLLM_NUM_ENGINES} \
    default_agent.vllm_tensor_parallel_size=${VLLM_TP} \
    default_agent.vllm_sync_backend="${SYNC_BACKEND}" \
    default_agent.colocate_all_models=True \
    default_agent.vllm_enable_sleep=False \
    default_agent.deepspeed_enable_sleep=False \
    default_agent.vllm_gpu_memory_utilization=${VLLM_GPU_MEM} \
    default_agent.lora_rank=64 \
    default_agent.lora_alpha=128 \
    shared_deepspeed_engines=True \
    shared_vllm_engines=True \
    default_agent.pretrain="${PRETRAIN_POP_A}" \
    default_agent.save_path="${SAVE_PATH}" \
    'default_agent.adam_betas=[0.9,0.999]' \
    default_agent.micro_train_batch_size=$((TRAIN_BATCH / (4 * GPU_PER_POPULATION))) \
    default_agent.train_batch_size="$TRAIN_BATCH" \
    default_agent.num_episodes=4 \
    default_agent.save_steps=50 \
    default_agent.eval_steps=10 \
    default_agent.logging_steps=1 \
    default_agent.max_samples=10000 \
    default_agent.micro_rollout_batch_size=2 \
    default_agent.rollout_batch_size=32 \
    default_agent.training_mode="rl" \
    default_agent.n_samples_per_prompt="$REPEATS" \
    default_agent.max_epochs=4 \
    default_agent.prompt_max_len=${PROMPT_MAX_LEN} \
    default_agent.generate_max_len=${GENERATE_MAX_LEN} \
    default_agent.temperature=1.0 \
    default_agent.eval_temperature=0.7 \
    default_agent.lambd=1.0 \
    default_agent.gamma=1.0 \
    default_agent.zero_stage=${ZERO_STAGE} \
    default_agent.bf16=True \
    default_agent.flash_attn=False +default_agent.use_sdpa=True \
    default_agent.actor_learning_rate=1e-6 \
    default_agent.critic_pretrain=null \
    default_agent.init_kl_coef=0.01 \
    default_agent.use_kl_loss=True \
    default_agent.max_ckpt_num=1 \
    default_agent.normalize_reward=False \
    default_agent.adam_offload=True \
    default_agent.gradient_checkpointing=True \
    default_agent.ckpt_path="${CKPT_PATH}" \
    packing_samples=False \
    mask_truncated_completions=True \
    shared_agents=False \
    evolution_interval=8 \
    evolution_save_dir="${SAVE_PATH}/evolution" \
    prompt_data="${PROMPT_DATA}" \
    add_prompt_suffix=null \
    input_key="prompt" \
    label_key="answer" \
    use_wandb=False \
    default_agent.seed="${SEED}" \
    default_agent.top_p=0.95 \
    default_agent.advantage_estimator=CAPO \
    rollout_limit="${LIMIT}" \
    problem_generation_enabled=False 2>&1 | tee "${LOG_PATH}"
