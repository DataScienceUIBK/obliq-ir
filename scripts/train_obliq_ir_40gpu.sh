#!/bin/bash
#SBATCH --job-name=obliq_ir_train
#SBATCH --partition=zen4_0768_h100x4
#SBATCH --qos=zen4_0768_h100x4
#SBATCH --nodes=10
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=22
#SBATCH --time=8:00:00
#SBATCH --output=logs/obliq_ir_%j.log

set -euo pipefail
cd "${OBLIQ_REPO_ROOT:?set OBLIQ_REPO_ROOT to the repo checkout}"

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=29510
echo "MASTER_ADDR=$MASTER_ADDR  MASTER_PORT=$MASTER_PORT  NNODES=$SLURM_NNODES NTASKS=$SLURM_NTASKS"

PY="${PYTHON:-python}"

srun --kill-on-bad-exit=1 --gpu-bind=none bash -c "
  unset CUDA_VISIBLE_DEVICES
  export RANK=\$SLURM_PROCID
  export LOCAL_RANK=\$SLURM_LOCALID
  export WORLD_SIZE=\$SLURM_NTASKS
  export CUDA_VISIBLE_DEVICES=0,1,2,3
  export MASTER_ADDR=$MASTER_ADDR
  export MASTER_PORT=$MASTER_PORT
  echo \"[rank \$RANK/\$WORLD_SIZE local=\$LOCAL_RANK on \$(hostname)] starting v7final (150k rows, writing = LUAR-distilled positives)\"
  $PY train/train_obliq_llama_lora.py \
      --train_jsonl outputs/train_jsonl/obliq_train_obliq_ir.jsonl \
      --output_dir outputs/checkpoints/obliq_ir_llama_lora \
      --run_name obliq_ir_40gpu \
      --per_device_train_batch_size 4 \
      --gradient_accumulation_steps 2 \
      --mini_batch_size 1 \
      --max_seq_length 1024 \
      --num_train_epochs 1 \
      --learning_rate 2e-4 \
      --lora_r 16 --lora_alpha 32 \
      --warmup_ratio 0.03 \
      --temperature 0.02
"
