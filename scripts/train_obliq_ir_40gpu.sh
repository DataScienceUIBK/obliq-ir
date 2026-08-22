#!/bin/bash
# Train OBLIQ-IR: 40 GPUs (10 nodes x 4), 1 epoch, ~50 minutes.
#
# This launcher is cluster-agnostic on purpose. Supply your own partition/QoS/account
# either on the command line:
#
#     sbatch --partition=<your_partition> --qos=<your_qos> scripts/train_obliq_ir_40gpu.sh
#
# or through the environment, which sbatch reads natively:
#
#     export SBATCH_PARTITION=<your_partition>
#     export SBATCH_QOS=<your_qos>
#     export SBATCH_ACCOUNT=<your_account>
#
# Required:
#     OBLIQ_REPO_ROOT   path to this checkout
# Optional:
#     PYTHON            interpreter to use            (default: python)
#     TRAIN_JSONL       training mixture              (default: data/obliq_ir_train.jsonl)
#     OUTPUT_DIR        where the adapter is written  (default: outputs/checkpoints/obliq_ir)
#
# Get the training mixture from the Hub first:
#     huggingface-cli download DataScience-UIBK/OBLIQ-IR-Data --repo-type dataset \
#         --include 'data/train/*' --local-dir obliq-ir-data
#     gunzip -c obliq-ir-data/data/train/obliq_ir_train.jsonl.gz > data/obliq_ir_train.jsonl

#SBATCH --job-name=obliq_ir_train
#SBATCH --nodes=10
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=22
#SBATCH --time=8:00:00
#SBATCH --output=logs/obliq_ir_%j.log

set -euo pipefail
cd "${OBLIQ_REPO_ROOT:?set OBLIQ_REPO_ROOT to the repo checkout}"
mkdir -p logs

export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG=WARN
export OMP_NUM_THREADS=4
export PYTHONUNBUFFERED=1

PY="${PYTHON:-python}"
TRAIN_JSONL="${TRAIN_JSONL:-data/obliq_ir_train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/checkpoints/obliq_ir}"

if [ ! -f "$TRAIN_JSONL" ]; then
    echo "[error] training mixture not found: $TRAIN_JSONL"
    echo "        download it from DataScience-UIBK/OBLIQ-IR-Data (see the header of this file)"
    exit 1
fi

MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=29510
echo "MASTER_ADDR=$MASTER_ADDR  MASTER_PORT=$MASTER_PORT  NNODES=$SLURM_NNODES  NTASKS=$SLURM_NTASKS"
echo "train_jsonl=$TRAIN_JSONL  output_dir=$OUTPUT_DIR"

# per_device 4 x 40 GPUs x grad-accum 2 = 320 anchors per step
srun --kill-on-bad-exit=1 --gpu-bind=none bash -c "
  unset CUDA_VISIBLE_DEVICES
  export RANK=\$SLURM_PROCID
  export LOCAL_RANK=\$SLURM_LOCALID
  export WORLD_SIZE=\$SLURM_NTASKS
  export CUDA_VISIBLE_DEVICES=0,1,2,3
  export MASTER_ADDR=$MASTER_ADDR
  export MASTER_PORT=$MASTER_PORT
  echo \"[rank \$RANK/\$WORLD_SIZE local=\$LOCAL_RANK on \$(hostname)] starting\"
  $PY train/train_obliq_llama_lora.py \
      --train_jsonl $TRAIN_JSONL \
      --output_dir $OUTPUT_DIR \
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
