#!/bin/bash
# Run remaining scene trainings sequentially
# This script detects if hook is still running and waits, then starts standup and jumpingjacks

export PATH="/root/miniconda3/envs/4DGS/bin:/root/miniconda3/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
BASE_DIR="/root/w/4DGaussians"
CONDA_ENV="4DGS"
TRAIN_CMD="python train.py --eval --white_background --iterations 30000 --coarse_iterations 3000 --quiet"

# Wait for hook to finish
while ps aux | grep -q "train.py.*hook_full"; do
    sleep 60
done

echo "=== Hook finished at $(date) ==="

# Train standup
echo "Starting standup training..."
python train.py \
    --source_path "${BASE_DIR}/data/dnerf/standup" \
    --model_path "${BASE_DIR}/output/standup_full" \
    --configs "arguments/dnerf/standup.py" \
    ${TRAIN_CMD} > "${BASE_DIR}/training_standup.log" 2>&1

echo "=== Standup finished at $(date) ==="

# Train jumpingjacks
echo "Starting jumpingjacks training..."
python train.py \
    --source_path "${BASE_DIR}/data/dnerf/jumpingjacks" \
    --model_path "${BASE_DIR}/output/jumpingjacks_full" \
    --configs "arguments/dnerf/jumpingjacks.py" \
    ${TRAIN_CMD} > "${BASE_DIR}/training_jumpingjacks.log" 2>&1

echo "=== Jumping Jacks finished at $(date) ==="
echo "=== ALL DONE ==="
