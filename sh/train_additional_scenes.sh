#!/bin/bash
export PATH="/root/miniconda3/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

CONDA_BASE="/root/miniconda3/bin/conda"
ENV="4DGS"
BASE_DIR="/root/w/4DGaussians"
DATA_DIR="${BASE_DIR}/data/dnerf"

TRAIN_CMD="python train.py --eval --white_background --iterations 30000 --coarse_iterations 3000 --quiet"

for scene in hook standup jumpingjacks; do
    echo ""
    echo "=========================================="
    echo "Starting training: ${scene} at $(date)"
    echo "=========================================="

    ${CONDA_BASE} run -n ${ENV} \
        ${TRAIN_CMD} \
        --source_path "${DATA_DIR}/${scene}" \
        --model_path "${BASE_DIR}/output/${scene}_full" \
        --configs "arguments/dnerf/${scene}.py"

    echo "=== $(date) ${scene} finished ==="
done

echo ""
echo "=== All training complete ==="
