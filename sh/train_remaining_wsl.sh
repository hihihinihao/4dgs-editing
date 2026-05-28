#!/bin/bash
export PATH="/root/miniconda3/envs/4DGS/bin:/root/miniconda3/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"

cd /root/w/4DGaussians

# Wait for hook
while ps aux | grep -q 'train.py.*hook_full'; do
    sleep 60
done

echo "=== Hook done at $(date), starting standup ==="

python train.py --eval --white_background --iterations 30000 --coarse_iterations 3000 --quiet \
    --source_path data/dnerf/standup \
    --model_path output/standup_full \
    --configs arguments/dnerf/standup.py > training_standup.log 2>&1

echo "=== Standup done at $(date), starting jumpingjacks ==="

python train.py --eval --white_background --iterations 30000 --coarse_iterations 3000 --quiet \
    --source_path data/dnerf/jumpingjacks \
    --model_path output/jumpingjacks_full \
    --configs arguments/dnerf/jumpingjacks.py > training_jumpingjacks.log 2>&1

echo "=== Jumping Jacks done at $(date) ==="
echo "ALL TRAINING COMPLETE"
