#!/bin/bash
export PATH="/root/miniconda3/envs/4DGS/bin:/root/miniconda3/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
cd /root/w/4DGaussians
python train.py --eval --white_background --iterations 30000 --coarse_iterations 3000 --quiet \
    --source_path data/dnerf/standup \
    --model_path output/standup_full \
    --configs arguments/dnerf/standup.py > training_standup.log 2>&1
echo "STANDUP DONE"
