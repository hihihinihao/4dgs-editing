#!/bin/bash
export PATH=/usr/local/cuda/bin:/root/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

cd /root/w/gaussian-splatting

conda run -n 4DGS \
python train.py \
    -s /root/w/3dgs_edit/data/lego_unified \
    -m /root/w/3dgs_edit/output/lego_stvs \
    --iterations 30000 \
    --save_iterations 7000 15000 30000 \
    --scaling_lr 0.003 \
    --percent_dense 0.005 \
    --densify_from_iter 500 \
    --densify_until_iter 15000 \
    --densification_interval 100 \
    --opacity_reset_interval 3000 \
    --quiet \
    --disable_viewer

echo "=== $(date +%H:%M:%S)  训练完成 ==="
