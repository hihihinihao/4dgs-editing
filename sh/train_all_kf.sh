#!/bin/bash
export PATH=/usr/local/cuda/bin:/root/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

cd /root/w/gaussian-splatting

BASE_DATA=/root/w/3dgs_edit/data/lego_kf
OUTPUT_BASE=/root/w/3dgs_edit/output/lego_kf

mkdir -p $OUTPUT_BASE

for kf_dir in "$BASE_DATA"/kf_*; do
    kf_name=$(basename "$kf_dir")
    echo ""
    echo "=============================================="
    echo "  训练: $kf_name"
    echo "=============================================="

    conda run -n 4DGS \
    python train.py \
        -s "$kf_dir" \
        -m "$OUTPUT_BASE/$kf_name" \
        --scaling_lr 0.003 \
        --percent_dense 0.005 \
        --densify_from_iter 500 \
        --densify_until_iter 15000 \
        --densification_interval 100 \
        --opacity_reset_interval 3000 \
        --save_iterations 7000 15000 30000 \
        --quiet

    echo "=== $(date +%H:%M:%S)  $kf_name 完成 ==="
done

echo ""
echo "=== $(date +%H:%M:%S)  全部训练完成 ==="
