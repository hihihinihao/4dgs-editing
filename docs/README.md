# 4D Gaussian Splatting — 外观编辑项目

4DGS 动态场景外观编辑：在预训练的 4D Gaussian Splatting 场景上，通过操控高斯球的 SH 系数和不透明度实现局部实时编辑，无需重新训练。

## 文件结构

```
├── editor/
│   ├── selector.py      # 3D→2D 投影、区域选择（矩形/mask/3D投影）
│   ├── appearance.py    # 外观编辑（改色、透明度、风格迁移、重置）
│   ├── temporal.py      # 时序传播（轨迹追踪扩展选择）
│   └── edit_4dgs.py     # 端到端编辑 pipeline 示例
├── app.py               # Gradio Web 交互界面
├── evaluate.py          # 量化评测脚本（PSNR/SSIM/LPIPS）
├── run_ablation.py      # 消融实验（SH 阶数 + Novel View + Opacity）
└── README.md
```

## 环境

- **平台**: WSL (Ubuntu) + Conda "4DGS"
- **GPU**: NVIDIA RTX 5070 Laptop GPU (CUDA 12.8)
- **PyTorch**: 2.11.0
- **依赖**: 4DGS (hustvl/4DGaussians), torchmetrics, gradio, torchvision

## 快速开始

```bash
# Gradio 交互界面
python app.py output/lego_full --iter 30000

# 量化评测
python evaluate.py output/lego_full --rgb 1.0 0.0 0.0

# 消融实验
python run_ablation.py output/lego_full --rect 200 200 600 600
```

## 核心功能

### 区域选择 (`editor/selector.py`)
- `project_to_pixels()` — 手动 3D→2D 投影（修复 4DGS coarse 模式 `viewspace_points` 全零问题）
- `select_gaussians_by_rect_3d()` — 矩形框选
- `render_selected_overlay()` — 选中区域高亮叠加

### 外观编辑 (`editor/appearance.py`)
- `recolor_gaussians()` — 修改 SH 第 0 阶系数实现颜色替换（高阶 SH 清零避免视角伪影）
- `set_opacity()` — 不透明度编辑（logit 空间直接赋值）
- `style_transfer_gaussians()` — 颜色统计风格迁移（均值/标准差对齐）
- `reset_edit()` — 编辑重置（高阶 SH 清零 + 透明度恢复）

### 时序传播 (`editor/temporal.py`)
- `propagate_edit()` — 语义标记（4DGS SH/opacity 为静态属性，修改自动全局传播）
- `select_by_trajectory()` — 轨迹追踪扩展选择（分块 cdist 避免 OOM）

### Web 界面 (`app.py`)
- 时间帧滑动选择
- 点击选区域（40×40 矩形）
- 颜色选择器 + 透明度滑块
- 多视角验证（环形 8 视角拼图）
- 一键重置

## 消融实验

在 D-NeRF lego 场景上进行消融实验（`run_ablation.py`）：

| 方法 | PSNR↑ | SSIM↑ | LPIPS↓ | EditDiff | BgDiff |
|------|-------|-------|--------|----------|-------|
| DC Only | 10.33 | 0.7110 | 0.4028 | 0.9715 | 0.5390 |
| Full SH | 10.91 | 0.7607 | 0.3786 | 0.9066 | 0.4849 |
| Opacity | 8.49 | - | - | 1.0831 | 0.8601 |

- **Full SH > DC Only**: 保留高阶 SH 系数可提升编辑后的渲染质量和视角一致性（PSNR +0.58 dB, SSIM +0.05, LPIPS -0.024）
- 编辑区域 (EditDiff) 和背景区域 (BgDiff) 差异表明编辑对背景的影响程度

## 已修复的问题

| 问题 | 修复方案 |
|------|----------|
| coarse 模式 viewspace_points 全零 | 使用 `full_proj_transform` 手动投影 |
| PSNR 公式错误（误用 MAE） | 改为 MSE: `pow(2).mean()` |
| 显存 OOM (34 GB cdist) | 分块处理 chunk_size=5000 |
| Camera 构造参数缺失 | 添加 `colmap_id`, `image`, `gt_alpha_mask`, `image_name`, `uid` |
| 重复创建 metric 对象 | 全局单例模式 |
| 重置速度慢（重加载 PLY） | 缓存 8 个参数属性 `.data.clone()` / `.data.copy_()` |

## 项目进度

- **Week 1-2** ✅ 环境搭建 + 模型训练（Lego PSNR 34.62/25.25 dB）
- **Week 3-4** ✅ 核心编辑模块（selector + appearance + temporal）
- **Week 4-5** ✅ Web UI (Gradio) + 量化评测脚本
- **Week 5-6** ✅ 消融实验 + Novel View 验证
- **Week 7** ✅ 代码整理 + README
