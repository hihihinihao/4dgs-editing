# 项目总结：4D Gaussian Splatting 外观编辑

---

## 一、项目概述

在预训练的 4D Gaussian Splatting (4DGS) 动态场景表示上，通过操控高斯球的球谐 (SH) 系数和不透明度属性，实现局部、实时、时序一致的颜色/材质编辑，无需重新训练。

**硬件**: NVIDIA RTX 5070 Laptop GPU (CUDA 12.8)  
**软件**: WSL (Ubuntu) + Conda "4DGS" + PyTorch 2.11.0  
**数据集**: D-NeRF lego

---

## 二、编辑管线（6 个核心模块）

### 2.1 区域选择 (`editor/selector.py`)
- `project_to_pixels()` — 手动 3D→2D 投影（修复 4DGS coarse 模式 `viewspace_points` 全零）
- `select_gaussians_by_rect_3d()` / `render_selected_overlay()`

### 2.2 外观编辑 (`editor/appearance.py`)
- `recolor_gaussians()` — SH 第 0 阶替换 + 高阶清零
- `set_opacity()` — 透明度编辑（logit 空间）
- `style_transfer_gaussians()` — 颜色风格迁移
- `reset_edit()` — 快速重置

### 2.3 时序传播 (`editor/temporal.py`)
- 4DGS SH/opacity 为静态属性，修改自动全局传播
- `select_by_trajectory()` — 轨迹追踪（分块 cdist 避免 OOM）

### 2.4 Web 界面 (`app.py`)
- Gradio 交互界面：时间帧滑动、点击选区、颜色/透明度编辑、多视角验证、一键重置

### 2.5 量化评测 (`evaluate.py`)
- PSNR / SSIM / LPIPS + 编辑区差异 / 背景差异

### 2.6 消融实验 (`run_ablation.py`)
- SH 阶数对比 (DC_only vs Full_SH) + Novel View + Opacity

---

## 三、已修复的问题

| 问题 | 现象 | 修复 |
|------|------|------|
| coarse 模式全零 | viewspace_points=0，选择失效 | `full_proj_transform` 手动投影 |
| PSNR 公式错误 | 误用 MAE 而非 MSE | `abs().mean()` → `pow(2).mean()` |
| 显存 OOM | 34 GB cdist | 分块 `chunk_size=5000` |
| Camera 构造参数缺失 | 缺少 colmap_id/image/uid | 补全全部参数 |
| 重复 metric 对象 | 每调用新建 60 个实例 | 全局单例 |
| 重置速度慢 | 重加载 PLY 需数秒 | 缓存 8 属性 `.data.clone()/.data.copy_()` |
| app.py 找不到数据集 | Scene 初始化失败 | 读取 `cfg_args` 恢复 source_path |

---

## 四、训练质量改进（三层次）

### 层次一：调超参数 (`lego_fix1`)
```bash
--scaling_lr 0.003        # 默认0.005 → 降40%
--percent_dense 0.005     # 默认0.01 → 减半
--densify_until_iter 15000
```

**效果**: Coarse PSNR 7.61→15.26 dB，Fine PSNR 不变 (25.00 dB)，高斯数 122k→112k

### 层次二：Scale 正则化 (`lego_fix2`)
在 `train.py` loss 中加入：
```python
scale_reg = torch.mean(torch.relu(scales - 0.3))     # 过大 scale 惩罚
aniso_reg = torch.mean(max_s / min_s - 1.0)           # 各向异性惩罚
loss += 0.001 * scale_reg + 0.0005 * aniso_reg
```

**效果**: **scale 爆炸完全消除**，各向异性 3288→1.1，BgDiff 降 90%

### 三组模型对比

| 指标 | lego_full | lego_fix1 | **lego_fix2** | **lego_fix3a** |
|:----|:--------:|:--------:|:------------:|:-------------:|
| Fine PSNR | 25.00 dB | 25.00 dB | 24.99 dB | **25.10 dB** |
| Coarse PSNR | 7.61 dB | 15.26 dB | 16.60 dB | **17.24 dB** |
| 高斯数 | 121,799 | 111,689 | 94,894 | **63,116** |
| max_scale | 5.87 | 2.08 | 0.30 | **0.28** |
| >0.5 高斯 | 39 | 15 | 0 | **0** |
| 各向异性比 | 3288 | 1375 | 1.1 | **1.0** |

### 层次三：有效秩正则化 + STVS 自适应密度控制 (`lego_fix3a`)

在 `train.py` loss 中加入 Phase 1（有效秩 + 各向异性惩罚）和 Phase 2（STVS 时序裁剪）：

**Phase 1 — 核心损失函数重构**:
- `effective_rank_loss()` — 谱熵有效秩正则化，惩罚针状高斯 (erank→1)，鼓励盘状 (erank≈2)
- `aniso_reg` — 各向异性比惩罚 (max_s/min_s)，直接控制轴比例
- `ARAPLoss` — 时空局部刚性约束（已注入但默认关闭，`--w_arap 0.0`）

**Phase 2 — STVS 自适应密度控制**:
- `compute_stvs_scores()` — 时序方差 × 平均 opacity 评估每个高斯稳定性
- `apply_stvs_pruning()` — 每隔 1500 迭代裁剪时序不稳定高斯
- 从 coarse→fine 过渡时开始（iter 3000），最终裁剪约 1% 每次

**训练参数**:
```bash
--scaling_lr 0.003 --percent_dense 0.005
--w_erank 0.001 --w_aniso 0.002
--stvs_threshold 0.015 --stvs_interval 1500 --stvs_start_iter 3000
```

**关键改进**:
1. **PSNR 三冠王** — Fine (25.10) / Coarse (17.24) 均为历史最高
2. **高斯数再减 33%** — 94k → 63k，STVS 持续裁掉动态浮游物
3. **各向异性完美控制** — 1.0（完全各向同性）
4. **max_scale 进一步降至 0.28** — 比 fix2 的 0.30 更紧凑

---

## 五、消融实验结果对比

| 方法 | 指标 | lego_full | **lego_fix2** | 改善 |
|:----|:----|:--------:|:-----------:|:---:|
| DC_only | PSNR↑ | 10.33 dB | **14.00 dB** | +3.67 |
| DC_only | SSIM↑ | 0.7110 | **0.8292** | +0.118 |
| DC_only | LPIPS↓ | 0.4028 | **0.1906** | -0.212 |
| DC_only | **BgDiff↓** | **0.5390** | **0.0476** | **-91%** |
| Full_SH | PSNR↑ | 10.91 dB | **14.28 dB** | +3.37 |
| Full_SH | **BgDiff↓** | **0.4849** | **0.0461** | **-90%** |
| Opacity | PSNR↑ | 8.49 dB | **12.96 dB** | +4.47 |

背景差异 (BgDiff) 降低 90% 是最大突破——紧凑的高斯球使编辑精准锁定在选区内，不再"漏色"。

---

## 六、文件清单

```
project/
├── editor/
│   ├── selector.py       区域选择（投影/矩形/mask）
│   ├── appearance.py     外观编辑（颜色/透明度/风格迁移）
│   ├── temporal.py       时序传播（轨迹追踪）
│   └── edit_4dgs.py      端到端编辑 pipeline 示例
├── app.py                Gradio Web 交互界面
├── evaluate.py           量化评测脚本
├── run_ablation.py       消融实验
├── demo_prepare.py       Demo 素材生成
├── README.md             项目说明
├── DEMO_GUIDE.md         录屏指南
├── SUMMARY.md            本文件（项目总结）
├── ablation_output/      原版消融实验结果
└── ablation_fix2/        Fix2 消融实验结果
```
