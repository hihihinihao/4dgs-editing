# Demo 录制指南

## 准备步骤

```bash
# 1. 生成演示素材
cd /root/w/4DGaussians
conda activate 4DGS
python demo_prepare.py output/lego_full --iter 30000 --output demo_output

# 2. 启动交互界面
python app.py output/lego_full --iter 30000 --port 7860
```

## 录屏脚本（2-3 分钟）

| 时间段 | 内容 | 操作 |
|--------|------|------|
| 0:00-0:20 | 展示未编辑的 D-NeRF lego 动态场景 | 滑动时间轴展示不同帧 |
| 0:20-0:50 | 区域选择演示 | 在 lego 挖掘机主体上点击（选择红色区域） |
| 0:50-1:30 | 颜色编辑 | 选色 → Apply Color，展示实时更新 |
| 1:30-2:00 | 多视角验证 | 点击 Novel View 按钮，8 方向渲染展示一致性 |
| 2:00-2:30 | 时序一致性 | 滑动时间轴各帧，红色在所有帧保持一致 |
| 2:30-3:00 | 消融效果对比 | 展示 `ablation_output/comparison_table.txt` |

## 素材文件

`demo_output/` 目录下包含：
- `frame_000.png` ~ `frame_007.png` — 8 个时间帧原图
- `edited_frame_000.png` ~ `edited_frame_007.png` — 编辑后对应帧
- `novel_views_before.png` — 编辑前 8 视角拼图
- `novel_views_after.png` — 编辑后 8 视角拼图
- `comparison.png` — 左右对比图

## 推荐录制工具

- OBS Studio（免费开源）
- Windows Game Bar（Win+G）
- ScreenToGif（轻量 GIF 录制）

## 演示要点

1. 先展示未编辑场景，强调"动态"特性（挖掘机臂在运动）
2. 选择区域时说明选择精度（~10% 高斯球被选中）
3. 编辑后展示多个视角 + 多个时间帧，强调一致性
4. 用消融实验表格说明 Full SH 优于 DC Only（PSNR +0.58 dB）
