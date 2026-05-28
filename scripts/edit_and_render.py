"""
编辑 4DGS 模型 + 多时间步渲染对比

流程:
  1. 加载 4DGS checkpoint (point_cloud.ply + deformation weights)
  2. 在 3D 空间框选区域 (手动设定 bbox)
  3. 调用 recolor_gaussians 改色
  4. 在 6 个时间步渲染编辑前/后对比
  5. 输出对比图
"""
import os, sys
sys.path.insert(0, "/root/w/4DGaussians")

import torch
import numpy as np
from PIL import Image
from argparse import ArgumentParser

from scene import Scene
from scene.cameras import Camera
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams
from argparse import Namespace

sys.path.insert(0, "/root/w/3dgs_edit")
from editor.appearance import recolor_gaussians

# ============================================================
# 配置
# ============================================================
MODEL_PATH  = "/root/w/4DGaussians/output/lego_full"
SOURCE_PATH = "/root/w/4DGaussians/data/dnerf/lego"
OUTPUT_DIR  = "/root/w/3dgs_edit/output/edit_demo"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 6 个时间步
TIME_STEPS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]

# 选择区域: 3D 包围盒 (xmin,xmax, ymin,ymax, zmin,zmax)
# 乐高场景: lego 大致在 [-1, 1]^3 范围
SELECT_BBOX = [0.3, 0.9, -0.3, 0.3, -0.5, 0.0]

TARGET_RGB = [1.0, 0.0, 0.0]  # 红色

# ============================================================
# 加载模型
# ============================================================
parser = ArgumentParser()
lp  = ModelParams(parser)
pp  = PipelineParams(parser)
hp  = ModelHiddenParams(parser)
args, _ = parser.parse_known_args()
args.model_path  = MODEL_PATH
args.source_path = SOURCE_PATH

dataset  = lp.extract(args)
pipe     = pp.extract(args)
hyper    = hp.extract(args)

# 从 cfg_args 合并训练超参数
cfg_path = os.path.join(MODEL_PATH, "cfg_args")
if os.path.exists(cfg_path):
    cfg_args = eval(open(cfg_path).read(), {"Namespace": Namespace})
    for k, v in vars(cfg_args).items():
        if hasattr(hyper, k):
            setattr(hyper, k, v)

gaussians = GaussianModel(dataset.sh_degree, hyper)
scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
bg = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")  # white bg for blender
cam_type = scene.dataset_type

print(f"Gaussians: {gaussians.get_xyz.shape[0]}")
print(f"Train cameras: {len(scene.getTrainCameras())}")

# ============================================================
# 获取参考相机 (第一个训练相机)
# ============================================================
ref_cam_info = scene.getTrainCameras()[0]
H = int(ref_cam_info.image_height)
W = int(ref_cam_info.image_width)
FoVx = ref_cam_info.FoVx
FoVy = ref_cam_info.FoVy
R_ref = ref_cam_info.R
T_ref = ref_cam_info.T
print(f"Image size: {W}x{H}, FoVx={FoVx:.4f}, FoVy={FoVy:.4f}")

# ============================================================
# 3D 框选
# ============================================================
xyz = gaussians.get_xyz
xmin, xmax, ymin, ymax, zmin, zmax = SELECT_BBOX
selected = ((xyz[:, 0] >= xmin) & (xyz[:, 0] <= xmax) &
            (xyz[:, 1] >= ymin) & (xyz[:, 1] <= ymax) &
            (xyz[:, 2] >= zmin) & (xyz[:, 2] <= zmax))
n_sel = selected.sum().item()
print(f"\n3D bbox selection [{xmin},{xmax},{ymin},{ymax},{zmin},{zmax}]: {n_sel}/{xyz.shape[0]} Gaussians")

# ============================================================
# 备份原始颜色
# ============================================================
orig_dc = gaussians._features_dc.detach().clone()
orig_rest = gaussians._features_rest.detach().clone()

# ============================================================
# 渲染函数
# ============================================================
def render_at_time(t, gs, bg, pipe, cam_type, W, H, FoVx, FoVy):
    dummy_img = torch.zeros((3, H, W), dtype=torch.float32)
    cam = Camera(
        colmap_id=0, R=R_ref, T=T_ref,
        FoVx=FoVx, FoVy=FoVy,
        image=dummy_img,
        gt_alpha_mask=None,
        image_name=f"t{t:.1f}", uid=0,
        data_device="cuda", time=t,
        mask=None
    )
    with torch.no_grad():
        result = render(cam, gs, pipe, bg, cam_type=cam_type)
    return result["render"].clamp(0, 1)

def save_img(tensor, path):
    arr = (tensor.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)

# ============================================================
# 渲染编辑前
# ============================================================
print("\n=== 渲染编辑前 ===")
before_imgs = []
for t in TIME_STEPS:
    img = render_at_time(t, gaussians, bg, pipe, cam_type, W, H, FoVx, FoVy)
    before_imgs.append(img)
    save_img(img, os.path.join(OUTPUT_DIR, f"before_t{t:.1f}.png"))
    print(f"  t={t:.1f} OK")

# ============================================================
# 施加编辑
# ============================================================
print(f"\n=== 施加编辑: RGB={TARGET_RGB} ===")
recolor_gaussians(gaussians, selected, torch.tensor(TARGET_RGB, device="cuda"))

# ============================================================
# 渲染编辑后
# ============================================================
print("\n=== 渲染编辑后 ===")
after_imgs = []
for t in TIME_STEPS:
    img = render_at_time(t, gaussians, bg, pipe, cam_type, W, H, FoVx, FoVy)
    after_imgs.append(img)
    save_img(img, os.path.join(OUTPUT_DIR, f"after_t{t:.1f}.png"))
    print(f"  t={t:.1f} OK")

# ============================================================
# 创建对比图
# ============================================================
print("\n=== 创建对比图 ===")
import torchvision
for i, t in enumerate(TIME_STEPS):
    comparison = torch.cat([before_imgs[i], after_imgs[i]], dim=2)
    torchvision.utils.save_image(comparison, os.path.join(OUTPUT_DIR, f"compare_t{t:.1f}.png"))

# 6 帧时序对比: 上排 before, 下排 after
rows = [
    torch.cat(before_imgs, dim=2),
    torch.cat(after_imgs, dim=2),
]
grid = torch.cat(rows, dim=1)
torchvision.utils.save_image(grid, os.path.join(OUTPUT_DIR, "timeline_comparison.png"))

print(f"\nDone. Results in {OUTPUT_DIR}")
print(f"  compare_t*.png - 单帧编辑前后对比")
print(f"  timeline_comparison.png - 6 时间步时序对比 (上: before, 下: after)")

# 恢复
gaussians._features_dc.data.copy_(orig_dc)
gaussians._features_rest.data.copy_(orig_rest)
