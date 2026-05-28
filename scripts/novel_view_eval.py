"""
Novel Viewpoint + Full Evaluation Pipeline

Phases:
  A. Generate 8 novel orbiting viewpoints, render with original 4DGS
  B. Apply edit, render same 8 views, make 2×4 comparison grid
  C. Run evaluate.py for PSNR/SSIM/LPIPS on standard test set
  D. Record editing time benchmark
"""
import os, sys, math, json, time
sys.path.insert(0, "/root/w/4DGaussians")
sys.path.insert(0, "/root/w/3dgs_edit")

import torch
import numpy as np
from PIL import Image
from argparse import ArgumentParser, Namespace

from scene import Scene
from scene.cameras import Camera
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams
from editor.appearance import recolor_gaussians

# ============================================================
# Config
# ============================================================
MODEL_PATH  = "/root/w/4DGaussians/output/lego_full"
SOURCE_PATH = "/root/w/4DGaussians/data/dnerf/lego"
OUTPUT_DIR  = "/root/w/3dgs_edit/output/novel_view_eval"
TARGET_TIME = 0.4
N_VIEWS     = 8
ORBIT_RADIUS = 4.03

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 0. Load model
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

cfg_path = os.path.join(MODEL_PATH, "cfg_args")
if os.path.exists(cfg_path):
    cfg_args = eval(open(cfg_path).read(), {"Namespace": Namespace})
    for k, v in vars(cfg_args).items():
        if hasattr(hyper, k):
            setattr(hyper, k, v)

gaussians = GaussianModel(dataset.sh_degree, hyper)
scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
bg = torch.tensor([1, 1, 1], dtype=torch.float32, device="cuda")
cam_type = scene.dataset_type

ref_cam = scene.getTrainCameras()[0]
H, W = int(ref_cam.image_height), int(ref_cam.image_width)
FoVx, FoVy = ref_cam.FoVx, ref_cam.FoVy
R_ref, T_ref = ref_cam.R, ref_cam.T

print(f"Loaded: {gaussians.get_xyz.shape[0]} Gaussians, {W}x{H}")
print(f"Train cameras: {len(scene.getTrainCameras())}, Test cameras: {len(scene.getTestCameras())}")
print(f"FOV: {FoVx:.4f}, {FoVy:.4f}")

# Backup original colors
orig_dc = gaussians._features_dc.detach().clone()
orig_rest = gaussians._features_rest.detach().clone()

# ============================================================
# A. Generate 8 novel orbiting viewpoints
# ============================================================
print("\n" + "="*60)
print("A. Generating 8 novel orbiting viewpoints")
print("="*60)

def generate_orbit_views(n_views, radius, target_time):
    cams = []
    for i in range(n_views):
        theta = 2 * math.pi * i / n_views
        pos = np.array([radius * math.sin(theta), 0.0, radius * math.cos(theta)])
        backward = pos / np.linalg.norm(pos)  # camera +Z in world (points behind camera)
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(up, backward)
        right = right / np.linalg.norm(right)
        true_up = np.cross(backward, right)

        # NeRF OpenGL c2w: [right | up | backward | position]
        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = true_up
        c2w[:3, 2] = backward
        c2w[:3, 3] = pos

        # Use exact 4DGS R,T convention from readCamerasFromTransforms
        matrix = np.linalg.inv(c2w)
        R = -np.transpose(matrix[:3, :3])
        R[:, 0] = -R[:, 0]
        T = -matrix[:3, 3]

        dummy = torch.zeros((3, H, W), dtype=torch.float32)
        cam = Camera(
            colmap_id=i, R=R, T=T,
            FoVx=FoVx, FoVy=FoVy,
            image=dummy, gt_alpha_mask=None,
            image_name=f"novel_{i:02d}", uid=i,
            data_device="cuda", time=target_time,
            mask=None
        )
        cams.append(cam)
    return cams

novel_cams = generate_orbit_views(N_VIEWS, ORBIT_RADIUS, TARGET_TIME)
print(f"  {len(novel_cams)} novel views at t={TARGET_TIME}, R={ORBIT_RADIUS}")

def render_cams(cams, gs, bg, pipe, cam_type, label=""):
    images, times = [], []
    for cam in cams:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            img = render(cam, gs, pipe, bg, cam_type=cam_type)["render"].clamp(0, 1)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        images.append(img)
        times.append(t1 - t0)
    avg_ms = np.mean(times) * 1000
    print(f"  {label}: {avg_ms:.1f}ms/view ({N_VIEWS/sum(times):.1f} FPS)")
    return images, times

def save_img(tensor, path):
    arr = (tensor.permute(1,2,0).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(arr).save(path)

def make_grid_img(images, cols=4, sep=4):
    n = len(images)
    rows = math.ceil(n / cols)
    _, H, W = images[0].shape
    grid = torch.ones((3, rows*H+(rows-1)*sep, cols*W+(cols-1)*sep), device=images[0].device) * 0.8
    for i, img in enumerate(images):
        r, c = divmod(i, cols)
        y, x = r*(H+sep), c*(W+sep)
        grid[:, y:y+H, x:x+W] = img
    return grid

# ============================================================
# B. Render original model at novel views
# ============================================================
print("\n" + "="*60)
print("B. Original model: novel view rendering")
print("="*60)

orig_novel, render_times = render_cams(novel_cams, gaussians, bg, pipe, cam_type, "original")
novel_dir = os.path.join(OUTPUT_DIR, "novel_views")
os.makedirs(novel_dir, exist_ok=True)
for i, img in enumerate(orig_novel):
    save_img(img, os.path.join(novel_dir, f"orig_{i:02d}.png"))

# ============================================================
# C. Apply edit
# ============================================================
print("\n" + "="*60)
print("C. Applying edit")
print("="*60)

xyz = gaussians.get_xyz
SEL = [0.3, 0.9, -0.3, 0.3, -0.5, 0.0]
xmin, xmax, ymin, ymax, zmin, zmax = SEL
selected = ((xyz[:,0]>=xmin)&(xyz[:,0]<=xmax)&(xyz[:,1]>=ymin)&(xyz[:,1]<=ymax)&(xyz[:,2]>=zmin)&(xyz[:,2]<=zmax))
n_sel = selected.sum().item()
print(f"  Selected {n_sel}/{xyz.shape[0]} Gaussians (bbox={SEL})")

torch.cuda.synchronize()
t0 = time.perf_counter()
recolor_gaussians(gaussians, selected, torch.tensor([1.0, 0.0, 0.0], device="cuda"))
torch.cuda.synchronize()
t1 = time.perf_counter()
single_edit_ms = (t1 - t0) * 1000
print(f"  Edit time: {single_edit_ms:.1f} ms")

# ============================================================
# D. Render edited model at novel views
# ============================================================
print("\n" + "="*60)
print("D. Edited model: novel view rendering")
print("="*60)

edit_novel, _ = render_cams(novel_cams, gaussians, bg, pipe, cam_type, "edited")
for i, img in enumerate(edit_novel):
    save_img(img, os.path.join(novel_dir, f"edit_{i:02d}.png"))

# ============================================================
# E. Comparison grids
# ============================================================
print("\n" + "="*60)
print("E. Creating 2x4 comparison grids")
print("="*60)

# Side-by-side per view
for i in range(N_VIEWS):
    side = torch.cat([orig_novel[i], edit_novel[i]], dim=2)
    save_img(side, os.path.join(novel_dir, f"compare_{i:02d}.png"))

# 2x4 grid of edited views
grid_edit = make_grid_img(edit_novel, cols=4)
save_img(grid_edit, os.path.join(OUTPUT_DIR, "grid_edited_2x4.png"))

# 2x4 grid of original views
grid_orig = make_grid_img(orig_novel, cols=4)
save_img(grid_orig, os.path.join(OUTPUT_DIR, "grid_original_2x4.png"))

# Side-by-side grid: top row = original, bottom row = edited
combined = torch.cat([grid_orig, grid_edit], dim=1)
save_img(combined, os.path.join(OUTPUT_DIR, "grid_before_after.png"))

# Best: side-by-side (orig|edit) for each view in 2x4
side_list = [torch.cat([orig_novel[i], edit_novel[i]], dim=2) for i in range(N_VIEWS)]
grid_side = make_grid_img(side_list, cols=4)
save_img(grid_side, os.path.join(OUTPUT_DIR, "grid_side_by_side_2x4.png"))

# ============================================================
# F. Restore original, evaluate on standard test set
# ============================================================
print("\n" + "="*60)
print("F. Standard test set evaluation")
print("="*60)

gaussians._features_dc.data.copy_(orig_dc)
gaussians._features_rest.data.copy_(orig_rest)
print("  Colors restored")

from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

psnr_m = PeakSignalNoiseRatio(data_range=1.0).cuda()
ssim_m = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
lpips_m = LearnedPerceptualImagePatchSimilarity(net_type="vgg").cuda()

test_cams = scene.getTestCameras()
print(f"  Test set: {len(test_cams)} cameras")

psnr_v, ssim_v, lpips_v = [], [], []
for cam in test_cams:
    with torch.no_grad():
        r = render(cam, gaussians, pipe, bg, cam_type=cam_type)["render"].clamp(0, 1)
        gt = cam.original_image.cuda().clamp(0, 1)
    psnr_v.append(psnr_m(r.unsqueeze(0), gt.unsqueeze(0)).item())
    ssim_v.append(ssim_m(r.unsqueeze(0), gt.unsqueeze(0)).item())
    lpips_v.append(lpips_m(r.unsqueeze(0), gt.unsqueeze(0)).item())

metrics = {
    "PSNR": round(float(np.mean(psnr_v)), 2),
    "SSIM": round(float(np.mean(ssim_v)), 4),
    "LPIPS": round(float(np.mean(lpips_v)), 4),
    "n_test_views": len(psnr_v),
}
print(f"  PSNR:  {metrics['PSNR']} dB (target: 25 dB)")
print(f"  SSIM:  {metrics['SSIM']}  (target: >0.93)")
print(f"  LPIPS: {metrics['LPIPS']}  (target: <0.06)")

# ============================================================
# G. Edit time benchmark
# ============================================================
print("\n" + "="*60)
print("G. Edit benchmark (10 runs)")
print("="*60)

edit_ms = []
for run in range(10):
    sel = selected.clone()
    c = float(run) / 10
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    recolor_gaussians(gaussians, sel, torch.tensor([c, 0, 0], device="cuda"))
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    edit_ms.append((t1 - t0) * 1000)

# Restore to red
recolor_gaussians(gaussians, selected, torch.tensor([1.0, 0.0, 0.0], device="cuda"))

perf = {
    "edit_time_ms": {
        "mean": round(float(np.mean(edit_ms)), 2),
        "std": round(float(np.std(edit_ms)), 2),
        "min": round(float(np.min(edit_ms)), 2),
        "max": round(float(np.max(edit_ms)), 2),
    },
    "render_novel_view_fps": round(N_VIEWS / sum(render_times), 1),
    "render_novel_view_ms": round(float(np.mean(render_times)) * 1000, 1),
}
print(f"  Edit: {perf['edit_time_ms']['mean']}ms ± {perf['edit_time_ms']['std']}ms")
print(f"  Render: {perf['render_novel_view_fps']} FPS ({perf['render_novel_view_ms']}ms/view)")

# ============================================================
# H. Save metrics.json
# ============================================================
summary = {
    "model": MODEL_PATH,
    "n_gaussians": gaussians.get_xyz.shape[0],
    "edit_bbox": SEL,
    "n_edited_gaussians": int(n_sel),
    "edit_color": [1.0, 0.0, 0.0],
    "metrics": metrics,
    "performance": perf,
    "novel_views": {
        "n_views": N_VIEWS,
        "orbit_radius": ORBIT_RADIUS,
        "target_time": TARGET_TIME,
    }
}
summary_path = os.path.join(OUTPUT_DIR, "metrics.json")
with open(summary_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"\n{'='*60}")
print(f"Results saved: {summary_path}")
print(json.dumps(summary, indent=2))
