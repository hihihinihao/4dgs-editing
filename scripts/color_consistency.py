"""
Quantify color consistency of edited region across test views and time.
Uses scene's built-in test cameras for reliable rendering.
"""
import os, sys, math, torch, numpy as np
sys.path.insert(0, "/root/w/4DGaussians")
from argparse import ArgumentParser, Namespace
from scene import Scene, GaussianModel
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams, ModelHiddenParams

# Load model
os.chdir("/root/w/4DGaussians")
parser = ArgumentParser()
mp = ModelParams(parser); pp = PipelineParams(parser); hp = ModelHiddenParams(parser)
args, _ = parser.parse_known_args()
args.model_path = '/root/w/4DGaussians/output/lego_full'
cfg_path = os.path.join(args.model_path, 'cfg_args')
with open(cfg_path) as f:
    cfg_args = eval(f.read(), {'Namespace': Namespace})
args.source_path = cfg_args.source_path
dataset = mp.extract(args); pipe = pp.extract(args); hyper = hp.extract(args)
for k, v in vars(cfg_args).items():
    if hasattr(hyper, k): setattr(hyper, k, v)
gaussians = GaussianModel(dataset.sh_degree, hyper)
scene = Scene(dataset, gaussians, load_iteration=30000, shuffle=False)
bg = torch.tensor([1,1,1], dtype=torch.float32, device='cuda')
N = gaussians.get_xyz.shape[0]

# Edit: recolor Lego's front panel
import editor.appearance as ea
xyz = gaussians.get_xyz
bbox = [0.3, 0.9, -0.3, 0.3, -0.5, 0.0]
xmin,xmax,ymin,ymax,zmin,zmax = bbox
selected = ((xyz[:,0]>=xmin)&(xyz[:,0]<=xmax)&(xyz[:,1]>=ymin)&(xyz[:,1]<=ymax)&(xyz[:,2]>=zmin)&(xyz[:,2]<=zmax))
target = torch.tensor([1.0, 0.0, 0.0], device='cuda')
orig_dc = gaussians._features_dc.detach().clone()
orig_rest = gaussians._features_rest.detach().clone()
ea.recolor_gaussians(gaussians, selected, target)
print(f"Edit: {selected.sum().item()} / {N} Gaussians recolored to red ({bbox})")

def project_to_pixels_simple(xyz, cam, H=800, W=800):
    """Simple projection: world → screen pixels."""
    import torch.nn.functional as F
    device = xyz.device
    ones = torch.ones((xyz.shape[0], 1), device=device)
    world = torch.cat([xyz, ones], dim=1)  # [N, 4] homogeneous

    # Camera extrinsics
    R = torch.tensor(cam.R, dtype=torch.float32, device=device)
    T = torch.tensor(cam.T, dtype=torch.float32, device=device).unsqueeze(1)
    # world → cam: P_cam = R @ X + T
    cam_coords = (R @ world[:, :3].T) + T  # [3, N]

    # Behind camera
    in_front = cam_coords[2] > 0.01

    # Project to NDC
    tan_fovx = math.tan(cam.FoVx / 2)
    tan_fovy = math.tan(cam.FoVy / 2)
    nx = cam_coords[0] / cam_coords[2] / tan_fovx
    ny = cam_coords[1] / cam_coords[2] / tan_fovy

    # NDC to pixel
    px = (nx + 1) * 0.5 * W
    py = (ny + 1) * 0.5 * H

    in_bounds = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    in_view = in_front & in_bounds

    return px, py, in_view

def get_edited_region_colors(gaussians, cam, selected, H=800, W=800):
    """Render a view and sample color at projected Gaussian positions."""
    with torch.no_grad():
        r = render(cam, gaussians, pipe, bg, stage='fine', cam_type=scene.dataset_type)['render'].clamp(0, 1)

    px, py, in_view = project_to_pixels_simple(gaussians.get_xyz, cam, H, W)
    sel_vis = selected & in_view
    n_vis = sel_vis.sum().item()

    if n_vis == 0:
        return n_vis, None, None

    y = py[sel_vis].clamp(0, H-1).long()
    x = px[sel_vis].clamp(0, W-1).long()
    colors = r[:, y, x]  # [3, n_vis]
    mean_rgb = colors.mean(dim=1)
    std_rgb = colors.std(dim=1)

    return n_vis, mean_rgb, std_rgb

# ================================================================
# 1. Multi-view color consistency across test cameras
# ================================================================
print(f"\n{'='*60}")
print("MULTI-VIEW CONSISTENCY (test cameras)")
print(f"{'='*60}")

test_cams = scene.getTestCameras()
# Use first 8 test cameras
n_test = min(8, len(test_cams))
mv_results = []

for i in range(n_test):
    cam = test_cams[i]
    n_vis, mean_rgb, std_rgb = get_edited_region_colors(gaussians, cam, selected)
    if mean_rgb is not None:
        mv_results.append(mean_rgb)
    print(f"  View {i}: {n_vis:5d} Gaussians visible — "
          f"R={mean_rgb[0]:.4f}  G={mean_rgb[1]:.4f}  B={mean_rgb[2]:.4f}"
          + (f"  (std={std_rgb[0]:.4f})" if std_rgb is not None else ""))

if len(mv_results) >= 2:
    mv_colors = torch.stack(mv_results)  # [n_views, 3]
    mv_mean = mv_colors.mean(dim=0)
    mv_std = mv_colors.std(dim=0)
    print(f"\n  === Cross-view stats ({len(mv_results)} views with visible edit) ===")
    print(f"    Mean RGB: R={mv_mean[0]:.4f}  G={mv_mean[1]:.4f}  B={mv_mean[2]:.4f}")
    print(f"    Std RGB:  R={mv_std[0]:.4f}  G={mv_std[1]:.4f}  B={mv_std[2]:.4f}")
    print(f"    Max per-channel Δ: {mv_std.max():.4f}")
    print(f"    Mean per-channel Δ: {mv_std.mean():.4f}")

# ================================================================
# 2. Temporal color consistency (same camera, multiple times)
# ================================================================
print(f"\n{'='*60}")
print("TEMPORAL CONSISTENCY")
print(f"{'='*60}")

n_times = 6
time_vals = np.linspace(0, 1, n_times)
temporal_results = []
cam0 = test_cams[0]

for t in time_vals:
    # Clone the camera with modified time
    cam_t = test_cams[0]
    cam_t.time = float(t)  # ensure float32

    with torch.no_grad():
        r = render(cam_t, gaussians, pipe, bg, cam_type=scene.dataset_type)['render'].clamp(0, 1)

    px, py, in_view = project_to_pixels_simple(gaussians.get_xyz, cam_t)
    sel_vis = selected & in_view
    n_vis = sel_vis.sum().item()

    if n_vis > 0:
        y = py[sel_vis].clamp(0, 799).long()
        x = px[sel_vis].clamp(0, 799).long()
        colors = r[:, y, x]
        mean_rgb = colors.mean(dim=1)
    else:
        mean_rgb = torch.zeros(3)

    temporal_results.append(mean_rgb)
    print(f"  t={t:.2f}: {n_vis:5d} visible — R={mean_rgb[0]:.4f}  G={mean_rgb[1]:.4f}  B={mean_rgb[2]:.4f}")

t_colors = torch.stack(temporal_results)
t_mean = t_colors.mean(dim=0)
t_std = t_colors.std(dim=0)
t_range = t_colors.max(dim=0)[0] - t_colors.min(dim=0)[0]
print(f"\n  === Temporal stats ===")
print(f"    Mean RGB:  R={t_mean[0]:.4f}  G={t_mean[1]:.4f}  B={t_mean[2]:.4f}")
print(f"    Std RGB:   R={t_std[0]:.4f}  G={t_std[1]:.4f}  B={t_std[2]:.4f}")
print(f"    Range RGB: R={t_range[0]:.4f}  G={t_range[1]:.4f}  B={t_range[2]:.4f}")
print(f"    Max per-channel Δ: {t_std.max():.4f}")

# ================================================================
# 3. Baseline: original (unedited) multi-view consistency
# ================================================================
print(f"\n{'='*60}")
print("UNEDITED BASELINE (first 8 test views)")
print(f"{'='*60}")

gaussians._features_dc.data.copy_(orig_dc)
gaussians._features_rest.data.copy_(orig_rest)

mv_orig = []
for i in range(n_test):
    cam = test_cams[i]
    n_vis, mean_rgb, _ = get_edited_region_colors(gaussians, cam, selected)
    if mean_rgb is not None:
        mv_orig.append(mean_rgb)
    print(f"  View {i}: {n_vis:5d} visible — R={mean_rgb[0]:.4f}  G={mean_rgb[1]:.4f}  B={mean_rgb[2]:.4f}")

if len(mv_orig) >= 2:
    omv = torch.stack(mv_orig)
    omv_std = omv.std(dim=0)
    print(f"  Original cross-view std: R={omv_std[0]:.4f}  G={omv_std[1]:.4f}  B={omv_std[2]:.4f}")

# Restore
gaussians._features_dc.data.copy_(orig_dc)
gaussians._features_rest.data.copy_(orig_rest)

print(f"\n{'='*60}")
print("CAPTION SUMMARY")
print(f"{'='*60}")
print(f"Multi-view edited color std (across {len(mv_results)} views):")
print(f"  R={mv_std[0]:.4f}  G={mv_std[1]:.4f}  B={mv_std[2]:.4f}  |  mean Δ = {mv_std.mean():.4f}")
print(f"Original unedited std (across {len(mv_orig)} views):")
print(f"  R={omv_std[0]:.4f}  G={omv_std[1]:.4f}  B={omv_std[2]:.4f}  |  mean Δ = {omv_std.mean():.4f}")
print(f"Temporal edited color std (across {n_times} time steps):")
print(f"  R={t_std[0]:.4f}  G={t_std[1]:.4f}  B={t_std[2]:.4f}  |  mean Δ = {t_std.mean():.4f}")
print(f"Temporal color range: R={t_range[0]:.4f}  G={t_range[1]:.4f}  B={t_range[2]:.4f}")
print("Done.")
