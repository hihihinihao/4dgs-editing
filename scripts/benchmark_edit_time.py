"""
Editing time benchmark: 4DGS vs static 3DGS on same hardware.
Measures SH tensor modification time — the core editing operation.
"""
import os, sys, torch, time, numpy as np
sys.path.insert(0, "/root/w/4DGaussians")
from argparse import ArgumentParser, Namespace
from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams

torch.cuda.synchronize()
device = 'cuda'

# ============================================================
# 1. Load 4DGS model
# ============================================================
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

gaussians_4d = GaussianModel(dataset.sh_degree, hyper)
scene = Scene(dataset, gaussians_4d, load_iteration=30000, shuffle=False)
N = gaussians_4d.get_xyz.shape[0]
SH_degree = dataset.sh_degree
print(f"4DGS model: {N} Gaussians, SH degree {SH_degree}")
print(f"  features_dc shape: {gaussians_4d._features_dc.shape}")
print(f"  features_rest shape: {gaussians_4d._features_rest.shape}")

# ============================================================
# 2. Create equivalent static 3DGS tensors
# ============================================================
# 3DGS uses the exact same SH tensor structure
static_dc = gaussians_4d._features_dc.detach().clone()
static_rest = gaussians_4d._features_rest.detach().clone()

# ============================================================
# 3. Benchmark: SH recolor operation (editor.recolor_gaussians equivalent)
# ============================================================
target = torch.tensor([1.0, 0.0, 0.0], device=device)
SH_C0 = 0.28209479177387814

def recolor_sh(dc_tensor, rest_tensor, mask, target_rgb):
    """Core SH recolor — same operation for both 3DGS and 4DGS."""
    target_sh0 = (target_rgb - 0.5) / SH_C0
    # Use .data to handle both leaf and non-leaf tensors
    dc_tensor.data[mask, 0, :] = target_sh0
    rest_tensor.data[mask] = 0.0

# Selection mask: simulate 10% of Gaussians selected
n_runs = 100
for select_pct in [0.01, 0.05, 0.10, 0.50]:
    n_sel = max(1, int(N * select_pct))
    sel = torch.randperm(N, device=device)[:n_sel]

    # --- Time on static tensors (static 3DGS) ---
    times_static = []
    for _ in range(n_runs):
        dc = static_dc.clone()
        rest = static_rest.clone()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        recolor_sh(dc, rest, sel, target)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times_static.append((t1 - t0) * 1000)
    mean_s = np.mean(times_static)
    std_s = np.std(times_static)

    # --- Time on 4DGS tensors (4DGS editing) ---
    times_4d = []
    for _ in range(n_runs):
        gaussians_4d._features_dc.data.copy_(static_dc)
        gaussians_4d._features_rest.data.copy_(static_rest)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        recolor_sh(gaussians_4d._features_dc, gaussians_4d._features_rest, sel, target)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times_4d.append((t1 - t0) * 1000)
    mean_4 = np.mean(times_4d)
    std_4 = np.std(times_4d)

    print(f"\nSelect {select_pct*100:.0f}% ({n_sel}/{N} Gaussians):")
    print(f"  Static 3DGS: {mean_s:.4f} ± {std_s:.4f} ms")
    print(f"  4DGS:        {mean_4:.4f} ± {std_4:.4f} ms")
    print(f"  Ratio:       {mean_s/max(mean_4,1e-8):.2f}x")

# ============================================================
# 4. Benchmark: Full editing pipeline on 4DGS
#    (projection + selection + recolor)
# ============================================================
print("\n" + "="*60)
print("Full pipeline timing (4DGS)")
print("="*60)

from editor.selector import project_to_pixels
from editor.appearance import recolor_gaussians
cam = scene.getTestCameras()[0]
H, W = 800, 800
rect = [200, 200, 600, 600]
x1, y1, x2, y2 = rect

# Warmup
gaussians_4d._features_dc.data.copy_(static_dc)
gaussians_4d._features_rest.data.copy_(static_rest)

pipeline_times = []
for _ in range(n_runs):
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    # Step 1: project to pixels
    px, py, in_view = project_to_pixels(gaussians_4d.get_xyz, cam, (H, W))

    # Step 2: rect selection
    selected = (px >= x1) & (px <= x2) & (py >= y1) & (py <= y2) & in_view

    # Step 3: recolor
    recolor_gaussians(gaussians_4d, selected, target)

    torch.cuda.synchronize()
    t1 = time.perf_counter()
    pipeline_times.append((t1 - t0) * 1000)

    # Reset
    gaussians_4d._features_dc.data.copy_(static_dc)
    gaussians_4d._features_rest.data.copy_(static_rest)

print(f"  Full pipeline (project+select+recolor): {np.mean(pipeline_times):.2f} ± {np.std(pipeline_times):.2f} ms")
print(f"  Selected: {selected.sum().item()}/{N} Gaussians")

print("\nDone.")
