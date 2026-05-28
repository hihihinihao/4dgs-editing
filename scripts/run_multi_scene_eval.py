"""
Multi-scene evaluation pipeline.
Evaluates 4DGS models on all D-NeRF scenes: lego, hook, standup, jumpingjacks.
For each scene: novel view rendering, editing, test set metrics.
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
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

# ============================================================
# Scene-specific configs
# ============================================================
SCENES = {
    "lego": {
        "model_path": "/root/w/4DGaussians/output/lego_full",
        "source_path": "/root/w/4DGaussians/data/dnerf/lego",
        "config": "/root/w/4DGaussians/arguments/dnerf/lego.py",
        "edit_bbox": [0.3, 0.9, -0.3, 0.3, -0.5, 0.0],
        "edit_color": [1.0, 0.0, 0.0],
        "radius": 4.03,
    },
    "hook": {
        "model_path": "/root/w/4DGaussians/output/hook_full",
        "source_path": "/root/w/4DGaussians/data/dnerf/hook",
        "config": "/root/w/4DGaussians/arguments/dnerf/hook.py",
        "edit_bbox": [-0.6, -0.1, -0.3, 0.4, -0.8, -0.2],
        "edit_color": [0.0, 0.0, 1.0],
        "radius": 4.03,
    },
    "standup": {
        "model_path": "/root/w/4DGaussians/output/standup_full",
        "source_path": "/root/w/4DGaussians/data/dnerf/standup",
        "config": "/root/w/4DGaussians/arguments/dnerf/standup.py",
        "edit_bbox": [-0.5, 0.5, -0.8, -0.2, -0.5, 0.5],
        "edit_color": [0.0, 1.0, 0.0],
        "radius": 4.03,
    },
    "jumpingjacks": {
        "model_path": "/root/w/4DGaussians/output/jumpingjacks_full",
        "source_path": "/root/w/4DGaussians/data/dnerf/jumpingjacks",
        "config": "/root/w/4DGaussians/arguments/dnerf/jumpingjacks.py",
        "edit_bbox": [-0.6, 0.6, -0.8, 0.8, -0.6, 0.6],
        "edit_color": [1.0, 0.5, 0.0],
        "radius": 4.03,
    },
}

N_VIEWS = 8
TARGET_TIME = 0.4
OUTPUT_BASE = "/root/w/3dgs_edit/output/multi_scene_eval"
os.makedirs(OUTPUT_BASE, exist_ok=True)

psnr_m = PeakSignalNoiseRatio(data_range=1.0).cuda()
ssim_m = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
lpips_m = LearnedPerceptualImagePatchSimilarity(net_type="vgg").cuda()

def generate_orbit_views(n_views, radius, target_time, H, W, FoVx, FoVy):
    cams = []
    for i in range(n_views):
        theta = 2 * math.pi * i / n_views
        pos = np.array([radius * math.sin(theta), 0.0, radius * math.cos(theta)])
        backward = pos / np.linalg.norm(pos)
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(up, backward)
        right = right / np.linalg.norm(right)
        true_up = np.cross(backward, right)

        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = true_up
        c2w[:3, 2] = backward
        c2w[:3, 3] = pos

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

def render_cams(cams, gs, bg, pipe, cam_type):
    images = []
    for cam in cams:
        with torch.no_grad():
            img = render(cam, gs, pipe, bg, cam_type=cam_type)["render"].clamp(0, 1)
        images.append(img)
    return images

def evaluate_scene(scene_name, cfg):
    print(f"\n{'='*70}")
    print(f"  Scene: {scene_name}")
    print(f"{'='*70}")

    model_path = cfg["model_path"]
    source_path = cfg["source_path"]

    if not os.path.exists(model_path):
        print(f"  SKIP: {model_path} not found")
        return None

    out_dir = os.path.join(OUTPUT_BASE, scene_name)
    os.makedirs(out_dir, exist_ok=True)

    # ---------- Load model ----------
    parser = ArgumentParser()
    lp  = ModelParams(parser)
    pp  = PipelineParams(parser)
    hp  = ModelHiddenParams(parser)
    args, _ = parser.parse_known_args()
    args.model_path  = model_path
    args.source_path = source_path

    # Load scene-specific hidden params config
    config_path = cfg.get("config")
    if config_path and os.path.exists(config_path):
        from utils.params_utils import merge_hparams
        import importlib.util, sys as _sys
        _spec = importlib.util.spec_from_file_location("config_mod", config_path)
        _config_mod = importlib.util.module_from_spec(_spec)
        _sys.modules["config_mod"] = _config_mod
        _spec.loader.exec_module(_config_mod)
        class ConfigWrapper(dict):
            def __init__(self, mod):
                super().__init__()
                for k in dir(mod):
                    if not k.startswith("_"):
                        v = getattr(mod, k)
                        if isinstance(v, dict):
                            self[k] = v
        config = ConfigWrapper(_config_mod)
        args = merge_hparams(args, config)

    dataset  = lp.extract(args)
    pipe     = pp.extract(args)
    hyper    = hp.extract(args)

    cfg_path = os.path.join(model_path, "cfg_args")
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
    n_gauss = gaussians.get_xyz.shape[0]

    print(f"  Gaussians: {n_gauss}, {W}x{H}")
    print(f"  Train cams: {len(scene.getTrainCameras())}, Test cams: {len(scene.getTestCameras())}")

    # Back up original colors
    orig_dc = gaussians._features_dc.detach().clone()
    orig_rest = gaussians._features_rest.detach().clone()

    # ---------- Test set evaluation ----------
    test_cams = scene.getTestCameras()
    psnr_vals, ssim_vals, lpips_vals = [], [], []

    for cam in test_cams:
        with torch.no_grad():
            r = render(cam, gaussians, pipe, bg, cam_type=cam_type)["render"].clamp(0, 1)
            gt = cam.original_image.cuda().clamp(0, 1)
        psnr_vals.append(psnr_m(r.unsqueeze(0), gt.unsqueeze(0)).item())
        ssim_vals.append(ssim_m(r.unsqueeze(0), gt.unsqueeze(0)).item())
        lpips_vals.append(lpips_m(r.unsqueeze(0), gt.unsqueeze(0)).item())

    metrics = {
        "PSNR": round(float(np.mean(psnr_vals)), 2),
        "SSIM": round(float(np.mean(ssim_vals)), 4),
        "LPIPS": round(float(np.mean(lpips_vals)), 4),
        "n_test_views": len(psnr_vals),
    }
    print(f"  Test: PSNR={metrics['PSNR']}dB, SSIM={metrics['SSIM']}, LPIPS={metrics['LPIPS']}")

    # ---------- Novel orbit views (original) ----------
    novel_cams = generate_orbit_views(N_VIEWS, cfg["radius"], TARGET_TIME, H, W, FoVx, FoVy)
    orig_novel = render_cams(novel_cams, gaussians, bg, pipe, cam_type)

    novel_dir = os.path.join(out_dir, "novel_views")
    os.makedirs(novel_dir, exist_ok=True)
    for i, img in enumerate(orig_novel):
        save_img(img, os.path.join(novel_dir, f"orig_{i:02d}.png"))
    grid_orig = make_grid_img(orig_novel, cols=4)
    save_img(grid_orig, os.path.join(out_dir, "grid_original.png"))

    # ---------- Apply edit ----------
    sel_bbox = cfg["edit_bbox"]
    edit_color = cfg["edit_color"]
    xyz = gaussians.get_xyz
    xmin, xmax, ymin, ymax, zmin, zmax = sel_bbox
    selected = ((xyz[:,0]>=xmin)&(xyz[:,0]<=xmax)&(xyz[:,1]>=ymin)&(xyz[:,1]<=ymax)&(xyz[:,2]>=zmin)&(xyz[:,2]<=zmax))
    n_sel = selected.sum().item()
    print(f"  Selected {n_sel}/{n_gauss} Gaussians ({100*n_sel/n_gauss:.1f}%)")

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    recolor_gaussians(gaussians, selected, torch.tensor(edit_color, device="cuda"))
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    edit_time_ms = (t1 - t0) * 1000

    # ---------- Render edited ----------
    edit_novel = render_cams(novel_cams, gaussians, bg, pipe, cam_type)
    for i, img in enumerate(edit_novel):
        save_img(img, os.path.join(novel_dir, f"edit_{i:02d}.png"))
    grid_edit = make_grid_img(edit_novel, cols=4)
    save_img(grid_edit, os.path.join(out_dir, "grid_edited.png"))

    # Side-by-side grid
    side_list = [torch.cat([orig_novel[i], edit_novel[i]], dim=2) for i in range(N_VIEWS)]
    grid_side = make_grid_img(side_list, cols=4)
    save_img(grid_side, os.path.join(out_dir, "grid_side_by_side.png"))

    # Before/after grid
    combined = torch.cat([grid_orig, grid_edit], dim=1)
    save_img(combined, os.path.join(out_dir, "grid_before_after.png"))

    # ---------- Edit benchmark (10 runs) ----------
    edit_times = []
    for run in range(10):
        c_val = float(run) / 10
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        recolor_gaussians(gaussians, selected, torch.tensor([c_val, 0, 0], device="cuda"))
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        edit_times.append((t1 - t0) * 1000)

    # Restore edit color
    recolor_gaussians(gaussians, selected, torch.tensor(edit_color, device="cuda"))

    perf = {
        "edit_time_ms": {
            "mean": round(float(np.mean(edit_times)), 2),
            "std": round(float(np.std(edit_times)), 2),
        },
        "n_gaussians": n_gauss,
        "n_edited": int(n_sel),
    }

    # ---------- Save metrics ----------
    result = {
        "scene": scene_name,
        "model": model_path,
        "metrics": metrics,
        "edit": {
            "bbox": sel_bbox,
            "color": edit_color,
            "n_edited": int(n_sel),
        },
        "performance": perf,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"  Edit time: {edit_time_ms:.3f}ms")
    return result


# ============================================================
# Run all scenes
# ============================================================
all_results = {}
for scene_name in ["lego", "hook", "standup", "jumpingjacks"]:
    cfg = SCENES[scene_name]
    res = evaluate_scene(scene_name, cfg)
    if res:
        all_results[scene_name] = res

# Global summary
print(f"\n\n{'='*70}")
print("  SUMMARY")
print(f"{'='*70}")
summary_rows = []
for scene_name in ["lego", "hook", "standup", "jumpingjacks"]:
    if scene_name in all_results:
        m = all_results[scene_name]["metrics"]
        p = all_results[scene_name]["performance"]
        e = all_results[scene_name]["edit"]
        summary_rows.append({
            "scene": scene_name,
            "PSNR": m["PSNR"],
            "SSIM": m["SSIM"],
            "LPIPS": m["LPIPS"],
            "n_gauss": p["n_gaussians"],
            "n_edit": p["n_edited"],
            "edit_ms": p["edit_time_ms"]["mean"],
        })
        print(f"  {scene_name:15s}  PSNR={m['PSNR']:5.2f}  SSIM={m['SSIM']:.4f}  LPIPS={m['LPIPS']:.4f}  "
              f"Gauss={p['n_gaussians']:6d}  Edited={p['n_edited']:5d}  Edit={p['edit_time_ms']['mean']:.3f}ms")

with open(os.path.join(OUTPUT_BASE, "summary.json"), "w") as f:
    json.dump(summary_rows, f, indent=2)

print(f"\n  Results saved to {OUTPUT_BASE}/")
