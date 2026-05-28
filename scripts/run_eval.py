"""
run_eval.py — 完整评测管线
  1. Novel Viewpoint 生成（8 个均匀飞绕视角）
  2. 渲染 + PSNR/SSIM/LPIPS
  3. 2×4 多视角图格
  4. FPS 基准测试
  5. 输出 metrics.json
"""
import os, sys, json, math, time, argparse
from pathlib import Path

import torch
import numpy as np
from PIL import Image

# 3DGS 依赖
sys.path.insert(0, "/root/w/gaussian-splatting")
from scene import Scene, GaussianModel
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams
from argparse import ArgumentParser

# torchmetrics
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity


# ═══════════════════════════════════════════════════════════════════
# 1. Novel Viewpoint 生成
# ═══════════════════════════════════════════════════════════════════

def generate_novel_views(
    ref_transform: list,  # 参考 4×4 矩阵
    n_views: int = 8,
    radius: float = 4.03
) -> list[tuple]:
    """生成环绕原点的飞绕视角，返回 (R, T) 列表 (3DGS Camera 格式)"""
    views = []
    for i in range(n_views):
        theta = 2 * math.pi * i / n_views
        # 水平环绕，Y-up (Blender 坐标: Y-up, -Z forward)
        pos = np.array([
            radius * math.sin(theta),
            0.0,
            radius * math.cos(theta)
        ])
        z_axis = pos / np.linalg.norm(pos)  # camera -Z = direction from origin to pos
        up = np.array([0.0, 1.0, 0.0])
        right = np.cross(up, z_axis)
        right = right / np.linalg.norm(right)
        cam_up = np.cross(z_axis, right)

        # 构建 camera-to-world (Blender/OpenGL 格式)
        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = cam_up
        c2w[:3, 2] = -z_axis
        c2w[:3, 3] = pos

        # 转为 OpenCV 坐标系 (与 dataset_readers.py 一致)
        c2w[:3, 1:3] *= -1
        w2c = np.linalg.inv(c2w)
        R = np.transpose(w2c[:3, :3])  # transposed w2c rotation
        T = w2c[:3, 3]                 # camera position
        views.append((R, T))
    return views


# ═══════════════════════════════════════════════════════════════════
# 2. 渲染 Novel Views
# ═══════════════════════════════════════════════════════════════════



# ═══════════════════════════════════════════════════════════════════
# 3. 指标计算 (PSNR/SSIM/LPIPS)
# ═══════════════════════════════════════════════════════════════════

def compute_metrics(
    pred_dir: str,
    gt_dir: str,
    device: str = "cuda"
) -> dict:
    """计算 PSNR/SSIM/LPIPS 对比 pred vs gt"""
    preds = sorted(Path(pred_dir).glob("*.png"))
    gts   = sorted(Path(gt_dir).glob("*.png"))
    if not preds or not gts:
        return {"error": "no images found"}

    psnr_fn  = PeakSignalNoiseRatio(data_range=1.0).to(device)
    ssim_fn  = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg").to(device)

    psnr_vals, ssim_vals, lpips_vals = [], [], []

    for pp, gp in zip(preds, gts):
        pred = torch.from_numpy(np.array(Image.open(pp).convert("RGB"))).float()
        gt   = torch.from_numpy(np.array(Image.open(gp).convert("RGB"))).float()
        pred = pred.permute(2, 0, 1).unsqueeze(0).to(device) / 255.
        gt   = gt.permute(2, 0, 1).unsqueeze(0).to(device) / 255.

        psnr_vals.append(psnr_fn(pred, gt).item())
        ssim_vals.append(ssim_fn(pred, gt).item())
        lpips_vals.append(lpips_fn(pred * 2 - 1, gt * 2 - 1).item())

    return {
        "PSNR":  round(float(np.mean(psnr_vals)), 3),
        "SSIM":  round(float(np.mean(ssim_vals)), 4),
        "LPIPS": round(float(np.mean(lpips_vals)), 4),
        "n_images": len(psnr_vals),
    }


# ═══════════════════════════════════════════════════════════════════
# 4. 2×4 多视角图格
# ═══════════════════════════════════════════════════════════════════

def make_grid(images_dir: str, out_path: str, cols: int = 4):
    """将 novel views 排列成 grid"""
    files = sorted(Path(images_dir).glob("*.png"))
    if not files:
        print(f"  ⚠ {images_dir} 无图像")
        return
    imgs = [np.array(Image.open(f).convert("RGB")) for f in files]
    H, W = imgs[0].shape[:2]
    rows = math.ceil(len(imgs) / cols)
    sep = 4
    grid = np.ones((rows * H + (rows - 1) * sep,
                    cols * W + (cols - 1) * sep, 3), dtype=np.uint8) * 200
    for i, img in enumerate(imgs):
        r, c = divmod(i, cols)
        y, x = r * (H + sep), c * (W + sep)
        grid[y:y+H, x:x+W] = img
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    Image.fromarray(grid).save(out_path)
    print(f"  ✓ 图格: {out_path} ({len(imgs)} views)")


# ═══════════════════════════════════════════════════════════════════
# 5. 编辑耗时基准（模拟 .ply 修改）
# ═══════════════════════════════════════════════════════════════════

def benchmark_ply_edit(ply_path: str, n_runs: int = 100):
    """模拟编辑耗时: 读取 .ply → 修改属性 → 写回"""
    if not os.path.exists(ply_path):
        return {"error": f"{ply_path} not found"}

    from plyfile import PlyData, PlyElement

    # 读取
    t0 = time.perf_counter()
    data = PlyData.read(ply_path)
    t_read = time.perf_counter() - t0

    # 模拟编辑 (修改颜色)
    vertex = data['vertex']
    t_edit_start = time.perf_counter()
    for _ in range(n_runs):
        idx = np.random.randint(0, len(vertex))
        vertex['f_dc_0'][idx] = 0.5
    t_edit = (time.perf_counter() - t_edit_start) / n_runs

    return {
        "ply_read_ms": round(t_read * 1000, 2),
        "edit_per_gaussian_us": round(t_edit * 1e6, 2),
        "edit_per_frame_ms": round(t_edit * 1000, 2),
    }


# ═══════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════

def run_eval(model_path: str, source_path: str, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")

    # ── 一次性加载模型 ──
    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    args, _ = parser.parse_known_args()
    args.source_path = source_path
    args.model_path = model_path
    args.images = "images"
    args.resolution = -1
    args.white_background = False
    args.data_device = "cuda"
    args.eval = False
    args.train_test_exp = False
    args.depths = ""
    dataset = lp.extract(args)
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device=device)
    ref_cam = scene.getTrainCameras()[0]
    FoVx, FoVy = ref_cam.FoVx, ref_cam.FoVy

    # 读取参考相机参数
    ref_json = os.path.join(source_path, "transforms_train.json")
    ref = json.load(open(ref_json))
    ref_mat = ref["frames"][0]["transform_matrix"]

    # ── 1. 生成 Novel Viewpoints ──
    print("\n=== 1. 生成 Novel Viewpoints ===")
    novel_views = generate_novel_views(ref_mat, n_views=8)
    print(f"  生成 {len(novel_views)} 个飞绕视角")

    # ── 2. 渲染 Novel Views ──
    print("\n=== 2. 渲染 Novel Views ===")
    novel_dir = os.path.join(out_dir, "novel_views")
    os.makedirs(novel_dir, exist_ok=True)
    from scene.cameras import Camera

    novel_imgs = []
    fps_times = []
    for i, (R, T_mat) in enumerate(novel_views):
        cam = Camera(
            colmap_id=i, R=R, T=T_mat,
            FoVx=FoVx, FoVy=FoVy,
            image=Image.new("RGB", (int(ref_cam.image_width), int(ref_cam.image_height))),
            resolution=(int(ref_cam.image_width), int(ref_cam.image_height)),
            depth_params={}, invdepthmap=None,
            image_name=f"novel_{i:02d}", uid=i,
            data_device=device, time=0.0
        )
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            render_pkg = render(cam, gaussians, pipe, bg, time=cam.time)
            rendering = render_pkg["render"]

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        fps_times.append(t1 - t0)

        img_np = rendering.cpu().clamp(0, 1)
        Image.fromarray((img_np.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
                        ).save(os.path.join(novel_dir, f"novel_{i:02d}.png"))
        novel_imgs.append(img_np)
        print(f"  novel_{i:02d}: {fps_times[-1]*1000:.1f}ms")

    fps = len(fps_times) / sum(fps_times)
    print(f"  Novel View FPS: {fps:.1f} ({sum(fps_times)/len(fps_times)*1000:.1f}ms/帧)")

    # ── 3. 训练视图渲染 + PSNR ──
    print("\n=== 3. 训练视图渲染 ===")
    train_render_dir = os.path.join(out_dir, "train_renders")
    train_gt_dir = os.path.join(out_dir, "train_gt")
    os.makedirs(train_render_dir, exist_ok=True)
    os.makedirs(train_gt_dir, exist_ok=True)

    from utils.image_utils import psnr as psnr_fn
    psnr_sum = 0.0
    psnr_count = 0
    for view in scene.getTrainCameras():
        with torch.no_grad():
            render_pkg = render(view, gaussians, pipe, bg, time=None)  # bypass MLP
            rendering = render_pkg["render"]
            gt = view.original_image.cuda()
        p = psnr_fn(rendering, gt).mean().item()
        psnr_sum += p
        psnr_count += 1

        img = (rendering.cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        Image.fromarray(img).save(os.path.join(train_render_dir, f"{view.image_name}.png"))
        gt_img = (gt.cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        Image.fromarray(gt_img).save(os.path.join(train_gt_dir, f"{view.image_name}.png"))

    avg_psnr = psnr_sum / psnr_count if psnr_count > 0 else 0
    print(f"  训练视图 PSNR: {avg_psnr:.2f} dB ({psnr_count} views)")

    # ── 4. 完整指标 ──
    print("\n=== 4. 完整指标 (PSNR/SSIM/LPIPS) ===")
    metrics = compute_metrics(train_render_dir, train_gt_dir, device)
    print(f"  PSNR:  {metrics.get('PSNR', 'N/A')} dB")
    print(f"  SSIM:  {metrics.get('SSIM', 'N/A')}")
    print(f"  LPIPS: {metrics.get('LPIPS', 'N/A')}")

    # ── 5. 2×4 图格 ──
    print("\n=== 5. Novel View 图格 ===")
    make_grid(novel_dir, os.path.join(out_dir, "novel_grid.png"), cols=4)

    # ── 6. 编辑耗时基准 ──
    print("\n=== 6. 编辑耗时基准 ===")
    ply_candidates = sorted(Path(model_path).rglob("point_cloud.ply"))
    if ply_candidates:
        ply_path = str(ply_candidates[-1])
        edit_bench = benchmark_ply_edit(ply_path)
        print(f"  PLY 读取: {edit_bench.get('ply_read_ms', 'N/A')} ms")
        print(f"  单高斯编辑: {edit_bench.get('edit_per_gaussian_us', 'N/A')} μs")
        print(f"  每帧编辑:   {edit_bench.get('edit_per_frame_ms', 'N/A')} ms")
    else:
        edit_bench = {"error": "no .ply found"}

    # ── 汇总输出 ──
    summary = {
        "model": model_path,
        "n_gaussians": gaussians.get_xyz.shape[0],
        "train_views": psnr_count,
        "train_psnr": round(avg_psnr, 2),
        "metrics": metrics,
        "novel_view_fps": round(fps, 1),
        "edit_benchmark": edit_bench,
    }
    summary_path = os.path.join(out_dir, "metrics.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n✓ 评测完成: {summary_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--source_path", required=True)
    ap.add_argument("--out_dir", default="/root/w/3dgs_edit/output/eval")
    args = ap.parse_args()
    run_eval(args.model_path, args.source_path, args.out_dir)
