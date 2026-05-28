"""
4DGS 编辑量化评测。

评测编辑质量:
  - PSNR / SSIM / LPIPS (编辑后 vs 编辑前，用于检测编辑引入了哪些变化)
  - 编辑区域平均色差 (期望有明显变化)
  - 未编辑区域平均色差 (期望接近零 = 背景无变化)
  - 多视角一致性

用法:
    python evaluate.py <model_path> [--rgb 1.0 0.0 0.0] [--rect 100 100 300 300]
"""
import os
import sys
import argparse
import torch
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene import Scene
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams
from editor.selector import project_to_pixels
from editor.appearance import recolor_gaussians


def psnr(img1, img2):
    """计算 PSNR (均方误差版本)."""
    mse = (img1 - img2).pow(2).mean()
    if mse == 0:
        return float("inf")
    return 10 * torch.log10(1.0 / mse)


def evaluate(model_path, target_rgb, rect, iteration=-1):
    parser = argparse.ArgumentParser()
    mp = ModelParams(parser)
    pp = PipelineParams(parser)
    hp = ModelHiddenParams(parser)
    args, _ = parser.parse_known_args()
    args.model_path = model_path

    # 从 cfg_args 读取 source_path
    from argparse import Namespace
    cfg_path = os.path.join(model_path, "cfg_args")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            cfg_args = eval(f.read(), {"Namespace": Namespace})
        args.source_path = cfg_args.source_path
    else:
        args.source_path = os.path.dirname(model_path)

    dataset = mp.extract(args)
    pipe = pp.extract(args)
    hyper = hp.extract(args)

    # 合并超参数
    if os.path.exists(cfg_path):
        for k, v in vars(cfg_args).items():
            if hasattr(hyper, k):
                setattr(hyper, k, v)

    gaussians = GaussianModel(dataset.sh_degree, hyper)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    bg = torch.tensor(
        [1, 1, 1] if dataset.white_background else [0, 0, 0],
        dtype=torch.float32, device="cuda"
    )
    cams = scene.getTestCameras()
    print(f"评测场景: {len(cams)} 个测试视角")

    # 选帧 + 手动投影
    cam = cams[0]
    with torch.no_grad():
        result = render(cam, gaussians, pipe, bg, stage="coarse")
    img_orig = result["render"]
    H, W = img_orig.shape[1:]

    px, py, in_view = project_to_pixels(gaussians.get_xyz, cam, (H, W))

    # 选择区域
    x1, y1, x2, y2 = rect
    mask = torch.zeros((H, W), dtype=torch.bool, device="cuda")
    mask[y1:y2, x1:x2] = True
    in_rect = (px >= x1) & (px <= x2) & (py >= y1) & (py <= y2)
    selected = in_rect & in_view
    n_sel = selected.sum().item()
    print(f"选中 {n_sel}/{selected.shape[0]} 高斯")

    # 编辑
    recolor_gaussians(gaussians, selected, torch.tensor(target_rgb, device="cuda"))

    # 评测多视角
    try:
        from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
        psnr_fn = PeakSignalNoiseRatio(data_range=1.0).cuda()
        ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
        lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type="vgg").cuda()
        HAS_TORCHMETRICS = True
        print("torchmetrics 可用，使用完整 PSNR/SSIM/LPIPS 评测")
    except ImportError:
        HAS_TORCHMETRICS = False
        print("torchmetrics 不可用，使用简化评测 (PSNR only)")

    psnr_vals, edit_diff_vals, bg_diff_vals = [], [], []
    ssim_vals, lpips_vals = [], []
    for ci, cam in enumerate(cams):
        with torch.no_grad():
            result_edit = render(cam, gaussians, pipe, bg, stage="coarse")
        img_edit = result_edit["render"]

        if ci == 0:
            img_orig_0 = img_orig
            img_edit_0 = img_edit

        # 选区 mask
        edit_mask = torch.zeros((H, W), dtype=torch.bool, device="cuda")
        edit_mask[y1:y2, x1:x2] = True

        unchanged = (~edit_mask).float().unsqueeze(0)  # [1, H, W]

        abs_diff = (img_edit - img_orig).abs()
        mean_diff_edit = (abs_diff * (1 - unchanged)).sum() / (1 - unchanged).sum().clamp(min=1)
        mean_diff_bg = (abs_diff * unchanged).sum() / unchanged.sum().clamp(min=1)

        if HAS_TORCHMETRICS:
            p = psnr_fn(img_edit.unsqueeze(0), img_orig.unsqueeze(0))
            s = ssim_fn(img_edit.unsqueeze(0), img_orig.unsqueeze(0))
            l = lpips_fn(img_edit.unsqueeze(0), img_orig.unsqueeze(0))
            ssim_vals.append(s.item())
            lpips_vals.append(l.item())
            metric_str = f"PSNR={p.item():.2f} SSIM={s.item():.4f} LPIPS={l.item():.4f}"
        else:
            p = psnr(img_edit, img_orig)
            metric_str = f"PSNR={p.item():.2f}"

        if ci < 5:
            print(f"  视角 {ci}: 编辑区差异={mean_diff_edit.item():.4f}, "
                  f"背景差异={mean_diff_bg.item():.4f}, {metric_str}")

        psnr_vals.append(p.item())
        edit_diff_vals.append(mean_diff_edit.item())
        bg_diff_vals.append(mean_diff_bg.item())

    print(f"\n=== 结果 ===")
    print(f"平均 PSNR:          {np.mean(psnr_vals):.2f} dB")
    print(f"平均编辑区色差:      {np.mean(edit_diff_vals):.4f}")
    print(f"平均背景色差:        {np.mean(bg_diff_vals):.4f}")
    if HAS_TORCHMETRICS:
        print(f"平均 SSIM:           {np.mean(ssim_vals):.4f}")
        print(f"平均 LPIPS:          {np.mean(lpips_vals):.4f}")

    # 保存对比图
    import torchvision
    comparison = torch.cat([img_orig_0, img_edit_0], dim=2)
    torchvision.utils.save_image(comparison, "evaluation_comparison.png")
    print("对比图已保存: evaluation_comparison.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", type=str)
    parser.add_argument("--rgb", type=float, nargs=3, default=[1.0, 0.0, 0.0])
    parser.add_argument("--rect", type=int, nargs=4, default=[150, 150, 350, 350])
    parser.add_argument("--iter", type=int, default=-1)
    args = parser.parse_args()
    evaluate(args.model_path, args.rgb, args.rect, args.iter)
