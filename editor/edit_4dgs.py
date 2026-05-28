"""
4DGS 外观编辑端到端管线。

用法:
    python editor/edit_4dgs.py <model_path> [--frame 0] [--iter 20000]

流程:
  1. 加载模型和场景
  2. 渲染指定帧
  3. 用户通过 mask 或矩形框选区域
  4. 修改 SH 系数 → 重新渲染
  5. 保存编辑结果
"""
import os
import sys
import argparse
import torch
import numpy as np
import torchvision
from pathlib import Path

# 将项目根目录加入 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scene import Scene
from scene.cameras import Camera
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams
from utils.general_utils import safe_state

from editor.selector import project_to_pixels, select_gaussians_by_rect_3d
from editor.appearance import recolor_gaussians, set_opacity


def load_model_and_scene(model_path, iteration=-1):
    """加载训练好的 4DGS 模型和场景。"""
    parser = argparse.ArgumentParser()
    model_params = ModelParams(parser)
    pipeline_params = PipelineParams(parser)
    hyperparams = ModelHiddenParams(parser)

    # 从 cfg_args 读取保存的参数
    from argparse import Namespace
    cfg_path = os.path.join(model_path, "cfg_args")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r") as f:
            cfg_args = eval(f.read(), {"Namespace": Namespace})
    else:
        raise FileNotFoundError(f"找不到 {cfg_path}")

    args, _ = parser.parse_known_args()
    args.model_path = model_path
    args.source_path = cfg_args.source_path

    dataset = model_params.extract(args)
    pipe = pipeline_params.extract(args)
    hyper = hyperparams.extract(args)

    # 合并训练超参数
    for k, v in vars(cfg_args).items():
        if hasattr(hyper, k):
            setattr(hyper, k, v)

    gaussians = GaussianModel(dataset.sh_degree, hyper)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    return gaussians, scene, pipe, dataset


def render_frame(gaussians, scene, pipe, dataset, frame_idx=0):
    """渲染指定帧索引的画面。"""
    cameras = scene.getVideoCameras()
    cam = cameras[frame_idx % len(cameras)]

    bg = torch.tensor(
        [1, 1, 1] if dataset.white_background else [0, 0, 0],
        dtype=torch.float32, device="cuda"
    )

    with torch.no_grad():
        result = render(cam, gaussians, pipe, bg, stage="coarse")

    return result["render"], result["viewspace_points"], cam


def edit_pipeline(gaussians, scene, pipe, dataset, output_dir, frame_idx=0,
                  target_rgb=None, mask_path=None, rect=None, alpha=None):
    """
    完整编辑管线: 渲染 → 选区域 → 编辑 → 保存。
    """
    os.makedirs(output_dir, exist_ok=True)

    # 1. 渲染原始帧
    img, vspace, cam = render_frame(gaussians, scene, pipe, dataset, frame_idx)
    H, W = img.shape[1:]

    torchvision.utils.save_image(img, os.path.join(output_dir, "before.png"))

    # 2. 手动投影（coarse 模式下 viewspace_points 全为零）
    px, py, in_view = project_to_pixels(gaussians.get_xyz, cam, (H, W))

    # 3. 选择区域
    if mask_path is not None:
        from PIL import Image
        mask_pil = Image.open(mask_path).convert("L")
        mask = torch.from_numpy(np.array(mask_pil) > 127).cuda()
        mask = mask[:H, :W]
        in_mask = mask[py, px]
        selected = in_mask & in_view
    elif rect is not None:
        x1, y1, x2, y2 = rect
        selected = select_gaussians_by_rect_3d(
            gaussians.get_xyz, cam, x1, y1, x2, y2, (H, W)
        )
    else:
        raise ValueError("必须提供 mask_path 或 rect")

    n_selected = selected.sum().item()
    n_total = selected.shape[0]
    print(f"选中 {n_selected}/{n_total} 高斯球 ({100*n_selected/n_total:.1f}%)")

    # 4. 编辑
    if target_rgb is not None:
        recolor_gaussians(gaussians, selected, torch.tensor(target_rgb))
        print(f"颜色编辑 → RGB{target_rgb}")
    if alpha is not None:
        set_opacity(gaussians, selected, alpha)
        print(f"透明度编辑 → {alpha}")

    # 5. 渲染编辑后结果（多帧验证时序一致性）
    video_cams = scene.getVideoCameras()
    for fi in [0, len(video_cams)//4, len(video_cams)//2, 3*len(video_cams)//4]:
        cam_f = video_cams[fi]
        bg = torch.tensor(
            [1,1,1] if dataset.white_background else [0,0,0],
            dtype=torch.float32, device="cuda"
        )
        edited = render(cam_f, gaussians, pipe, bg, stage="coarse")["render"]
        torchvision.utils.save_image(
            edited,
            os.path.join(output_dir, f"after_t{fi:03d}.png")
        )

    print(f"结果已保存到 {output_dir}")
    return selected


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", type=str)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--iter", type=int, default=-1)
    parser.add_argument("--rgb", type=float, nargs=3, default=None,
                        help="目标颜色 R G B (0~1)")
    parser.add_argument("--rect", type=int, nargs=4, default=None,
                        help="矩形框选 x1 y1 x2 y2")
    parser.add_argument("--alpha", type=float, default=None,
                        help="透明度 0~1")
    parser.add_argument("--output", type=str, default="edit_output")
    args = parser.parse_args()

    gaussians, scene, pipe, dataset = load_model_and_scene(
        args.model_path, args.iter
    )

    edit_pipeline(
        gaussians, scene, pipe, dataset,
        output_dir=args.output,
        frame_idx=args.frame,
        target_rgb=args.rgb,
        rect=args.rect,
        alpha=args.alpha,
    )
