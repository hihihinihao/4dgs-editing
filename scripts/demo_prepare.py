"""
Demo 准备脚本：批量生成演示用帧 + 多视角验证图。

用法:
    python demo_prepare.py <model_path> [--iter 30000] [--output demo_output]

输出:
    demo_output/
    ├── frame_000.png ... frame_0XX.png  (多个时间帧的原图)
    ├── edited_frame_000.png ...          (编辑后的帧)
    ├── novel_views_before.png           (编辑前多视角)
    ├── novel_views_after.png            (编辑后多视角)
    └── comparison.png                   (before/after 对比图)
"""
import torch, os, sys, math, numpy as np
from argparse import ArgumentParser, Namespace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene import Scene
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams
from editor.selector import project_to_pixels, render_selected_overlay
from editor.appearance import recolor_gaussians, set_opacity
import torchvision

SH_C0 = 0.28209479177387814


def load_model(model_path, iteration):
    parser = ArgumentParser()
    mp = ModelParams(parser); pp = PipelineParams(parser); hp = ModelHiddenParams(parser)
    args, _ = parser.parse_known_args()
    args.model_path = model_path
    cfg_path = os.path.join(model_path, 'cfg_args')
    with open(cfg_path) as f:
        cfg_args = eval(f.read(), {'Namespace': Namespace})
    args.source_path = cfg_args.source_path
    dataset = mp.extract(args); pipe = pp.extract(args); hyper = hp.extract(args)
    for k, v in vars(cfg_args).items():
        if hasattr(hyper, k): setattr(hyper, k, v)
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)
    bg = torch.tensor([1,1,1] if dataset.white_background else [0,0,0], dtype=torch.float32, device='cuda')
    return gaussians, scene, pipe, bg


def save_params(gaussians):
    attrs = ['_xyz','_features_dc','_features_rest','_opacity','_scaling','_rotation','_deformation_table','_deformation_accum']
    return {a: getattr(gaussians, a).data.clone() for a in attrs}


def restore_params(gaussians, params):
    for a, v in params.items():
        getattr(gaussians, a).data.copy_(v)


def render_novel_views(gaussians, pipe, bg, ref_cam, n_views=8):
    from scene.cameras import Camera
    renders = []
    H, W = ref_cam.image_height, ref_cam.image_width
    FoVx, FoVy = ref_cam.FoVx, ref_cam.FoVy
    for i in range(n_views):
        angle = i * 2 * math.pi / n_views
        r = 4.0
        cam_center = np.array([r*math.cos(angle), 0.0, r*math.sin(angle)])
        look_at = np.array([0.0, 0.0, 0.0])
        up = np.array([0.0, 1.0, 0.0])
        z_axis = (cam_center - look_at) / np.linalg.norm(cam_center - look_at)
        x_axis = np.cross(up, z_axis); x_axis /= np.linalg.norm(x_axis)
        y_axis = np.cross(z_axis, x_axis)
        R = np.stack([x_axis, y_axis, z_axis], axis=1)
        T = -R @ cam_center
        dummy_img = torch.zeros((3, H, W), dtype=torch.float32)
        novel_cam = Camera(colmap_id=0, R=R, T=T, FoVx=FoVx, FoVy=FoVy,
                           image=dummy_img, gt_alpha_mask=None,
                           image_name=f'n_{i}', uid=i, time=getattr(ref_cam, 'time', 0.0), data_device='cuda')
        with torch.no_grad():
            r = render(novel_cam, gaussians, pipe, bg, stage='coarse')
        renders.append(r['render'].cpu())
    return torchvision.utils.make_grid(renders, nrow=4, padding=4)


def make_comparison(img_before, img_after):
    """左右拼接 before/after 对比图。"""
    return torch.cat([img_before.cpu(), img_after.cpu()], dim=2)


def main():
    parser = ArgumentParser()
    parser.add_argument('model_path', type=str)
    parser.add_argument('--iter', type=int, default=30000)
    parser.add_argument('--output', type=str, default='demo_output')
    parser.add_argument('--rgb', type=float, nargs=3, default=[1.0, 0.0, 0.0])
    parser.add_argument('--rect', type=int, nargs=4, default=[200, 200, 600, 600])
    args = parser.parse_args()

    out = args.output
    os.makedirs(out, exist_ok=True)

    print('Loading model...')
    gaussians, scene, pipe, bg = load_model(args.model_path, args.iter)
    cams = scene.getTestCameras()
    print(f'  {gaussians.get_xyz.shape[0]} gaussians, {len(cams)} test cameras')

    cam0 = cams[0]
    with torch.no_grad():
        r0 = render(cam0, gaussians, pipe, bg, stage='coarse')
    H, W = r0['render'].shape[1:]

    # 选择区域
    px, py, in_view = project_to_pixels(gaussians.get_xyz, cam0, (H, W))
    x1, y1, x2, y2 = args.rect
    selected = (px >= x1) & (px <= x2) & (py >= y1) & (py <= y2) & in_view
    print(f'Selected: {selected.sum().item()}/{selected.shape[0]} gaussians')

    orig_params = save_params(gaussians)

    # === Step 1: 渲染多个时间帧的原图 ===
    print('\n[1] Rendering original frames...')
    n_frames = min(8, len(cams))
    for i in range(n_frames):
        with torch.no_grad():
            r = render(cams[i], gaussians, pipe, bg, stage='coarse')
        torchvision.utils.save_image(r['render'], f'{out}/frame_{i:03d}.png')
    print(f'  Saved {n_frames} frames')

    # === Step 2: 多视角渲染（编辑前） ===
    print('\n[2] Rendering novel views (before edit)...')
    grid_before = render_novel_views(gaussians, pipe, bg, cam0)
    torchvision.utils.save_image(grid_before, f'{out}/novel_views_before.png')

    # === Step 3: 应用颜色编辑 ===
    print('\n[3] Applying color edit...')
    target = torch.tensor(list(args.rgb), device='cuda')
    with torch.no_grad():
        target_sh0 = (target - 0.5) / SH_C0
        gaussians._features_dc[selected, 0, :] = target_sh0
        gaussians._features_rest[selected] = 0.0

    # === Step 4: 渲染编辑后多视角 ===
    print('\n[4] Rendering novel views (after edit)...')
    grid_after = render_novel_views(gaussians, pipe, bg, cam0)
    torchvision.utils.save_image(grid_after, f'{out}/novel_views_after.png')

    # === Step 5: 渲染编辑后多个时间帧 ===
    print('\n[5] Rendering edited frames...')
    for i in range(n_frames):
        with torch.no_grad():
            r = render(cams[i], gaussians, pipe, bg, stage='coarse')
        torchvision.utils.save_image(r['render'], f'{out}/edited_frame_{i:03d}.png')

    # === Step 6: 对比图（第一帧 before/after 左右拼接） ===
    print('\n[6] Creating comparison...')
    with torch.no_grad():
        r_before = render(cam0, gaussians, pipe, bg, stage='coarse')  # will still show edit since params are modified
    restore_params(gaussians, orig_params)
    with torch.no_grad():
        r_orig = render(cam0, gaussians, pipe, bg, stage='coarse')

    # Re-apply edit for after comparison
    with torch.no_grad():
        gaussians._features_dc[selected, 0, :] = target_sh0
        gaussians._features_rest[selected] = 0.0
    with torch.no_grad():
        r_edited = render(cam0, gaussians, pipe, bg, stage='coarse')

    comp = make_comparison(r_orig['render'], r_edited['render'])
    torchvision.utils.save_image(comp, f'{out}/comparison.png')

    print(f'\nAll demo assets saved to {out}/')
    print('  - frame_000.png ... frame_007.png  (original frames)')
    print('  - edited_frame_000.png ...          (edited frames)')
    print('  - novel_views_before.png            (8-view grid before)')
    print('  - novel_views_after.png             (8-view grid after)')
    print('  - comparison.png                    (before/after side-by-side)')


if __name__ == '__main__':
    main()
