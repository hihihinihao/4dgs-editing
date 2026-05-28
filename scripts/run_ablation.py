"""
消融实验: SH 阶数 + Novel View 渲染。

用法:
    python run_ablation.py output/lego_full --rect 200 200 600 600

输出:
    ablation_output/
    ├── dc_only/     (改DC + 清零高阶SH)
    ├── full_sh/     (改DC + 保留高阶SH)
    ├── opacity/     (透明度编辑)
    ├── novel_views_*.png
    └── comparison_table.txt
"""
import torch, os, sys, math, numpy as np
from argparse import ArgumentParser, Namespace
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import Scene
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams
from editor.selector import project_to_pixels
from editor.appearance import set_opacity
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


def compute_masked_metrics(edited, original, bg_mask):
    """
    Compute PSNR/SSIM/LPIPS on background (unedited) region only.

    bg_mask: bool tensor [H, W], True = background pixels (unchanged).

    For PSNR: compute MSE only on background pixels.
    For SSIM/LPIPS: replace edited-region pixels with original values,
    so the metric only reflects background differences.
    """
    H, W = original.shape[1:]
    device = original.device

    # --- Bg-PSNR: MSE on background pixels only ---
    bg_mask_3ch = bg_mask.unsqueeze(0).expand_as(original)  # [3, H, W]
    n_bg = bg_mask_3ch.sum().clamp(min=1)
    mse = ((edited - original) * bg_mask_3ch).pow(2).sum() / n_bg
    bg_psnr = 10 * torch.log10(1.0 / mse)

    # --- Bg-SSIM / Bg-LPIPS: nullify edit region by restoring original pixels ---
    edited_nulled = edited.clone()
    edited_nulled[~bg_mask_3ch] = original[~bg_mask_3ch]

    from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

    ssim_fn = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)
    lpips_fn = LearnedPerceptualImagePatchSimilarity(net_type='vgg').to(device)

    bg_ssim = ssim_fn(edited_nulled.unsqueeze(0), original.unsqueeze(0))
    bg_lpips = lpips_fn(edited_nulled.unsqueeze(0), original.unsqueeze(0))

    return {
        'bg_psnr': bg_psnr.item(),
        'bg_ssim': bg_ssim.item(),
        'bg_lpips': bg_lpips.item(),
    }


def render_original_views(gaussians, pipe, bg, cams):
    origs = []
    for cam in cams:
        with torch.no_grad():
            r = render(cam, gaussians, pipe, bg, stage='coarse')
        origs.append(r['render'])
    return origs


def evaluate_views(gaussians, pipe, bg, cams, origs, edit_mask_rect):
    psnr_list, ssim_list, lpips_list = [], [], []
    edit_diff_list, bg_diff_list = [], []
    H, W = origs[0].shape[1:]
    x1, y1, x2, y2 = edit_mask_rect
    for ci, cam in enumerate(cams):
        with torch.no_grad():
            r = render(cam, gaussians, pipe, bg, stage='coarse')
        edited = r['render']
        orig = origs[ci]
        mask = torch.zeros((H, W), dtype=torch.bool, device='cuda')
        mask[y1:y2, x1:x2] = True
        bg_mask = ~mask  # True on unedited (background) pixels

        # Background-only metrics
        bg_m = compute_masked_metrics(edited, orig, bg_mask)
        psnr_list.append(bg_m['bg_psnr'])
        ssim_list.append(bg_m['bg_ssim'])
        lpips_list.append(bg_m['bg_lpips'])

        # EditDiff / BgDiff (unchanged)
        abs_diff = (edited - orig).abs()
        edit_mask_f = mask.float().unsqueeze(0)
        bg_mask_f = bg_mask.float().unsqueeze(0)
        e_diff = (abs_diff * edit_mask_f).sum() / edit_mask_f.sum().clamp(min=1)
        b_diff = (abs_diff * bg_mask_f).sum() / bg_mask_f.sum().clamp(min=1)
        edit_diff_list.append(e_diff.item())
        bg_diff_list.append(b_diff.item())
    return {
        'psnr_mean': np.mean(psnr_list), 'psnr_std': np.std(psnr_list),
        'ssim_mean': np.mean(ssim_list), 'ssim_std': np.std(ssim_list),
        'lpips_mean': np.mean(lpips_list), 'lpips_std': np.std(lpips_list),
        'edit_diff_mean': np.mean(edit_diff_list), 'bg_diff_mean': np.mean(bg_diff_list),
    }


def render_novel_views(gaussians, pipe, bg, ref_cam, n_views=8):
    """环形多视角渲染，使用 ref_cam 的 FoV 和分辨率。"""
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
                           image_name=f'n_{i}', uid=i, time=0.0, data_device='cuda')
        with torch.no_grad():
            r = render(novel_cam, gaussians, pipe, bg, stage='coarse')
        renders.append(r['render'].cpu())
    return torchvision.utils.make_grid(renders, nrow=4, padding=4)


def main():
    parser = ArgumentParser()
    parser.add_argument('model_path', type=str)
    parser.add_argument('--rgb', type=float, nargs=3, default=[1.0, 0.0, 0.0])
    parser.add_argument('--rect', type=int, nargs=4, default=[200, 200, 600, 600])
    parser.add_argument('--iter', type=int, default=30000)
    parser.add_argument('--output', type=str, default='ablation_output')
    args = parser.parse_args()

    out = args.output
    os.makedirs(out, exist_ok=True)
    device = 'cuda'

    gaussians, scene, pipe, bg = load_model(args.model_path, args.iter)
    cams = scene.getTestCameras()
    print(f'Model: {gaussians.get_xyz.shape[0]} gaussians, {len(cams)} test views')

    cam0 = cams[0]
    with torch.no_grad():
        r0 = render(cam0, gaussians, pipe, bg, stage='coarse')
    H, W = r0['render'].shape[1:]
    px, py, in_view = project_to_pixels(gaussians.get_xyz, cam0, (H, W))
    x1, y1, x2, y2 = args.rect
    selected = (px >= x1) & (px <= x2) & (py >= y1) & (py <= y2) & in_view
    n_sel = selected.sum().item()
    print(f'Selected: {n_sel}/{selected.shape[0]} gaussians')

    orig_params = save_params(gaussians)
    target = torch.tensor(list(args.rgb), device=device)

    print('Rendering original views...')
    origs = render_original_views(gaussians, pipe, bg, cams)
    print(f'  {len(origs)} views cached')

    # === Ablation 1: SH DC-only vs Full SH ===
    print('\n=== [1] SH Order Ablation ===')
    sh_results = {}
    for mode_name, zero_high in [('DC_only', True), ('Full_SH', False)]:
        restore_params(gaussians, orig_params)
        with torch.no_grad():
            target_sh0 = (target - 0.5) / SH_C0
            gaussians._features_dc[selected, 0, :] = target_sh0
            if zero_high:
                gaussians._features_rest[selected] = 0.0
        for ci in range(min(5, len(cams))):
            with torch.no_grad():
                r = render(cams[ci], gaussians, pipe, bg, stage='coarse')
            torchvision.utils.save_image(r['render'], f'{out}/{mode_name}_view_{ci}.png')
        metrics = evaluate_views(gaussians, pipe, bg, cams, origs, args.rect)
        sh_results[mode_name] = metrics
        print(f'  {mode_name}: PSNR={metrics["psnr_mean"]:.2f}±{metrics["psnr_std"]:.2f}, '
              f'SSIM={metrics["ssim_mean"]:.4f}, LPIPS={metrics["lpips_mean"]:.4f}, '
              f'edit_diff={metrics["edit_diff_mean"]:.4f}, bg_diff={metrics["bg_diff_mean"]:.4f}')

    # === Novel Views ===
    print('\n=== [2] Novel View Rendering ===')
    for mode_name in ['DC_only', 'Full_SH']:
        restore_params(gaussians, orig_params)
        with torch.no_grad():
            target_sh0 = (target - 0.5) / SH_C0
            gaussians._features_dc[selected, 0, :] = target_sh0
            if mode_name == 'DC_only':
                gaussians._features_rest[selected] = 0.0
        grid = render_novel_views(gaussians, pipe, bg, cam0)
        torchvision.utils.save_image(grid, f'{out}/novel_views_{mode_name}.png')
        print(f'  Saved: novel_views_{mode_name}.png')

    # === Ablation 3: Opacity ===
    print('\n=== [3] Opacity Ablation ===')
    restore_params(gaussians, orig_params)
    set_opacity(gaussians, selected, 0.0)
    op_metrics = evaluate_views(gaussians, pipe, bg, cams, origs, args.rect)
    for ci in range(min(5, len(cams))):
        with torch.no_grad():
            r = render(cams[ci], gaussians, pipe, bg, stage='coarse')
        torchvision.utils.save_image(r['render'], f'{out}/opacity_view_{ci}.png')
    print(f'  Opacity: PSNR={op_metrics["psnr_mean"]:.2f}, edit_diff={op_metrics["edit_diff_mean"]:.4f}')

    # === Results Table ===
    print('\n=== RESULTS TABLE ===')
    header = f'{"Method":<15} {"Bg-PSNR↑":<10} {"Bg-SSIM↑":<10} {"Bg-LPIPS↓":<10} {"EditDiff":<10} {"BgDiff":<10}'
    sep = '-' * len(header)
    print(header); print(sep)
    for name, m in sh_results.items():
        print(f'{name:<15} {m["psnr_mean"]:<10.2f} {m["ssim_mean"]:<10.4f} {m["lpips_mean"]:<10.4f} {m["edit_diff_mean"]:<10.4f} {m["bg_diff_mean"]:<10.4f}')
    print(f'{"Opacity":<15} {op_metrics["psnr_mean"]:<10.2f} {"-":<10} {"-":<10} {op_metrics["edit_diff_mean"]:<10.4f} {op_metrics["bg_diff_mean"]:<10.4f}')

    with open(f'{out}/comparison_table.txt', 'w') as f:
        f.write(f'Model: {args.model_path}\n')
        f.write(f'Rect: {args.rect}, RGB: {args.rgb}\n\n')
        f.write(f'{"Method":<15} {"Bg-PSNR↑":<10} {"Bg-SSIM↑":<10} {"Bg-LPIPS↓":<10} {"EditDiff":<10} {"BgDiff":<10}\n')
        f.write('-' * 65 + '\n')
        for name, m in sh_results.items():
            f.write(f'{name:<15} {m["psnr_mean"]:<10.2f} {m["ssim_mean"]:<10.4f} {m["lpips_mean"]:<10.4f} {m["edit_diff_mean"]:<10.4f} {m["bg_diff_mean"]:<10.4f}\n')
        f.write(f'{"Opacity":<15} {op_metrics["psnr_mean"]:<10.2f} {"-":<10} {"-":<10} {op_metrics["edit_diff_mean"]:<10.4f} {op_metrics["bg_diff_mean"]:<10.4f}\n')
    print(f'\nResults saved to {out}/comparison_table.txt')


if __name__ == '__main__':
    main()
