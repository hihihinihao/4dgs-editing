import torch


def project_to_pixels(xyz, cam, image_hw):
    """将 3D 高斯坐标投影到 2D 像素坐标。

    4DGS coarse 模式下 viewspace_points 全为零，
    必须手动投影。

    Args:
        xyz: [N, 3] 3D 坐标 (cuda)
        cam: Camera 对象 (含 full_proj_transform)
        image_hw: (H, W)

    Returns:
        px: [N] long 像素 x
        py: [N] long 像素 y
        in_view: [N] bool 在视锥内
    """
    H, W = image_hw
    full_proj = cam.full_proj_transform.cuda()
    ones = torch.ones(xyz.shape[0], 1, device=xyz.device)
    xyz_homo = torch.cat([xyz, ones], dim=1)
    clip_space = xyz_homo @ full_proj.T
    ndc = clip_space[:, :2] / (clip_space[:, 3:4] + 1e-8)
    in_view = (ndc[:, 0].abs() <= 1.) & (ndc[:, 1].abs() <= 1.) & (clip_space[:, 3] > 0)
    px = ((ndc[:, 0] + 1) * 0.5 * W).clamp(0, W - 1)
    py = ((ndc[:, 1] + 1) * 0.5 * H).clamp(0, H - 1)
    return px.long(), py.long(), in_view


def select_gaussians_by_mask(means2D, mask, image_hw):
    """
    根据 2D mask 筛选高斯球。

    注意: 4DGS coarse 模式下 viewspace_points (即 means2D) 全为零，
          此函数在这种情况下会返回全 False。请改用 project_to_pixels
          手动投影后再筛选。

    Args:
        means2D: [N, 2] 高斯球投影坐标 (归一化 [-1, 1])
        mask:    [H, W] bool tensor，用户选择的区域
        image_hw: (H, W) 图像尺寸

    Returns:
        [N] bool tensor — True 表示该高斯在 mask 内
    """
    H, W = image_hw
    if means2D.shape[0] > 0 and means2D.abs().max() < 1e-6:
        import warnings
        warnings.warn(
            "means2D 全为零 (coarse 模式常见)。"
            "改用 project_to_pixels + select_by_rect_3d 进行手动投影。"
        )
        return torch.zeros(means2D.shape[0], dtype=torch.bool, device=means2D.device)
    px = ((means2D[:, 0] + 1) * 0.5 * W).long().clamp(0, W - 1)
    py = ((means2D[:, 1] + 1) * 0.5 * H).long().clamp(0, H - 1)
    return mask[py, px]


def select_gaussians_by_rect(means2D, x1, y1, x2, y2, image_hw):
    """
    矩形框选: 所有投影在 (x1,y1)-(x2,y2) 矩形内的高斯。

    Returns:
        [N] bool tensor
    """
    H, W = image_hw
    px = ((means2D[:, 0] + 1) * 0.5 * W)
    py = ((means2D[:, 1] + 1) * 0.5 * H)
    return (px >= x1) & (px <= x2) & (py >= y1) & (py <= y2)


def select_gaussians_by_rect_3d(xyz, cam, x1, y1, x2, y2, image_hw):
    """3D 版矩形框选：先投影再筛选。"""
    px, py, in_view = project_to_pixels(xyz, cam, image_hw)
    in_rect = (px >= x1) & (px <= x2) & (py >= y1) & (py <= y2)
    return in_rect & in_view


def render_selected_overlay(rendered_img, selected_mask, color=(1.0, 0.0, 0.0), alpha=0.3):
    """
    在渲染图上叠加高亮显示选中区域。

    Args:
        rendered_img: [3, H, W] float tensor (0~1)
        selected_mask: [H, W] bool tensor
        color: RGB 高亮色
        alpha: 叠加透明度

    Returns:
        [3, H, W] float tensor
    """
    overlay = rendered_img.clone()
    c = torch.tensor(color, device=rendered_img.device).view(3, 1, 1)
    mask_3c = selected_mask.float().unsqueeze(0)
    overlay = overlay * (1 - mask_3c * alpha) + c * mask_3c * alpha
    return overlay
