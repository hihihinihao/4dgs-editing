import torch
import math

SH_C0 = 0.28209479177387814


def recolor_gaussians(gaussians, selected_mask, target_rgb):
    """
    将选中高斯球的颜色替换为目标颜色（修改 SH 第 0 阶系数）。

    Args:
        gaussians:  GaussianModel 对象
        selected_mask: [N] bool，被选中的高斯
        target_rgb: [3] float tensor/RGB，目标颜色 (0~1)
    """
    target_rgb = target_rgb.to(gaussians._features_dc.device)
    # 反向计算 SH 直流分量: color = SH_C0 * dc + 0.5
    target_sh0 = (target_rgb - 0.5) / SH_C0

    with torch.no_grad():
        gaussians._features_dc[selected_mask, 0, :] = target_sh0
        # 高阶 SH 置零：颜色不随视角变化，更稳定
        gaussians._features_rest[selected_mask] = 0.0


def set_opacity(gaussians, selected_mask, alpha_value=0.0):
    """
    修改选中高斯球的不透明度。

    Args:
        gaussians: GaussianModel 对象
        selected_mask: [N] bool
        alpha_value: 0.0(透明) ~ 1.0(完全不透明)
    """
    if alpha_value <= 0:
        logit = -100.0
    elif alpha_value >= 1.0:
        logit = 100.0
    else:
        logit = math.log(alpha_value / (1 - alpha_value))

    with torch.no_grad():
        gaussians._opacity[selected_mask] = logit


def style_transfer_gaussians(gaussians, selected_mask, ref_mean, ref_std):
    """
    颜色风格迁移：将选中区域的 RGB 均值/方差对齐到参考值。

    这是 Chanel-wise 的简单统计匹配，不需要额外图像输入。

    Args:
        gaussians: GaussianModel 对象
        selected_mask: [N] bool
        ref_mean: [3] 参考 RGB 均值 (0~1)
        ref_std:  [3] 参考 RGB 标准差
    """
    device = gaussians._features_dc.device
    ref_mean = ref_mean.to(device)
    ref_std = ref_std.to(device)

    with torch.no_grad():
        # 当前选中高斯球的有效颜色 = SH_C0 * dc + 0.5
        curr_dc = gaussians._features_dc[selected_mask, 0, :]
        curr_color = curr_dc * SH_C0 + 0.5

        curr_mean = curr_color.mean(dim=0)
        curr_std = curr_color.std(dim=0)

        # 统计匹配: new = (old - curr_mean) / curr_std * ref_std + ref_mean
        new_color = (curr_color - curr_mean) / (curr_std + 1e-8) * ref_std + ref_mean
        new_color = new_color.clamp(0.0, 1.0)

        # 写回 SH 系数
        new_dc = (new_color - 0.5) / SH_C0
        gaussians._features_dc[selected_mask, 0, :] = new_dc
        # 高阶 SH 置零
        gaussians._features_rest[selected_mask] = 0.0


def reset_edit(gaussians, selected_mask):
    """
    重置选中区域的编辑（清零高阶 SH，恢复 opacity）。

    注意：此操作无法恢复原始颜色，仅用于重置到"中性"状态。
    """
    with torch.no_grad():
        gaussians._features_rest[selected_mask] = 0.0
        gaussians._opacity[selected_mask] = 0.0
