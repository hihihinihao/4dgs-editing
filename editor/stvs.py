"""
STVS: Spatial-Temporal Variance Score 自适应密度控制。

在训练过程中周期性地评估每个高斯球的时序稳定性，
移除在动态边缘产生"浮游物"的高斯球。

Score = Var(μ(t)) · Mean(α(t))
    - 时序方差高 → 位置不稳定（浮动伪影）
    - 平均 opacity 高 → 在渲染中可见
    - 两者乘积 → 筛选可见的浮动高斯
"""
import torch


@torch.no_grad()
def compute_stvs_scores(gaussians, n_times=8):
    """计算所有高斯的 STVS 分数。

    对每个高斯球，在 n_times 个时间步上采样其变形后位置和 opacity，
    计算: score = var(mu) * mean(alpha)

    Args:
        gaussians: GaussianModel 实例
        n_times: 采样的时间步数 (均匀分布)

    Returns:
        scores: [N] float32 tensor, 值越大越可能是浮动伪影
        valid_mask: [N] bool, 哪些高斯被成功评估
    """
    device = gaussians.get_xyz.device
    N = gaussians.get_xyz.shape[0]

    # 动态高斯子集 (有 deformation 的才需要评估)
    deform_mask = gaussians._deformation_table.bool() if hasattr(gaussians, '_deformation_table') else torch.ones(N, dtype=torch.bool, device=device)

    if deform_mask.sum() == 0:
        return torch.zeros(N, device=device), torch.zeros(N, dtype=torch.bool, device=device)

    # 均匀采样时间步
    time_values = torch.linspace(0, 1, n_times, device=device)

    # 收集变形后的位置和 opacity
    pos_list = []
    alpha_list = []

    means3D = gaussians.get_xyz       # [N, 3] canonical
    scales = gaussians._scaling        # [N, 3] log-scale
    rotations = gaussians._rotation    # [N, 4]
    opacity = gaussians._opacity       # [N, 1]
    features = gaussians.get_features  # [N, 16, 3]

    for t in time_values:
        time_tensor = t.view(1, 1).expand(N, 1).to(device)  # [N, 1]

        # 调用变形网络 (输出: [means, scales, rotations, opacity, features])
        deformed = gaussians._deformation(
            means3D, scales, rotations, opacity, features, time_tensor
        )
        deformed_means = deformed[0]          # [N, 3]
        deformed_opacity = torch.sigmoid(deformed[3])  # [N, 1] → [0, 1]

        pos_list.append(deformed_means[deform_mask].unsqueeze(0))     # [1, D, 3]
        alpha_list.append(deformed_opacity[deform_mask].unsqueeze(0)) # [1, D, 1]

    # [n_times, D, 3] 和 [n_times, D, 1]
    pos_tensor = torch.cat(pos_list, dim=0)
    alpha_tensor = torch.cat(alpha_list, dim=0)

    # 时序方差 (每个高斯在 3 个轴上的方差之和)
    pos_var = pos_tensor.var(dim=0).sum(dim=-1)   # [D]
    mean_alpha = alpha_tensor.mean(dim=0).squeeze(-1)  # [D]

    # STVS score = var(mu) * mean(alpha)
    scores = torch.zeros(N, device=device)
    scores[deform_mask] = pos_var * mean_alpha

    # 有些高斯可能 deformation 输出极小，标记有效
    valid_mask = deform_mask & ~torch.isnan(scores)

    return scores, valid_mask


def apply_stvs_pruning(gaussians, threshold=0.015, n_times=8, prune_ratio=0.01, min_prune=10):
    """计算 STVS 并裁剪浮动高斯。

    裁剪策略: 超过 threshold 的直接裁剪。
    另加 protect_ratio: 最多裁剪掉 prune_ratio 比例的高斯，防止过度裁剪。

    Args:
        gaussians: GaussianModel 实例
        threshold: STVS 分数阈值 (超过即裁剪)
        n_times: 时间采样步数
        prune_ratio: 单次最多裁剪比例
        min_prune: 最少裁剪数

    Returns:
        n_pruned: 实际裁剪的高斯数
    """
    scores, valid_mask = compute_stvs_scores(gaussians, n_times=n_times)

    total = scores.shape[0]
    valid_count = valid_mask.sum().item()

    if valid_count == 0:
        print(f'[STVS] No deformable Gaussians, skipping')
        return 0

    # 初始掩码: 超过阈值
    prune_mask = scores > threshold

    n_high_score = prune_mask.sum().item()

    # 限制单次裁剪比例
    max_prune = max(int(total * prune_ratio), min_prune)

    if n_high_score > max_prune:
        # 只保留最高的 max_prune 个
        # 对超过阈值的部分按分数排序
        high_scores = scores[prune_mask]
        _, idx = torch.topk(high_scores, n_high_score)
        # 只保留分数最低的 max_prune 个 (裁剪掉最高的 max_prune 个以外的)
        # 实际上: 取第 (n_high_score - max_prune) 百分位的值作为新阈值
        kth = n_high_score - max_prune
        if kth > 0:
            threshold_actual = high_scores.kthvalue(kth).values
            prune_mask = scores > threshold_actual

    n_pruned = prune_mask.sum().item()

    if n_pruned > 0:
        gaussians.prune_points(prune_mask)
        print(f'[STVS] Pruned {n_pruned}/{total} gaussians (score>{threshold:.4f}, '
              f'max scores={scores.max():.4f}, mean scores={scores.mean():.4f})')

    return n_pruned
