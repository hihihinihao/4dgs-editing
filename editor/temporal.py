import torch


def propagate_edit(gaussians):
    """
    SH 系数和 opacity 是 4DGS 的静态属性（不随时间变化）。
    修改一次后，所有时间步自动生效——无需额外操作。

    此函数仅作语义标记，确认传播已完成。
    """
    pass


def select_by_trajectory(gaussians, initial_mask, deformation_field, time_steps, k=5, radius=0.1):
    """
    追踪选中高斯在多个时间步的位置，扩展选择范围。

    当高斯运动到新的位置时，其附近的其他高斯可能原本不在 mask 内，
    但为了编辑在时间上平滑，需要一并选中。

    使用分块 cdist 避免 O(N²) 显存溢出 (121k × 70k ≈ 34 GB)。

    Args:
        gaussians: GaussianModel 对象
        initial_mask: [N] bool 初始选中的高斯
        deformation_field: callable(t) -> [N, 3] 位移量
        time_steps: list of float 需要检查的时间步
        k: 近邻数 (当前未使用，使用半径阈值)
        radius: 邻域半径

    Returns:
        [N] bool 扩展后的 mask
    """
    all_selected = initial_mask.clone()
    xyz = gaussians.get_xyz
    chunk_size = 5000  # 每批最多 5k 个点，避免 OOM

    for t in time_steps:
        deform = deformation_field(t) if callable(deformation_field) else deformation_field[t]
        deformed_means = xyz + deform

        selected_pts = deformed_means[initial_mask]
        if selected_pts.shape[0] == 0:
            continue

        n_selected = selected_pts.shape[0]
        nearby = torch.zeros(xyz.shape[0], dtype=torch.bool, device=xyz.device)

        # 分块处理：每次只取 selected_pts 的一个子集做 cdist
        for start in range(0, n_selected, chunk_size):
            end = min(start + chunk_size, n_selected)
            chunk = selected_pts[start:end]        # [chunk_size, 3]
            dists = torch.cdist(deformed_means, chunk)  # [N, chunk_size]
            min_dists, _ = dists.min(dim=1)
            nearby |= min_dists < radius

        all_selected |= nearby

    return all_selected
