"""
高级正则化损失函数。

包含:
    1. effective_rank_loss — 谱有效秩正则化，惩罚针状高斯 (erank→1)
    2. compute_arap_loss — 时空局部刚性约束 (As-Rigid-As-Possible)

用法:
    from editor.losses import effective_rank_loss, ARAPLoss
    loss_erank = effective_rank_loss(gaussians.get_scaling)
    arap = ARAPLoss(k=6, chunk_size=5000)
    loss_arap = arap(xyz_canonical, xyz_deformed)
"""
import torch


def effective_rank_loss(scales, min_scale_weight=0.001):
    """谱有效秩正则化: 惩罚针状高斯 (erank≈1), 鼓励盘状 (erank≈2)。

    通过对 Scale 矩阵的谱熵 (spectral entropy) 求有效秩，
    促使每个高斯球呈椭球盘状而非细长针状。

    Args:
        scales: [N, 3] 激活后的 scale (实数空间, 非 log 空间)
        min_scale_weight: 最小轴惩罚系数 (抑制膨胀气泡)

    Returns:
        scalar loss
    """
    sq = scales ** 2                              # [N, 3]
    sum_sq = sq.sum(dim=1, keepdim=True) + 1e-8    # [N, 1]
    q = sq / sum_sq                                # [N, 3] 归一化比例

    # 谱香农熵 → 有效秩
    entropy = -torch.sum(q * torch.log(q + 1e-8), dim=1)   # [N]
    erank = torch.exp(entropy)                             # [N]

    # 惩罚 erank 趋近 1 (针状): -log(erank-1) 在 erank→1 时 → +∞
    loss_erank = torch.mean(torch.relu(-torch.log(erank - 1.0 + 1e-6)))

    # 抑制最小轴过大 (各向同性气泡)
    loss_min_scale = torch.mean(scales.min(dim=1)[0])

    return loss_erank + min_scale_weight * loss_min_scale


class ARAPLoss:
    """ARAP 时空局部刚性约束。

    在 canonical 空间预计算 KNN 索引，然后在训练时对变形后的
    高斯位置施加强度保持约束: ||x_i - x_j|| ≈ ||(x_i+d_i) - (x_j+d_j)||
    即相邻高斯间的相对几何在时间变换中应尽量保持不变。

    使用分块 cdist 避免 O(N²) 显存溢出。
    """

    def __init__(self, k=6, chunk_size=5000, subsample=4096):
        """
        Args:
            k: 近邻数
            chunk_size: cdist 分块大小
            subsample: 每步随机采样点数 (减计算量)
        """
        self.k = k
        self.chunk_size = chunk_size
        self.subsample = subsample
        self._knn_indices = None
        self._canonical_xyz = None

    @torch.no_grad()
    def build_knn(self, xyz_canonical):
        """预计算 KNN 索引 (仅需调用一次)。

        Args:
            xyz_canonical: [N, 3] 参考帧 (通常 t=0) 的高斯坐标
        """
        N = xyz_canonical.shape[0]
        device = xyz_canonical.device

        if N > 200000:
            print(f"[ARAP] N={N} > 200k, 采样构建 KNN")
            idx = torch.randperm(N, device=device)[:200000]
            xyz = xyz_canonical[idx]
            N_eff = 200000
        else:
            xyz = xyz_canonical
            N_eff = N
            idx = torch.arange(N, device=device)

        # 分块计算 cdist 找 KNN
        knn_all = []
        for start in range(0, N_eff, self.chunk_size):
            end = min(start + self.chunk_size, N_eff)
            chunk = xyz[start:end]                      # [C, 3]
            dists = torch.cdist(chunk, xyz)             # [C, N_eff]
            _, knn = torch.topk(dists, self.k + 1, dim=1, largest=False)
            knn = knn[:, 1:]                            # 排除自身
            knn_all.append(knn)

        self._knn_indices = torch.cat(knn_all, dim=0)   # [N_eff, k]
        self._canonical_xyz = xyz
        self._sample_idx = idx
        print(f"[ARAP] KNN 构建完成: {N_eff} 个点, k={self.k}")

    def _compute_edges(self, xyz, indices):
        """计算边向量: xyz[i] - xyz[j] for j in indices[i]。

        Args:
            xyz: [N, 3]
            indices: [N, k] 邻居索引

        Returns:
            edges: [N*k, 3] 边向量
        """
        N, k = indices.shape
        src = xyz.unsqueeze(1).expand(-1, k, -1)               # [N, k, 3]
        dst = xyz[indices]                                     # [N, k, 3]
        edges = (src - dst).reshape(-1, 3)                     # [N*k, 3]
        return edges

    def __call__(self, xyz_canonical, xyz_deformed):
        """计算 ARAP 损失。

        Args:
            xyz_canonical: [N, 3] canonical 坐标
            xyz_deformed: [N, 3] 变形后坐标

        Returns:
            scalar ARAP loss
        """
        if self._knn_indices is None:
            self.build_knn(xyz_canonical)

        N = self._knn_indices.shape[0]
        device = xyz_canonical.device

        # 随机采样子集减少计算量
        if self.subsample and N > self.subsample:
            perm = torch.randperm(N, device=device)[:self.subsample]
            indices = self._knn_indices[perm]                  # [S, k]
            cano = self._canonical_xyz[perm]                   # [S, 3]
            defo = xyz_deformed[self._sample_idx[perm]]        # [S, 3]
        else:
            indices = self._knn_indices
            cano = self._canonical_xyz
            defo = xyz_deformed

        # canonical 边向量
        e_cano = self._compute_edges(cano, indices)            # [S*k, 3]
        # deformed 边向量
        e_defo = self._compute_edges(defo, indices)            # [S*k, 3]

        # 边长度变化 MSE (简化 ARAP: 仅约束长度, 不含旋转项)
        len_cano = torch.norm(e_cano, dim=1)
        len_defo = torch.norm(e_defo, dim=1)
        loss = torch.mean((len_cano - len_defo) ** 2)

        return loss


def create_loss_weights(parser):
    """为 ArgumentParser 添加损失权重参数。

    用法:
        parser = ArgumentParser()
        ...
        create_loss_weights(parser)
        args = parser.parse_args()
    """
    group = parser.add_argument_group('Loss weights')
    group.add_argument('--w_erank', type=float, default=0.001,
                       help='Effective rank loss weight')
    group.add_argument('--w_arap', type=float, default=0.0005,
                       help='ARAP loss weight (fine stage only)')
    group.add_argument('--w_arap_min_scale', type=float, default=0.001,
                       help='Min scale penalty weight in erank loss')
    group.add_argument('--arap_k', type=int, default=6,
                       help='KNN neighbors for ARAP')
    group.add_argument('--arap_subsample', type=int, default=4096,
                       help='ARAP random subsample per step')
