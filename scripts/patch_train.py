"""Patch train.py: add time parameter to render + STVS pruning"""
import sys

path = sys.argv[1]

with open(path, 'r') as f:
    content = f.read()

# 1. In the render call, add time=viewpoint_cam.time
old_render = "        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE)"
new_render = "        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp, separate_sh=SPARSE_ADAM_AVAILABLE, time=viewpoint_cam.time)"
assert old_render in content, 'render call not found!'
content = content.replace(old_render, new_render, 1)
print('render time param: OK')

# 2. After loss backward and before progress bar, add STVS tracking + pruning
old_pbar = """        with torch.no_grad():
            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log"""

new_pbar = """        with torch.no_grad():
            # STVS: collect per-Gaussian statistics
            mu_t = render_pkg.get("means3D")
            alpha_t = render_pkg.get("opacity")
            if mu_t is not None and alpha_t is not None:
                gaussians.mu_history.append(mu_t.detach())
                gaussians.alpha_history.append(alpha_t.detach())
                # 限制历史缓存大小
                MAX_HISTORY = 100
                if len(gaussians.mu_history) > MAX_HISTORY:
                    gaussians.mu_history.pop(0)
                    gaussians.alpha_history.pop(0)

            # STVS 修剪: 每 1500 次迭代（3000 次后开始）
            if iteration % 1500 == 0 and iteration > 3000:
                n_gauss = gaussians.get_xyz.shape[0]
                # 筛选出与当前高斯数量匹配的历史记录
                valid_mu = [m for m in gaussians.mu_history if m.shape[0] == n_gauss]
                valid_alpha = [a for a in gaussians.alpha_history if a.shape[0] == n_gauss]
                if len(valid_mu) >= 3:
                    mu_stack = torch.stack(valid_mu, dim=0)       # (T, N, 3)
                    alpha_stack = torch.stack(valid_alpha, dim=0) # (T, N, 1)
                    var_mu = torch.var(mu_stack, dim=0).sum(dim=-1)          # (N,)
                    mean_alpha = torch.mean(alpha_stack, dim=0).squeeze(-1)  # (N,)
                    stvs_score = var_mu * mean_alpha
                    n_pruned = gaussians.prune_by_stvs(stvs_score, threshold=0.015)
                    if n_pruned and n_pruned > 0:
                        print(f"\\n[ITER {iteration}] STVS 修剪: 移除 {n_pruned} 个高斯 (剩余 {gaussians.get_xyz.shape[0]})")
                # 清空历史，重新收集
                gaussians.mu_history = []
                gaussians.alpha_history = []

            # Progress bar
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log"""

assert old_pbar in content, 'progress bar section not found!'
content = content.replace(old_pbar, new_pbar, 1)
print('STVS tracking + pruning: OK')

with open(path, 'w') as f:
    f.write(content)
print('train.py patched OK')
