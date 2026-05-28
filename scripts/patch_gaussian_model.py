"""Patch gaussian_model.py: add tmp_radii init + prune_by_stvs method"""
import sys

path = sys.argv[1]

with open(path, 'r') as f:
    content = f.read()

# 1. Add tmp_radii init
old1 = '        self.max_radii2D = torch.empty(0)'
new1 = '        self.max_radii2D = torch.empty(0)\n        self.tmp_radii = torch.empty(0)'
assert old1 in content, 'max_radii2D not found'
content = content.replace(old1, new1, 1)
print('tmp_radii init: OK')

# 2. Add prune_by_stvs method
old2 = '''    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1'''

new2 = '''    def add_densification_stats(self, viewspace_point_tensor, update_filter):
        self.xyz_gradient_accum[update_filter] += torch.norm(viewspace_point_tensor.grad[update_filter,:2], dim=-1, keepdim=True)
        self.denom[update_filter] += 1

    def prune_by_stvs(self, stvs_score, threshold=0.015):
        """STVS prune: remove Gaussians with high spatio-temporal variance"""
        if self.get_xyz.shape[0] == 0:
            return 0
        prune_mask = stvs_score > threshold
        n_prune = prune_mask.sum().item()
        if n_prune > 0:
            self.prune_points(prune_mask)
        return n_prune'''

assert old2 in content, 'add_densification_stats not found'
content = content.replace(old2, new2, 1)
print('prune_by_stvs: OK')

with open(path, 'w') as f:
    f.write(content)
print('Written OK')
