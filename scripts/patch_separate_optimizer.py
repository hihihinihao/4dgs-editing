"""Fix: separate optimizer for time_offset MLP, update capture/restore"""
import sys
path = sys.argv[1]
with open(path, 'r') as f:
    content = f.read()

# 1. Replace the param group definition
old = """        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
            {'params': self.time_offset_network.parameters(), 'lr': training_args.time_offset_lr, "name": "time_offset"},
        ]"""

new = """        l = [
            {'params': [self._xyz], 'lr': training_args.position_lr_init * self.spatial_lr_scale, "name": "xyz"},
            {'params': [self._features_dc], 'lr': training_args.feature_lr, "name": "f_dc"},
            {'params': [self._features_rest], 'lr': training_args.feature_lr / 20.0, "name": "f_rest"},
            {'params': [self._opacity], 'lr': training_args.opacity_lr, "name": "opacity"},
            {'params': [self._scaling], 'lr': training_args.scaling_lr, "name": "scaling"},
            {'params': [self._rotation], 'lr': training_args.rotation_lr, "name": "rotation"},
        ]
        self.time_offset_optimizer = torch.optim.Adam(self.time_offset_network.parameters(), lr=training_args.time_offset_lr)"""

if old in content:
    content = content.replace(old, new, 1)
    print('Separate optimizer: OK')
else:
    print('WARNING: training_setup pattern not found!')
    # Try to find what's actually there
    import re
    m = re.search(r"l = \[.*?\]", content, re.DOTALL)
    if m:
        print(f'  Found: {m.group()[:80]}...')

# 2. Update capture
old2 = """            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.time_offset_network.state_dict(),"""

new2 = """            self.optimizer.state_dict(),
            self.spatial_lr_scale,
            self.time_offset_network.state_dict(),
            self.time_offset_optimizer.state_dict(),"""

if old2 in content:
    content = content.replace(old2, new2, 1)
    print('capture: OK')
else:
    print('WARNING: capture pattern not found!')

# 3. Update restore
old3 = """        mlp_state_dict) = model_args
        if mlp_state_dict is not None:
            self.time_offset_network.load_state_dict(mlp_state_dict)"""

new3 = """        mlp_state_dict, topt_state_dict) = model_args
        if mlp_state_dict is not None:
            self.time_offset_network.load_state_dict(mlp_state_dict)
        if topt_state_dict is not None:
            self.time_offset_optimizer.load_state_dict(topt_state_dict)"""

if old3 in content:
    content = content.replace(old3, new3, 1)
    print('restore: OK')
else:
    print('WARNING: restore pattern not found!')

with open(path, 'w') as f:
    f.write(content)
print('All patches applied!')
