"""
ARAP evaluation — edge-length change between canonical and deformed positions.
"""
import os, sys, torch
sys.path.insert(0, "/root/w/4DGaussians")
from argparse import ArgumentParser, Namespace
from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams

def main():
    os.chdir("/root/w/4DGaussians")
    path = '/root/w/4DGaussians/output/lego_full'
    if not os.path.exists(path):
        print(f"Model not found: {path}")
        return

    parser = ArgumentParser()
    mp = ModelParams(parser); pp = PipelineParams(parser); hp = ModelHiddenParams(parser)
    args, _ = parser.parse_known_args()
    args.model_path = path
    cfg_path = os.path.join(path, 'cfg_args')
    with open(cfg_path) as f:
        cfg_args = eval(f.read(), {'Namespace': Namespace})
    args.source_path = cfg_args.source_path
    dataset = mp.extract(args); pipe = pp.extract(args); hyper = hp.extract(args)
    for k, v in vars(cfg_args).items():
        if hasattr(hyper, k): setattr(hyper, k, v)
    gaussians = GaussianModel(dataset.sh_degree, hyper)
    scene = Scene(dataset, gaussians, load_iteration=30000, shuffle=False)
    N = gaussians.get_xyz.shape[0]
    print(f"Model loaded: {N} gaussians")

    device = 'cuda'
    xyz_canon = gaussians.get_xyz.detach()
    scales = gaussians.get_scaling.detach()
    rots = gaussians.get_rotation.detach()
    opac = gaussians.get_opacity.detach()
    shs = gaussians.get_features.detach()

    # KNN on subset
    n_sample = min(10000, N)
    k, n_times, n_edges = 6, 8, 2000
    perm = torch.randperm(N, device=device)[:n_sample]
    xyz_samp = xyz_canon[perm]
    dists = torch.cdist(xyz_samp, xyz_samp)
    knn_idx = dists.argsort(dim=1)[:, 1:k+1]
    ri = torch.randint(0, n_sample, (n_edges,), device=device)
    rj = knn_idx[ri, torch.randint(0, k, (n_edges,), device=device)]
    d_canon = torch.norm(xyz_canon[perm[ri]] - xyz_canon[perm[rj]], dim=1)

    all_changes = []
    for t in torch.linspace(0, 1, n_times, device=device):
        time_t = t.expand(N, 1)
        with torch.no_grad():
            xyz_def, _, _, _, _ = gaussians._deformation(xyz_canon, scales, rots, opac, shs, time_t)
        d_def = torch.norm(xyz_def[perm[ri]] - xyz_def[perm[rj]], dim=1)
        all_changes.append((d_def - d_canon).abs())

    c = torch.stack(all_changes).mean(dim=0)
    print(f"\nEdge-length change (canonical vs deformed, no ARAP):")
    print(f"  Mean:   {c.mean().item():.5f}")
    print(f"  Std:    {c.std().item():.5f}")
    print(f"  Median: {c.median().item():.5f}")
    print(f"  P90:    {c.quantile(0.9).item():.5f}")
    print(f"  Sampled {n_sample}/{N} G, {n_edges} edges, {n_times} time steps")

if __name__ == '__main__':
    main()
