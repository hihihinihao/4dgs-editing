"""Check scene geometry for better edit bbox."""
import os, sys, importlib.util
sys.path.insert(0, "/root/w/4DGaussians")
sys.path.insert(0, "/root/w/3dgs_edit")
sys.path.insert(0, "/root/w/4DGaussians/arguments")

from argparse import ArgumentParser
from scene import Scene, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams
from utils.params_utils import merge_hparams

parser = ArgumentParser()
lp, pp, hp = ModelParams(parser), PipelineParams(parser), ModelHiddenParams(parser)
args, _ = parser.parse_known_args()

scene = "jumpingjacks"
args.model_path = f"/root/w/4DGaussians/output/{scene}_full"
args.source_path = f"/root/w/4DGaussians/data/dnerf/{scene}"

# Load config
_spec = importlib.util.spec_from_file_location("cfg", f"/root/w/4DGaussians/arguments/dnerf/{scene}.py")
_cfg = importlib.util.module_from_spec(_spec)
sys.modules["cfg"] = _cfg
_spec.loader.exec_module(_cfg)

class CW(dict):
    def __init__(self, mod):
        super().__init__()
        for k in dir(mod):
            if not k.startswith("_"):
                v = getattr(mod, k)
                if isinstance(v, dict):
                    self[k] = v

args = merge_hparams(args, CW(_cfg))
dataset = lp.extract(args)
pipe = pp.extract(args)
hyper = hp.extract(args)
gaussians = GaussianModel(dataset.sh_degree, hyper)
scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)

xyz = gaussians.get_xyz
print(f"Gaussians: {xyz.shape[0]}")
print(f"X: [{xyz[:,0].min().item():.2f}, {xyz[:,0].max().item():.2f}]")
print(f"Y: [{xyz[:,1].min().item():.2f}, {xyz[:,1].max().item():.2f}]")
print(f"Z: [{xyz[:,2].min().item():.2f}, {xyz[:,2].max().item():.2f}]")

# Try wider bbox to find right region
for y_range in [(0.5, 1.8), (0.0, 1.0), (-1.0, 1.0)]:
    mask = ((xyz[:,1] >= y_range[0]) & (xyz[:,1] <= y_range[1]))
    print(f"  y=[{y_range[0]:.1f},{y_range[1]:.1f}]: {mask.sum().item()} Gaussians")
