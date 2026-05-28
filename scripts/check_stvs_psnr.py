"""Quick PSNR check on STVS model renders vs training views"""
import os, sys, json, math
sys.path.insert(0, "/root/w/gaussian-splatting")
sys.path.insert(0, "/root/w/3dgs_edit")

import torch
import numpy as np
from PIL import Image
from scene import Scene, GaussianModel
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams, ModelHiddenParams
from argparse import ArgumentParser

model_path = "/root/w/3dgs_edit/output/lego_stvs"
parser = ArgumentParser()
lp = ModelParams(parser)
pp = PipelineParams(parser)
hp = ModelHiddenParams(parser)
args, _ = parser.parse_known_args()
args.model_path = model_path
from argparse import Namespace
cfg_path = os.path.join(model_path, "cfg_args")
if os.path.exists(cfg_path):
    cfg_args = eval(open(cfg_path).read(), {"Namespace": Namespace})
    args.source_path = cfg_args.source_path
else:
    args.source_path = "/root/w/4DGaussians/data/dnerf/lego"

dataset = lp.extract(args)
pipe = pp.extract(args)
hyper = hp.extract(args)
if os.path.exists(cfg_path):
    for k, v in vars(cfg_args).items():
        if hasattr(hyper, k):
            setattr(hyper, k, v)

gaussians = GaussianModel(dataset.sh_degree, hyper)
scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)
bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

from utils.image_utils import psnr as psnr_fn
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

psnr_m = PeakSignalNoiseRatio(data_range=1.0).cuda()
ssim_m = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
lpips_m = LearnedPerceptualImagePatchSimilarity(net_type="vgg").cuda()

train_cams = scene.getTrainCameras()
psnr_vals, ssim_vals, lpips_vals = [], [], []

for i, cam in enumerate(train_cams):
    with torch.no_grad():
        render_pkg = render(cam, gaussians, pipe, bg, stage="fine", time=cam.time)
        rendering = render_pkg["render"]
        gt = cam.original_image.cuda()

    p = psnr_m(rendering.unsqueeze(0), gt.unsqueeze(0)).item()
    s = ssim_m(rendering.unsqueeze(0), gt.unsqueeze(0)).item()
    l = lpips_m(rendering.unsqueeze(0), gt.unsqueeze(0)).item()
    psnr_vals.append(p)
    ssim_vals.append(s)
    lpips_vals.append(l)

print(f"STVS model: {len(train_cams)} train views")
print(f"PSNR:  {np.mean(psnr_vals):.2f} dB")
print(f"SSIM:  {np.mean(ssim_vals):.4f}")
print(f"LPIPS: {np.mean(lpips_vals):.4f}")

# Also check test views
test_cams = scene.getTestCameras()
if test_cams:
    t_psnr, t_ssim, t_lpips = [], [], []
    for cam in test_cams:
        with torch.no_grad():
            render_pkg = render(cam, gaussians, pipe, bg, stage="fine", time=cam.time)
            rendering = render_pkg["render"]
            gt = cam.original_image.cuda()
        t_psnr.append(psnr_m(rendering.unsqueeze(0), gt.unsqueeze(0)).item())
        t_ssim.append(ssim_m(rendering.unsqueeze(0), gt.unsqueeze(0)).item())
        t_lpips.append(lpips_m(rendering.unsqueeze(0), gt.unsqueeze(0)).item())
    print(f"\nTest views: {len(test_cams)}")
    print(f"Test PSNR:  {np.mean(t_psnr):.2f} dB")
    print(f"Test SSIM:  {np.mean(t_ssim):.4f}")
    print(f"Test LPIPS: {np.mean(t_lpips):.4f}")
