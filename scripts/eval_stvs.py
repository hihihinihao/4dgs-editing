"""Evaluate STVS unified model: render + PSNR"""
import torch, os
from argparse import ArgumentParser
from scene import Scene, GaussianModel
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams
from utils.image_utils import psnr
from utils.loss_utils import l1_loss
import torchvision.transforms.functional as TF

model_path = "/root/w/3dgs_edit/output/lego_stvs"
source_path = "/root/w/3dgs_edit/data/lego_unified"

parser = ArgumentParser()
lp = ModelParams(parser)
pp = PipelineParams(parser)
args, _ = parser.parse_known_args()

# Override paths
args.source_path = source_path
args.model_path = model_path
args.images = "images"
args.resolution = -1
args.white_background = False
args.data_device = "cuda"
args.eval = False
args.train_test_exp = False
args.depths = ""

dataset = lp.extract(args)
pipe = pp.extract(args)

gaussians = GaussianModel(dataset.sh_degree)
scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)

bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

psnr_total = 0.0
l1_total = 0.0
n_views = 0

os.makedirs(os.path.join(model_path, "eval_renders"), exist_ok=True)

for view in scene.getTrainCameras():
    rendering = render(view, gaussians, pipe, bg, time=None)["render"]
    gt = view.original_image.cuda()

    l1 = l1_loss(rendering, gt).item()
    p = psnr(rendering, gt).mean().item()

    psnr_total += p
    l1_total += l1
    n_views += 1

    # save some samples
    if n_views <= 10:
        TF.to_pil_image(rendering.cpu()).save(
            os.path.join(model_path, "eval_renders", f"render_{n_views:02d}_t{view.time:.1f}.png"))
        TF.to_pil_image(gt.cpu()).save(
            os.path.join(model_path, "eval_renders", f"gt_{n_views:02d}_t{view.time:.1f}.png"))

print(f"\n评估完成: {n_views} 帧")
print(f"平均 PSNR: {psnr_total / n_views:.2f}")
print(f"平均 L1 Loss: {l1_total / n_views:.6f}")
print(f"模型点数: {gaussians.get_xyz.shape[0]}")
