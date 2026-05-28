"""Render all 6 trained keyframe models + evaluate PSNR"""
import torch, os
from argparse import ArgumentParser
from scene import Scene, GaussianModel
from gaussian_renderer import render
from arguments import ModelParams, PipelineParams
from utils.image_utils import psnr
from utils.loss_utils import l1_loss
import torchvision.transforms.functional as TF

output_root = "/root/w/3dgs_edit/output/lego_kf_render"
data_root = "/root/w/3dgs_edit/data/lego_kf"
model_root = "/root/w/3dgs_edit/output/lego_kf"

os.makedirs(output_root, exist_ok=True)

results = []

for ki in range(6):
    kf_name = f"kf_{ki:02d}"
    source_path = os.path.join(data_root, kf_name)
    model_path = os.path.join(model_root, kf_name)

    parser = ArgumentParser()
    lp = ModelParams(parser)
    pp = PipelineParams(parser)
    args, _ = parser.parse_known_args()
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
    dataset.source_path = source_path
    dataset.model_path = model_path
    pipe = pp.extract(args)

    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=-1, shuffle=False)

    bg = torch.tensor([0, 0, 0], dtype=torch.float32, device="cuda")

    out_dir = os.path.join(output_root, kf_name)
    os.makedirs(os.path.join(out_dir, "render"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "gt"), exist_ok=True)

    psnr_sum = 0.0
    n_views = 0

    for view in scene.getTrainCameras():
        with torch.no_grad():
            render_pkg = render(view, gaussians, pipe, bg, time=None)
            rendering = render_pkg["render"]
            gt = view.original_image.cuda()

        p = psnr(rendering, gt).mean().item()
        psnr_sum += p
        n_views += 1

        TF.to_pil_image(rendering.cpu()).save(
            os.path.join(out_dir, "render", f"{view.image_name}.png"))
        TF.to_pil_image(gt.cpu()).save(
            os.path.join(out_dir, "gt", f"{view.image_name}.png"))

    avg_psnr = psnr_sum / n_views if n_views > 0 else 0
    n_points = gaussians.get_xyz.shape[0]
    results.append((kf_name, avg_psnr, n_points, n_views))
    print(f"{kf_name}: PSNR={avg_psnr:.2f}, 点数={n_points}, 视图={n_views}")

print("\n=== 汇总 ===")
for kf, psnr_val, n_pts, n_v in results:
    print(f"  {kf}: PSNR {psnr_val:.2f} dB, {n_pts} 个高斯")
print(f"\n平均 PSNR: {sum(r[1] for r in results) / len(results):.2f} dB")
