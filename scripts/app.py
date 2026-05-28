"""
4DGS 外观编辑 Web UI (Gradio)

用法:
    python app.py <model_path> [--iter 20000]

依赖:
    pip install gradio
"""
import os
import sys
import argparse
import torch
import numpy as np
import gradio as gr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from scene import Scene
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams
from editor.selector import project_to_pixels, render_selected_overlay
from editor.appearance import recolor_gaussians, set_opacity, reset_edit


class Editor4DGS:
    def __init__(self, model_path, iteration=-1):
        parser = argparse.ArgumentParser()
        mp = ModelParams(parser)
        pp = PipelineParams(parser)
        hp = ModelHiddenParams(parser)
        args, _ = parser.parse_known_args()
        args.model_path = model_path

        # 从保存的 cfg_args 中恢复原始数据集路径
        cfg_path = os.path.join(model_path, 'cfg_args')
        if os.path.exists(cfg_path):
            from argparse import Namespace
            with open(cfg_path) as f:
                cfg_args = eval(f.read(), {'Namespace': Namespace})
            args.source_path = cfg_args.source_path

        self.dataset = mp.extract(args)
        self.pipe = pp.extract(args)
        self.hyper = hp.extract(args)
        # 恢复训练时的超参数
        if os.path.exists(cfg_path):
            for k, v in vars(cfg_args).items():
                if hasattr(self.hyper, k):
                    setattr(self.hyper, k, v)
        self._iteration = iteration

        self.gaussians = GaussianModel(self.dataset.sh_degree, self.hyper)
        self.scene = Scene(self.dataset, self.gaussians,
                           load_iteration=iteration, shuffle=False)
        self.cameras = self.scene.getVideoCameras()
        self.num_frames = len(self.cameras)
        self.current_time = 0

        self.bg = torch.tensor(
            [1, 1, 1] if self.dataset.white_background else [0, 0, 0],
            dtype=torch.float32, device="cuda"
        )

        # 缓存初始参数，用于快速 reset (避免重加载 PLY)
        self._param_attrs = [
            '_xyz', '_features_dc', '_features_rest',
            '_opacity', '_scaling', '_rotation',
            '_deformation_table', '_deformation_accum',
        ]
        self._orig_params = {
            attr: getattr(self.gaussians, attr).data.clone()
            for attr in self._param_attrs
        }

        self.selected_mask = None
        self._last_px = None
        self._last_py = None
        self._last_in_view = None
        self._last_img_hw = None
        self._last_cam = None

    def render(self, frame_idx):
        """渲染指定帧，返回 [H, W, 3] numpy array (0~255)。"""
        cam = self.cameras[frame_idx % self.num_frames]
        with torch.no_grad():
            result = render(cam, self.gaussians, self.pipe, self.bg, stage="coarse")
        img = result["render"]  # [3, H, W]
        H, W = img.shape[1:]

        self._last_cam = cam
        self._last_img_hw = (H, W)
        # 手动投影（coarse 模式下 viewspace_points 全为零）
        px, py, in_view = project_to_pixels(
            self.gaussians.get_xyz, cam, (H, W)
        )
        self._last_px = px
        self._last_py = py
        self._last_in_view = in_view

        return (img.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    def select_region(self, img, evt: gr.SelectData):
        """用户点击选择区域。"""
        if self._last_px is None:
            return img

        H, W = self._last_img_hw
        # 根据点击位置生成矩形 mask（以点击点为中心的 40x40 区域）
        x, y = evt.index
        half = 20
        x1, y1 = max(0, x - half), max(0, y - half)
        x2, y2 = min(W - 1, x + half), min(H - 1, y + half)

        mask = torch.zeros((H, W), dtype=torch.bool, device="cuda")
        mask[y1:y2, x1:x2] = True

        # 直接用像素坐标筛选（避免 viewspace_points 全零问题）
        in_rect = (self._last_px >= x1) & (self._last_px <= x2) \
                & (self._last_py >= y1) & (self._last_py <= y2)
        self.selected_mask = in_rect & self._last_in_view

        n_selected = self.selected_mask.sum().item()
        n_total = self.selected_mask.shape[0]
        print(f"[选择] {n_selected}/{n_total} ({100*n_selected/n_total:.1f}%)")

        # 高亮显示
        overlay = render_selected_overlay(
            torch.from_numpy(img / 255).permute(2, 0, 1).cuda(),
            mask, color=(1.0, 0.0, 0.0), alpha=0.3
        )
        return (overlay.permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)

    def apply_color(self, color_hex):
        """应用颜色编辑。"""
        if self.selected_mask is None or self.selected_mask.sum() == 0:
            raise gr.Error("请先在画面上点击选择区域")
        # 解析 hex 颜色
        rgb = tuple(int(color_hex[i:i+2], 16) / 255 for i in (1, 3, 5))
        target = torch.tensor(rgb, device="cuda")

        recolor_gaussians(self.gaussians, self.selected_mask, target)
        print(f"[编辑] 颜色 → RGB{rgb}")

        return self.render(self.current_time)

    def apply_opacity(self, alpha):
        """应用透明度编辑。"""
        if self.selected_mask is None or self.selected_mask.sum() == 0:
            raise gr.Error("请先在画面上点击选择区域")
        set_opacity(self.gaussians, self.selected_mask, alpha)
        print(f"[编辑] 透明度 → {alpha}")
        return self.render(self.current_time)

    def reset(self):
        """重置到初始帧（从缓存恢复参数，无需重加载 PLY）。"""
        for attr in self._param_attrs:
            orig = self._orig_params[attr]
            getattr(self.gaussians, attr).data.copy_(orig)
        self.selected_mask = None
        print("[重置] 模型已恢复初始状态")
        return self.render(self.current_time)

    def set_frame(self, frame_idx):
        """切换时间帧。"""
        self.current_time = int(frame_idx)
        return self.render(self.current_time)

    def render_novel_views(self, n_views=8):
        """生成多视角渲染拼图。"""
        import torchvision
        import math

        cam = self.cameras[0]
        H, W = cam.image_height, cam.image_width
        renders = []
        for i in range(n_views):
            angle = i * 2 * math.pi / n_views
            r = 4.0
            from scene.cameras import Camera
            import numpy as np

            cam_center = np.array([r * math.cos(angle), 0.0, r * math.sin(angle)])
            look_at = np.array([0.0, 0.0, 0.0])
            up = np.array([0.0, 1.0, 0.0])

            z_axis = (cam_center - look_at) / np.linalg.norm(cam_center - look_at)
            x_axis = np.cross(up, z_axis)
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)

            R = np.stack([x_axis, y_axis, z_axis], axis=1)
            T = -R @ cam_center

            # 构造虚拟 Camera (4DGS Camera 需要 image/gt_alpha_mask 等)
            dummy_img = torch.zeros((3, H, W), dtype=torch.float32)
            time_val = float(cam.time) if hasattr(cam, 'time') else 0.0
            novel_cam = Camera(
                colmap_id=0, R=R, T=T,
                FoVx=cam.FoVx, FoVy=cam.FoVy,
                image=dummy_img, gt_alpha_mask=None,
                image_name=f"novel_{i}", uid=i,
                time=time_val,
                data_device="cuda",
            )
            with torch.no_grad():
                result = render(novel_cam, self.gaussians, self.pipe,
                                self.bg, stage="coarse")
            renders.append(result["render"].cpu())

        grid = torchvision.utils.make_grid(renders, nrow=4, padding=4)
        return (grid.permute(1, 2, 0).numpy() * 255).astype(np.uint8)


def create_ui(model_path, iteration=-1):
    editor = Editor4DGS(model_path, iteration)
    init_img = editor.render(0)

    with gr.Blocks(title="4DGS 场景编辑器", css="footer {visibility: hidden}") as demo:
        gr.Markdown("# 4D 动态场景外观编辑")
        gr.Markdown("点击画面选择区域 → 选择颜色 → 应用编辑")

        with gr.Row():
            with gr.Column(scale=3):
                canvas = gr.Image(
                    value=init_img,
                    label="场景视图（点击选择区域）",
                    interactive=True,
                    height=500,
                )
            with gr.Column(scale=1):
                frame_slider = gr.Slider(
                    0, max(editor.num_frames - 1, 1),
                    value=0, step=1, label="时间帧"
                )
                color_picker = gr.ColorPicker(label="目标颜色", value="#ff0000")
                alpha_slider = gr.Slider(0, 1, value=1.0, step=0.1,
                                         label="不透明度")
                with gr.Row():
                    btn_color = gr.Button("应用颜色", variant="primary")
                    btn_opacity = gr.Button("应用透明度")
                btn_novel = gr.Button("多视角验证")
                btn_reset = gr.Button("重置")

        frame_slider.change(editor.set_frame, frame_slider, canvas)
        canvas.select(editor.select_region, canvas, canvas)
        btn_color.click(editor.apply_color, color_picker, canvas)
        btn_opacity.click(editor.apply_opacity, alpha_slider, canvas)
        btn_novel.click(editor.render_novel_views, outputs=canvas)
        btn_reset.click(editor.reset, outputs=canvas)

    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model_path", type=str, help="训练好的模型路径")
    parser.add_argument("--iter", type=int, default=-1,
                        help="加载的迭代次数，默认最新")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="创建公开链接")
    args = parser.parse_args()

    demo = create_ui(args.model_path, args.iter)
    demo.launch(server_port=args.port, share=args.share)
