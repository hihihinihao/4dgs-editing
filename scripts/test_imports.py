"""Test imports for multi-scene evaluation"""
import sys
sys.path.insert(0, "/root/w/4DGaussians")
sys.path.insert(0, "/root/w/3dgs_edit")

from scene import Scene
from scene.cameras import Camera
from gaussian_renderer import render, GaussianModel
from arguments import ModelParams, PipelineParams, ModelHiddenParams
from editor.appearance import recolor_gaussians
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

print("All imports OK")
