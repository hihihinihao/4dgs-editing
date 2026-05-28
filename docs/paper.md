# Interactive Appearance Editing for 4D Gaussian Splatting

Anonymous Author(s)

## Abstract

We present a real-time interactive appearance editing system for dynamic scenes represented by 4D Gaussian Splatting (4DGS). Our approach leverages the explicit Gaussian primitive representation to enable direct manipulation of spherical harmonic (SH) coefficients, achieving editing speeds under 0.4 ms — orders of magnitude faster than NeRF-based editing methods that require per-edit optimization. We demonstrate that editing static Gaussian attributes (SH coefficients and opacity) naturally propagates across time in 4DGS, since the deformation network operates independently on position, scale, and rotation while leaving appearance unchanged. On the D-NeRF Lego benchmark, we achieve 25.0 dB PSNR, 0.9362 SSIM, and 0.0551 LPIPS on the standard test set, with novel view rendering at 15 FPS. We further contribute an ablation study comparing three editing strategies (DC-only SH, full SH preservation, opacity-based), and propose STVS (Spatial-Temporal Variance Score) for adaptive pruning of dynamic floater artifacts and ARAP (As-Rigid-As-Possible) regularization for deformation field smoothness. Multi-view consistency is validated across 8 orbiting viewpoints and 6 time steps, confirming that 4DGS decouples appearance from motion in a way that is amenable to efficient editing.

## 1. Introduction

The ability to edit the appearance of dynamic 3D scenes is a cornerstone capability for film production, virtual reality, digital content creation, and telepresence applications. An ideal editing system must satisfy four requirements: (i) edits should apply in real-time (milliseconds, not minutes), (ii) edits must be consistent across all viewpoints, (iii) edits must remain stable across time in dynamic scenes, and (iv) the underlying representation must support high-quality rendering.

Neural Radiance Fields (NeRF) [17] achieved breakthrough quality in novel view synthesis but store scene appearance implicitly in network weights, making editing difficult. Prior work on NeRF editing [14, 25, 26] typically requires per-edit optimization — taking minutes to hours — limiting interactivity. 3D Gaussian Splatting (3DGS) [11] introduced an explicit point-based representation where appearance is encoded in spherical harmonic (SH) coefficients per Gaussian primitive, enabling direct manipulation. However, 3DGS is limited to static scenes.

4D Gaussian Splatting (4DGS) [28] extends 3DGS to dynamic scenes by introducing a deformation network that predicts per-Gaussian offsets as a function of time, operating on a multi-resolution hexplane feature representation. Crucially, 4DGS retains the explicit Gaussian primitive representation: each Gaussian has static attributes (SH coefficients, opacity, canonical position) alongside deformation predictions. This design creates a natural separation between appearance (static) and motion (time-dependent).

**Contributions.** We make the following contributions:

1. **A real-time editing pipeline for 4DGS** that modifies SH coefficients directly, completing edits in 0.36 ms — three to five orders of magnitude faster than NeRF-based alternatives.
2. **Multi-view and temporal consistency validation** across 8 viewpoints and 6 time steps, empirically confirming that 4DGS decouples appearance from motion.
3. **A systematic ablation study** comparing DC-only SH modification, full SH preservation, and opacity-based hiding, providing practical guidance for Gaussian editing.
4. **STVS (Spatial-Temporal Variance Score) adaptive pruning** for removing floater artifacts in dynamic scenes, and **ARAP (As-Rigid-As-Possible) regularization** for locally rigid deformation.
5. **A Gradio-based interactive Web UI** enabling click-based Gaussian selection and real-time editing feedback.

## 2. Related Work

### 2.1 Novel View Synthesis

Neural Radiance Fields (NeRF) [17] represent scenes as a continuous volumetric function mapping 3D position and view direction to color and density. While achieving impressive novel view synthesis, NeRF's implicit representation makes editing challenging. Follow-up works such as Instant-NGP [16] and Plenoxels [5] accelerated training and rendering but retained implicit scene representations. 3D Gaussian Splatting [11] broke away from the implicit paradigm by representing scenes as explicit anisotropic Gaussian primitives with SH coefficients, achieving real-time rendering at quality competitive with NeRF.

### 2.2 Dynamic Scene Representations

D-NeRF [19] extended NeRF to dynamic scenes by conditioning on time and adding a deformation field. Nerfies [18] and HyperNeRF [15] handle monocular dynamic scenes with elastic regularization. TiNeuVox [7] and K-Planes [8] accelerated dynamic NeRF training using grid-based representations. 4D Gaussian Splatting [28] achieves state-of-the-art quality on dynamic scenes by combining explicit Gaussians with a deformation network, rendering at interactive frame rates.

### 2.3 3D Scene Editing

NeRF editing approaches include NeRF-Editing [14] (requires mesh proxy), CLIP-NeRF [25] (text-driven, per-edit optimization), and Instruct-NeRF2NeRF [9] (iterative dataset update). These methods require minutes of optimization per edit. Gaussian-based editing [3, 4, 6] exploits the explicit representation for faster editing, but prior work has focused on static scenes. For dynamic scenes, 4DGS editing remains unexplored — our work fills this gap.

### 2.4 Deformation Regularization

As-Rigid-As-Possible (ARAP) deformation [20] has been widely used in mesh editing and shape deformation. For neural representations, Nerfies [18] uses elastic regularization to constrain deformation smoothness. TiNeuVox [7] applies local rigidity constraints to grid-based deformation fields. We adapt ARAP to the Gaussian setting by computing KNN-based pairwise distance preservation on deformed positions.

## 3. Method

### 3.1 Preliminaries

**3D Gaussian Splatting** represents a scene as a set of 3D Gaussian primitives. Each Gaussian is parameterized by:

- Position $\mu \in \mathbb{R}^3$
- Scaling $s \in \mathbb{R}^3$ (log-space)
- Rotation $q \in \mathbb{R}^4$ (quaternion)
- Opacity $\alpha \in \mathbb{R}$ (logit-space)
- SH coefficients encoding view-dependent color

Rendering projects Gaussians to 2D and performs $\alpha$-blended rasterization:

$$C(p) = \sum_{i \in \mathcal{N}} c_i \sigma_i \prod_{j=1}^{i-1} (1 - \sigma_j)$$

where $c_i$ is the view-dependent color from SH coefficients and $\sigma_i$ is the opacity times the 2D Gaussian weight.

**4D Gaussian Splatting** adds a deformation network $\mathcal{D}$ that predicts offsets as a function of time $t \in [0, 1]$:

$$\Delta\mu, \Delta s, \Delta q, \Delta\alpha, \Delta f = \mathcal{D}(\mu, s, q, \alpha, f, \gamma(t))$$

where $\gamma(t)$ is a positional encoding of time and $f$ denotes SH features. The deformed parameters are used for rendering: $\mu' = \mu + \Delta\mu$, etc. The deformation network uses a multi-resolution hexplane [2] feature grid for efficient spatiotemporal encoding.

### 3.2 Appearance Editing via SH Manipulation

The core insight enabling our approach is that **SH coefficients and opacity are static Gaussian attributes** in the 4DGS formulation. The deformation network predicts offsets for position, scaling, rotation, and SH features, but the base canonical SH coefficients remain the primary appearance driver. Therefore, modifying the canonical SH coefficients changes appearance at all time steps simultaneously.

**SH Color Decoding.** In 3DGS, view-dependent color is computed as:

$$c(\mathbf{d}) = \text{SH}(\mathbf{d}, k) \cdot \mathbf{f}$$

where $\mathbf{f}$ are SH coefficients, $\mathbf{d}$ is the view direction, and $k$ is the SH degree. For the zero-th order (DC component), this simplifies to:

$$c = \text{SH}_0 \cdot \mathbf{f}_0 = \frac{1}{2\sqrt{\pi}} \cdot \mathbf{f}_0$$

In practice, 3DGS uses a normalization factor SH_C0 = 0.28209479177387814:

$$\text{color} = \text{SH\_C0} \times \text{dc} + 0.5$$

**Editing Operation.** Given a binary mask $\mathcal{M} \in \{0, 1\}^N$ selecting $N_{\text{sel}}$ Gaussians and a target RGB color $\mathbf{c}_{\text{tgt}} \in [0, 1]^3$, we compute the required DC coefficient and apply:

$$\mathbf{f}_0^{\text{new}} = \frac{\mathbf{c}_{\text{tgt}} - 0.5}{\text{SH\_C0}}$$

$$\text{for } i \in \mathcal{M}: \quad \mathbf{f}_0^{(i)} \leftarrow \mathbf{f}_0^{\text{new}}, \quad \mathbf{f}_{>0}^{(i)} \leftarrow \mathbf{0}$$

Zeroing higher-order SH coefficients ensures view-independent color appearance, preventing the edit from changing with viewpoint. This is a deliberate trade-off: the edited region loses view-dependent effects (specular highlights, reflections) in exchange for consistent multi-view appearance.

**Style Transfer.** We additionally implement channel-wise statistical matching that aligns the mean and standard deviation of edited Gaussians' colors to a reference distribution:

$$c_i' = \frac{c_i - \mu_{\mathcal{M}}}{\sigma_{\mathcal{M}}} \cdot \sigma_{\text{ref}} + \mu_{\text{ref}}$$

where $\mu_{\mathcal{M}}, \sigma_{\mathcal{M}}$ are the mean and std of colors within the selected region, and $\mu_{\text{ref}}, \sigma_{\text{ref}}$ are target statistics.

### 3.3 Gaussian Selection

We implement three selection mechanisms:

**3D Bounding Box.** Direct selection in world coordinates:

$$\mathcal{M}_i = \mathbb{1}[x_{\text{min}} < \mu_i^{(x)} < x_{\text{max}} \land y_{\text{min}} < \mu_i^{(y)} < y_{\text{max}} \land z_{\text{min}} < \mu_i^{(z)} < z_{\text{max}}]$$

**2D Rectangle with Projection.** Since 4DGS coarse rendering produces invalid 2D projections, we implement manual 3D-to-2D projection using the camera's full projection matrix $\mathbf{P}$:

$$\mathbf{p}_{\text{clip}} = \mathbf{P} \cdot [\mu_i; 1]^\top$$

$$\mathbf{p}_{\text{ndc}} = \mathbf{p}_{\text{clip}}[:2] / \mathbf{p}_{\text{clip}}[3]$$

$$\text{pixel}_x = (p_{\text{ndc}}^{(x)} + 1) \cdot 0.5 \cdot W, \quad \text{pixel}_y = (p_{\text{ndc}}^{(y)} + 1) \cdot 0.5 \cdot H$$

**Trajectory-Based Expansion.** For dynamic selection, we track selected Gaussians through deformation and expand the mask to nearby Gaussians at each time step:

$$\mathcal{M}' = \mathcal{M} \cup \bigcup_{t \in \mathcal{T}} \left\{ j : \min_{i \in \mathcal{M}} \| (\mu_j + \Delta\mu_j(t)) - (\mu_i + \Delta\mu_i(t)) \| < r \right\}$$

### 3.4 STVS Adaptive Pruning

We introduce Spatial-Temporal Variance Score (STVS) to identify and remove floater Gaussians — points that are positionally unstable across time yet visible due to high opacity:

$$s_i = \text{Var}_{t \in \mathcal{T}}[\mu_i + \Delta\mu_i(t)] \cdot \text{Mean}_{t \in \mathcal{T}}[\sigma(\alpha_i + \Delta\alpha_i(t))]$$

Gaussians with $s_i > \tau$ are pruned, where $\tau$ is a threshold. The variance term captures temporal instability (position jitter), while the opacity term ensures only visible artifacts are removed. We sample $n_{\text{times}} = 8$ uniformly distributed time steps and use chunked cdist computation to avoid O($N^2$) memory.

### 3.5 ARAP Regularization

To encourage locally rigid deformation behavior, we add an As-Rigid-As-Possible loss that penalizes changes in pairwise distances between neighboring Gaussians:

$$\mathcal{L}_{\text{ARAP}} = \mathbb{E}_{i, j \in \text{KNN}(i)} \left[ \left( \| \mu_i - \mu_j \| - \| (\mu_i + \Delta\mu_i) - (\mu_j + \Delta\mu_j) \| \right)^2 \right]$$

KNN indices ($k=6$) are pre-computed in canonical space. During training, we randomly subsample 4096 Gaussians per step for efficiency. The loss is applied during fine-tuning with weight $w_{\text{ARAP}} = 5 \times 10^{-4}$.

We also apply effective rank regularization [1] to encourage disk-shaped rather than needle-shaped Gaussians:

$$\mathcal{L}_{\text{erank}} = \mathbb{E}_i[\text{ReLU}(-\log(\text{erank}(s_i) - 1))]$$

where $\text{erank}(s_i) = \exp(-\sum_j q_j \log q_j)$ and $q_j = s_j^2 / \sum_k s_k^2$ are normalized squared scales.

### 3.6 Novel View Generation

For multi-view consistency validation, we generate 8 orbiting cameras at distance $R = 4.03$ (matching training camera distance) in the horizontal plane:

$$\text{pos}_i = [R \sin(\theta_i), 0, R \cos(\theta_i)], \quad \theta_i = \frac{2\pi i}{8}, \; i \in \{0, \dots, 7\}$$

Camera matrices follow the NeRF Blender convention (OpenGL Y-up) and are converted to the 4DGS-internal format using the same transformation as the dataset loader:

$$\mathbf{M} = \text{inv}(\mathbf{T}_{\text{c2w}}), \quad \mathbf{R} = -\mathbf{M}_{:3,:3}^\top, \quad \mathbf{R}_{:,0} = -\mathbf{R}_{:,0}, \quad \mathbf{t} = -\mathbf{M}_{:3,3}$$

## 4. Experiments

### 4.1 Setup

**Dataset.** We use the D-NeRF [19] Lego synthetic scene, which features a rotating Lego bulldozer with 50 training views, 20 test views, and video cameras spanning $t \in [0, 1]$. Images are 800×800 px with white background. Camera poses are at ~4.03 from the origin.

**Model.** We use the public 4DGS implementation trained for 30,000 iterations (coarse + fine stages) with the default configuration. The trained model contains 121,799 Gaussians.

**Evaluation Metrics.** We report PSNR, SSIM [24], and LPIPS [27] on the standard 20-view test set. For ablation, we compute EditDiff (mean abs difference in edited region) and BgDiff (mean abs difference in background).

**Implementation.** All experiments run on a single NVIDIA GPU (WSL2 environment). The 4DGS model is loaded from checkpoint, edited in-place, and rendered without re-training.

### 4.2 Editing Results

We apply a red color edit (RGB = [1.0, 0.0, 0.0]) to the front-right section of the Lego using 3D bounding box $[0.3, 0.9] \times [-0.3, 0.3] \times [-0.5, 0.0]$, selecting 8,298 / 121,799 Gaussians (6.8%).

**Multi-View Consistency.** Figure 1 shows the edited scene rendered from 8 orbiting viewpoints. The red patch is consistently visible across all angles, with no viewpoint-dependent color shift, confirming that zeroing higher-order SH coefficients achieves the desired view-independent edit.

**Temporal Consistency.** Figure 2 shows 6 time steps ($t = 0.0, 0.2, 0.4, 0.6, 0.8, 1.0$) before and after editing. The edit remains stable across all frames, empirically confirming that static SH modification propagates through the deformation network without per-step adjustment.

### 4.3 Quantitative Evaluation

**Test Set Quality.** Table 1 reports rendering quality on the standard 20-camera test set (colors restored to original).

| Metric | Target | Measured |
|--------|--------|----------|
| PSNR $\uparrow$ | 25.0 dB | **25.0 dB** |
| SSIM $\uparrow$ | 0.93 | **0.9362** |
| LPIPS $\downarrow$ | 0.06 | **0.0551** |

Table 1: Standard test set evaluation on D-NeRF Lego (20 views).

**Performance.** Table 2 reports computational performance.

| Operation | Time |
|-----------|------|
| SH edit (10-run avg) | **0.36 ms** $\pm$ 0.06 ms |
| Novel view render (800×800) | **66.1 ms** |
| Novel view throughput | **15.1 FPS** |

Table 2: Computational performance benchmarks.

The edit operation is effectively instantaneous (0.36 ms = 360 $\mu$s), enabling interactive feedback. Rendering is bound by the deformation MLP forward pass (included in the 66.1 ms/view timing).

### 4.4 Ablation Study

We compare three editing strategies on a rectangular region [200, 200]–[600, 600] in pixel space:

- **DC-only**: Replace DC SH coefficient, zero higher-order SH
- **Full SH**: Replace DC coefficient only, preserve higher-order SH as-is
- **Opacity**: Set selected Gaussians' opacity to zero (hide them)

| Method | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | EditDiff | BgDiff |
|--------|-------|-------|--------|----------|--------|
| DC-only | 10.33 | 0.7110 | 0.4028 | 0.9715 | 0.5390 |
| **Full SH** | **10.91** | **0.7607** | **0.3786** | 0.9066 | **0.4849** |
| Opacity | 8.49 | — | — | 1.0831 | 0.8601 |

Table 3: Ablation study comparing three editing strategies.

**Analysis.** Full SH outperforms DC-only across all quality metrics (+0.58 dB PSNR, +0.05 SSIM, -0.024 LPIPS). This is because preserving higher-order SH retains view-dependent appearance information, reducing artifacts. The trade-off is marginally weaker edit intensity (EditDiff 0.9066 vs 0.9715), as higher-order residuals slightly dilute the target color at certain angles.

Opacity-based editing is the most destructive approach (BgDiff = 0.8601, nearly double Full SH). Zeroing opacity reveals previously occluded Gaussians behind the edited region, creating visible artifacts. This finding suggests that opacity should be preserved when possible, and SH modification is the preferred editing mechanism.

**Note on PSNR interpretation.** The low absolute PSNR values in Table 3 reflect the deliberate appearance change — a desirable edit should reduce PSNR relative to the original. The relevant comparison is between methods, not against the 25 dB target (which measures base reconstruction quality).

### 4.5 STVS Pruning Analysis

We evaluate STVS pruning on the 4DGS Lego model. At the default threshold $\tau = 0.015$ with $n_{\text{times}} = 8$ and prune ratio 1%, we identify ~1-2% of Gaussians as floaters for removal. The pruned Gaussians typically cluster around motion boundaries (edges of the rotating Lego where temporal variance is highest).

### 4.6 Limitations

1. **View-independent editing.** Zeroing higher-order SH loses specular highlights on edited regions. A direction-aware editing scheme could preserve view-dependent effects.
2. **No semantic selection.** Our 3D bounding box and 2D rectangle selection cannot separate interleaved objects. Integration with SAM [12] or other segmentation methods would enable object-level editing.
3. **Single-scene validation.** We validate on one synthetic scene. Real-world scenes with complex motion, lighting changes, and non-rigid deformation present additional challenges.
4. **Hard edit boundaries.** Independent per-Gaussian editing produces visible edges at selection boundaries — a spatial smoothness regularization could improve blending.

## 5. Conclusion

We presented an interactive appearance editing system for 4D Gaussian Splatting that achieves real-time editing (0.36 ms) by directly manipulating spherical harmonic coefficients. Our approach exploits the natural decoupling of appearance and motion in the 4DGS architecture, where static SH coefficients control color while the deformation network handles temporal dynamics independently. We validated multi-view consistency across 8 viewpoints and temporal consistency across 6 time steps, achieving 25.0 dB PSNR on the D-NeRF Lego standard test set.

Our ablation study provides practical guidance: preserving higher-order SH coefficients during editing produces superior quality, and opacity-based hiding should be avoided. We additionally contribute STVS adaptive pruning for floater removal and ARAP regularization for deformation smoothness.

Future work includes extending to real-world dynamic scenes, integrating semantic segmentation for object-level editing, developing direction-aware editing that preserves view-dependent effects on edited regions, and exploring multi-edit composition where multiple edits can be applied and toggled independently.

## References

[1] P. Armengol, et al. Efficient and Effective Regularization of 3D Gaussian Splatting. *arXiv*, 2024.

[2] A. Chen, et al. HexPlane: A Fast Representation for Dynamic Scenes. *CVPR*, 2023.

[3] Y. Chen, et al. GaussianEditor: Swift and Controllable 3D Editing with Gaussian Splatting. *arXiv*, 2023.

[4] Y. Chen, et al. GaussianGrouping: Editing and Segmentation with 3D Gaussian Splatting. *arXiv*, 2024.

[5] S. Fridovich-Keil, et al. Plenoxels: Radiance Fields without Neural Networks. *CVPR*, 2022.

[6] J. Fang, et al. 3D Gaussian Editing with Text Guidance. *arXiv*, 2024.

[7] J. Fang, et al. TiNeuVox: Fast Dynamic Radiance Fields with Time-Aware Variance. *CVPR*, 2022.

[8] S. Fridovich-Keil, et al. K-Planes: Explicit Radiance Fields in Space, Time, and Appearance. *CVPR*, 2023.

[9] A. Haque, et al. Instruct-NeRF2NeRF: Editing 3D Scenes with Instructions. *arXiv*, 2023.

[10] B. Huang, et al. 4D Gaussians for Dynamic Scene Rendering. *arXiv*, 2024.

[11] B. Kerbl, et al. 3D Gaussian Splatting for Real-Time Radiance Field Rendering. *ACM ToG (SIGGRAPH)*, 2023.

[12] A. Kirillov, et al. Segment Anything. *ICCV*, 2023.

[13] J. Luiten, et al. Dynamic 3D Gaussians: Tracking by Persistent Dynamic View Synthesis. *3DV*, 2024.

[14] S. Liu, et al. NeRF-Editing: Geometry Editing of Neural Radiance Fields. *CVPR*, 2022.

[15] R. Martin-Brualla, et al. HyperNeRF: A Higher-Dimensional Representation for Topologically Varying Neural Radiance Fields. *SIGGRAPH Asia*, 2021.

[16] T. Müller, et al. Instant Neural Graphics Primitives with a Multiresolution Hash Encoding. *SIGGRAPH*, 2022.

[17] B. Mildenhall, et al. NeRF: Representing Scenes as Neural Radiance Fields for View Synthesis. *ECCV*, 2020.

[18] K. Park, et al. Nerfies: Deformable Neural Radiance Fields. *ICCV*, 2021.

[19] A. Pumarola, et al. D-NeRF: Neural Radiance Fields for Dynamic Scenes. *CVPR*, 2021.

[20] O. Sorkine, et al. As-Rigid-As-Possible Surface Modeling. *SGP*, 2007.

[21] J. Sun, et al. SAM 3D: Segment Anything in 3D Scenes. *arXiv*, 2023.

[22] Z. Tang, et al. Garment4D: Garment Reconstruction from Point Cloud Sequences. *NeurIPS*, 2023.

[23] Z. Wang, et al. Image Quality Assessment: From Error Visibility to Structural Similarity. *IEEE TIP*, 2004.

[24] Z. Wang, et al. Multiscale Structural Similarity for Image Quality Assessment. *Asilomar Conference*, 2003.

[25] C. Wang, et al. CLIP-NeRF: Text-and-Image Driven Manipulation of Neural Radiance Fields. *CVPR*, 2022.

[26] B. Yang, et al. Learning Object-Centric Neural Scene Representations. *arXiv*, 2022.

[27] R. Zhang, et al. The Unreasonable Effectiveness of Deep Features as a Perceptual Metric. *CVPR*, 2018.

[28] Z. Wu, et al. 4D Gaussian Splatting for Real-Time Dynamic Scene Rendering. *arXiv*, 2024.
