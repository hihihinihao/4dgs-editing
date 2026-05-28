from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE
import os

prs = Presentation()
prs.slide_width = Inches(13.333)
prs.slide_height = Inches(7.5)

# ─── color palette ───
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
DARK = RGBColor(0x1D, 0x1D, 0x1F)
BLUE = RGBColor(0x25, 0x63, 0xEB)
LIGHT_BG = RGBColor(0xF5, 0xF5, 0xF7)
GRAY = RGBColor(0x86, 0x86, 0x8B)
GREEN = RGBColor(0x05, 0x96, 0x69)
RED_ACC = RGBColor(0xC6, 0x28, 0x28)

IMG_DIR = "D:/100-Study/110-materials/116-year3semester2/3D/project"

def add_bg(slide, color=WHITE):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color

def add_shape_bg(slide, left, top, width, height, color):
    shape = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, left, top, width, height)
    shape.fill.solid()
    shape.fill.fore_color.rgb = color
    shape.line.fill.background()
    return shape

def add_text_box(slide, left, top, width, height, text, font_size=18, bold=False, color=DARK, align=PP_ALIGN.LEFT, font_name="Calibri"):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(font_size)
    p.font.bold = bold
    p.font.color.rgb = color
    p.font.name = font_name
    p.alignment = align
    return txBox

def add_bullet_text(slide, left, top, width, height, items, font_size=16, color=DARK, spacing=Pt(8)):
    txBox = slide.shapes.add_textbox(left, top, width, height)
    tf = txBox.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        if i == 0:
            p = tf.paragraphs[0]
        else:
            p = tf.add_paragraph()
        p.text = item
        p.font.size = Pt(font_size)
        p.font.color.rgb = color
        p.font.name = "Calibri"
        p.space_after = spacing
        p.level = 0
    return txBox

def add_image(slide, path, left, top, width=None, height=None):
    full = os.path.join(IMG_DIR, path) if not os.path.isabs(path) else path
    if os.path.exists(full):
        if width and height:
            slide.shapes.add_picture(full, left, top, width, height)
        elif width:
            slide.shapes.add_picture(full, left, top, width=width)
        elif height:
            slide.shapes.add_picture(full, left, top, height=height)
        else:
            slide.shapes.add_picture(full, left, top)
    else:
        add_text_box(slide, left, top, Inches(4), Inches(0.5), f"[Image: {path}]", font_size=12, color=GRAY)

# ════════════════════════════════════════════════
# Slide 1: Title
# ════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])  # blank
add_bg(slide, LIGHT_BG)
add_shape_bg(slide, Inches(0), Inches(0), Inches(13.333), Inches(3.2), BLUE)
add_text_box(slide, Inches(1), Inches(0.8), Inches(11), Inches(1.2),
    "Interactive Appearance Editing for 4D Gaussian Splatting",
    font_size=38, bold=True, color=WHITE)
add_text_box(slide, Inches(1), Inches(2.1), Inches(11), Inches(0.6),
    "Real-Time Color Editing of Dynamic 3D Scenes via SH Coefficient Manipulation",
    font_size=20, color=RGBColor(0xDB, 0xE4, 0xFF))
add_text_box(slide, Inches(1), Inches(3.8), Inches(11), Inches(0.5),
    "Su Haizhou  |  2330026138@mail.bnbu.edu.cn",
    font_size=18, color=GRAY)
add_text_box(slide, Inches(1), Inches(4.4), Inches(11), Inches(0.5),
    "BNU-Baptist University College, Beijing Normal University",
    font_size=14, color=GRAY)

# ════════════════════════════════════════════════
# Slide 2: Problem & Motivation
# ════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_shape_bg(slide, Inches(0), Inches(0), Inches(0.3), Inches(7.5), BLUE)
add_text_box(slide, Inches(0.8), Inches(0.4), Inches(12), Inches(0.7),
    "Problem & Motivation", font_size=32, bold=True, color=DARK)

add_text_box(slide, Inches(0.8), Inches(1.3), Inches(5.5), Inches(0.4),
    "Why edit dynamic 3D scenes?", font_size=20, bold=True, color=BLUE)
add_bullet_text(slide, Inches(0.8), Inches(1.8), Inches(5.5), Inches(2.5), [
    "• Film post-production & VR content creation",
    "• Digital twins & telepresence applications",
    "• Real-time feedback essential for creative workflows",
], font_size=16)

add_text_box(slide, Inches(0.8), Inches(4.2), Inches(5.5), Inches(0.4),
    "Four requirements for an ideal system:", font_size=20, bold=True, color=BLUE)
add_bullet_text(slide, Inches(0.8), Inches(4.7), Inches(5.5), Inches(2.5), [
    "(i) Real-time editing (ms, not minutes)",
    "(ii) Multi-view consistency",
    "(iii) Temporal stability in dynamic scenes",
    "(iv) High-quality rendering",
], font_size=16)

# Right column: gap analysis
add_shape_bg(slide, Inches(7.0), Inches(1.3), Inches(5.8), Inches(5.5), LIGHT_BG)
add_text_box(slide, Inches(7.3), Inches(1.5), Inches(5.2), Inches(0.4),
    "The Gap", font_size=20, bold=True, color=RED_ACC)
add_text_box(slide, Inches(7.3), Inches(2.2), Inches(5.2), Inches(4.5),
    "NeRF: high quality, but implicit → minutes per edit"
    "\n\n3DGS: explicit, fast render, but static only"
    "\n\n4DGS: dynamic + explicit, but editing unexplored",
    font_size=16, color=DARK)
add_text_box(slide, Inches(7.3), Inches(5.5), Inches(5.2), Inches(0.8),
    "Our goal: Real-time editing for 4DGS\nby exploiting static SH attributes",
    font_size=18, bold=True, color=BLUE)

# ════════════════════════════════════════════════
# Slide 3: Background — 3DGS → 4DGS
# ════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_shape_bg(slide, Inches(0), Inches(0), Inches(0.3), Inches(7.5), BLUE)
add_text_box(slide, Inches(0.8), Inches(0.4), Inches(12), Inches(0.7),
    "Background: 3DGS → 4DGS", font_size=32, bold=True, color=DARK)

# 3DGS box
add_shape_bg(slide, Inches(0.8), Inches(1.4), Inches(5.5), Inches(2.6), LIGHT_BG)
add_text_box(slide, Inches(1.1), Inches(1.6), Inches(5), Inches(0.4),
    "3D Gaussian Splatting (Static)", font_size=18, bold=True, color=BLUE)
add_bullet_text(slide, Inches(1.1), Inches(2.1), Inches(5), Inches(1.8), [
    "• Scene = set of 3D Gaussian primitives",
    "• Each Gaussian: position μ, SH coefficients f, opacity α",
    "• Rendering: α-blended rasterization",
    "• Explicit → direct primitive manipulation possible",
], font_size=14, spacing=Pt(4))

# Arrow
add_text_box(slide, Inches(6.4), Inches(2.2), Inches(0.8), Inches(0.5),
    "→", font_size=36, bold=True, color=BLUE, align=PP_ALIGN.CENTER)

# 4DGS box
add_shape_bg(slide, Inches(7.2), Inches(1.4), Inches(5.5), Inches(2.6), LIGHT_BG)
add_text_box(slide, Inches(7.5), Inches(1.6), Inches(5), Inches(0.4),
    "4D Gaussian Splatting (Dynamic)", font_size=18, bold=True, color=BLUE)
add_bullet_text(slide, Inches(7.5), Inches(2.1), Inches(5), Inches(1.8), [
    "• Adds deformation network D(t)",
    "• Predicts offsets: Δμ, Δs, Δq, Δα, Δf",
    "• SH coefficients f are CANONICAL (static)",
    "• Deformation network does NOT alter base color",
], font_size=14, spacing=Pt(4))

# Key insight callout
add_shape_bg(slide, Inches(0.8), Inches(4.5), Inches(11.9), Inches(2.5), RGBColor(0xEB, 0xF5, 0xEB))
add_text_box(slide, Inches(1.2), Inches(4.7), Inches(11), Inches(0.4),
    "✨ Key Insight: Appearance (SH) is decoupled from Motion (deformation)",
    font_size=20, bold=True, color=GREEN)
add_text_box(slide, Inches(1.2), Inches(5.3), Inches(11), Inches(1.5),
    "Editing SH coefficients changes color at ALL time steps simultaneously.\n"
    "No per-frame adjustment needed — edit once, propagate automatically.",
    font_size=16, color=DARK)

# ════════════════════════════════════════════════
# Slide 4: Method — Editing Pipeline
# ════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_shape_bg(slide, Inches(0), Inches(0), Inches(0.3), Inches(7.5), BLUE)
add_text_box(slide, Inches(0.8), Inches(0.4), Inches(12), Inches(0.7),
    "Method: SH Editing Pipeline", font_size=32, bold=True, color=DARK)

# Pipeline steps
steps = [
    ("1. Selection", "3D bbox / 2D rect / trajectory", BLUE),
    ("2. SH Editing", "f₀ = (c_tgt - 0.5) / SH_C0\nHigher SH → zero", GREEN),
    ("3. Instant Apply", "0.16 ms · tensor scatter (matches static 3DGS)\nNo optimization needed", RGBColor(0x7C, 0x3A, 0xED)),
]
for i, (title, desc, color) in enumerate(steps):
    x = Inches(0.8 + i * 4.2)
    add_shape_bg(slide, x, Inches(1.4), Inches(3.8), Inches(2.2), LIGHT_BG)
    add_shape_bg(slide, x, Inches(1.4), Inches(3.8), Inches(0.5), color)
    add_text_box(slide, Inches(x/914400 + 0.2), Inches(1.6), Inches(3.4), Inches(0.4),
        title, font_size=18, bold=True, color=WHITE)
    add_text_box(slide, Inches(x/914400 + 0.2), Inches(2.2), Inches(3.4), Inches(1.2),
        desc, font_size=15, color=DARK)

# Arrow between steps
for i in range(2):
    add_text_box(slide, Inches(4.75 + i * 4.2), Inches(2.0), Inches(0.5), Inches(0.5),
        "→", font_size=28, bold=True, color=GRAY, align=PP_ALIGN.CENTER)

# Selection methods detail
add_text_box(slide, Inches(0.8), Inches(4.0), Inches(12), Inches(0.4),
    "Selection Methods", font_size=20, bold=True, color=BLUE)
add_bullet_text(slide, Inches(0.8), Inches(4.5), Inches(3.8), Inches(2.5), [
    "• 3D bounding box in world coords",
    "  [xmin,xmax]×[ymin,ymax]×[zmin,zmax]",
    "• Used for main experiment:",
    "  [0.3,0.9]×[-0.3,0.3]×[-0.5,0.0]",
], font_size=14, spacing=Pt(4))

add_bullet_text(slide, Inches(5.0), Inches(4.5), Inches(3.8), Inches(2.5), [
    "• 2D rectangle with manual projection",
    "  (coarse mode: viewspace_points = 0)",
    "• Uses full projection matrix P",
    "  p_clip = P · [μ; 1]",
], font_size=14, spacing=Pt(4))

add_bullet_text(slide, Inches(9.2), Inches(4.5), Inches(3.8), Inches(2.5), [
    "• Trajectory-based expansion",
    "  for moving objects",
    "• Chunked cdist avoids O(N²)",
    "  memory for 121K Gaussians",
], font_size=14, spacing=Pt(4))

# ════════════════════════════════════════════════
# Slide 5: Results — Multi-view + Temporal
# ════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_shape_bg(slide, Inches(0), Inches(0), Inches(0.3), Inches(7.5), BLUE)
add_text_box(slide, Inches(0.8), Inches(0.3), Inches(12), Inches(0.6),
    "Results: Multi-View & Temporal Consistency", font_size=32, bold=True, color=DARK)

# Multi-view image
add_image(slide, "images/grid_edited_2x4_sm.png", Inches(0.8), Inches(1.0), width=Inches(8.0))
add_text_box(slide, Inches(0.8), Inches(5.0), Inches(8.0), Inches(0.4),
    "Lego: 8 orbiting viewpoints (t=0.4, R=4.03)", font_size=12, color=GRAY, align=PP_ALIGN.CENTER)

# Right side: multi-scene validation
add_shape_bg(slide, Inches(9.2), Inches(1.0), Inches(3.8), Inches(4.0), LIGHT_BG)
add_text_box(slide, Inches(9.5), Inches(1.2), Inches(3.2), Inches(0.4),
    "Multi-Scene Validation", font_size=16, bold=True, color=BLUE)
add_bullet_text(slide, Inches(9.5), Inches(1.7), Inches(3.2), Inches(3.2), [
    "Lego (rigid rotation)",
    "  ✓ Rigid rotation",
    "Hook (rope deform)",
    "  ✓ Non-rigid deformation",
    "Standup (articulated)",
    "  ✓ Articulated motion",
    "Jumping Jacks (fast limbs)",
    "  ✓ Fast period motion",
], font_size=13, spacing=Pt(2))

add_text_box(slide, Inches(0.8), Inches(5.5), Inches(5.5), Inches(0.8),
    "✅ Edit visible in ALL 8 views — positionally stable, color-consistent, no viewpoint-dependent shift",
    font_size=14, bold=True, color=GREEN)

add_text_box(slide, Inches(0.8), Inches(6.2), Inches(11.7), Inches(0.8),
    "✅ Temporal consistency across all 4 scenes — edit propagates automatically through deformation network"
    "\n   → Decoupling of SH (appearance) from deformation (motion) is a GENERAL property of 4DGS",
    font_size=14, bold=True, color=GREEN)

# ════════════════════════════════════════════════
# Slide 6: Results — Quantitative
# ════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_shape_bg(slide, Inches(0), Inches(0), Inches(0.3), Inches(7.5), BLUE)
add_text_box(slide, Inches(0.8), Inches(0.4), Inches(12), Inches(0.7),
    "Results: Quantitative Evaluation", font_size=32, bold=True, color=DARK)

# Multi-scene table
add_shape_bg(slide, Inches(0.8), Inches(1.2), Inches(7.5), Inches(2.6), LIGHT_BG)
add_text_box(slide, Inches(1.1), Inches(1.4), Inches(7), Inches(0.4),
    "Multi-Scene Test Set Quality (4 D-NeRF scenes)", font_size=16, bold=True, color=DARK)
add_text_box(slide, Inches(1.1), Inches(1.9), Inches(7), Inches(1.8),
    "Lego:         PSNR 25.0  |  SSIM 0.9362  |  LPIPS 0.0551  |  121.8K Gaussians\n"
    "Hook:         29.9 dB    |  0.9696        |  0.0340        |  34.0K Gaussians\n"
    "Standup:      35.4 dB    |  0.9855        |  0.0190        |  23.3K Gaussians\n"
    "Jumping Jacks: 33.5 dB   |  0.9818        |  0.0255        |  24.9K Gaussians\n\n"
    "→ Consistent reconstruction quality across diverse motion types",
    font_size=14, color=DARK)

# Performance table
add_shape_bg(slide, Inches(8.8), Inches(1.2), Inches(4.0), Inches(2.6), LIGHT_BG)
add_text_box(slide, Inches(9.1), Inches(1.4), Inches(3.4), Inches(0.4),
    "Performance (Lego)", font_size=16, bold=True, color=DARK)
add_text_box(slide, Inches(9.1), Inches(1.9), Inches(3.4), Inches(1.8),
    "Edit time:    0.16 ms ± 0.03 (4DGS)\n"
    "Render/view:  66.1 ms\n"
    "Throughput:   15.1 FPS\n\n"
    "NeRF editing: ~minutes (10⁵×)\n"
    "GaussEdit:    ~0.16 ms (same HW)  ← Static 3DGS baseline",
    font_size=13, color=DARK)

# Ablation
add_shape_bg(slide, Inches(0.8), Inches(4.2), Inches(11.9), Inches(3.0), LIGHT_BG)
add_text_box(slide, Inches(1.1), Inches(4.4), Inches(11.3), Inches(0.4),
    "Ablation Study: Editing Strategies (Lego)", font_size=18, bold=True, color=DARK)

add_text_box(slide, Inches(1.1), Inches(5.0), Inches(11.3), Inches(2.0),
    "Full SH (preserve higher-order SH):   Best quality  |  Bg-PSNR 12.49  |  Bg-SSIM 0.8928  ✅\n"
    "DC-only (zero higher SH):            Good baseline  |  Bg-PSNR 11.80  |  Bg-SSIM 0.8704\n"
    "Opacity (hide Gaussians):            Destructive    |  Bg-PSNR 9.23   |  ---  ❌\n\n"
    "→ Full SH recommended: preserves view-dependent details, lower background leakage\n"
    "→ Ablation pattern holds across all 4 scenes (Full SH > DC-only > Opacity)",
    font_size=14, color=DARK)

# ════════════════════════════════════════════════
# Slide 7: STVS + ARAP
# ════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, WHITE)
add_shape_bg(slide, Inches(0), Inches(0), Inches(0.3), Inches(7.5), BLUE)
add_text_box(slide, Inches(0.8), Inches(0.4), Inches(12), Inches(0.7),
    "Novel Contributions: STVS & ARAP", font_size=32, bold=True, color=DARK)

# STVS
add_shape_bg(slide, Inches(0.8), Inches(1.3), Inches(5.8), Inches(2.8), LIGHT_BG)
add_text_box(slide, Inches(1.1), Inches(1.5), Inches(5.2), Inches(0.4),
    "STVS: Spatial-Temporal Variance Score", font_size=18, bold=True, color=GREEN)
add_text_box(slide, Inches(1.1), Inches(2.0), Inches(5.2), Inches(1.8),
    "sᵢ = Var[μ + Δμ(t)] · Mean[σ(α + Δα(t))]\n\n"
    "• Identifies floater Gaussians at motion boundaries\n"
    "• Pruned ~1-2% of Gaussians (τ = 0.015)\n"
    "• Pruned score: 0.027 vs retained: 0.003 (9× higher)\n"
    "• Confirms targeting temporally unstable regions",
    font_size=14, color=DARK)

# ARAP
add_shape_bg(slide, Inches(7.0), Inches(1.3), Inches(5.8), Inches(2.8), LIGHT_BG)
add_text_box(slide, Inches(7.3), Inches(1.5), Inches(5.2), Inches(0.4),
    "ARAP: As-Rigid-As-Possible Regularization", font_size=18, bold=True, color=BLUE)
add_text_box(slide, Inches(7.3), Inches(2.0), Inches(5.2), Inches(1.8),
    "ℒ = E[||μᵢ - μⱼ|| - ||μ'ᵢ - μ'ⱼ||]²\n\n"
    "• KNN (k=6) pairwise distance preservation (proposed)\n"
    "• Baseline edge-length change: 0.0139 (no ARAP training)\n"
    "• Weight: w = 5 × 10⁻⁴, subsample: 4096 pts\n"
    "• Training integration needs dynamic-Gaussian KNN rebuild",
    font_size=14, color=DARK)

# Limitations
add_shape_bg(slide, Inches(0.8), Inches(4.5), Inches(11.9), Inches(2.6), RGBColor(0xFF, 0xF3, 0xE0))
add_text_box(slide, Inches(1.1), Inches(4.7), Inches(11.3), Inches(0.4),
    "Limitations & Future Work", font_size=18, bold=True, color=RED_ACC)
add_text_box(slide, Inches(1.1), Inches(5.2), Inches(11.3), Inches(1.8),
    "• View-independent editing (loses specular highlights) → direction-aware SH modulation\n"
    "• No semantic selection → integrate SAM for object-level segmentation\n"
    "• Synthetic-only validation → real-world dynamic scenes (DyNeRF, Nerfies)\n"
    "• Hard edit boundaries → spatial smoothness regularization\n"
    "• Multi-edit composition → layer-based editing analogous to 2D tools",
    font_size=14, color=DARK)

# ════════════════════════════════════════════════
# Slide 8: Conclusion
# ════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, LIGHT_BG)
add_shape_bg(slide, Inches(0), Inches(0), Inches(13.333), Inches(2.0), DARK)
add_text_box(slide, Inches(1), Inches(0.5), Inches(11), Inches(1.0),
    "Conclusion", font_size=36, bold=True, color=WHITE)

add_shape_bg(slide, Inches(0.8), Inches(2.5), Inches(5.8), Inches(4.5), WHITE)
add_text_box(slide, Inches(1.1), Inches(2.7), Inches(5.2), Inches(0.4),
    "What We Achieved", font_size=20, bold=True, color=GREEN)
add_text_box(slide, Inches(1.1), Inches(3.3), Inches(5.2), Inches(3.5),
    "✅ Real-time 4DGS editing at 0.16 ms (matches static 3DGS)\n"
    "   (105× faster than NeRF editing)\n\n"
    "✅ Validated on 4 D-NeRF scenes (Lego,\n"
    "   Hook, Standup, Jumping Jacks)\n\n"
    "✅ Multi-view & temporal consistency\n\n"
    "✅ 25.0 dB PSNR, 0.936 SSIM, 0.055 LPIPS\n\n"
    "✅ Ablation study with actionable insights\n\n"
    "✅ STVS pruning & proposed ARAP regularization",
    font_size=15, color=DARK)

add_shape_bg(slide, Inches(7.0), Inches(2.5), Inches(5.8), Inches(4.5), WHITE)
add_text_box(slide, Inches(7.3), Inches(2.7), Inches(5.2), Inches(0.4),
    "Key Takeaways", font_size=20, bold=True, color=BLUE)
add_text_box(slide, Inches(7.3), Inches(3.3), Inches(5.2), Inches(3.5),
    "1. 4DGS decouples appearance from motion\n"
    "   → SH edits propagate across time automatically\n\n"
    "2. Explicit Gaussian representation\n"
    "   → direct tensor manipulation, no optimization\n\n"
    "3. Full SH preservation > DC-only > Opacity\n"
    "   → retain higher-order SH for quality\n\n"
    "4. Dynamic scene editing is practical NOW\n"
    "   → 0.16 ms editing (as fast as static 3DGS) + 15 FPS rendering",
    font_size=15, color=DARK)

# ════════════════════════════════════════════════
# Slide 9: Thank You
# ════════════════════════════════════════════════
slide = prs.slides.add_slide(prs.slide_layouts[6])
add_bg(slide, DARK)
add_text_box(slide, Inches(1), Inches(2.5), Inches(11), Inches(1.0),
    "Thank You!", font_size=48, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
add_text_box(slide, Inches(1), Inches(3.8), Inches(11), Inches(0.8),
    "Questions?",
    font_size=28, color=RGBColor(0xDB, 0xE4, 0xFF), align=PP_ALIGN.CENTER)
add_text_box(slide, Inches(1), Inches(5.2), Inches(11), Inches(0.5),
    "Su Haizhou  ·  2330026138@mail.bnbu.edu.cn",
    font_size=18, color=GRAY, align=PP_ALIGN.CENTER)

# ─── save ───
out = os.path.join(IMG_DIR, "presentation.pptx")
prs.save(out)
print(f"Saved: {out}")
print(f"Slides: {len(prs.slides)}")
