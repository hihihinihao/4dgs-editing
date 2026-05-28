"""Concatenate keyframe renders into pseudo-dynamic video(s)"""
import os, subprocess, glob

render_root = "/root/w/3dgs_edit/output/lego_kf_render"
video_root = os.path.join(render_root, "videos")
os.makedirs(video_root, exist_ok=True)

# ── 1. Per-keyframe flyaround videos ──
for ki in range(6):
    kf_name = f"kf_{ki:02d}"
    render_dir = os.path.join(render_root, kf_name, "render")
    images = sorted(glob.glob(os.path.join(render_dir, "*.png")))
    if not images:
        print(f"  {kf_name}: no renders found, skipping")
        continue

    list_file = os.path.join(render_root, kf_name, "filelist.txt")
    with open(list_file, "w") as f:
        for im in images:
            f.write(f"file '{im}'\nduration 0.5\n")
    out_path = os.path.join(video_root, f"{kf_name}.mp4")

    result = subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0",
        "-i", list_file,
        "-vf", "scale=800:800:force_original_aspect_ratio=decrease,pad=800:800:(ow-iw)/2:(oh-ih)/2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p",
        out_path
    ], capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  {kf_name}: ffmpeg error: {result.stderr.strip()}")
    print(f"  {kf_name}: {len(images)} frames -> {out_path}")

# ── 2. Full temporal sequence: same-camera across all 6 keyframes ──
print("\n--- 制作全时序视频 ---")
all_frames = []
for ki in range(6):
    kf_name = f"kf_{ki:02d}"
    render_dir = os.path.join(render_root, kf_name, "render")
    for im in sorted(glob.glob(os.path.join(render_dir, "*.png"))):
        base = os.path.splitext(os.path.basename(im))[0]
        all_frames.append((base, ki, im))

all_frames.sort(key=lambda x: (x[0], x[1]))

list_file = os.path.join(video_root, "full_sequence.txt")
with open(list_file, "w") as f:
    for _, _, path in all_frames:
        f.write(f"file '{path}'\nduration 0.3\n")

out_path = os.path.join(video_root, "full_sequence.mp4")
result = subprocess.run([
    "ffmpeg", "-y", "-f", "concat", "-safe", "0",
    "-i", list_file,
    "-vf", "scale=800:800:force_original_aspect_ratio=decrease,pad=800:800:(ow-iw)/2:(oh-ih)/2",
    "-c:v", "libx264", "-pix_fmt", "yuv420p",
    out_path
], capture_output=True, text=True)
if result.returncode != 0:
    print(f"  full: ffmpeg error: {result.stderr.strip()}")
print(f"  全时序: {len(all_frames)} frames -> {out_path}")

print("\n完成!")
