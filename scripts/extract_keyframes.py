"""
extract_keyframes.py — 从 D-NeRF 数据集中提取关键帧
改进版：支持 --all_cameras 模式，让每个关键帧包含全部相机视角
"""
import json, shutil, argparse
from pathlib import Path
import numpy as np

def extract_keyframes(input_dir, output_dir, n_keyframes=6, tolerance=0.05, all_cameras=False):
    input_dir  = Path(input_dir)
    output_dir = Path(output_dir)

    with open(input_dir / "transforms_train.json") as f:
        meta = json.load(f)

    frames = meta["frames"]
    times  = [fr.get("time", 0.0) for fr in frames]
    t_min, t_max = min(times), max(times)

    kf_times = np.linspace(t_min, t_max, n_keyframes)
    print(f"关键帧时间点: {kf_times.tolist()}")
    print(f"总帧数: {len(frames)}")

    # 检查原始数据的时间-相机分布
    unique_times = sorted(set(round(t, 4) for t in times))
    unique_poses = len(set(str(fr["transform_matrix"]) for fr in frames))
    print(f"唯一时间值: {len(unique_times)}")
    print(f"唯一相机位姿: {unique_poses}")

    for ki, kf_t in enumerate(kf_times):
        if all_cameras:
            # 模式 A: 全部相机 — 所有帧都分配给每个关键帧
            indices = list(range(len(frames)))
            print(f"  kf_{ki:02d} (t={kf_t:.2f}): ALL_CAMERAS 模式 -> {len(indices)} 帧")
        else:
            # 模式 B: 时间容差 — 只选时间相近的帧
            dists   = [abs(t - kf_t) for t in times]
            indices = [i for i, d in enumerate(dists) if d < tolerance]
            if not indices:
                indices = [int(np.argmin(dists))]
            print(f"  kf_{ki:02d} (t={kf_t:.2f}): tolerance={tolerance} -> {len(indices)} 帧")

        kf_dir = output_dir / f"kf_{ki:02d}"
        kf_dir.mkdir(parents=True, exist_ok=True)
        (kf_dir / "images").mkdir(exist_ok=True)

        kf_frames = []
        for idx in indices:
            fr = frames[idx]
            src_img = input_dir / (fr["file_path"] + ".png")
            if not src_img.exists():
                src_img = input_dir / fr["file_path"]
            if src_img.exists():
                dst_img = kf_dir / "images" / src_img.name
                if not dst_img.exists():
                    shutil.copy2(src_img, dst_img)

                kf_frames.append({
                    **fr,
                    "file_path": f"./images/{src_img.stem}",
                    "time": kf_t      # 统一设为该关键帧的目标时间
                })

        kf_meta = {
            "camera_angle_x": meta.get("camera_angle_x", 0.6911),
            "frames": kf_frames
        }
        with open(kf_dir / "transforms_train.json", "w") as f:
            json.dump(kf_meta, f, indent=2)
        with open(kf_dir / "transforms_test.json", "w") as f:
            json.dump(kf_meta, f, indent=2)

        print(f"  -> {kf_dir}: {len(kf_frames)} 帧")

    print(f"\n✓ 提取完成: {output_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",       required=True)
    ap.add_argument("--output",      required=True)
    ap.add_argument("--n_keyframes", type=int,   default=6)
    ap.add_argument("--tolerance",   type=float,  default=0.05)
    ap.add_argument("--all_cameras", action="store_true")
    args = ap.parse_args()
    extract_keyframes(args.input, args.output, args.n_keyframes, args.tolerance, args.all_cameras)
