"""
合并所有关键帧为统一数据集，给每帧加上 time 标签。
"""
import json, shutil, os, sys
from pathlib import Path

def merge(input_base: str, output_dir: str):
    input_base = Path(input_base)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "images").mkdir(exist_ok=True)

    n_kf = len(list(input_base.glob("kf_*")))
    all_frames = []
    cam_angle_x = None

    for ki in range(n_kf):
        kf_dir = input_base / f"kf_{ki:02d}"
        tf_path = kf_dir / "transforms_train.json"
        if not tf_path.exists():
            print(f"跳过 {kf_dir}")
            continue

        with open(tf_path) as f:
            meta = json.load(f)
        if cam_angle_x is None:
            cam_angle_x = meta.get("camera_angle_x", 0.6911)

        t_val = round(ki / (n_kf - 1), 2) if n_kf > 1 else 0.0

        for fr in meta["frames"]:
            src_img = kf_dir / (fr["file_path"] + ".png")
            if not src_img.exists():
                # 可能已经是全路径
                src_img = Path(fr["file_path"])
                if not src_img.exists():
                    print(f"  警告: 找不到 {src_img}")
                    continue

            new_name = f"kf{ki:02d}_{src_img.stem}.png"
            dst_img = output_dir / "images" / new_name
            shutil.copy2(src_img, dst_img)

            new_frame = {
                **fr,
                "file_path": f"./images/{Path(new_name).stem}",
                "time": t_val,
            }
            all_frames.append(new_frame)

        print(f"  kf_{ki:02d} (t={t_val}): {len(meta['frames'])} frames")

    merged = {
        "camera_angle_x": cam_angle_x,
        "frames": all_frames,
    }

    with open(output_dir / "transforms_train.json", "w") as f:
        json.dump(merged, f, indent=2)
    with open(output_dir / "transforms_test.json", "w") as f:
        json.dump(merged, f, indent=2)

    print(f"\n合并完成: {len(all_frames)} 帧 → {output_dir}")
    return str(output_dir)

if __name__ == "__main__":
    merge(
        input_base=sys.argv[1] if len(sys.argv) > 1 else "/root/w/3dgs_edit/data/lego_kf",
        output_dir=sys.argv[2] if len(sys.argv) > 2 else "/root/w/3dgs_edit/data/lego_unified",
    )
