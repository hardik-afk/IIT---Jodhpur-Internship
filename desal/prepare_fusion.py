"""Build a basic pixel-level early-fusion dataset from the rgb/ and thermal/ folders made by prepare.

  python prepare_fusion.py --data prepared_csv

Each fused image has three channels: red, green and thermal (thermal replaces blue).
Labels are copied from the RGB dataset (RGB and thermal share the same boxes).
Writes <data>/fused/ and <data>/fused.yaml, so training works like the other modes:
  python run_config.py configs/fused.yaml
"""
import argparse, shutil
from pathlib import Path
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    a = ap.parse_args()
    rgb_root, th_root, out = a.data / "rgb", a.data / "thermal", a.data / "fused"
    for p in (rgb_root, th_root, a.data / "rgb.yaml"):
        if not p.exists():
            raise SystemExit(f"Not found: {p}. Run prepare first.")
    if out.exists():
        shutil.rmtree(out)
    total, resized, missing = 0, 0, []
    for sp_dir in sorted((rgb_root / "images").iterdir()):
        sp = sp_dir.name
        (out / "images" / sp).mkdir(parents=True)
        (out / "labels" / sp).mkdir(parents=True)
        n = 0
        for rgb_path in sorted(sp_dir.iterdir()):
            th_path = th_root / "images" / sp / (rgb_path.stem + ".png")
            if not th_path.is_file():
                missing.append(rgb_path.name)
                continue
            rgb = np.array(Image.open(rgb_path).convert("RGB"))
            th = Image.open(th_path).convert("L")
            if th.size != (rgb.shape[1], rgb.shape[0]):
                th = th.resize((rgb.shape[1], rgb.shape[0]), Image.BILINEAR)
                resized += 1
            fused = np.stack([rgb[..., 0], rgb[..., 1], np.array(th)], axis=-1)
            Image.fromarray(fused).save(out / "images" / sp / (rgb_path.stem + ".png"))
            lab = rgb_root / "labels" / sp / (rgb_path.stem + ".txt")
            shutil.copy2(lab, out / "labels" / sp / lab.name)
            n += 1
        total += n
        print(f"  {sp:5s} {n} fused images")
    lines = (a.data / "rgb.yaml").read_text().splitlines()
    lines = [f'path: "{out.resolve().as_posix()}"' if l.startswith("path:") else l for l in lines]
    (a.data / "fused.yaml").write_text("\n".join(lines) + "\n")
    print(f"Fused dataset written to {out.resolve()} ({total} images)")
    if resized:
        print(f"  thermal resized to match RGB size for {resized} images")
    if missing:
        print(f"  WARNING: no thermal image for {len(missing)} RGB images (first: {missing[:3]})")


if __name__ == "__main__":
    main()
