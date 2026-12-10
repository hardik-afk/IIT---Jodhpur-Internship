"""View samples from the shortlisted datasets (pip install numpy pillow matplotlib).
M3T:    python desal_viewer.py --images M3T2/images/train --thermal M3T2/ir/train --labels M3T2/labels/train
BFDD:   python desal_viewer.py --images <RGB folder> --thermal <IR folder>
Others: python desal_viewer.py --images <image folder>
"""
import argparse, random
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
M3T_NAMES = ["Crack", "Paint peeling", "Efflorescence", "Window", "AC unit",
             "Vent", "Delamination", "Water seepage"]

def index(folder):
    return {p.relative_to(folder).with_suffix("").as_posix(): p
            for p in sorted(Path(folder).rglob("*")) if p.suffix.lower() in EXTS}

def load_thermal(path):
    a = np.array(Image.open(path)).astype(float)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    valid = a[np.isfinite(a)]
    if path.suffix.lower() in {".tif", ".tiff"}:
        valid = valid[valid >= 200]   # M3T: skip low border fill when scaling
    lo, hi = np.percentile(valid if valid.size else a, [1, 99])
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)

def draw_boxes(ax, label_file, w, h):
    if not label_file.is_file():
        return
    for line in label_file.read_text().splitlines():
        f = line.split()
        if len(f) != 5:
            continue
        c, x, y, bw, bh = int(float(f[0])), *map(float, f[1:])
        left, top = (x - bw / 2) * w, (y - bh / 2) * h
        ax.add_patch(Rectangle((left, top), bw * w, bh * h, fill=False, color="lime"))
        name = M3T_NAMES[c] if 0 <= c < len(M3T_NAMES) else str(c)
        ax.text(left, top, name, color="lime", fontsize=7)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--thermal", type=Path)
    ap.add_argument("--labels", type=Path, help="YOLO labels (M3T class names)")
    ap.add_argument("-n", type=int, default=3)
    ap.add_argument("--save")
    a = ap.parse_args()
    rgb = index(a.images)
    th = index(a.thermal) if a.thermal else {}
    keys = sorted(rgb.keys() & th.keys() if a.thermal else rgb.keys())
    if not keys:
        raise SystemExit("No images (or no matching filenames). Check the folders.")
    keys = random.sample(keys, max(1, min(a.n, len(keys))))
    cols = 2 if a.thermal else 1
    fig, axes = plt.subplots(len(keys), cols, figsize=(5 * cols, 4 * len(keys)), squeeze=False)
    for row, k in zip(axes, keys):
        img = ImageOps.exif_transpose(Image.open(rgb[k])).convert("RGB")
        shown = [(img, k)]
        if a.thermal:
            shown.append((load_thermal(th[k]), "Thermal"))
        for ax, (data, title) in zip(row, shown):
            ax.imshow(data, cmap="inferno")
            ax.set_title(title, fontsize=8)
            ax.axis("off")
            if a.labels:
                height, width = np.asarray(data).shape[:2]
                draw_boxes(ax, a.labels / f"{k}.txt", width, height)
    fig.tight_layout()
    fig.savefig(a.save, dpi=120) if a.save else plt.show()

if __name__ == "__main__":
    main()