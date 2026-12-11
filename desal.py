"""View samples from the shortlisted datasets (pip install numpy pillow matplotlib).
M3T:    python desal_viewer.py --images M3T2/images/train --thermal M3T2/ir/train --labels M3T2/labels/train
BFDD:   python desal_viewer.py --images <RGB folder> --thermal <IR folder>
Check:  add --verify (and --masks <Label folder> for BFDD) to check pairing and annotations
Others: python desal_viewer.py --images <image folder>
"""
import argparse, random
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image, ImageOps

# Used when the script is started with no arguments (e.g. the VS Code Run button).
DEFAULT_IMAGES = r"C:\Users\abhin\Downloads\M3T2\M3T2\images\train"
DEFAULT_THERMAL = r"C:\Users\abhin\Downloads\M3T2\M3T2\ir\train"
DEFAULT_LABELS = r"C:\Users\abhin\Downloads\M3T2\M3T2\labels\train"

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


def gray(img):
    return np.array(img.convert("L"), float) / 255

def edges(a, size=128):
    im = Image.fromarray((a * 255).astype(np.uint8)).resize((size, size))
    gy, gx = np.gradient(np.array(im, float))
    m = np.hypot(gx, gy)
    return (m - m.mean()) / (m.std() + 1e-9)

def verify(a):
    a.max = 200
    load_rgb = lambda p: ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    ncc = lambda x, y: float((x * y).mean())
    rgb, th = index(a.images), index(a.thermal)

    print("== 1. PAIRING ==")
    both = sorted(rgb.keys() & th.keys())
    print(f"RGB files: {len(rgb)} | thermal files: {len(th)} | matched by name: {len(both)}")
    print(f"RGB without thermal: {len(rgb.keys() - th.keys())} | thermal without RGB: {len(th.keys() - rgb.keys())}")
    if not both:
        raise SystemExit("No name-matched pairs. Send me example filenames from each folder.")
    sample = random.sample(both, min(a.max, len(both)))
    sizes = {}
    true_s, shuf_s = [], []
    thermals = {k: edges(load_thermal(th[k])) for k in sample}
    for i, k in enumerate(sample):
        r = load_rgb(rgb[k])
        t = Image.open(th[k])
        sizes[(r.size, t.size)] = sizes.get((r.size, t.size), 0) + 1
        e = edges(gray(r))
        true_s.append(ncc(e, thermals[k]))
        other = sample[(i + 1) % len(sample)]
        shuf_s.append(ncc(e, thermals[other]))
    for (rs, ts), c in sizes.items():
        print(f"  RGB size {rs} / thermal size {ts}: {c} pairs")
    wins = np.mean(np.array(true_s) > np.array(shuf_s)) if len(sample) > 1 else float("nan")
    print(f"Edge correlation, true pairs: {np.mean(true_s):.3f} | shuffled pairs: {np.mean(shuf_s):.3f}")
    print(f"True pair scores higher than a shuffled one in {wins:.0%} of cases")
    worst = sorted(zip(true_s, sample))[:5]
    print("Weakest pairs (check these by eye): " + ", ".join(f"{k} ({v:.2f})" for v, k in worst))
    print("  (heuristic: well above 50% and a clear gap suggests correct pairing/alignment;")
    print("   thermal and RGB edges differ, so the absolute value can be low)")

    chosen = random.sample(both, min(a.n, len(both)))
    cols = 2 + (1 if a.masks else 0)
    fig, axes = plt.subplots(len(chosen), cols, figsize=(5 * cols, 4 * len(chosen)), squeeze=False)

    if a.labels:
        print("\n== 2a. YOLO BOXES ==")
        lab = {p.relative_to(a.labels).with_suffix("").as_posix(): p for p in a.labels.rglob("*.txt")}
        print(f"Label files: {len(lab)} | images with no label file: {len(rgb.keys() - lab.keys())} | labels with no image: {len(lab.keys() - rgb.keys())}")
        bad = {"format": 0, "range": 0, "tiny": 0, "empty": 0}
        classes, boxes = {}, 0
        for k, p in lab.items():
            lines = [l.split() for l in p.read_text().splitlines() if l.strip()]
            if not lines:
                bad["empty"] += 1
            for f in lines:
                if len(f) != 5:
                    bad["format"] += 1
                    continue
                c, x, y, w, h = int(float(f[0])), *map(float, f[1:])
                classes[c] = classes.get(c, 0) + 1
                boxes += 1
                if min(x, y, w, h) < 0 or x + w / 2 > 1.001 or y + h / 2 > 1.001 or x - w / 2 < -0.001 or y - h / 2 < -0.001:
                    bad["range"] += 1
                if w * h < 1e-4:
                    bad["tiny"] += 1
        print(f"Boxes: {boxes} | class counts: {dict(sorted(classes.items()))}")
        print(f"Problems: {bad}")
    if a.masks:
        print("\n== 2b. MASKS ==")
        mk = index(a.masks)
        print(f"Mask files: {len(mk)} | images without a mask: {len(rgb.keys() - mk.keys())}")
        mismatch, vals = 0, set()
        for k in sample:
            if k in mk:
                m = np.array(Image.open(mk[k]))
                vals |= set(np.unique(m).tolist()[:20])
                if (m.shape[1], m.shape[0]) != load_rgb(rgb[k]).size:
                    mismatch += 1
        print(f"Masks whose size differs from the RGB image: {mismatch} of {len(sample)} checked")
        print(f"Pixel values seen: {sorted(vals)[:20]}")

    for row, k in zip(axes, chosen):
        r = load_rgb(rgb[k])
        t = load_thermal(th[k])
        row[0].imshow(r); row[0].set_title(f"RGB {k}", fontsize=8)
        row[1].imshow(t, cmap="inferno"); row[1].set_title("Thermal", fontsize=8)
        for ax, (w, h) in zip(row[:2], (r.size, t.shape[::-1])):
            ax.axis("off")
            if a.labels and k in lab:
                for line in lab[k].read_text().splitlines():
                    f = line.split()
                    if len(f) == 5:
                        x, y, bw, bh = map(float, f[1:])
                        ax.add_patch(Rectangle(((x - bw / 2) * w, (y - bh / 2) * h), bw * w, bh * h, fill=False, color="lime"))
        if a.masks and k in mk:
            m = np.array(Image.open(mk[k]))
            if m.ndim == 3:
                m = m[..., 0]
            row[2].imshow(r); row[2].imshow(np.ma.masked_equal(m, 0), alpha=0.5, cmap="jet")
            row[2].set_title("RGB + mask", fontsize=8); row[2].axis("off")
        elif a.masks:
            row[2].axis("off")
    fig.tight_layout(); fig.savefig(a.save or "verify_report.png", dpi=110)
    print("\nSaved visual report: " + (a.save or "verify_report.png"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path)
    ap.add_argument("--thermal", type=Path)
    ap.add_argument("--labels", type=Path, help="YOLO labels (M3T class names)")
    ap.add_argument("-n", type=int, default=3)
    ap.add_argument("--masks", type=Path, help="mask folder (BFDD Label), used with --verify")
    ap.add_argument("--verify", action="store_true", help="check pairing and annotations")
    ap.add_argument("--save")
    a = ap.parse_args()
    if a.images is None:  # no arguments: run the M3T check with the default paths
        a.images, a.thermal, a.labels = Path(DEFAULT_IMAGES), Path(DEFAULT_THERMAL), Path(DEFAULT_LABELS)
        a.verify = True
        print("No arguments given: running the M3T check with the default paths.")
    if a.verify:
        if not a.thermal:
            ap.error("--verify needs --thermal")
        return verify(a)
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
