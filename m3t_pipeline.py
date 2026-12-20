"""M3T YOLO pipeline: verify annotations, prepare RGB-only and thermal-only
datasets, and train baselines.

Setup (use Python 3.10 to 3.12):   pip install ultralytics pillow numpy

--src is the M3T folder that contains images/, ir/ and labels/ (each with train/).

  python m3t_pipeline.py verify  --src <M3T2 folder>
  python m3t_pipeline.py prepare --src <M3T2 folder> --out prepared
  python m3t_pipeline.py train   --data prepared --mode rgb
  python m3t_pipeline.py train   --data prepared --mode thermal
  python m3t_pipeline.py smoke   --src <M3T2 folder>      (small test of everything)
"""
import argparse, json, random, re, shutil
from pathlib import Path
import numpy as np
from PIL import Image

CLASS_NAMES = ["Crack", "Paint peeling", "Efflorescence", "Window",
               "AC unit", "Vent", "Delamination", "Water seepage"]
EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def index(folder, exts=EXTS):
    folder = Path(folder)
    return {p.relative_to(folder).with_suffix("").as_posix(): p
            for p in sorted(folder.rglob("*")) if p.suffix.lower() in exts}


def split_dirs(src, split):
    src = Path(src)
    return src / "images" / split, src / "ir" / split, src / "labels" / split


def group_of(key):
    """Frames from the same flight share a date, so the date is the group."""
    m = re.search(r"\d{8}", key)
    return m.group(0) if m else key


def thermal_to_u8(path):
    """Scale one thermal image (8 or 16 bit) to 0..255, per image, as in the viewer."""
    a = np.array(Image.open(path)).astype(float)
    if a.ndim == 3:
        a = a[..., :3].mean(axis=2)
    v = a[np.isfinite(a)]
    if path.suffix.lower() in {".tif", ".tiff"} and (v >= 200).any():
        v = v[v >= 200]
    lo, hi = np.percentile(v, [1, 99])
    return (np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


# ----------------------------------------------------------------- verify
def verify(src, split="train"):
    img_d, ir_d, lab_d = split_dirs(src, split)
    for d in (img_d, ir_d, lab_d):
        if not d.is_dir():
            raise SystemExit(f"Folder not found: {d}")
    rgb, th = index(img_d), index(ir_d)
    lab = index(lab_d, {".txt"})
    print(f"== VERIFY ({split}) ==")
    print(f"RGB {len(rgb)} | thermal {len(th)} | labels {len(lab)}")
    errors = []
    for name, a, b in (("RGB without thermal", rgb, th), ("thermal without RGB", th, rgb),
                       ("RGB without label", rgb, lab), ("label without RGB", lab, rgb)):
        miss = sorted(a.keys() - b.keys())
        if miss:
            errors.append(f"{name}: {len(miss)} (e.g. {miss[:3]})")
    keys = sorted(rgb.keys() & th.keys())
    size_bad = [k for k in keys if Image.open(rgb[k]).size != Image.open(th[k]).size]
    if size_bad:
        errors.append(f"RGB/thermal size differs: {len(size_bad)} (e.g. {size_bad[:3]})")
    counts, boxes, empty, tiny = {}, 0, 0, []
    for k, p in lab.items():
        rows = [l.split() for l in p.read_text().splitlines() if l.strip()]
        if not rows:
            empty += 1
        for f in rows:
            if len(f) != 5:
                errors.append(f"malformed line in {k}: {' '.join(f)}")
                continue
            c = int(float(f[0]))
            x, y, w, h = map(float, f[1:])
            counts[c] = counts.get(c, 0) + 1
            boxes += 1
            if not 0 <= c < len(CLASS_NAMES):
                errors.append(f"bad class id {c} in {k}")
            if min(x, y, w, h) < 0 or x + w / 2 > 1.001 or y + h / 2 > 1.001 or x - w / 2 < -0.001 or y - h / 2 < -0.001:
                errors.append(f"box outside image in {k}")
            if w * h < 1e-4:
                tiny.append(k)
    print(f"Boxes {boxes} | empty label files {empty} | tiny boxes {len(tiny)}")
    print("Class counts: " + ", ".join(f"{CLASS_NAMES[c] if 0 <= c < 8 else c}={n}" for c, n in sorted(counts.items())))
    if errors:
        print(f"PROBLEMS ({len(errors)}):")
        for e in errors[:15]:
            print("  -", e)
    else:
        print("No blocking problems found.")
    return not errors, counts


# ---------------------------------------------------------------- prepare
def prepare(src, out, max_n=0, val_frac=0.2, seed=0, skip_verify=False):
    ok, _ = (True, None) if skip_verify else verify(src, "train")
    if not ok:
        raise SystemExit("Fix the problems above, or use --skip-verify to continue anyway.")
    random.seed(seed)
    img_d, ir_d, lab_d = split_dirs(src, "train")
    rgb, th, lab = index(img_d), index(ir_d), index(lab_d, {".txt"})
    keys = sorted(rgb.keys() & th.keys() & lab.keys())
    if max_n and len(keys) > max_n:
        keys = sorted(random.sample(keys, max_n))
    # validation: use the dataset's own val split if present, else hold out whole flights
    val_img, val_ir, val_lab = split_dirs(src, "val")
    items = {}
    if val_img.is_dir() and val_ir.is_dir() and val_lab.is_dir():
        vr, vt, vl = index(val_img), index(val_ir), index(val_lab, {".txt"})
        vkeys = sorted(vr.keys() & vt.keys() & vl.keys())
        if max_n:
            vkeys = vkeys[: max(4, max_n // 4)]
        for k in keys:
            items[k] = ("train", rgb[k], th[k], lab[k])
        for k in vkeys:
            items["val__" + k] = ("val", vr[k], vt[k], vl[k])
        how = "dataset's own val split"
    else:
        groups = sorted({group_of(k) for k in keys})
        random.shuffle(groups)
        val_groups, n_val = set(), 0
        for g in groups:
            if n_val >= val_frac * len(keys):
                break
            val_groups.add(g)
            n_val += sum(group_of(k) == g for k in keys)
        if len(groups) < 2 or n_val == 0 or n_val == len(keys):
            how = "random image split (only one flight found)"
            val_set = set(random.sample(keys, max(1, int(val_frac * len(keys)))))
            for k in keys:
                items[k] = ("val" if k in val_set else "train", rgb[k], th[k], lab[k])
        else:
            how = f"whole-flight split ({len(val_groups)} of {len(groups)} flights held out)"
            for k in keys:
                items[k] = ("val" if group_of(k) in val_groups else "train", rgb[k], th[k], lab[k])
    out = Path(out)
    for mode in ("rgb", "thermal"):
        if (out / mode).exists():
            shutil.rmtree(out / mode)
        for sp in ("train", "val"):
            (out / mode / "images" / sp).mkdir(parents=True)
            (out / mode / "labels" / sp).mkdir(parents=True)
    summary = {"split": how, "train": 0, "val": 0, "classes": {"train": {}, "val": {}}}
    for key, (sp, r, t, l) in items.items():
        stem = key.replace("/", "__")
        shutil.copy2(r, out / "rgb" / "images" / sp / (stem + r.suffix.lower()))
        g = thermal_to_u8(t)
        Image.fromarray(np.stack([g, g, g], axis=-1)).save(out / "thermal" / "images" / sp / (stem + ".png"))
        for mode in ("rgb", "thermal"):
            shutil.copy2(l, out / mode / "labels" / sp / (stem + ".txt"))
        summary[sp] += 1
        for line in l.read_text().splitlines():
            if line.strip():
                c = CLASS_NAMES[int(float(line.split()[0]))]
                summary["classes"][sp][c] = summary["classes"][sp].get(c, 0) + 1
    names = "\n".join(f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES))
    for mode in ("rgb", "thermal"):
        (out / f"{mode}.yaml").write_text(
            f'path: "{(out / mode).resolve().as_posix()}"\ntrain: images/train\nval: images/val\nnames:\n{names}\n')
    (out / "prepare_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n== PREPARED == ({how})")
    print(f"train {summary['train']} | val {summary['val']} images -> {out.resolve()}")
    print("  rgb.yaml and thermal.yaml written (same images, same labels, two modalities)")
    return summary


# ------------------------------------------------------------------ train
def train(data, mode, epochs=50, imgsz=640, batch=16, model="yolo11n.pt",
          device="", seed=0, quick=False, name=None):
    try:
        from ultralytics import YOLO
    except ImportError:
        raise SystemExit("ultralytics is not installed. Run: pip install ultralytics  (Python 3.10 to 3.12)")
    data = Path(data)
    cfg = data / f"{mode}.yaml"
    if not cfg.is_file():
        raise SystemExit(f"{cfg} not found. Run the prepare step first.")
    args = dict(data=str(cfg), epochs=epochs, imgsz=imgsz, batch=batch, device=device or None,
                seed=seed, project=str((data / "runs").resolve()), name=name or mode,
                exist_ok=True, workers=0 if quick else 2, plots=not quick, verbose=not quick)
    if mode == "thermal":
        args.update(hsv_h=0.0, hsv_s=0.0)  # colour jitter is meaningless for grey thermal images
    print(f"\n== TRAIN {mode.upper()} == model {model}, {epochs} epochs, imgsz {imgsz}, batch {batch}")
    yolo = YOLO(model)
    yolo.train(**args)
    m = yolo.val(data=str(cfg), imgsz=imgsz, batch=batch, device=device or None, plots=False, verbose=False)
    res = {"mode": mode, "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
    (data / "runs" / f"{mode}_results.json").write_text(json.dumps(res, indent=2))
    print(f"{mode}: mAP@0.5 = {res['mAP50']:.3f} | mAP@0.5:0.95 = {res['mAP50-95']:.3f}")
    return res


def smoke(src, out="prepared_smoke", n=60, epochs=2, imgsz=320, model="yolo11n.pt", device=""):
    print("SMOKE TEST: small sample, few epochs. Scores will be near zero; the goal is only to check that every step runs.\n")
    prepare(src, out, max_n=n)
    results = [train(out, m, epochs=epochs, imgsz=imgsz, batch=8, model=model,
                     device=device, quick=True) for m in ("rgb", "thermal")]
    print("\n== SMOKE TEST PASSED ==")
    for r in results:
        print(f"  {r['mode']:8s} mAP@0.5 = {r['mAP50']:.3f}")
    print(f"Outputs: {Path(out).resolve()}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("verify"); v.add_argument("--src", required=True); v.add_argument("--split", default="train")
    p = sub.add_parser("prepare")
    p.add_argument("--src", required=True); p.add_argument("--out", default="prepared")
    p.add_argument("--max", type=int, default=0, help="use only N images (0 = all)")
    p.add_argument("--val-frac", type=float, default=0.2); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--skip-verify", action="store_true")
    t = sub.add_parser("train")
    t.add_argument("--data", default="prepared"); t.add_argument("--mode", choices=["rgb", "thermal"], required=True)
    t.add_argument("--epochs", type=int, default=50); t.add_argument("--imgsz", type=int, default=640)
    t.add_argument("--batch", type=int, default=16); t.add_argument("--model", default="yolo11n.pt")
    t.add_argument("--device", default=""); t.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("smoke")
    s.add_argument("--src", required=True); s.add_argument("--out", default="prepared_smoke")
    s.add_argument("--n", type=int, default=60); s.add_argument("--epochs", type=int, default=2)
    s.add_argument("--imgsz", type=int, default=320); s.add_argument("--model", default="yolo11n.pt")
    s.add_argument("--device", default="")
    a = ap.parse_args()
    if a.cmd == "verify":
        verify(a.src, a.split)
    elif a.cmd == "prepare":
        prepare(a.src, a.out, a.max, a.val_frac, a.seed, a.skip_verify)
    elif a.cmd == "train":
        train(a.data, a.mode, a.epochs, a.imgsz, a.batch, a.model, a.device, a.seed)
    else:
        smoke(a.src, a.out, a.n, a.epochs, a.imgsz, a.model, a.device)


if __name__ == "__main__":
    main()
