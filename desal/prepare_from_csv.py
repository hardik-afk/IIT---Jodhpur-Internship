"""Build RGB-only and thermal-only YOLO datasets (train/val/test) from Hanshika's pair_index.csv."""
import argparse, json, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from m3t_pipeline import thermal_to_u8

CLASSES = {
    "M3T2": ["surface_crack", "paint_peeling", "efflorescence", "window",
             "ac_unit", "vent", "delamination", "water_seepage"],
    "BFDD_working_copy": ["cracks", "peeling", "hollow_areas", "stains", "erosion"],
}
SPLITS = ("train", "val", "test")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="")
    ap.add_argument("--rgb-dir", default="")
    ap.add_argument("--thermal-dir", default="")
    ap.add_argument("--label-dir", default="")
    ap.add_argument("--dataset", required=True, choices=list(CLASSES))
    ap.add_argument("--pairs", default="pair_index.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=0, help="pairs per split (0 = all)")
    a = ap.parse_args()

    root, out = Path(a.root), Path(a.out)
    by_name = bool(a.rgb_dir and a.thermal_dir and a.label_dir)
    if not by_name and not a.root:
        raise SystemExit("Give --root, or all three of --rgb-dir --thermal-dir --label-dir.")

    def stem_index(folder, exts):
        return {p.stem: p for p in Path(folder).rglob("*") if p.suffix.lower() in exts}
    if by_name:
        img_x = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
        ri, ti = stem_index(a.rgb_dir, img_x), stem_index(a.thermal_dir, img_x)
        li = stem_index(a.label_dir, {".txt"})
        print(f"found by name: rgb {len(ri)} | thermal {len(ti)} | labels {len(li)}")
    df = pd.read_csv(a.pairs)
    df = df[df.dataset == a.dataset]
    if a.max:
        df = df.groupby("split").head(a.max)
    names = CLASSES[a.dataset]

    for mode in ("rgb", "thermal"):
        if (out / mode).exists():
            shutil.rmtree(out / mode)
        for sp in SPLITS:
            (out / mode / "images" / sp).mkdir(parents=True)
            (out / mode / "labels" / sp).mkdir(parents=True)

    missing, size_diff, bad_cls = [], [], []
    done = {sp: 0 for sp in SPLITS}
    for r in df.itertuples():
        if by_name:
            rgb, th, lab = ri.get(r.image_id), ti.get(r.image_id), li.get(r.image_id)
            if not (rgb and th and lab):
                missing.append(f"{r.image_id}: " + ", ".join(
                    n for n, v in (("rgb", rgb), ("thermal", th), ("label", lab)) if not v) + " not found")
                continue
        else:
            rgb, th, lab = root / r.rgb_path, root / r.thermal_path, root / r.yolo_label_path
            if not (rgb.is_file() and th.is_file() and lab.is_file()):
                missing.append(str(rgb if not rgb.is_file() else th if not th.is_file() else lab))
                continue
        if Image.open(rgb).size != Image.open(th).size:
            size_diff.append(r.image_id)
        txt = lab.read_text()
        if any(int(float(l.split()[0])) >= len(names) for l in txt.splitlines() if l.strip()):
            bad_cls.append(r.image_id)
            continue
        sp, stem = r.split, r.image_id
        shutil.copy2(rgb, out / "rgb" / "images" / sp / (stem + rgb.suffix.lower()))
        g = thermal_to_u8(th)
        Image.fromarray(np.stack([g, g, g], axis=-1)).save(out / "thermal" / "images" / sp / (stem + ".png"))
        for mode in ("rgb", "thermal"):
            (out / mode / "labels" / sp / (stem + ".txt")).write_text(txt)
        done[sp] += 1

    nm = "\n".join(f"  {i}: {n}" for i, n in enumerate(names))
    for mode in ("rgb", "thermal"):
        (out / f"{mode}.yaml").write_text(
            f'path: "{(out / mode).resolve().as_posix()}"\n'
            f"train: images/train\nval: images/val\ntest: images/test\nnames:\n{nm}\n")

    print(f"\n== {a.dataset}: pairs written -> {out.resolve()}")
    for sp in SPLITS:
        print(f"  {sp:5s} {done[sp]} of {(df.split == sp).sum()} in CSV")
    if missing:
        print(f"  MISSING files: {len(missing)}. First 3:")
        for m in missing[:3]:
            print("    ", m)
        print("  -> check the folder paths you gave.")
    if size_diff:
        print(f"  RGB/thermal size differs: {len(size_diff)} (e.g. {size_diff[:3]})")
    if bad_cls:
        print(f"  skipped (class id out of range): {len(bad_cls)}")
    (out / "prepare_summary.json").write_text(json.dumps(
        {"dataset": a.dataset, "written": done, "missing": len(missing),
         "size_diff": len(size_diff), "bad_class": len(bad_cls)}, indent=2))


if __name__ == "__main__":
    main()