"""Evaluate a trained YOLO baseline on the held-out test split.

  python evaluate_model.py --data prepared_csv --mode rgb
  python evaluate_model.py --data prepared_csv --mode thermal
  python evaluate_model.py --data prepared_csv --mode fused

--data  folder made by prepare (contains rgb/, thermal/, runs/ and the .yaml files)
--mode  which trained model to evaluate (uses <data>/runs/<mode>/weights/best.pt)

Writes to results/<mode>_<split>/ :
  summary.json, per_class_metrics.csv, confusion_matrix.csv, training_curves.png,
  ultralytics_val/ (confusion matrix, PR and F1 curves), samples/good, samples/failures,
  failure_cases.csv, plus copies of the training args.yaml and results.csv.
"""
import argparse, csv, json, shutil
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from PIL import Image


def read_names(yaml_path):
    names, on = {}, False
    for line in Path(yaml_path).read_text().splitlines():
        if line.strip() == "names:":
            on = True
        elif on and ":" in line:
            k, v = line.split(":", 1)
            names[int(k)] = v.strip()
    return names


def read_labels(path):
    out = []
    if Path(path).is_file():
        for line in Path(path).read_text().splitlines():
            f = line.split()
            if len(f) == 5:
                out.append((int(float(f[0])), *map(float, f[1:])))
    return out


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[0] - a[2] / 2, a[1] - a[3] / 2, a[0] + a[2] / 2, a[1] + a[3] / 2
    bx1, by1, bx2, by2 = b[0] - b[2] / 2, b[1] - b[3] / 2, b[0] + b[2] / 2, b[1] + b[3] / 2
    iw, ih = max(0, min(ax2, bx2) - max(ax1, bx1)), max(0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def match(gt, pred, thr=0.5):
    """Greedy, class-aware matching. Returns (missed ground-truth boxes, false-positive predictions)."""
    used, fps = set(), []
    for p in sorted(pred, key=lambda t: -t[5]):
        best, bj = 0.0, None
        for j, g in enumerate(gt):
            if j in used or g[0] != p[0]:
                continue
            v = iou(p[1:5], g[1:5])
            if v > best:
                best, bj = v, j
        if bj is not None and best >= thr:
            used.add(bj)
        else:
            fps.append(p)
    return [g for j, g in enumerate(gt) if j not in used], fps


def draw(ax, img, boxes, names, title, color):
    ax.imshow(img)
    w, h = img.size
    for b in boxes:
        c, x, y, bw, bh = b[:5]
        ax.add_patch(Rectangle(((x - bw / 2) * w, (y - bh / 2) * h), bw * w, bh * h,
                               fill=False, color=color, linewidth=1.2))
        label = names.get(c, str(c)) + (f" {b[5]:.2f}" if len(b) > 5 else "")
        ax.text((x - bw / 2) * w, (y - bh / 2) * h, label, color=color, fontsize=6)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def save_sample(path, img_path, gt, pred, names, note):
    img = Image.open(img_path).convert("RGB")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    draw(axes[0], img, gt, names, "True boxes", "lime")
    draw(axes[1], img, pred, names, "Model predictions", "red")
    fig.suptitle(f"{img_path.stem}   {note}", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_curves(results_csv, out_png):
    rows = list(csv.DictReader(open(results_csv)))
    keys = {k.strip(): k for k in rows[0]}

    def col(name):
        return [float(r[keys[name]]) for r in rows]
    ep = col("epoch")
    fig, axes = plt.subplots(2, 3, figsize=(14, 7))
    for i, l in enumerate(("box_loss", "cls_loss", "dfl_loss")):
        axes[0, i].plot(ep, col(f"train/{l}"), label="train")
        axes[0, i].plot(ep, col(f"val/{l}"), label="validation")
        axes[0, i].set_title(l); axes[0, i].set_xlabel("epoch"); axes[0, i].legend()
    axes[1, 0].plot(ep, col("metrics/mAP50(B)"), label="mAP@0.5")
    axes[1, 0].plot(ep, col("metrics/mAP50-95(B)"), label="mAP@0.5:0.95")
    axes[1, 0].set_title("validation mAP"); axes[1, 0].set_xlabel("epoch"); axes[1, 0].legend()
    axes[1, 1].plot(ep, col("metrics/precision(B)"), label="precision")
    axes[1, 1].plot(ep, col("metrics/recall(B)"), label="recall")
    axes[1, 1].set_title("validation precision and recall"); axes[1, 1].set_xlabel("epoch"); axes[1, 1].legend()
    tr = np.sum([col(f"train/{l}") for l in ("box_loss", "cls_loss", "dfl_loss")], axis=0)
    va = np.sum([col(f"val/{l}") for l in ("box_loss", "cls_loss", "dfl_loss")], axis=0)
    axes[1, 2].plot(ep, tr, label="train"); axes[1, 2].plot(ep, va, label="validation")
    axes[1, 2].set_title("total loss"); axes[1, 2].set_xlabel("epoch"); axes[1, 2].legend()
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--mode", required=True, choices=["rgb", "thermal", "fused"])
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--imgsz", type=int, default=0, help="default: the size used in training")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="")
    ap.add_argument("--out", default="")
    ap.add_argument("--pred-conf", type=float, default=0.25, help="confidence for the sample images and failure cases")
    ap.add_argument("--poor-ap50", type=float, default=0.3, help="classes with AP@0.5 below this are flagged")
    ap.add_argument("--n-samples", type=int, default=6)
    a = ap.parse_args()
    from ultralytics import YOLO

    run = a.data / "runs" / a.mode
    weights = run / "weights" / "best.pt"
    cfg = a.data / f"{a.mode}.yaml"
    if not weights.is_file():
        raise SystemExit(f"Weights not found: {weights}\nTrain this mode first.")
    imgsz = a.imgsz
    if not imgsz and (run / "args.yaml").is_file():
        for line in (run / "args.yaml").read_text().splitlines():
            if line.startswith("imgsz:"):
                imgsz = int(line.split(":")[1])
    imgsz = imgsz or 640
    names = read_names(cfg)
    out = Path(a.out or f"results/{a.mode}_{a.split}")
    (out / "samples" / "good").mkdir(parents=True, exist_ok=True)
    (out / "samples" / "failures").mkdir(parents=True, exist_ok=True)
    for f in ("args.yaml", "results.csv"):
        if (run / f).is_file():
            shutil.copy2(run / f, out / f)

    # 1. metrics on the held-out split
    print(f"== Evaluating {a.mode} model on the {a.split} split (imgsz {imgsz}) ==")
    model = YOLO(str(weights))
    m = model.val(data=str(cfg), split=a.split, imgsz=imgsz, batch=a.batch, device=a.device or None,
                  plots=True, project=str(out.resolve()), name="ultralytics_val", exist_ok=True, verbose=False)

    lab_dir = a.data / a.mode / "labels" / a.split
    img_dir = a.data / a.mode / "images" / a.split
    n_inst = {}
    for p in lab_dir.glob("*.txt"):
        for c, *_ in read_labels(p):
            n_inst[c] = n_inst.get(c, 0) + 1
    n_images = len(list(img_dir.iterdir()))

    # 2. per-class table
    cm = np.asarray(m.confusion_matrix.matrix)
    nc = len(names)
    rows = []
    for k, c in enumerate(m.box.ap_class_index):
        c = int(c)
        row = {"class_id": c, "class": names.get(c, str(c)), "test_boxes": n_inst.get(c, 0),
               "precision": float(m.box.p[k]), "recall": float(m.box.r[k]), "F1": float(m.box.f1[k]),
               "AP50": float(m.box.ap50[k]), "AP50-95": float(m.box.ap[k])}
        if cm.shape[0] == nc + 1:  # confusion matrix is [predicted, true]
            row["undetected"] = int(cm[nc, c])
            row["false_positives"] = int(cm[c, nc])
            others = cm[:nc, c].copy(); others[c] = 0
            row["predicted_as_other_class"] = int(others.sum())
            row["most_confused_with"] = names.get(int(others.argmax()), "") if others.max() > 0 else ""
        rows.append(row)
    p_all, r_all = float(m.box.mp), float(m.box.mr)
    overall = {"split": a.split, "images": n_images, "boxes": int(sum(n_inst.values())),
               "precision": p_all, "recall": r_all,
               "F1": 2 * p_all * r_all / (p_all + r_all) if p_all + r_all else 0.0,
               "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
    with open(out / "per_class_metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["class"])
        w.writeheader(); w.writerows(rows)
    labels = [names.get(i, str(i)) for i in range(nc)] + ["background"]
    with open(out / "confusion_matrix.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["predicted \\ true"] + labels)
        for i, r in enumerate(cm):
            w.writerow([labels[i]] + [int(v) for v in r])
    absent = [names[c] for c in names if n_inst.get(c, 0) == 0]
    poor = sorted([r for r in rows if r["AP50"] < a.poor_ap50], key=lambda r: r["AP50"])
    (out / "summary.json").write_text(json.dumps(
        {"mode": a.mode, "weights": str(weights), "imgsz": imgsz, "overall": overall,
         "poor_classes": [r["class"] for r in poor], "classes_without_test_boxes": absent}, indent=2))

    print(f"\nOverall ({overall['images']} images, {overall['boxes']} boxes): "
          f"P {p_all:.3f} | R {r_all:.3f} | F1 {overall['F1']:.3f} | "
          f"mAP@0.5 {overall['mAP50']:.3f} | mAP@0.5:0.95 {overall['mAP50-95']:.3f}")
    print(f"\n{'class':16s} {'boxes':>6s} {'P':>6s} {'R':>6s} {'F1':>6s} {'AP50':>6s} {'AP50-95':>8s}")
    for r in sorted(rows, key=lambda r: r["AP50"]):
        print(f"{r['class']:16s} {r['test_boxes']:6d} {r['precision']:6.3f} {r['recall']:6.3f} "
              f"{r['F1']:6.3f} {r['AP50']:6.3f} {r['AP50-95']:8.3f}")
    if absent:
        print(f"No test boxes for: {', '.join(absent)} (cannot be scored)")
    print(f"\nPoorly performing classes (AP@0.5 < {a.poor_ap50}): "
          + (", ".join(f"{r['class']} ({r['AP50']:.2f})" for r in poor) or "none"))
    for r in poor:
        extra = ""
        if "undetected" in r:
            extra = (f", {r['undetected']} of {r['test_boxes']} boxes not detected, "
                     f"{r['predicted_as_other_class']} predicted as another class")
            if r["most_confused_with"]:
                extra += f" (most often {r['most_confused_with']})"
        print(f"  - {r['class']}: recall {r['recall']:.2f}, precision {r['precision']:.2f}{extra}")

    # 3. training curves
    if (run / "results.csv").is_file():
        try:
            plot_curves(run / "results.csv", out / "training_curves.png")
        except Exception as e:
            print("Could not draw training curves:", e)

    # 4. sample predictions and failure cases
    paths = sorted(img_dir.iterdir())
    records = []
    for r in model.predict([str(p) for p in paths], conf=a.pred_conf, imgsz=imgsz, batch=a.batch,
                           device=a.device or None, stream=True, verbose=False):
        pred = [(int(c), *map(float, xywhn), float(s))
                for c, xywhn, s in zip(r.boxes.cls, r.boxes.xywhn, r.boxes.conf)]
        p = Path(r.path)
        gt = read_labels(lab_dir / (p.stem + ".txt"))
        missed, fps = match(gt, pred)
        records.append({"path": p, "gt": gt, "pred": pred, "missed": missed, "fps": fps})
    with open(out / "failure_cases.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true_boxes", "predicted_boxes", "missed", "false_positives", "missed_classes"])
        for rec in sorted(records, key=lambda r: -(len(r["missed"]) + len(r["fps"]))):
            w.writerow([rec["path"].name, len(rec["gt"]), len(rec["pred"]), len(rec["missed"]), len(rec["fps"]),
                        " ".join(sorted({names.get(g[0], str(g[0])) for g in rec["missed"]}))])
    worst = sorted(records, key=lambda r: -(len(r["missed"]) + len(r["fps"])))
    good = sorted([r for r in records if r["gt"] and not r["missed"] and not r["fps"]],
                  key=lambda r: -len(r["gt"]))
    chosen = []
    for r in poor:  # make sure each poorly performing class is shown
        cid = r["class_id"]
        cand = [x for x in worst if any(g[0] == cid for g in x["missed"]) and x not in chosen]
        chosen += cand[:2]
    for x in worst:
        if len(chosen) >= a.n_samples + 2 * len(poor):
            break
        if (x["missed"] or x["fps"]) and x not in chosen:
            chosen.append(x)
    for i, x in enumerate(chosen):
        save_sample(out / "samples" / "failures" / f"fail_{i:02d}_{x['path'].stem}.png", x["path"], x["gt"],
                    x["pred"], names, f"missed {len(x['missed'])} | false positives {len(x['fps'])}")
    for i, x in enumerate(good[: a.n_samples]):
        save_sample(out / "samples" / "good" / f"good_{i:02d}_{x['path'].stem}.png", x["path"], x["gt"],
                    x["pred"], names, f"all {len(x['gt'])} boxes found, no false positives")
    print(f"\nSaved {len(chosen)} failure samples and {min(len(good), a.n_samples)} good samples "
          f"(predictions with confidence >= {a.pred_conf}).")
    print(f"All results are in: {out.resolve()}")


if __name__ == "__main__":
    main()
