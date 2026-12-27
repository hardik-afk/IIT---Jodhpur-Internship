"""Train a YOLO model from a config file, so every experiment is recorded exactly.

  python run_config.py configs/rgb.yaml
  python run_config.py configs/thermal.yaml
  python run_config.py configs/fused.yaml          (run prepare_fusion.py first)
  python run_config.py configs/rgb.yaml --dry-run   (print the settings only)

Optional overrides for quick tests: --epochs --imgsz --batch --device
Results go to <data>/runs/<mode>/ (the layout evaluate_model.py expects).
"""
import argparse, json
from pathlib import Path
import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--imgsz", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--device")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    for k in ("epochs", "imgsz", "batch", "device"):
        if getattr(a, k) is not None:
            cfg[k] = getattr(a, k)
    mode, data = cfg["mode"], Path(cfg["data"])
    data_yaml = data / f"{mode}.yaml"
    args = dict(data=str(data_yaml), epochs=int(cfg.get("epochs", 50)), imgsz=int(cfg.get("imgsz", 640)),
                batch=int(cfg.get("batch", 16)), device=cfg.get("device") or None,
                seed=int(cfg.get("seed", 0)), project=str((data / "runs").resolve()), name=mode,
                exist_ok=True, workers=int(cfg.get("workers", 2)), plots=True)
    if mode in ("thermal", "fused"):
        args.update(hsv_h=0.0, hsv_s=0.0)  # colour jitter would corrupt thermal / thermal-channel images
    print(f"== {mode.upper()} ==  model {cfg.get('model', 'yolo11n.pt')}")
    for k, v in args.items():
        print(f"  {k}: {v}")
    if a.dry_run:
        return
    if not data_yaml.is_file():
        raise SystemExit(f"{data_yaml} not found. Run prepare (and prepare_fusion.py for fused) first.")
    from ultralytics import YOLO
    model = YOLO(cfg.get("model", "yolo11n.pt"))
    model.train(**args)
    m = model.val(data=str(data_yaml), split="val", imgsz=args["imgsz"], batch=args["batch"],
                  device=args["device"], plots=False, verbose=False)
    res = {"mode": mode, "split": "val", "mAP50": float(m.box.map50), "mAP50-95": float(m.box.map)}
    (data / "runs" / f"{mode}_results.json").write_text(json.dumps(res, indent=2))
    print(f"{mode} (validation): mAP@0.5 = {res['mAP50']:.3f} | mAP@0.5:0.95 = {res['mAP50-95']:.3f}")


if __name__ == "__main__":
    main()
