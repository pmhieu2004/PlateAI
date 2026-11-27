from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLO Classification for plate color and one/two-line type.")
    parser.add_argument("--data", type=Path, required=True, help="Path to exported classifier directory")
    parser.add_argument("--base-model", default="yolo26n-cls.pt")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", default="")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--name", default="plate-classifier")
    parser.add_argument("--version", default=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "license_plate_classifier.onnx")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.base_model)
    kwargs = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "workers": args.workers,
        "project": str(PROJECT_ROOT / "training" / "runs"),
        "name": args.name,
        "exist_ok": False,
        "plots": True,
    }
    if args.device:
        kwargs["device"] = args.device
    results = model.train(**kwargs)
    best_path = Path(results.save_dir) / "weights" / "best.pt"
    if not best_path.exists():
        raise RuntimeError(f"Training finished without best.pt in {results.save_dir}")
    trained = YOLO(str(best_path))
    metrics = trained.val(data=str(args.data.resolve()), imgsz=args.imgsz, device=args.device or None)
    exported = Path(trained.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True, opset=12))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, args.output)
    class_names = [str(trained.names[index]) for index in sorted(trained.names)]
    metadata = {
        "name": args.name,
        "version": args.version,
        "task": "plate-classification",
        "class_names": class_names,
        "base_model": args.base_model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "best_checkpoint": str(best_path),
        "metrics": {"top1": float(metrics.top1), "top5": float(metrics.top5)},
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
