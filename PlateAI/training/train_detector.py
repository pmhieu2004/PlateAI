from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_dataset_yaml(path: Path) -> Path:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    configured_root = Path(str(payload.get("path") or "."))
    if not configured_root.is_absolute():
        configured_root = (path.parent / configured_root).resolve()
    payload["path"] = configured_root.as_posix()
    resolved = path.parent / ".plateai-resolved-dataset.yaml"
    resolved.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return resolved


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune a license-plate detector and export ONNX for PlateAI.")
    parser.add_argument("--data", type=Path, required=True, help="Path to extracted YOLO dataset.yaml")
    parser.add_argument("--base-model", default="yolo26n.pt", help="Ultralytics pretrained checkpoint")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--device", default="", help="GPU index such as 0, or cpu")
    parser.add_argument("--workers", type=int, default=0, help="Use 0 on Windows for reliable data loading")
    parser.add_argument("--name", default="plate-detector")
    parser.add_argument("--version", default=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "license_plate_detector.onnx")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path = args.data.resolve()
    if not data_path.exists():
        raise FileNotFoundError(data_path)
    data_path = resolve_dataset_yaml(data_path)
    model = YOLO(args.base_model)
    train_kwargs = {
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "workers": args.workers,
        "project": str(PROJECT_ROOT / "training" / "runs"),
        "name": args.name,
        "exist_ok": False,
        "single_cls": True,
        "plots": True,
    }
    if args.device:
        train_kwargs["device"] = args.device
    results = model.train(**train_kwargs)
    save_dir = Path(results.save_dir)
    best_path = save_dir / "weights" / "best.pt"
    if not best_path.exists():
        raise RuntimeError(f"Training finished without best.pt in {save_dir}")

    trained = YOLO(str(best_path))
    metrics = trained.val(data=str(data_path), split="val", imgsz=args.imgsz, device=args.device or None)
    exported_path = Path(trained.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True, opset=12))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported_path, args.output)

    metadata = {
        "name": args.name,
        "version": args.version,
        "base_model": args.base_model,
        "data": str(data_path),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "best_checkpoint": str(best_path),
        "onnx_path": str(args.output.resolve()),
        "metrics": {
            "map50_95": float(metrics.box.map),
            "map50": float(metrics.box.map50),
            "map75": float(metrics.box.map75),
        },
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
