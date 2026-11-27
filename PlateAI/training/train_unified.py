from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import yaml
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_dataset_yaml(path: Path) -> tuple[Path, list[str]]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    configured_root = Path(str(payload.get("path") or "."))
    if not configured_root.is_absolute():
        configured_root = (path.parent / configured_root).resolve()
    payload["path"] = configured_root.as_posix()
    names = payload.get("names") or {}
    if isinstance(names, dict):
        class_names = [str(names[index] if index in names else names[str(index)]) for index in range(len(names))]
    else:
        class_names = [str(name) for name in names]
    resolved = path.parent / ".plateai-resolved-unified.yaml"
    resolved.write_text(yaml.safe_dump(payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return resolved, class_names


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train one YOLO model for plate boxes, characters, color and type.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--base-model", default="yolo26n.pt")
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--device", default="")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--name", default="plate-unified")
    parser.add_argument("--version", default=datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S"))
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "models" / "license_plate_unified.onnx")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_path, class_names = resolve_dataset_yaml(args.data.resolve())
    model = YOLO(args.base_model)
    kwargs = {
        "data": str(data_path),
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
    metrics = trained.val(data=str(data_path), split="val", imgsz=args.imgsz, device=args.device or None)
    exported = Path(trained.export(format="onnx", imgsz=args.imgsz, dynamic=False, simplify=True, opset=12))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(exported, args.output)
    metadata = {
        "name": args.name,
        "version": args.version,
        "task": "unified-license-plate-recognition",
        "capabilities": ["plate_detection", "character_ocr", "plate_color", "plate_type"],
        "class_names": class_names,
        "base_model": args.base_model,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "input_size": args.imgsz,
        "best_checkpoint": str(best_path),
        "metrics": {"map50_95": float(metrics.box.map), "map50": float(metrics.box.map50)},
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
