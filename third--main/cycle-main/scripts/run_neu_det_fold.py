from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

MODEL_REGISTRY = {
    "yolo": {
        "factory_name": "YOLO",
        "default_weights": "yolov8n.pt",
    },
    "rtdetr": {
        "factory_name": "RTDETR",
        "default_weights": "rtdetr-l.pt",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/validate YOLO or RT-DETR on a specific NEU-DET CV fold."
    )
    parser.add_argument("--model-name", choices=sorted(MODEL_REGISTRY), required=True)
    parser.add_argument("--fold-id", type=int, required=True)
    parser.add_argument("--splits-root", type=Path, default=Path("runs/neu_det/splits"))
    parser.add_argument("--dataset-yaml", type=Path, required=True, help="Base YAML with 'path' and 'names'.")
    parser.add_argument("--weights", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="0")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project", type=Path, default=Path("runs/neu_det"))
    parser.add_argument("--exp-prefix", type=str, default="cv")
    parser.add_argument("--dry-run", action="store_true", help="Validate input/output paths only.")
    return parser.parse_args()


def _load_base_yaml(path: Path) -> Dict[str, Any]:
    # keep dependency light; minimal parser for plain JSON-like yaml via PyYAML fallback
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyYAML is required. Please install pyyaml>=6.0.") from exc
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid dataset yaml: {path}")
    return data


def _write_fold_yaml(base_yaml: Dict[str, Any], fold_dir: Path, out_path: Path) -> None:
    payload = dict(base_yaml)
    payload["train"] = str((fold_dir / "train.txt").resolve())
    payload["val"] = str((fold_dir / "val.txt").resolve())
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise RuntimeError("PyYAML is required. Please install pyyaml>=6.0.") from exc
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")


def _flatten_per_class_ap(metrics: Any, class_names: List[str]) -> Dict[str, float]:
    ap_values = getattr(getattr(metrics, "box", None), "maps", None)
    if ap_values is None:
        return {}
    values = list(ap_values)
    result: Dict[str, float] = {}
    for idx, value in enumerate(values):
        name = class_names[idx] if idx < len(class_names) else f"class_{idx}"
        result[name] = float(value)
    return result


def _append_csv(path: Path, row: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = ["model_name", "fold_id", "seed", "AP50", "mAP50_95", "per_class_AP"]
    exists = path.exists()
    with path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=header)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main() -> None:
    args = parse_args()
    fold_dir = args.splits_root / f"fold_{args.fold_id}"
    train_txt = fold_dir / "train.txt"
    val_txt = fold_dir / "val.txt"
    if not train_txt.exists() or not val_txt.exists():
        raise FileNotFoundError(f"Missing fold split files under: {fold_dir}")

    base_yaml = _load_base_yaml(args.dataset_yaml)
    run_dir = args.project / args.model_name / f"fold_{args.fold_id}"
    run_dir.mkdir(parents=True, exist_ok=True)
    fold_yaml = run_dir / "dataset.fold.yaml"
    _write_fold_yaml(base_yaml, fold_dir, fold_yaml)

    if args.dry_run:
        print(f"[DRY-RUN] fold yaml written to: {fold_yaml}")
        print(f"[DRY-RUN] using train split: {train_txt}")
        print(f"[DRY-RUN] using val split: {val_txt}")
        return

    registry = MODEL_REGISTRY[args.model_name]
    weights = args.weights or registry["default_weights"]

    try:
        from ultralytics import RTDETR, YOLO
    except ImportError as exc:
        raise RuntimeError("Ultralytics runtime dependencies are missing. Install libGL/OpenCV runtime and retry.") from exc

    factories = {"YOLO": YOLO, "RTDETR": RTDETR}
    model = factories[registry["factory_name"]](weights)

    run_name = f"{args.exp_prefix}_{args.model_name}_fold{args.fold_id}_seed{args.seed}"
    model.train(
        data=str(fold_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        seed=args.seed,
        device=args.device,
        workers=args.workers,
        project=str(args.project),
        name=run_name,
    )

    metrics = model.val(data=str(fold_yaml), split="val")
    class_names_raw = base_yaml.get("names", [])
    class_names = list(class_names_raw.values()) if isinstance(class_names_raw, dict) else list(class_names_raw)

    payload = {
        "model_name": args.model_name,
        "fold_id": args.fold_id,
        "seed": args.seed,
        "AP50": float(getattr(metrics.box, "map50", 0.0)),
        "mAP50_95": float(getattr(metrics.box, "map", 0.0)),
        "per_class_AP": _flatten_per_class_ap(metrics, class_names),
    }

    json_path = run_dir / "metrics.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _append_csv(args.project / "cv_metrics.csv", {
        **payload,
        "per_class_AP": json.dumps(payload["per_class_AP"], ensure_ascii=False),
    })

    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
