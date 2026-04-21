from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert per-fold metrics into long-form tables for ANOVA/Tukey HSD."
    )
    parser.add_argument("--input-csv", type=Path, default=Path("runs/neu_det/cv_metrics.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("runs/neu_det/stats"))
    return parser.parse_args()


def _read_rows(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics CSV: {path}")
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _safe_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    rows = _read_rows(args.input_csv)

    metric_long: List[Dict[str, Any]] = []
    class_long: List[Dict[str, Any]] = []

    for row in rows:
        common = {
            "model_name": row.get("model_name", ""),
            "fold_id": int(row.get("fold_id", 0)),
            "seed": int(row.get("seed", 0)),
        }
        metric_long.append({**common, "metric_name": "AP50", "metric_value": _safe_float(row.get("AP50"))})
        metric_long.append({**common, "metric_name": "mAP50_95", "metric_value": _safe_float(row.get("mAP50_95"))})

        per_class = row.get("per_class_AP", "{}")
        try:
            class_dict = json.loads(per_class)
        except json.JSONDecodeError:
            class_dict = {}
        if isinstance(class_dict, dict):
            for class_name, class_ap in class_dict.items():
                class_long.append({
                    **common,
                    "class_name": class_name,
                    "AP": _safe_float(class_ap),
                })

    _write_csv(
        args.output_dir / "anova_ready_metrics_long.csv",
        metric_long,
        ["model_name", "fold_id", "seed", "metric_name", "metric_value"],
    )
    _write_csv(
        args.output_dir / "anova_ready_per_class_long.csv",
        class_long,
        ["model_name", "fold_id", "seed", "class_name", "AP"],
    )

    summary = {
        "num_rows": len(rows),
        "metric_long_rows": len(metric_long),
        "class_long_rows": len(class_long),
        "output_dir": str(args.output_dir.resolve()),
    }
    (args.output_dir / "stats_export_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
