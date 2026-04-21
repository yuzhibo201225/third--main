from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create stratified 4-fold CV splits for NEU-DET in YOLO label format."
    )
    parser.add_argument("--images-dir", type=Path, required=True, help="Directory with dataset images.")
    parser.add_argument("--labels-dir", type=Path, required=True, help="Directory with YOLO txt labels.")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/neu_det/splits"))
    parser.add_argument("--num-folds", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--strict", action="store_true", help="Fail if an image has no label file.")
    return parser.parse_args()


def _find_images(images_dir: Path) -> List[Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return sorted([p for p in images_dir.rglob("*") if p.suffix.lower() in exts])


def _read_image_classes(label_path: Path) -> List[int]:
    if not label_path.exists():
        return []
    classes: List[int] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        cls_str = raw.split()[0]
        classes.append(int(float(cls_str)))
    return classes


def _primary_class(classes: Sequence[int]) -> int:
    counts = Counter(classes)
    # deterministic tie break: smaller class id first
    return sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]


def _round_robin_stratified(
    samples: Sequence[Tuple[Path, int]], num_folds: int, seed: int
) -> Dict[int, List[Path]]:
    by_class: Dict[int, List[Path]] = defaultdict(list)
    for img_path, cls in samples:
        by_class[cls].append(img_path)

    rng = random.Random(seed)
    folds: Dict[int, List[Path]] = {i: [] for i in range(num_folds)}
    for cls, items in sorted(by_class.items(), key=lambda kv: kv[0]):
        items = list(items)
        rng.shuffle(items)
        for idx, item in enumerate(items):
            folds[idx % num_folds].append(item)

    for k in range(num_folds):
        folds[k] = sorted(folds[k])
    return folds


def _write_lines(path: Path, values: Iterable[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(values) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    images = _find_images(args.images_dir)
    if not images:
        raise FileNotFoundError(f"No images found under: {args.images_dir}")

    samples: List[Tuple[Path, int]] = []
    dropped = 0
    for image_path in images:
        rel = image_path.relative_to(args.images_dir)
        label_path = (args.labels_dir / rel).with_suffix(".txt")
        classes = _read_image_classes(label_path)
        if not classes:
            if args.strict:
                raise FileNotFoundError(f"Missing or empty label file: {label_path}")
            dropped += 1
            continue
        samples.append((image_path.resolve(), _primary_class(classes)))

    if len(samples) < args.num_folds:
        raise ValueError(
            f"Not enough labeled samples ({len(samples)}) for {args.num_folds} folds."
        )

    folds = _round_robin_stratified(samples, args.num_folds, args.seed)
    summary = {
        "num_images_scanned": len(images),
        "num_images_used": len(samples),
        "num_images_dropped": dropped,
        "num_folds": args.num_folds,
        "seed": args.seed,
        "folds": {},
    }

    for fold_id in range(args.num_folds):
        fold_dir = args.output_dir / f"fold_{fold_id}"
        val_set = {p.resolve() for p in folds[fold_id]}
        train_paths = [str(p) for i in range(args.num_folds) if i != fold_id for p in folds[i]]
        val_paths = [str(p) for p in folds[fold_id]]
        _write_lines(fold_dir / "train.txt", sorted(train_paths))
        _write_lines(fold_dir / "val.txt", sorted(val_paths))

        class_dist = Counter()
        for img_path, cls in samples:
            if img_path.resolve() in val_set:
                class_dist[cls] += 1

        summary["folds"][str(fold_id)] = {
            "train_size": len(train_paths),
            "val_size": len(val_paths),
            "val_primary_class_distribution": dict(sorted(class_dist.items())),
        }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "split_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
