"""Plot only numeric metrics present in the dataset comparison CSV."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "evaluation"

from . import config


METRICS = {
    "precision": "Precision", "recall": "Recall", "f1": "F1", "mota": "MOTA",
    "id_switches": "ID switches", "idf1": "IDF1", "fps": "FPS",
    "fragmentation": "Track fragmentation", "unique_local_ids": "Unique local IDs",
    "average_track_length": "Average track length", "yolo_detections": "YOLO detections",
}


def plot(comparison: str | Path = config.OUTPUT_ROOT / "comparison_dataset.csv",
         output_dir: str | Path = config.OUTPUT_ROOT / "plots") -> list[Path]:
    import matplotlib.pyplot as plt
    comparison, output_dir = Path(comparison), Path(output_dir)
    if not comparison.exists():
        raise FileNotFoundError(f"Comparison CSV not found: {comparison}")
    with comparison.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for column, title in METRICS.items():
        available = []
        for row in rows:
            try:
                value = float(row[column])
            except (KeyError, TypeError, ValueError):
                continue
            available.append((row.get("tracker", ""), value))
        if not available:
            continue
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar([x[0] for x in available], [x[1] for x in available])
        ax.set_title(title); ax.set_ylabel(title); ax.set_xlabel("Tracker")
        fig.tight_layout()
        path = output_dir / f"{column}.png"
        fig.savefig(path, dpi=140); plt.close(fig)
        paths.append(path)
    print(f"Created {len(paths)} plots in {output_dir}")
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", type=Path, default=config.OUTPUT_ROOT / "comparison_dataset.csv")
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_ROOT / "plots")
    args = parser.parse_args()
    plot(args.comparison, args.output_dir)


if __name__ == "__main__":
    main()
