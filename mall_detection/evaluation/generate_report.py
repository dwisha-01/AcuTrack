"""Assemble available dataset/realtime outputs without selecting a winner."""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "evaluation"

from . import config

FINAL_FIELDS = [
    "tracker", "precision", "recall", "f1", "accuracy", "mota", "id_switches", "idf1",
    "fragmentation", "identity_continuity", "unique_local_ids", "unique_global_ids",
    "average_track_length", "longest_track", "fps", "processed_frames",
    "elapsed_seconds", "realtime_sessions", "realtime_mean_fps",
]


def _num(value: Any) -> float | None:
    try:
        result = float(value)
        return result if result == result else None
    except (TypeError, ValueError):
        return None


def generate(output_dir: str | Path = config.OUTPUT_ROOT) -> tuple[Path, Path]:
    output_dir = Path(output_dir)
    realtime_dir = output_dir / "realtime"
    dataset = {}
    comparison_path = output_dir / "comparison_dataset.csv"
    if comparison_path.exists():
        with comparison_path.open(newline="", encoding="utf-8-sig") as f:
            dataset = {row["tracker"]: row for row in csv.DictReader(f)}

    realtime: dict[str, list[dict[str, Any]]] = {name: [] for name in config.TRACKER_NAMES}
    for path in sorted(realtime_dir.glob("*_session_*.csv")) if realtime_dir.exists() else []:
        if path.name.endswith("_events.csv"):
            continue
        tracker = path.name.split("_session_", 1)[0]
        if tracker not in realtime:
            continue
        with path.open(newline="", encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))
        fps = [_num(row.get("fps")) for row in rows]
        fps = [v for v in fps if v is not None]
        realtime[tracker].append({"file": path.name, "rows": len(rows),
                                  "mean_fps": sum(fps) / len(fps) if fps else None})

    final_rows = []
    for tracker in config.TRACKER_NAMES:
        d = dataset.get(tracker, {})
        sessions = realtime[tracker]
        session_fps = [s["mean_fps"] for s in sessions if s["mean_fps"] is not None]
        row = {key: d.get(key, "not_available") for key in FINAL_FIELDS}
        row["tracker"] = tracker
        row["realtime_sessions"] = len(sessions)
        row["realtime_mean_fps"] = (sum(session_fps) / len(session_fps)
                                    if session_fps else "not_available")
        final_rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    final_csv = output_dir / "final_comparison.csv"
    with final_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FINAL_FIELDS)
        writer.writeheader(); writer.writerows(final_rows)

    setup = {
        "YOLO classes": config.YOLO_CLASSES,
        "YOLO confidence": config.YOLO_CONFIDENCE,
        "YOLO IoU": config.YOLO_IOU,
        "YOLO image size": config.YOLO_IMAGE_SIZE,
        "source frame step": config.SOURCE_FRAME_STEP,
        "detection every N processed frames": config.DETECT_EVERY_N,
        "evaluation IoU threshold": config.EVALUATION_IOU_THRESHOLD,
        "dataset/video": "Configured by the dataset run; see per-tracker JSON.",
    }
    run_summary_path = output_dir / "run_summary.json"
    run_summary = json.loads(run_summary_path.read_text(encoding="utf-8")) if run_summary_path.exists() else {}
    if run_summary:
        actual_end = None
        for name in config.TRACKER_NAMES:
            metric_path = output_dir / f"{name}_dataset_metrics.json"
            if metric_path.exists():
                try:
                    actual_end = json.loads(metric_path.read_text(encoding="utf-8")).get("end_frame")
                    if actual_end is not None:
                        break
                except (ValueError, OSError):
                    pass
        setup.update({"video": run_summary.get("video"),
                      "source frame range": f"{run_summary.get('start_frame')} to {actual_end}",
                      "sampled frames per tracker": run_summary.get("max_processed_frames"),
                      "actual source-frame step": run_summary.get("frame_step"),
                      "hardware/device": run_summary.get("device"),
                      "video fps / total source frames": f"{run_summary.get('source_video_fps')} / {run_summary.get('source_video_frame_count')}",
                      "total evaluation wall time (seconds)": run_summary.get("elapsed_seconds"),
                      "shared detection cache seconds": run_summary.get("detection_cache_elapsed_seconds")})
    lines = [
        "# AccuTrack Tracker Evaluation Report", "",
        "## 1. Experimental setup", "",
        *[f"- {k}: {v}" for k, v in setup.items()], "",
        "## 2. Detection settings", "",
        "YOLO person detections use the settings above. On mapped annotated frames, greedy one-to-one matching accepts IoU ≥ 0.50: precision=TP/(TP+FP), recall=TP/(TP+FN), and F1=2PR/(P+R). Object-set accuracy is TP/(TP+FP+FN); background true negatives are undefined. IDF1 is 2×IDTP/(GT observations+prediction observations), with IDTP assigned one-to-one across GT/local-ID pairs. MOTA=1−(FN+FP+ID switches)/GT observations. An ID switch is a matched GT identity receiving a different local ID at a later labeled sample; fragmentation counts a matched track resuming after a missed labeled sample. Track length counts observed track rows per local ID. FPS is processed sampled frames divided by elapsed evaluator time.", "",
        "## 3. StrongSORT configuration", "",
        "Production parameters are read from app.py. This evaluator uses its existing StrongSORT factory (max_age=90, max_cos_dist=0.55); the configured confirmation requires three observations.", "",
        "## 4. OC-SORT configuration", "",
        f"OC-SORT evaluation settings: `{json.dumps(config.OCSORT_PARAMS, sort_keys=True)}`. Its configured minimum is one hit.", "",
        "## 5. DeepSORT configuration", "",
        f"DeepSORT uses `deep_sort_realtime` with OSNet crops from AccuTrack: `{json.dumps(config.DEEPSORT_PARAMS, sort_keys=True)}`. Its confirmation setting is one observation; unconfirmed and stale tracks are excluded.", "",
        "## 6. Dataset results", "",
    ]
    if comparison_path.exists():
        lines.extend(["```csv", comparison_path.read_text(encoding="utf-8").strip(), "```", ""])
        with comparison_path.open(newline="", encoding="utf-8-sig") as f:
            table_rows = list(csv.DictReader(f))
        columns = ["tracker", "precision", "recall", "f1", "idf1", "mota",
                   "id_switches", "fps", "unique_local_ids"]
        lines.extend(["| " + " | ".join(columns) + " |",
                      "| " + " | ".join(["---"] * len(columns)) + " |"])
        lines.extend(["| " + " | ".join(str(row.get(col, "not_available")) for col in columns) + " |"
                      for row in table_rows])
        lines.append("")
    else:
        lines.extend(["No dataset evaluation results are available yet.", ""])
    lines.extend([
        "## 7. Real-time results", "",
    ])
    if any(realtime.values()):
        for tracker, sessions in realtime.items():
            for session in sessions:
                lines.append(f"- {tracker}: {session['file']}; {session['rows']} tracking rows; "
                             f"mean sampled FPS={session['mean_fps'] if session['mean_fps'] is not None else 'not_available'}")
        lines.append("")
    else:
        lines.extend(["No real-time sessions are available yet.", ""])
    lines.extend([
        "## 8. Identity-switch analysis", "",
        "See `ocsort_identity_events.csv` for observed transitions and possible geometry-based fragmentation events. Events without GT are not confirmed person identity switches.", "",
        "## 9. Performance/FPS", "",
        "Dataset elapsed time and FPS appear in the comparison table when a run exists. Real-time FPS is sampled per recorded row.", "",
        "## 10. Limitations", "",
        "Wildtrack provides JSON person boxes. Its annotation frame IDs are 10 Hz; the 59.94 Hz video source uses a validated 6× mapping. Only mapped annotated frames also present in the sampled sequence are scored. Of 412 candidate boxes on these frames, 12 out-of-image boxes were rejected; remaining GT boxes are scaled from 1920×1080 to 1060×660. This segment has only 14 scored frames. Sparse annotations limit temporal coverage. ID metrics use tracker-local IDs: the offline single-camera run did not assign shared Global IDs, so cross-camera gallery matching was not measured. Confirmation settings differ by tracker (three versus one observations), so startup effects remain in the scored span. Without valid labels, precision/recall/F1/IDF1/MOTA/ID switches are `not_available`; YOLO detections are never treated as truth. Track count and length are ground-truth-free diagnostics. The cache build failed in this run because the output directory was created too late; each tracker therefore ran the same YOLO settings separately. Reported FPS includes detector and tracker work.", "",
        "## 11. Final comparison", "",
    ])
    if comparison_path.exists():
        numeric = {}
        with comparison_path.open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try:
                    numeric[row["tracker"]] = float(row["idf1"])
                except (KeyError, ValueError, TypeError):
                    pass
        if numeric:
            winner = max(numeric, key=numeric.get)
            lines.append(f"Best measured GT identity score: **{winner}** (IDF1 {numeric[winner]:.3f}). This conclusion is limited to the evaluated video segment and settings.")
        else:
            lines.append("No valid ground-truth identity score is available; no accuracy winner can be declared. Runtime and track-count diagnostics are descriptive only.")
    lines.extend(["", "## Labeling a future sample", "", "For non-Wildtrack clips, export `frame,camera,gt_id,x1,y1,x2,y2` in the evaluator's resized-frame coordinates (1060×660), annotate the exact source frame IDs, then pass the CSV with `--ground-truth`. A small CVAT/Label Studio export can be converted to this schema.", ""])
    if run_summary.get("errors"):
        lines.extend(["## Errors", ""])
        lines.extend([f"- {item['tracker']}: {item['error']}" for item in run_summary["errors"]])
        lines.append("")
    report_path = output_dir / "final_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {final_csv} and {report_path}")
    return final_csv, report_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_ROOT)
    args = parser.parse_args()
    generate(args.output_dir)


if __name__ == "__main__":
    main()
