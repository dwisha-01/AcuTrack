"""Run one or all tracker evaluators under a shared dataset/realtime interface."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "evaluation"

from . import config


def _write_dataset_comparison(output_dir: Path) -> None:
    fields = ["tracker", "precision", "recall", "f1", "accuracy", "mota", "id_switches",
              "idf1", "fragmentation", "identity_continuity", "unique_local_ids",
              "unique_global_ids", "avg_track_length", "average_track_length", "longest_track", "fps",
              "processed_frames", "elapsed_seconds", "yolo_detections", "yolo_calls",
              "total_track_observations", "ground_truth_frames", "invalid_prediction_boxes"]
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in config.TRACKER_NAMES:
        path = output_dir / f"{name}_dataset_metrics.json"
        metrics = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        row = {field: metrics.get(field, "not_available") for field in fields}
        row["tracker"] = name
        row["avg_track_length"] = metrics.get("average_track_length", "not_available")
        rows.append(row)
    with (output_dir / "comparison_dataset.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dataset", "realtime"), required=True)
    parser.add_argument("--tracker", choices=(*config.TRACKER_NAMES, "all"), required=True)
    parser.add_argument("--video", type=Path, default=config.DEFAULT_VIDEO)
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument("--camera", default=config.CAMERA_NAME)
    parser.add_argument("--camera-device", type=int, default=0)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frame-step", type=int, default=config.SOURCE_FRAME_STEP,
                        help="Source frames to skip between evaluated frames")
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_ROOT)
    args = parser.parse_args()
    # Keep --help fast: loading Ultralytics, BoxMOT and the production app can
    # take tens of seconds and is unnecessary until after arguments are valid.
    from .dataset_evaluator import build_detection_cache, evaluate_dataset
    from .realtime_evaluator import run as run_realtime
    args.output_dir.mkdir(parents=True, exist_ok=True)
    detection_cache = None
    detection_cache_seconds = None
    detection_cache_error = None
    if args.mode == "dataset" and args.tracker == "all" and args.max_frames is not None:
        try:
            detection_cache, detection_cache_seconds = build_detection_cache(
                args.video, start_frame=args.start_frame, max_frames=args.max_frames,
                frame_step=args.frame_step, output_path=args.output_dir / "shared_detections.json")
            print(f"Cached shared YOLO detections in {detection_cache_seconds:.2f}s: {detection_cache}")
        except Exception as exc:
            detection_cache_error = repr(exc)
            print(f"Detection cache failed; each tracker will run the same detector settings: {exc}")
            (args.output_dir / "run.log").write_text(
                f"Shared detection cache failed: {exc}\nFalling back to identical per-tracker YOLO settings.\n",
                encoding="utf-8")
    selected = config.TRACKER_NAMES if args.tracker == "all" else (args.tracker,)
    if args.mode == "dataset" and args.ground_truth is None:
        wildtrack_gt = config.PROJECT_ROOT / "Wildtrack" / "annotations_positions"
        if wildtrack_gt.is_dir():
            args.ground_truth = wildtrack_gt
    run_log = args.output_dir / "run.log"
    errors = []
    run_started = time.perf_counter()
    for name in selected:
        try:
            if args.mode == "dataset":
                evaluate_dataset(name, args.video, args.ground_truth, camera=args.camera,
                                 max_frames=args.max_frames, start_frame=args.start_frame,
                                 output_dir=args.output_dir, frame_step=args.frame_step,
                                 detection_cache=detection_cache)
            else:
                run_realtime(name, args.camera_device, args.camera,
                             args.output_dir / "realtime")
        except Exception as exc:
            import traceback
            detail = traceback.format_exc()
            errors.append({"tracker": name, "error": repr(exc), "traceback": detail})
            print(f"ERROR {name}: {exc}")
            with run_log.open("a", encoding="utf-8") as f:
                f.write(f"\n[{name}] {detail}\n")
    if args.mode == "dataset":
        _write_dataset_comparison(args.output_dir)
    try:
        import torch
        device = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    except Exception:
        device = "unknown"
    metadata = {
        "mode": args.mode, "video": str(args.video.resolve()) if args.mode == "dataset" else None,
        "ground_truth": str(args.ground_truth.resolve()) if args.ground_truth else None,
        "camera": args.camera, "trackers": list(selected), "start_frame": args.start_frame,
        "max_processed_frames": args.max_frames, "frame_step": args.frame_step,
        "yolo_model": str(config.YOLO_MODEL), "yolo_classes": config.YOLO_CLASSES,
        "yolo_confidence": config.YOLO_CONFIDENCE, "yolo_iou": config.YOLO_IOU,
        "yolo_image_size": config.YOLO_IMAGE_SIZE,
        "detection_every_n_processed_frames": config.DETECT_EVERY_N,
        "device": device, "platform": platform.platform(),
        "shared_detection_cache": str(detection_cache.resolve()) if detection_cache else None,
        "detection_cache_error": detection_cache_error,
        "detection_cache_elapsed_seconds": detection_cache_seconds,
        "elapsed_seconds": round(time.perf_counter() - run_started, 3), "errors": errors,
    }
    if args.mode == "dataset":
        metadata["tracker_metrics"] = {}
        for name in selected:
            metrics_path = args.output_dir / f"{name}_dataset_metrics.json"
            if metrics_path.exists():
                metadata["tracker_metrics"][name] = json.loads(metrics_path.read_text(encoding="utf-8"))
    (args.output_dir / "run_summary.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
