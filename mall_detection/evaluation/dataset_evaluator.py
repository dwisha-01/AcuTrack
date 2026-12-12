"""Evaluate one BoxMOT/AccuTrack tracker on the shared video and cadence."""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "evaluation"

from . import config
from .ground_truth import load_ground_truth
from .metrics import calculate_metrics
from .schema import PREDICTION_FIELDS, PredictionRecord, prediction_from_row


EXTRA_FIELDS = ["row_type", "detection_index", "yolo_ran", "ocsort_updated",
                "yolo_detection_count", "processing_ms"]


def build_detection_cache(video: str | Path, *, start_frame: int, max_frames: int,
                          frame_step: int, output_path: str | Path) -> tuple[Path, float]:
    """Run YOLO once and save frame-keyed detections for all tracker adapters."""
    video, output_path = Path(video), Path(output_path)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    model = YOLO(str(config.YOLO_MODEL))
    cache: dict[str, list[list[float]]] = {}
    processed = 0
    started = time.perf_counter()
    try:
        while processed < max_frames:
            if processed:
                for _ in range(frame_step - 1):
                    if not cap.grab():
                        break
            ok, raw = cap.read()
            if not ok:
                break
            source_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
            processed += 1
            if processed % config.DETECT_EVERY_N != 0:
                continue
            frame = cv2.resize(raw, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            result = model(frame, classes=config.YOLO_CLASSES, verbose=False,
                           conf=config.YOLO_CONFIDENCE, iou=config.YOLO_IOU,
                           imgsz=config.YOLO_IMAGE_SIZE)[0]
            boxes = result.boxes
            if boxes is not None and len(boxes):
                dets = np.column_stack((boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy(),
                                        boxes.cls.cpu().numpy())).astype(np.float32)
                cache[str(source_index)] = dets.tolist()
            else:
                cache[str(source_index)] = []
    finally:
        cap.release()
    output_path.write_text(json.dumps(cache), encoding="utf-8")
    return output_path, time.perf_counter() - started


def recalculate_metrics(tracker_name: str, *, ground_truth_path: str | Path,
                        camera: str, output_dir: str | Path,
                        iou_threshold: float = config.EVALUATION_IOU_THRESHOLD) -> dict[str, Any]:
    """Re-score saved track rows after annotation frame mapping validation."""
    output_dir = Path(output_dir)
    metrics_path = output_dir / f"{tracker_name}_dataset_metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = list(csv.DictReader((output_dir / f"{tracker_name}_dataset_predictions.csv").open(
        newline="", encoding="utf-8-sig")))
    predictions = [prediction_from_row(r) for r in rows if r.get("row_type") == "TRACK"]
    times = {}
    for row in rows:
        if row.get("processing_ms"):
            times[int(row["frame"])] = float(row["processing_ms"])
    result = calculate_metrics(predictions, None, processed_frames=int(metrics["processed_frames"]),
                               elapsed_seconds=float(metrics["elapsed_seconds"]),
                               frame_times_ms=list(times.values()))
    gt = load_ground_truth(ground_truth_path, camera=camera)
    start, end = int(metrics.get("start_frame", 0)), int(metrics["end_frame"])
    step = int(metrics.get("actual_frame_step", config.SOURCE_FRAME_STEP))
    gt = [g for g in gt if start <= g.frame <= end and (g.frame - start) % step == 0]
    sx, sy = config.FRAME_WIDTH / 1920.0, config.FRAME_HEIGHT / 1080.0
    gt = [type(g)(g.frame, g.camera, g.gt_id, g.x1*sx, g.y1*sy, g.x2*sx, g.y2*sy) for g in gt]
    gt_frames = {g.frame for g in gt}
    gt_predictions = [p for p in predictions if p.frame in gt_frames]
    gt_metrics = calculate_metrics(gt_predictions, gt, iou_threshold=iou_threshold)
    for key in ("precision", "recall", "f1", "accuracy", "accuracy_definition", "tp", "fp",
                "fn", "mota", "id_switches", "id_switch_rate", "idf1", "fragmentation",
                "identity_continuity"):
        result[key] = gt_metrics[key]
    result["ground_truth_frames"] = len(gt_frames)
    result["ground_truth_observations"] = len(gt)
    result.update({k: v for k, v in metrics.items() if k not in result})
    result["ground_truth_frame_scale"] = 6
    result["ground_truth_mapping_note"] = "Wildtrack 10 Hz annotation frame multiplied by 6 to match 59.94 Hz source-video frame numbering"
    result["evaluation_iou_threshold"] = iou_threshold
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def _tracker_factory(name: str, camera: str) -> tuple[Any, Any, Any]:
    """Return tracker, output normalizer, and runtime-only Global ID lookup."""
    if name == "strongsort":
        import app as acu
        acu.trackers[camera] = None
        tracker = acu.get_tracker(camera)
        def normalize(output: Any, _frame: np.ndarray) -> list[tuple[int, float, float, float, float, float]]:
            rows = np.asarray(output) if output is not None else np.empty((0, 8))
            if not rows.size:
                return []
            rows = rows.reshape(-1, rows.shape[-1])
            return [(int(r[4]), float(r[5]), *map(float, r[:4])) for r in rows]
        def gid_lookup(local_id: int) -> int | str | None:
            return acu.local_to_global.get((camera, local_id))
        return tracker, normalize, gid_lookup

    if name == "ocsort":
        from boxmot.trackers.ocsort.ocsort import OcSort
        tracker = OcSort(**config.OCSORT_PARAMS)
        def normalize(output: Any, _frame: np.ndarray) -> list[tuple[int, float, float, float, float, float]]:
            rows = np.asarray(output) if output is not None else np.empty((0, 8))
            if not rows.size:
                return []
            rows = rows.reshape(-1, 8)
            # Match AccuTrack's OC-SORT adapter, which adds one to BoxMOT IDs.
            return [(int(r[4]) + 1, float(r[5]), *map(float, r[:4])) for r in rows]
        return tracker, normalize, lambda _local_id: None

    if name == "deepsort":
        from deep_sort_realtime.deepsort_tracker import DeepSort
        from reid_search import extract_reid_embedding
        tracker = DeepSort(**config.DEEPSORT_PARAMS)
        confidences: dict[int, float] = {}
        def update(detections: np.ndarray, frame: np.ndarray) -> list[tuple[int, float, float, float, float, float]]:
            height, width = frame.shape[:2]
            raw_dets, embeds, supplementary = [], [], []
            for x1, y1, x2, y2, confidence, cls in detections:
                left, top = max(0, int(x1)), max(0, int(y1))
                right, bottom = min(width, int(x2)), min(height, int(y2))
                if right <= left or bottom <= top:
                    continue
                emb = extract_reid_embedding(frame[top:bottom, left:right])
                if emb is None:
                    continue
                raw_dets.append(([left, top, right - left, bottom - top], float(confidence), str(int(cls))))
                embeds.append(np.asarray(emb, dtype=np.float32).reshape(-1))
                supplementary.append({"embedding": embeds[-1], "confidence": float(confidence)})
            tracks = tracker.update_tracks(raw_dets, embeds=embeds, others=supplementary)
            output = []
            for track in tracks:
                # Count only tracks updated by a detection on this frame;
                # stale predictions would otherwise inflate observations.
                if not track.is_confirmed() or track.time_since_update != 0:
                    continue
                local_id = int(track.track_id)
                details = track.get_det_supplementary()
                if track.time_since_update == 0 and isinstance(details, dict):
                    confidences[local_id] = float(details.get("confidence", 1.0))
                x1, y1, x2, y2 = map(float, track.to_ltrb())
                if x2 > x1 and y2 > y1:
                    output.append((local_id, confidences.get(local_id, 0.0), x1, y1, x2, y2))
            return output
        return tracker, update, lambda _local_id: None

    raise ValueError(f"Unsupported tracker {name!r}; choose {', '.join(config.TRACKER_NAMES)}")


def evaluate_dataset(tracker_name: str, video: str | Path = config.DEFAULT_VIDEO,
                     ground_truth_path: str | Path | None = None,
                     *, camera: str = config.CAMERA_NAME, max_frames: int | None = None,
                     start_frame: int = 0, frame_step: int = config.SOURCE_FRAME_STEP,
                     detection_cache: str | Path | None = None,
                     output_dir: str | Path = config.OUTPUT_ROOT,
                     iou_threshold: float = config.EVALUATION_IOU_THRESHOLD) -> dict[str, Any]:
    if tracker_name not in config.TRACKER_NAMES:
        raise ValueError(f"tracker must be one of {config.TRACKER_NAMES}")
    video = Path(video)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = output_dir / f"{tracker_name}_dataset_predictions.csv"
    metrics_path = output_dir / f"{tracker_name}_dataset_metrics.json"
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")
    if frame_step < 1 or start_frame < 0 or (max_frames is not None and max_frames < 1):
        raise ValueError("frame_step/max_frames must be positive and start_frame non-negative")
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    cached = json.loads(Path(detection_cache).read_text(encoding="utf-8")) if detection_cache else None
    model = YOLO(str(config.YOLO_MODEL)) if cached is None else None
    tracker, update_tracker, global_id_lookup = _tracker_factory(tracker_name, camera)
    predictions: list[PredictionRecord] = []
    frame_times_ms: list[float] = []
    processed = 0
    source_index = start_frame
    previous_tracks: list[tuple[int, float, float, float, float, float]] = []
    yolo_detection_count = 0
    yolo_calls = 0
    started = time.perf_counter()

    try:
        with prediction_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=[*PREDICTION_FIELDS, *EXTRA_FIELDS])
            writer.writeheader()
            while max_frames is None or processed < max_frames:
                if processed:
                    for _ in range(frame_step - 1):
                        if not cap.grab():
                            break
                ok, raw = cap.read()
                if not ok:
                    break
                source_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                processed += 1
                begin = time.perf_counter()
                timestamp = datetime.now(timezone.utc).isoformat()
                frame = cv2.resize(raw, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
                yolo_ran = processed % config.DETECT_EVERY_N == 0
                dets = np.empty((0, 6), dtype=np.float32)
                if yolo_ran:
                    yolo_calls += 1
                    if cached is not None:
                        dets = np.asarray(cached.get(str(source_index), []), dtype=np.float32).reshape(-1, 6)
                    else:
                        result = model(
                            frame, classes=config.YOLO_CLASSES, verbose=False,
                            conf=config.YOLO_CONFIDENCE, iou=config.YOLO_IOU,
                            imgsz=config.YOLO_IMAGE_SIZE,
                        )[0]
                        boxes = result.boxes
                        if boxes is not None and len(boxes):
                            dets = np.column_stack((boxes.xyxy.cpu().numpy(),
                                                   boxes.conf.cpu().numpy(),
                                                   boxes.cls.cpu().numpy())).astype(np.float32)
                    yolo_detection_count += len(dets)
                    for det_index, det in enumerate(dets):
                        writer.writerow({
                            "frame": source_index, "timestamp": timestamp, "camera": camera,
                            "tracker": tracker_name, "local_id": "",
                            "global_id": "not_available", "confidence": float(det[4]),
                            "x1": float(det[0]), "y1": float(det[1]),
                            "x2": float(det[2]), "y2": float(det[3]),
                            "box_area": max(0.0, float(det[2] - det[0])) * max(0.0, float(det[3] - det[1])),
                            "row_type": "YOLO_DETECTION", "detection_index": det_index,
                            "yolo_ran": True, "ocsort_updated": False,
                            "yolo_detection_count": len(dets), "processing_ms": "",
                        })
                    if tracker_name == "deepsort":
                        previous_tracks = update_tracker(dets, frame)
                    else:
                        previous_tracks = update_tracker(tracker.update(dets, frame), frame)
                elapsed_ms = (time.perf_counter() - begin) * 1000.0
                frame_times_ms.append(elapsed_ms)
                if previous_tracks:
                    for local_id, confidence, x1, y1, x2, y2 in previous_tracks:
                        gid = global_id_lookup(local_id)
                        record = PredictionRecord(
                            frame=source_index, timestamp=timestamp, camera=camera,
                            tracker=tracker_name, local_id=local_id, global_id=gid,
                            confidence=confidence, x1=x1, y1=y1, x2=x2, y2=y2,
                        )
                        predictions.append(record)
                        writer.writerow({**record.to_dict(),
                                         "global_id": gid if gid is not None else "not_available",
                                         "row_type": "TRACK",
                                         "detection_index": "", "yolo_ran": yolo_ran,
                                         "ocsort_updated": yolo_ran,
                                         "yolo_detection_count": len(dets),
                                         "processing_ms": round(elapsed_ms, 4)})
                else:
                    writer.writerow({"frame": source_index, "timestamp": timestamp,
                                     "camera": camera, "tracker": tracker_name,
                                     "global_id": "not_available", "row_type": "FRAME",
                                     "yolo_ran": yolo_ran,
                                     "ocsort_updated": yolo_ran,
                                     "yolo_detection_count": len(dets),
                                     "processing_ms": round(elapsed_ms, 4)})
    finally:
        cap.release()

    elapsed = time.perf_counter() - started
    gt = load_ground_truth(ground_truth_path, camera=camera) if ground_truth_path else None
    predictions_for_gt = predictions
    if gt:
        # Wildtrack ships a sparse annotation every five source frames. Only
        # compare on annotated source-frame IDs, and scale its 1920x1080 boxes
        # into the evaluator's exact resized image coordinate system.
        sx, sy = config.FRAME_WIDTH / 1920.0, config.FRAME_HEIGHT / 1080.0
        end_frame = source_index if processed else start_frame - 1
        gt = [type(g)(g.frame, g.camera, g.gt_id, g.x1 * sx, g.y1 * sy,
                      g.x2 * sx, g.y2 * sy) for g in gt
              if start_frame <= g.frame <= end_frame and (g.frame - start_frame) % frame_step == 0]
        gt_frames = {g.frame for g in gt}
        predictions_for_gt = [p for p in predictions if p.frame in gt_frames]
    metrics = calculate_metrics(
        predictions, None, iou_threshold=iou_threshold,
        processed_frames=processed, elapsed_seconds=elapsed, frame_times_ms=frame_times_ms,
    )
    if gt:
        gt_metrics = calculate_metrics(predictions_for_gt, gt, iou_threshold=iou_threshold)
        for key in ("precision", "recall", "f1", "accuracy", "accuracy_definition", "tp",
                    "fp", "fn", "mota", "id_switches", "id_switch_rate", "idf1",
                    "fragmentation", "identity_continuity"):
            metrics[key] = gt_metrics[key]
        metrics["ground_truth_frames"] = len({g.frame for g in gt})
        metrics["ground_truth_observations"] = len(gt)
    metrics.update({
        "tracker": tracker_name, "video": str(video), "camera": camera,
        "yolo_model": str(config.YOLO_MODEL), "yolo_confidence": config.YOLO_CONFIDENCE,
        "yolo_iou": config.YOLO_IOU, "yolo_imgsz": config.YOLO_IMAGE_SIZE,
        "source_frame_step": config.SOURCE_FRAME_STEP,
        "actual_frame_step": frame_step,
        "start_frame": start_frame,
        "end_frame": source_index if processed else None,
        "detect_every_n_processed_frames": config.DETECT_EVERY_N,
        "yolo_detections": yolo_detection_count,
        "yolo_calls": yolo_calls,
        "ground_truth": str(ground_truth_path) if ground_truth_path else "not_available",
        "detection_cache": str(Path(detection_cache).resolve()) if detection_cache else "disabled",
        "evaluation_iou_threshold": iou_threshold,
    })
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"{tracker_name}: {processed} processed frames, {len(predictions)} tracked rows; "
          f"predictions={prediction_path}; metrics={metrics_path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker", choices=config.TRACKER_NAMES, required=True)
    parser.add_argument("--video", type=Path, default=config.DEFAULT_VIDEO)
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument("--camera", default=config.CAMERA_NAME)
    parser.add_argument("--max-frames", type=int)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--frame-step", type=int, default=config.SOURCE_FRAME_STEP)
    parser.add_argument("--output-dir", type=Path, default=config.OUTPUT_ROOT)
    parser.add_argument("--iou-threshold", type=float, default=config.EVALUATION_IOU_THRESHOLD)
    args = parser.parse_args()
    evaluate_dataset(args.tracker, args.video, args.ground_truth, camera=args.camera,
                     max_frames=args.max_frames, start_frame=args.start_frame,
                     frame_step=args.frame_step, output_dir=args.output_dir,
                     iou_threshold=args.iou_threshold)


if __name__ == "__main__":
    main()
