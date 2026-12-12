"""Run a 100-source-frame OC-SORT smoke test using AccuTrack cadence/settings."""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from boxmot.trackers.ocsort.ocsort import OcSort
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
VIDEO = ROOT / "Wildtrack" / "cam1.mp4"
OUTPUT = ROOT / "outputs" / "ocsort_smoke.csv"
SOURCE_FRAMES = 100
FRAME_STEP = 2
DETECT_EVERY_N = 2
FRAME_SIZE = (1060, 660)
CSV_FIELDS = [
    "frame", "processed", "yolo_ran", "ocsort_updated", "local_id",
    "confidence", "x1", "y1", "x2", "y2", "box_area",
]


def run() -> tuple[int, int, int]:
    cap = cv2.VideoCapture(str(VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO}")

    model = YOLO(str(ROOT / "yolov8n.pt"))
    tracker = OcSort(
        max_age=90,
        det_thresh=0.35,
        min_hits=1,
        iou_threshold=0.30,
        delta_t=3,
        inertia=0.20,
    )
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    processed_frames = 0
    detection_count = 0
    track_ids: set[int] = set()
    previous_tracks = np.empty((0, 8), dtype=np.float32)

    try:
        with OUTPUT.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            writer.writeheader()
            for source_index in range(SOURCE_FRAMES):
                print(f"Processing frame {source_index + 1}/{SOURCE_FRAMES}", flush=True)

                # Match app.py's source cadence: read frame 0, skip frame 1,
                # read frame 2, and so on. No detections are made on skipped frames.
                if source_index % FRAME_STEP:
                    if not cap.grab():
                        break
                    writer.writerow({
                        "frame": source_index, "processed": False,
                        "yolo_ran": False, "ocsort_updated": False,
                    })
                    continue

                ok, raw = cap.read()
                if not ok:
                    break
                processed_frames += 1
                frame = cv2.resize(raw, FRAME_SIZE)
                yolo_ran = processed_frames % DETECT_EVERY_N == 0
                if yolo_ran:
                    result = model(
                        frame, classes=[0], verbose=False,
                        conf=0.35, iou=0.50, imgsz=480,
                    )[0]
                    boxes = result.boxes
                    if boxes is None or len(boxes) == 0:
                        detections = np.empty((0, 6), dtype=np.float32)
                    else:
                        detection_count += len(boxes)
                        detections = np.column_stack((
                            boxes.xyxy.cpu().numpy(),
                            boxes.conf.cpu().numpy(),
                            boxes.cls.cpu().numpy(),
                        )).astype(np.float32)
                    raw_tracks = tracker.update(detections, frame)
                    previous_tracks = (
                        np.asarray(raw_tracks, dtype=np.float32).reshape(-1, 8)
                        if raw_tracks is not None and np.asarray(raw_tracks).size
                        else np.empty((0, 8), dtype=np.float32)
                    )
                tracks = previous_tracks
                rows = []
                for track in tracks:
                    # The AccuTrack OC-SORT adapter converts BoxMOT's zero-based
                    # track IDs to one-based local IDs.
                    local_id = int(track[4]) + 1
                    track_ids.add(local_id)
                    x1, y1, x2, y2 = map(float, track[:4])
                    rows.append({
                        "frame": source_index, "processed": True,
                        "yolo_ran": yolo_ran, "ocsort_updated": yolo_ran,
                        "local_id": local_id, "confidence": float(track[5]),
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "box_area": max(0.0, x2 - x1) * max(0.0, y2 - y1),
                    })
                if rows:
                    writer.writerows(rows)
                else:
                    writer.writerow({
                        "frame": source_index, "processed": True,
                        "yolo_ran": yolo_ran, "ocsort_updated": yolo_ran,
                    })
    finally:
        cap.release()

    print(f"Processed frames: {processed_frames}")
    print(f"Detections: {detection_count}")
    print(f"Unique local tracks: {len(track_ids)}")
    print(f"CSV: {OUTPUT}")
    return processed_frames, detection_count, len(track_ids)


if __name__ == "__main__":
    run()
