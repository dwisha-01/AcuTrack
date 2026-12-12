"""Real-time camera evaluator with optional manual identity-event recording."""

from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path
import sys

import cv2
import numpy as np
from ultralytics import YOLO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "evaluation"

from . import config
from .dataset_evaluator import _tracker_factory
from .realtime_ground_truth import append_event
from .schema import PREDICTION_FIELDS

REALTIME_FIELDS = [*PREDICTION_FIELDS, "fps"]


def run(tracker_name: str, camera_device: int = 0, camera_name: str = config.CAMERA_NAME,
        output_dir: str | Path | None = None) -> Path | None:
    output_dir = Path(output_dir or (config.OUTPUT_ROOT / "realtime"))
    output_dir.mkdir(parents=True, exist_ok=True)
    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_path = output_dir / f"{tracker_name}_session_{session_id}.csv"
    events_path = output_dir / f"{tracker_name}_session_{session_id}_events.csv"
    camera = cv2.VideoCapture(camera_device)
    if not camera.isOpened():
        raise RuntimeError(f"Could not open camera device {camera_device}")
    model = YOLO(str(config.YOLO_MODEL))
    tracker, normalize, global_id_lookup = _tracker_factory(tracker_name, camera_name)
    previous_tracks = []
    frame_number = 0
    frame_times: list[float] = []
    records: list[dict[str, object]] = []
    recording = False
    saved_path: Path | None = None

    def save_records() -> None:
        nonlocal saved_path
        if not records:
            print("No recorded tracking rows to save.")
            return
        with session_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=REALTIME_FIELDS)
            writer.writeheader(); writer.writerows(records)
        saved_path = session_path
        print(f"Saved {len(records)} tracking rows to {session_path}")

    print("R start/stop recording | S save session | Q quit")
    print("Manual event keys: 1 enter, 2 leave, 3 reappear, 4 identity switch, 5 people count, 6 expected ID")
    event_map = {ord("1"): "person_enters", ord("2"): "person_leaves",
                 ord("3"): "person_reappears", ord("4"): "identity_switch_observed"}
    try:
        while True:
            ok, raw = camera.read()
            if not ok:
                break
            started = time.perf_counter()
            frame_number += 1
            frame = cv2.resize(raw, (config.FRAME_WIDTH, config.FRAME_HEIGHT))
            yolo_ran = frame_number % config.DETECT_EVERY_N == 0
            if yolo_ran:
                result = model(frame, classes=config.YOLO_CLASSES, verbose=False,
                               conf=config.YOLO_CONFIDENCE, iou=config.YOLO_IOU,
                               imgsz=config.YOLO_IMAGE_SIZE)[0]
                boxes = result.boxes
                if boxes is None or not len(boxes):
                    detections = np.empty((0, 6), dtype=np.float32)
                else:
                    detections = np.column_stack((boxes.xyxy.cpu().numpy(),
                                                  boxes.conf.cpu().numpy(),
                                                  boxes.cls.cpu().numpy())).astype(np.float32)
                if tracker_name == "deepsort":
                    previous_tracks = normalize(detections, frame)
                else:
                    previous_tracks = normalize(tracker.update(detections, frame), frame)
            elapsed = time.perf_counter() - started
            frame_times.append(elapsed)
            fps = 1.0 / elapsed if elapsed > 0 else 0.0
            shown = frame.copy()
            timestamp = datetime.now(timezone.utc).isoformat()
            for local_id, confidence, x1, y1, x2, y2 in previous_tracks:
                global_id = global_id_lookup(local_id)
                label = f"L{local_id}"
                if global_id is not None:
                    label += f" / G{global_id}"
                cv2.rectangle(shown, (int(x1), int(y1)), (int(x2), int(y2)), (30, 210, 70), 2)
                cv2.putText(shown, label, (int(x1), max(18, int(y1) - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 210, 70), 2)
                if recording:
                    records.append({
                        "frame": frame_number, "timestamp": timestamp,
                        "camera": camera_name, "tracker": tracker_name,
                        "local_id": local_id,
                        "global_id": global_id if global_id is not None else "not_available",
                        "confidence": confidence, "x1": x1, "y1": y1,
                        "x2": x2, "y2": y2,
                        "box_area": max(0.0, x2 - x1) * max(0.0, y2 - y1),
                        "fps": fps,
                    })
            cv2.putText(shown, f"{tracker_name} | {fps:.1f} FPS | "
                        f"REC {recording} | R record S save Q quit",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (20, 20, 230), 2)
            cv2.imshow(f"AccuTrack evaluation: {tracker_name}", shown)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                save_records()
                break
            if key in (ord("r"), ord("R")):
                recording = not recording
                print(f"Recording {'started' if recording else 'stopped'} at frame {frame_number}")
            elif key in (ord("s"), ord("S")):
                save_records()
            elif key in event_map:
                append_event(events_path, frame=frame_number, camera=camera_name,
                             event=event_map[key], timestamp=timestamp)
                print(f"Recorded event {event_map[key]} at frame {frame_number}")
            elif key in (ord("5"), ord("6")):
                if key == ord("5"):
                    value = input("Expected number of people: ").strip()
                    append_event(events_path, frame=frame_number, camera=camera_name,
                                 event="expected_number_of_people", expected_count=int(value),
                                 timestamp=timestamp)
                else:
                    value = input("Expected identity: ").strip()
                    append_event(events_path, frame=frame_number, camera=camera_name,
                                 event="expected_identity", expected_id=value,
                                 timestamp=timestamp)
    finally:
        camera.release()
        cv2.destroyAllWindows()
    return saved_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracker", choices=config.TRACKER_NAMES, required=True)
    parser.add_argument("--camera-device", type=int, default=0)
    parser.add_argument("--camera", default=config.CAMERA_NAME)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    run(args.tracker, args.camera_device, args.camera, args.output_dir)


if __name__ == "__main__":
    main()
