"""Record AccuTrack's existing StrongSORT pipeline to CSV for evaluation.

Run from ``mall_detection`` so model and video paths resolve as in app.py.
The runner intentionally follows the application's source-frame stepping,
YOLO cadence, tracker-update cadence, embedding extraction and GID decisions.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np

import app as acu


CSV_FIELDS = [
    "frame", "processed_frame", "timestamp", "camera", "yolo_inference", "track_update",
    "detection_index", "x1", "y1", "x2", "y2", "bbox_area",
    "yolo_confidence", "local_track_id", "global_id", "embedding_present",
    "embedding_dimension", "embedding_norm", "best_global_distance",
    "second_best_global_distance", "matching_threshold", "match_accepted",
    "new_global_id", "tracker_algorithm", "video_name",
]
EVENT_FIELDS = [
    "frame", "timestamp", "camera", "event", "previous_local_id",
    "new_local_id", "previous_global_id", "current_global_id",
]


def _number(value: Any) -> str | float | int:
    if value is None:
        return ""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return ""
    return value if math.isfinite(value) else ""


def _reset_in_memory_state(camera: str) -> None:
    """Isolate a diagnostic run without changing any configured thresholds."""
    acu.trackers[camera] = None
    with acu.gallery_lock:
        acu.global_gallery.clear()
        acu.global_face_gallery.clear()
        acu.local_to_global.clear()
        acu.global_last_seen.clear()
        acu.next_global_id = 1
        acu._global_id_diagnostic_seen.clear()
        acu.face_aligned_tracks.clear()
        acu.track_last_face_check.clear()
    acu.last_db_sighting_time.clear()


def _make_track_status_map(tracker: Any) -> dict[int, str]:
    statuses: dict[int, str] = {}
    for track in getattr(getattr(tracker, "tracker", None), "tracks", []):
        tsu = getattr(track, "time_since_update", 0)
        statuses[track.id] = "ACTIVE" if tsu == 0 else ("COASTING" if tsu <= 15 else "STALE")
    return statuses


def _track_embedding(tracker: Any, local_id: int) -> np.ndarray | None:
    for track in getattr(getattr(tracker, "tracker", None), "tracks", []):
        if track.id == local_id and track.features is not None and len(track.features):
            emb = np.asarray(track.features[-1])
            return emb / (np.linalg.norm(emb) + 1e-8)
    return None


def _id_change_events(camera: str, frame: int, timestamp: str,
                      gid_to_local: dict[int, int], local_to_gid: dict[int, int],
                      previous_gid_to_local: dict[int, int],
                      previous_local_to_gid: dict[int, int]) -> list[dict[str, Any]]:
    """Compare adjacent inference states; this does not infer person identity."""
    events = []
    for gid, local_id in gid_to_local.items():
        old_local_id = previous_gid_to_local.get(gid)
        if old_local_id is not None and old_local_id != local_id:
            events.append({
                "frame": frame, "timestamp": timestamp, "camera": camera,
                "event": "LOCAL_ID_CHANGE", "previous_local_id": old_local_id,
                "new_local_id": local_id, "previous_global_id": gid,
                "current_global_id": gid,
            })
    for local_id, gid in local_to_gid.items():
        old_gid = previous_local_to_gid.get(local_id)
        if old_gid is not None and old_gid != gid:
            events.append({
                "frame": frame, "timestamp": timestamp, "camera": camera,
                "event": "GLOBAL_ID_CHANGE", "previous_local_id": local_id,
                "new_local_id": local_id, "previous_global_id": old_gid,
                "current_global_id": gid,
            })
    return events


def _process_track_frame(
    camera: str,
    tracker: Any,
    tracks: np.ndarray,
    frame: np.ndarray,
    run_detection: bool,
    diagnostics: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    statuses = _make_track_status_map(tracker)
    active_gids, ghost_claims = acu.reserve_existing_global_ids(camera, tracks, statuses)
    claimed_gids = set(active_gids)
    ordered = sorted(tracks, key=lambda tr: 0 if statuses.get(int(tr[4]), "ACTIVE") == "ACTIVE" else 1)
    rows: list[dict[str, Any]] = []

    for tr in ordered:
        x1, y1, x2, y2 = (int(v) for v in tr[:4])
        local_id = int(tr[4])
        conf = float(tr[5]) if len(tr) > 5 else None
        area = max(0, x2 - x1) * max(0, y2 - y1)
        key = (camera, local_id)
        fallback_gid = -(acu.CAMERA_INDEX[camera] * 100000 + local_id + 1)
        gid = acu.local_to_global.get(key, fallback_gid)
        embedding = None

        if run_detection:
            status = statuses.get(local_id, "ACTIVE")
            should_match = status == "ACTIVE" or (key in acu.local_to_global and acu.local_to_global[key] > 0)
            if should_match:
                embedding = _track_embedding(tracker, local_id)
                if embedding is not None:
                    # The app deduplicates these diagnostic events per binding.
                    # Clear only that diagnostic cache each inference frame so
                    # this CSV can capture each real decision; matching state is
                    # untouched.
                    acu._global_id_diagnostic_seen.clear()
                    gid = acu.match_or_register(
                        camera, local_id, embedding,
                        exclude_gids=claimed_gids,
                        box_area=area,
                        frame=frame,
                        bbox=(x1, y1, x2, y2),
                        confidence=conf if conf is not None else 1.0,
                        current_zone=None,
                        run_face_detection=True,
                        ghost_claims=ghost_claims,
                    )
                    claimed_gids.add(gid)
                    ghost_claims.pop(gid, None)
        else:
            # No new embedding or matching operation happened on this frame.
            embedding = None

        diag = diagnostics.get(local_id, {}) if run_detection else {}
        det_index: Any = ""
        if run_detection and len(tr) > 7:
            try:
                candidate = int(tr[7])
                if candidate >= 0:
                    det_index = candidate
            except (TypeError, ValueError):
                pass
        rows.append({
            "detection_index": det_index,
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "bbox_area": area,
            "yolo_confidence": _number(conf) if run_detection else "",
            "local_track_id": local_id,
            "global_id": gid,
            "embedding_present": bool(embedding is not None) if run_detection else False,
            "embedding_dimension": int(embedding.size) if embedding is not None else "",
            "embedding_norm": _number(np.linalg.norm(embedding)) if embedding is not None else "",
            "best_global_distance": _number(diag.get("best_cosine_distance")),
            "second_best_global_distance": _number(diag.get("second_best_cosine_distance")),
            "matching_threshold": _number(diag.get("actual_threshold")),
            "match_accepted": (
                diag.get("decision") in ("match", "existing_binding")
                if diag else ""
            ),
            "new_global_id": diag.get("decision") == "new_gid" if diag else "",
        })
    return rows


def run(video: Path, output: Path, events_output: Path, camera: str,
        start_frame: int = 0, max_frames: int | None = None) -> tuple[int, int, int]:
    _reset_in_memory_state(camera)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    model = acu._load_yolo()
    tracker = acu.get_tracker(camera)
    prev_tracks = np.empty((0, 7), dtype=float)
    diagnostics: dict[int, dict[str, Any]] = {}
    old_emit = acu.emit_global_id_diagnostic
    old_diag_flag = acu.STRONGSORT_DIAGNOSTICS
    old_db_put = acu.db_queue.put
    event_rows: list[dict[str, Any]] = []
    data_rows = 0
    frame_ordinal = 0
    processed_count = 0
    previous_gid_to_local: dict[int, int] = {}
    previous_local_to_gid: dict[int, int] = {}
    source_index = start_frame

    def capture_diagnostic(event: dict[str, Any]) -> None:
        diagnostics[int(event["local_track_id"])] = dict(event)

    acu.emit_global_id_diagnostic = capture_diagnostic
    acu.STRONGSORT_DIAGNOSTICS = False
    # match_or_register's DB write is an app side effect, irrelevant to this
    # isolated evaluation; suppress queue insertion for the runner's lifetime.
    acu.db_queue.put = lambda *args, **kwargs: None
    output.parent.mkdir(parents=True, exist_ok=True)
    events_output.parent.mkdir(parents=True, exist_ok=True)

    try:
        with output.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
            while max_frames is None or frame_ordinal < max_frames:
                ok, raw = cap.read()
                if not ok:
                    break
                if frame_ordinal and acu.FRAME_STEP > 1:
                    # The app grabs FRAME_STEP-1 source frames before each read.
                    for _ in range(acu.FRAME_STEP - 1):
                        if not cap.grab():
                            break
                        source_index += 1
                source_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                frame = cv2.resize(raw, (acu.FRAME_W, acu.FRAME_H))
                frame_ordinal += 1
                processed_count += 1
                run_detection = processed_count % acu.DETECT_EVERY_N == 0
                detection_rows: list[dict[str, Any]] = []

                if run_detection:
                    results = model(frame, classes=[0], verbose=False, conf=0.35, iou=0.50, imgsz=480)
                    dets = np.empty((0, 6))
                    boxes = results[0].boxes
                    if boxes is not None and len(boxes) > 0:
                        dets = np.column_stack([
                            boxes.xyxy.cpu().numpy(),
                            boxes.conf.cpu().numpy(),
                            boxes.cls.cpu().numpy(),
                        ])
                    tracks = tracker.update(dets, frame)
                    prev_tracks = tracks
                    diagnostics.clear()
                    tracks = acu.deduplicate_tracks(tracks)
                    # Keep unassociated YOLO detections visible in the CSV.
                    for di, det in enumerate(dets):
                        detection_rows.append({
                            "detection_index": di, "x1": det[0], "y1": det[1],
                            "x2": det[2], "y2": det[3],
                            "bbox_area": max(0.0, det[2] - det[0]) * max(0.0, det[3] - det[1]),
                            "yolo_confidence": _number(det[4]),
                            "local_track_id": "", "global_id": "",
                            "embedding_present": "", "embedding_dimension": "",
                            "embedding_norm": "", "best_global_distance": "",
                            "second_best_global_distance": "", "matching_threshold": "",
                            "match_accepted": "", "new_global_id": "",
                        })
                else:
                    # This mirrors app.py: use the prior track list for display,
                    # without pretending a detection or tracker update occurred.
                    tracks = prev_tracks
                    tracks = acu.deduplicate_tracks(tracks)

                acu._global_id_diagnostic_seen.clear()
                track_rows = _process_track_frame(
                    camera, tracker, tracks, frame, run_detection, diagnostics
                )
                if run_detection:
                    print(f"[diagnostic] frame={source_index} detections={len(dets)} tracks={len(tracks)} csv_track_rows={len(track_rows)}")
                time_text = f"{source_index / fps:.6f}"
                base = {
                    "frame": source_index, "processed_frame": frame_ordinal,
                    "timestamp": time_text, "camera": camera,
                    "yolo_inference": run_detection, "track_update": run_detection,
                    "tracker_algorithm": "StrongSORT+OSNet", "video_name": video.name,
                }
                if track_rows:
                    for row in track_rows:
                        writer.writerow({**base, **row})
                        data_rows += 1
                    if run_detection:
                        associated = {
                            int(row["detection_index"])
                            for row in track_rows
                            if row["detection_index"] != ""
                        }
                        for row in detection_rows:
                            if row["detection_index"] not in associated:
                                writer.writerow({**base, **row})
                                data_rows += 1
                else:
                    # A frame with detections but no tracks still emits its YOLO rows.
                    rows = detection_rows or [{
                        "detection_index": "", "x1": "", "y1": "", "x2": "", "y2": "",
                        "bbox_area": "", "yolo_confidence": "", "local_track_id": "",
                        "global_id": "", "embedding_present": "", "embedding_dimension": "",
                        "embedding_norm": "", "best_global_distance": "",
                        "second_best_global_distance": "", "matching_threshold": "",
                        "match_accepted": "", "new_global_id": "",
                    }]
                    for row in rows:
                        writer.writerow({**base, **row})
                        data_rows += 1
                if run_detection:
                    current_gid_to_local: dict[int, int] = {}
                    current_local_to_gid: dict[int, int] = {}
                    for row in track_rows:
                        gid = int(row["global_id"])
                        lid = int(row["local_track_id"])
                        current_gid_to_local[gid] = lid
                        current_local_to_gid[lid] = gid
                    event_rows.extend(_id_change_events(
                        camera, source_index, time_text,
                        current_gid_to_local, current_local_to_gid,
                        previous_gid_to_local, previous_local_to_gid,
                    ))
                    previous_gid_to_local = current_gid_to_local
                    previous_local_to_gid = current_local_to_gid
    finally:
        acu.emit_global_id_diagnostic = old_emit
        acu.STRONGSORT_DIAGNOSTICS = old_diag_flag
        acu.db_queue.put = old_db_put
        cap.release()

    with events_output.open("w", newline="", encoding="utf-8") as event_file:
        event_writer = csv.DictWriter(event_file, fieldnames=EVENT_FIELDS)
        event_writer.writeheader()
        event_writer.writerows(event_rows)
    return frame_ordinal, data_rows, len(event_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Input video path")
    parser.add_argument("--output", type=Path, default=Path("outputs/strongsort_diagnostic.csv"))
    parser.add_argument("--events-output", type=Path, default=Path("outputs/strongsort_id_events.csv"))
    parser.add_argument("--camera", default="cam1", choices=sorted(acu.CAMERA_INDEX))
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=None,
                        help="Maximum processed frames (after app-style source stepping)")
    args = parser.parse_args()
    if args.start_frame < 0 or (args.max_frames is not None and args.max_frames <= 0):
        parser.error("--start-frame must be >= 0 and --max-frames must be > 0")
    count, rows, events = run(args.video, args.output, args.events_output,
                              args.camera, args.start_frame, args.max_frames)
    print(f"Processed frames: {count}; CSV rows: {rows}; ID events: {events}")
    print(f"Track CSV: {args.output.resolve()}")
    print(f"Event CSV: {args.events_output.resolve()}")


if __name__ == "__main__":
    main()
