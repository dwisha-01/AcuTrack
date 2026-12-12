"""Summarize observed OC-SORT ID transitions without asserting identity GT."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "evaluation"

from . import config
from .ground_truth import load_ground_truth
from .metrics import iou, one_to_one_iou_match
from .schema import PredictionRecord, prediction_from_row

EVENT_FIELDS = [
    "frame", "camera", "old_local_id", "new_local_id", "old_global_id",
    "new_global_id", "box_area", "confidence", "event_type",
]


def analyze(predictions_path: str | Path,
            output_path: str | Path = config.OUTPUT_ROOT / "ocsort_identity_events.csv",
            ground_truth_path: str | Path | None = None,
            *, small_box_area: float = 12_000.0, long_gap_frames: int = 20,
            short_track_frames: int = 3) -> list[dict[str, Any]]:
    predictions = []
    with Path(predictions_path).open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row.get("local_id") not in (None, "") and row.get("x1") not in (None, ""):
                predictions.append(prediction_from_row(row))
    by_frame: dict[tuple[str, int], list[PredictionRecord]] = defaultdict(list)
    by_track: dict[tuple[str, str], list[PredictionRecord]] = defaultdict(list)
    for p in predictions:
        by_frame[(p.camera, p.frame)].append(p)
        by_track[(p.camera, str(p.local_id))].append(p)
    events: list[dict[str, Any]] = []

    def emit(frame: int, camera: str, old: PredictionRecord | None,
             new: PredictionRecord | None, kind: str) -> None:
        record = new or old
        events.append({
            "frame": frame, "camera": camera,
            "old_local_id": old.local_id if old else "",
            "new_local_id": new.local_id if new else "",
            "old_global_id": old.global_id if old and old.global_id is not None else "",
            "new_global_id": new.global_id if new and new.global_id is not None else "",
            "box_area": record.box_area if record else "",
            "confidence": record.confidence if record and record.confidence is not None else "",
            "event_type": kind,
        })

    cameras = sorted({camera for camera, _ in by_frame})
    for camera in cameras:
        frame_numbers = sorted(frame for cam, frame in by_frame if cam == camera)
        for before_frame, after_frame in zip(frame_numbers, frame_numbers[1:]):
            if after_frame - before_frame > long_gap_frames:
                continue
            old_rows, new_rows = by_frame[(camera, before_frame)], by_frame[(camera, after_frame)]
            old_gid: dict[str, PredictionRecord] = {
                str(p.global_id): p for p in old_rows if p.global_id is not None
            }
            new_gid: dict[str, PredictionRecord] = {
                str(p.global_id): p for p in new_rows if p.global_id is not None
            }
            for gid in old_gid.keys() & new_gid.keys():
                old, new = old_gid[gid], new_gid[gid]
                if str(old.local_id) != str(new.local_id):
                    emit(after_frame, camera, old, new, "LOCAL_ID_SWITCH")
                    emit(after_frame, camera, old, new, "GLOBAL_ID_RECOVERY")
                    if new.box_area is not None and new.box_area <= small_box_area:
                        emit(after_frame, camera, old, new, "SMALL_PERSON_ID_SWITCH")
                    if after_frame - before_frame > 4:
                        emit(after_frame, camera, old, new, "POSSIBLE_OCCLUSION_RECOVERY")
            old_local: dict[str, PredictionRecord] = {str(p.local_id): p for p in old_rows}
            new_local: dict[str, PredictionRecord] = {str(p.local_id): p for p in new_rows}
            for local_id in old_local.keys() & new_local.keys():
                old, new = old_local[local_id], new_local[local_id]
                if old.global_id is not None and new.global_id is not None and str(old.global_id) != str(new.global_id):
                    emit(after_frame, camera, old, new, "GLOBAL_ID_SWITCH")

            # Geometry-only replacement candidates are explicitly labelled as
            # fragmentation candidates, never as confirmed person identity.
            lost = [p for k, p in old_local.items() if k not in new_local]
            born = [p for k, p in new_local.items() if k not in old_local]
            candidates = []
            for old in lost:
                for new in born:
                    overlap = iou((old.x1, old.y1, old.x2, old.y2),
                                  (new.x1, new.y1, new.x2, new.y2))
                    old_c = ((old.x1 + old.x2) / 2, (old.y1 + old.y2) / 2)
                    new_c = ((new.x1 + new.x2) / 2, (new.y1 + new.y2) / 2)
                    distance = ((old_c[0] - new_c[0]) ** 2 + (old_c[1] - new_c[1]) ** 2) ** 0.5
                    diagonal = max(((old.x2 - old.x1) ** 2 + (old.y2 - old.y1) ** 2) ** 0.5, 1)
                    if overlap >= 0.05 or distance <= max(24, diagonal * 0.65):
                        candidates.append((-(overlap - distance / diagonal), old, new))
            used_old: set[str] = set(); used_new: set[str] = set()
            for _, old, new in sorted(candidates, key=lambda x: x[0]):
                if str(old.local_id) in used_old or str(new.local_id) in used_new:
                    continue
                used_old.add(str(old.local_id)); used_new.add(str(new.local_id))
                emit(after_frame, camera, old, new, "LOCAL_FRAGMENTATION")
                if (old.global_id is not None and new.global_id is not None
                        and str(old.global_id) != str(new.global_id)):
                    # Geometry suggests continuity, while the app's mapping
                    # changed. This is observed evidence, not GT-confirmed IDSW.
                    emit(after_frame, camera, old, new, "GLOBAL_ID_SWITCH")
                if new.box_area is not None and new.box_area <= small_box_area:
                    emit(after_frame, camera, old, new, "SMALL_PERSON_ID_SWITCH")

    if ground_truth_path:
        gt = load_ground_truth(ground_truth_path, camera=cameras[0] if cameras else config.CAMERA_NAME)
        gt_by_frame: dict[tuple[str, int], list[Any]] = defaultdict(list)
        for row in gt:
            gt_by_frame[(row.camera, row.frame)].append(row)
        previous_gt_match: dict[tuple[str, str], PredictionRecord] = {}
        for camera, frame in sorted(by_frame):
            preds = by_frame[(camera, frame)]
            gts = gt_by_frame.get((camera, frame), [])
            matches = one_to_one_iou_match(gts, preds, config.EVALUATION_IOU_THRESHOLD)
            for gi, pi, _ in matches:
                gt_id, pred = str(gts[gi].gt_id), preds[pi]
                identity = (camera, gt_id)
                old_pred = previous_gt_match.get(identity)
                if (old_pred is not None and old_pred.global_id is not None
                        and pred.global_id is not None
                        and str(old_pred.global_id) != str(pred.global_id)):
                    emit(frame, camera, old_pred, pred, "GLOBAL_ID_SWITCH")
                previous_gt_match[identity] = pred

    for (camera, local_id), rows in by_track.items():
        rows.sort(key=lambda p: p.frame)
        if len(rows) <= short_track_frames:
            emit(rows[-1].frame, camera, rows[0], rows[-1], "LOCAL_FRAGMENTATION")
        for before, after in zip(rows, rows[1:]):
            if after.frame - before.frame > long_gap_frames:
                emit(after.frame, camera, before, after, "POSSIBLE_OCCLUSION_RECOVERY")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
        writer.writeheader(); writer.writerows(events)
    print(f"Wrote {len(events)} observed/possible events to {output_path}")
    return events


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path,
                        default=config.OUTPUT_ROOT / "ocsort_dataset_predictions.csv")
    parser.add_argument("--ground-truth", type=Path)
    parser.add_argument("--output", type=Path,
                        default=config.OUTPUT_ROOT / "ocsort_identity_events.csv")
    args = parser.parse_args()
    analyze(args.predictions, args.output, args.ground_truth)


if __name__ == "__main__":
    main()
