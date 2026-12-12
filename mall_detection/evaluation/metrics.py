"""Dependency-light detection, identity, track-length, and runtime metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
from typing import Any, Iterable

from .schema import GroundTruthRecord, PredictionRecord

NOT_AVAILABLE = "not_available"


def iou(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    ax1, ay1, ax2, ay2 = map(float, box_a)
    bx1, by1, bx2, by2 = map(float, box_b)
    iw = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    ih = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - intersection
    return intersection / union if union > 0 else 0.0


def one_to_one_iou_match(gt_boxes: list[Any], pred_boxes: list[Any],
                         threshold: float = 0.50) -> list[tuple[int, int, float]]:
    """Greedy maximum-IoU one-to-one assignment above a configurable threshold."""
    candidates = []
    for gi, gt in enumerate(gt_boxes):
        for pi, pred in enumerate(pred_boxes):
            overlap = iou((gt.x1, gt.y1, gt.x2, gt.y2),
                          (pred.x1, pred.y1, pred.x2, pred.y2))
            if overlap >= threshold:
                candidates.append((-overlap, gi, pi))
    matches = []
    used_gt: set[int] = set()
    used_pred: set[int] = set()
    for neg_iou, gi, pi in sorted(candidates):
        if gi not in used_gt and pi not in used_pred:
            used_gt.add(gi)
            used_pred.add(pi)
            matches.append((gi, pi, -neg_iou))
    return matches


def _id_assignment_max(pair_counts: Counter[tuple[str, str]]) -> int:
    if not pair_counts:
        return 0
    gt_ids = sorted({gt for gt, _ in pair_counts})
    pred_ids = sorted({pred for _, pred in pair_counts})
    try:
        from scipy.optimize import linear_sum_assignment
        import numpy as np
        matrix = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.int64)
        g_index, p_index = {x: i for i, x in enumerate(gt_ids)}, {x: i for i, x in enumerate(pred_ids)}
        for (gt, pred), count in pair_counts.items():
            matrix[g_index[gt], p_index[pred]] = count
        rows, cols = linear_sum_assignment(matrix, maximize=True)
        return int(matrix[rows, cols].sum())
    except ImportError:
        used_gt: set[str] = set()
        used_pred: set[str] = set()
        total = 0
        for (gt, pred), count in sorted(pair_counts.items(), key=lambda x: -x[1]):
            if gt not in used_gt and pred not in used_pred:
                total += count
                used_gt.add(gt)
                used_pred.add(pred)
        return total


def calculate_metrics(
    predictions: list[PredictionRecord],
    ground_truth: list[GroundTruthRecord] | None = None,
    *,
    iou_threshold: float = 0.50,
    processed_frames: int = 0,
    elapsed_seconds: float | None = None,
    frame_times_ms: list[float] | None = None,
) -> dict[str, Any]:
    """Calculate metrics; GT-dependent values remain explicitly unavailable."""
    invalid_prediction_boxes = sum(
        1 for p in predictions if not all(math.isfinite(float(v)) for v in (p.x1, p.y1, p.x2, p.y2))
        or p.x2 <= p.x1 or p.y2 <= p.y1
    )
    valid_predictions = [p for p in predictions if p.local_id is not None
                         and all(math.isfinite(float(v)) for v in (p.x1, p.y1, p.x2, p.y2))
                         and p.x2 > p.x1 and p.y2 > p.y1]
    local_ids = {str(p.local_id) for p in valid_predictions}
    global_ids = {str(p.global_id) for p in valid_predictions if p.global_id is not None}
    track_lengths = Counter((p.camera, str(p.local_id)) for p in valid_predictions)
    total_tracked_frames = len({(p.camera, p.frame) for p in valid_predictions})
    lengths = list(track_lengths.values())
    result: dict[str, Any] = {
        "processed_frames": int(processed_frames),
        "elapsed_seconds": round(float(elapsed_seconds), 6) if elapsed_seconds is not None else NOT_AVAILABLE,
        "fps": round(processed_frames / elapsed_seconds, 6)
        if elapsed_seconds and elapsed_seconds > 0 else NOT_AVAILABLE,
        "average_frame_processing_ms": round(sum(frame_times_ms) / len(frame_times_ms), 6)
        if frame_times_ms else NOT_AVAILABLE,
        "unique_local_ids": len(local_ids),
        "unique_global_ids": len(global_ids) if global_ids else NOT_AVAILABLE,
        "average_track_length": round(sum(lengths) / len(lengths), 6) if lengths else 0.0,
        "longest_track": max(lengths, default=0),
        "total_tracked_frames": total_tracked_frames,
        "total_track_observations": len(valid_predictions),
        "invalid_prediction_boxes": invalid_prediction_boxes,
        "precision": NOT_AVAILABLE, "recall": NOT_AVAILABLE, "f1": NOT_AVAILABLE,
        "accuracy": NOT_AVAILABLE, "tp": NOT_AVAILABLE, "fp": NOT_AVAILABLE,
        "fn": NOT_AVAILABLE, "mota": NOT_AVAILABLE, "id_switches": NOT_AVAILABLE,
        "id_switch_rate": NOT_AVAILABLE, "idf1": NOT_AVAILABLE,
        "fragmentation": NOT_AVAILABLE, "identity_continuity": NOT_AVAILABLE,
    }
    if not ground_truth:
        return result

    gt_by_frame: dict[tuple[str, int], list[GroundTruthRecord]] = defaultdict(list)
    pred_by_frame: dict[tuple[str, int], list[PredictionRecord]] = defaultdict(list)
    for gt in ground_truth:
        gt_by_frame[(gt.camera, gt.frame)].append(gt)
    for pred in valid_predictions:
        pred_by_frame[(pred.camera, pred.frame)].append(pred)

    tp = fp = fn = 0
    pairs: Counter[tuple[str, str]] = Counter()
    gt_track_observations: dict[tuple[str, str], list[tuple[int, str | None]]] = defaultdict(list)
    for key in set(gt_by_frame) | set(pred_by_frame):
        gts = gt_by_frame.get(key, [])
        preds = pred_by_frame.get(key, [])
        matches = one_to_one_iou_match(gts, preds, iou_threshold)
        tp += len(matches)
        fp += len(preds) - len(matches)
        fn += len(gts) - len(matches)
        matched_gt = {gi for gi, _, _ in matches}
        matched_pred = {pi for _, pi, _ in matches}
        for gi, pi, _ in matches:
            gt, pred = gts[gi], preds[pi]
            if pred.local_id is not None:
                pairs[(f"{gt.camera}:{gt.gt_id}", f"{pred.camera}:{pred.local_id}")] += 1
                gt_track_observations[(gt.camera, str(gt.gt_id))].append((gt.frame, str(pred.local_id)))
        for gi, gt in enumerate(gts):
            if gi not in matched_gt:
                gt_track_observations[(gt.camera, str(gt.gt_id))].append((gt.frame, None))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    idtp = _id_assignment_max(pairs)
    gt_count = len(ground_truth)
    pred_count = len(valid_predictions)
    idf1 = 2 * idtp / (gt_count + pred_count) if gt_count + pred_count else 0.0
    switches = transitions = fragmentation = 0
    same_identity_transitions = 0
    for observations in gt_track_observations.values():
        observations.sort(key=lambda x: x[0])
        previous_match: str | None = None
        was_unmatched_after_match = False
        matched_before = False
        for _, pred_id in observations:
            if pred_id is None:
                if matched_before:
                    was_unmatched_after_match = True
                continue
            if matched_before:
                transitions += 1
                if pred_id != previous_match:
                    switches += 1
                else:
                    same_identity_transitions += 1
                if was_unmatched_after_match:
                    fragmentation += 1
            previous_match = pred_id
            matched_before = True
            was_unmatched_after_match = False
    result.update({
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 6), "recall": round(recall, 6),
        "f1": round(f1, 6),
        # Object-set accuracy (Jaccard = TP/(TP+FP+FN)); detection true
        # negatives are undefined without a finite background grid.
        "accuracy": round(tp / (tp + fp + fn), 6) if tp + fp + fn else 0.0,
        "accuracy_definition": "TP/(TP+FP+FN) object-set (Jaccard) accuracy",
        "mota": round(1 - (fn + fp + switches) / len(ground_truth), 6) if ground_truth else 0.0,
        "id_switches": switches,
        "id_switch_rate": round(switches / transitions, 6) if transitions else 0.0,
        "idf1": round(idf1, 6), "fragmentation": fragmentation,
        "identity_continuity": round(same_identity_transitions / transitions, 6)
        if transitions else 0.0,
    })
    return result
