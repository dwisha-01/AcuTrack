"""Common CSV/data records used by dataset and real-time evaluation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


PREDICTION_FIELDS = [
    "frame", "timestamp", "camera", "tracker", "local_id", "global_id",
    "confidence", "x1", "y1", "x2", "y2", "box_area",
]
GROUND_TRUTH_FIELDS = ["frame", "camera", "gt_id", "x1", "y1", "x2", "y2"]


@dataclass(frozen=True)
class PredictionRecord:
    frame: int
    timestamp: str
    camera: str
    tracker: str
    local_id: int | str | None
    global_id: int | str | None
    confidence: float | None
    x1: float
    y1: float
    x2: float
    y2: float
    box_area: float | None = None

    def to_dict(self) -> dict[str, Any]:
        row = asdict(self)
        if row["box_area"] is None:
            row["box_area"] = max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)
        return row


@dataclass(frozen=True)
class GroundTruthRecord:
    frame: int
    camera: str
    gt_id: int | str
    x1: float
    y1: float
    x2: float
    y2: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def prediction_from_row(row: dict[str, Any]) -> PredictionRecord:
    def optional_id(value: Any) -> int | str | None:
        if value in (None, "", "not_available", "null"):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return str(value)

    def optional_float(value: Any) -> float | None:
        if value in (None, "", "not_available", "null"):
            return None
        return float(value)

    return PredictionRecord(
        frame=int(row["frame"]), timestamp=str(row.get("timestamp", "")),
        camera=str(row.get("camera", "cam1")), tracker=str(row.get("tracker", "")),
        local_id=optional_id(row.get("local_id")), global_id=optional_id(row.get("global_id")),
        confidence=optional_float(row.get("confidence")),
        x1=float(row["x1"]), y1=float(row["y1"]),
        x2=float(row["x2"]), y2=float(row["y2"]),
        box_area=optional_float(row.get("box_area")),
    )


def ground_truth_from_row(row: dict[str, Any]) -> GroundTruthRecord:
    return GroundTruthRecord(
        frame=int(row["frame"]), camera=str(row.get("camera", "cam1")),
        gt_id=str(row["gt_id"]), x1=float(row["x1"]), y1=float(row["y1"]),
        x2=float(row["x2"]), y2=float(row["y2"]),
    )
