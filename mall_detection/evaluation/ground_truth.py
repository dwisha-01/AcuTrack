"""Read user-provided ground truth in AccuTrack CSV or MOTChallenge format."""

from __future__ import annotations

import csv
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "evaluation"

from .schema import GroundTruthRecord


def load_ground_truth(path: str | Path, *, camera: str = "cam1",
                      mot_style: bool | None = None,
                      wildtrack_frame_scale: int = 6) -> list[GroundTruthRecord]:
    """Load `frame,camera,gt_id,x1,y1,x2,y2` or MOT `frame,id,x,y,w,h,...`.

    MOT's x/y/width/height are converted to x1/y1/x2/y2. MOT files do not
    identify a camera, so the supplied camera label is attached to each row.
    """
    path = Path(path)
    if path.is_dir():
        # Wildtrack annotations_positions are keyed by source-frame number,
        # sampled every five frames. viewNum 0..6 maps to cam1..cam7.
        view_num = int(camera.lower().removeprefix("cam")) - 1
        records = []
        for annotation in sorted(path.glob("*.json")):
            try:
                frame = int(annotation.stem)
            except ValueError:
                continue
            with annotation.open(encoding="utf-8") as f:
                people = json.load(f)
            if not isinstance(people, list):
                raise ValueError(f"Expected a list of people in {annotation}")
            for person in people:
                views = person.get("views", [])
                view = next((v for v in views if int(v.get("viewNum", -1)) == view_num), None)
                if view is None:
                    continue
                x1, y1 = float(view["xmin"]), float(view["ymin"])
                x2, y2 = float(view["xmax"]), float(view["ymax"])
                # Native Wildtrack view size is 1920x1080. Reject malformed or
                # off-image annotations instead of silently clipping them.
                if min(x1, y1, x2, y2) < 0 or x2 <= x1 or y2 <= y1 or x2 > 1920 or y2 > 1080:
                    continue
                records.append(GroundTruthRecord(frame * wildtrack_frame_scale, camera, str(person["personID"]),
                                                 x1, y1, x2, y2))
        if not records:
            raise ValueError(f"No valid Wildtrack boxes found in {path} for {camera}")
        return records
    with path.open(newline="", encoding="utf-8-sig") as f:
        sample = f.read(2048)
        f.seek(0)
        has_header = any(ch.isalpha() for ch in sample.splitlines()[0]) if sample else False
        if mot_style is None:
            mot_style = not has_header
        records: list[GroundTruthRecord] = []
        if mot_style:
            for row in csv.reader(f):
                if not row or row[0].lstrip().startswith("#"):
                    continue
                if len(row) < 6:
                    raise ValueError(f"MOT row needs at least 6 columns: {row}")
                frame, gt_id = int(float(row[0])), str(row[1])
                x, y, width, height = map(float, row[2:6])
                records.append(GroundTruthRecord(
                    frame, camera, gt_id, x, y, x + width, y + height
                ))
        else:
            reader = csv.DictReader(f)
            required = {"frame", "gt_id", "x1", "y1", "x2", "y2"}
            if not reader.fieldnames or not required.issubset(
                {name.strip().lower() for name in reader.fieldnames}
            ):
                raise ValueError("GT CSV must have frame,camera,gt_id,x1,y1,x2,y2 columns")
            key_map = {name.strip().lower(): name for name in reader.fieldnames}
            for row in reader:
                records.append(GroundTruthRecord(
                    frame=int(row[key_map["frame"]]),
                    camera=row.get(key_map.get("camera", ""), camera) or camera,
                    gt_id=str(row[key_map["gt_id"]]),
                    x1=float(row[key_map["x1"]]), y1=float(row[key_map["y1"]]),
                    x2=float(row[key_map["x2"]]), y2=float(row[key_map["y2"]]),
                ))
    return records
