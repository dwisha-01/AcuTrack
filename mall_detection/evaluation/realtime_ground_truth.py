"""Manual event annotations for webcam sessions; never implies box-level GT."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "evaluation"

from . import config

EVENT_FIELDS = ["timestamp", "frame", "camera", "expected_id", "event", "expected_count", "notes"]
EVENT_TYPES = (
    "person_enters", "person_leaves", "person_reappears", "expected_identity",
    "expected_number_of_people", "identity_switch_observed",
)


def append_event(path: str | Path, *, frame: int, camera: str, event: str,
                 expected_id: str = "", expected_count: int | None = None,
                 notes: str = "", timestamp: str | None = None) -> None:
    if event not in EVENT_TYPES:
        raise ValueError(f"event must be one of {EVENT_TYPES}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists() and path.stat().st_size > 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=EVENT_FIELDS)
        if not exists:
            writer.writeheader()
        writer.writerow({
            "timestamp": timestamp or datetime.now(timezone.utc).isoformat(),
            "frame": frame, "camera": camera, "expected_id": expected_id,
            "event": event, "expected_count": expected_count or "", "notes": notes,
        })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True, help="Session identifier used in output filename")
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--camera", default=config.CAMERA_NAME)
    parser.add_argument("--event", choices=EVENT_TYPES, required=True)
    parser.add_argument("--expected-id", default="")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--notes", default="")
    args = parser.parse_args()
    path = config.OUTPUT_ROOT / "realtime" / f"{args.session}_events.csv"
    append_event(path, frame=args.frame, camera=args.camera, event=args.event,
                 expected_id=args.expected_id, expected_count=args.expected_count,
                 notes=args.notes)
    print(path)


if __name__ == "__main__":
    main()
