"""Shared, evaluation-only settings; these do not alter production trackers."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLO_MODEL = PROJECT_ROOT / "yolov8n.pt"
YOLO_CLASSES = [0]
YOLO_CONFIDENCE = 0.35
YOLO_IOU = 0.50
YOLO_IMAGE_SIZE = 480
FRAME_WIDTH = 1060
FRAME_HEIGHT = 660
SOURCE_FRAME_STEP = 2
DETECT_EVERY_N = 2
EVALUATION_IOU_THRESHOLD = 0.50
TRACKER_NAMES = ("strongsort", "ocsort", "deepsort")
CAMERA_NAME = "cam1"
DEFAULT_VIDEO = PROJECT_ROOT / "Wildtrack" / "cam1.mp4"
OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "evaluation"

# OC-SORT settings match the existing diagnostic/AccuTrack OC-SORT adapter.
OCSORT_PARAMS = {
    "max_age": 90,
    "det_thresh": 0.35,
    "min_hits": 1,
    "iou_threshold": 0.30,
    "delta_t": 3,
    "inertia": 0.20,
    "min_conf": 0.1,
    "use_byte": False,
}

# DeepSORT uses the project's existing OSNet embedding extractor for local
# association; DeepSORT's packaged embedder remains disabled.
DEEPSORT_PARAMS = {
    "max_age": 90,
    "n_init": 1,
    "max_cosine_distance": 0.55,
    "nn_budget": 100,
    "embedder": None,
}
