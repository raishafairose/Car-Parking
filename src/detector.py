"""
detector.py — YOLOv8-based vehicle detector.

Wraps Ultralytics' YOLOv8 so the rest of the project never has to
import ultralytics directly.  Only returns detections for the vehicle
classes listed in config.py.
"""

import os
import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class VehicleDetector:
    """
    Loads a YOLOv8 model and runs inference on a single BGR frame.

    The model is downloaded automatically the first time if it is not
    found at `model_path`.  Ultralytics caches weights in ~/.cache/ultralytics.

    Parameters
    ----------
    model_path : str
        Path to the .pt weights file  (e.g. "models/yolov8n.pt").
    vehicle_classes : list[int]
        COCO class IDs to keep (e.g. [2, 3, 5, 7] for car/motorcycle/bus/truck).
    conf : float
        Minimum confidence threshold.
    iou : float
        IoU threshold for non-max suppression.
    """

    def __init__(
        self,
        model_path: str,
        vehicle_classes: List[int],
        conf: float = 0.40,
        iou:  float = 0.45,
    ):
        from ultralytics import YOLO   # imported here so the file is importable
                                       # even before ultralytics is installed
        self.vehicle_classes = set(vehicle_classes)
        self.conf = conf
        self.iou  = iou

        # ── Load weights ───────────────────────────────────────────────────
        model_path = Path(model_path)
        if not model_path.exists():
            logger.warning(
                "Model file not found at '%s'. "
                "Ultralytics will attempt to download it automatically.",
                model_path,
            )
            # Ensure parent directory exists so the model can be saved there
            model_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            self.model = YOLO(str(model_path))
            logger.info("YOLOv8 model loaded: %s", model_path)
        except Exception as exc:
            raise RuntimeError(
                f"Could not load YOLO model from '{model_path}'. "
                f"Original error: {exc}"
            ) from exc

    # ──────────────────────────────────────────────────────────────────────
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float, int]]:
        """
        Run detection on one BGR frame.

        Returns
        -------
        list of (x1, y1, x2, y2, confidence, class_id)
            Only entries whose class_id is in self.vehicle_classes are returned.
        """
        results = self.model(
            frame,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )

        detections = []
        for result in results:
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls[0])
                if cls_id not in self.vehicle_classes:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                detections.append((x1, y1, x2, y2, conf, cls_id))

        return detections

    # ──────────────────────────────────────────────────────────────────────
    def detect_and_track(self, frame: np.ndarray, tracker: str = "bytetrack"):
        """
        Run detection + built-in Ultralytics tracking in a single call.

        Returns the raw Ultralytics Results object so the Tracker wrapper
        can parse box IDs from it.
        """
        results = self.model.track(
            frame,
            conf=self.conf,
            iou=self.iou,
            tracker=f"{tracker}.yaml",
            persist=True,       # keep track IDs across frames
            verbose=False,
            classes=list(self.vehicle_classes),
        )
        return results
