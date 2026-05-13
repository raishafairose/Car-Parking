"""
tracker.py — Vehicle tracking layer.

Uses Ultralytics' built-in ByteTrack / BotSORT (no separate library needed).
Each tracked vehicle receives a persistent integer ID that survives momentary
occlusions so the counter never double-counts the same physical car.

The Tracker class is intentionally thin: it delegates everything to the
detector's `detect_and_track` method and just parses the results into a
clean list of TrackedVehicle objects.
"""

import logging
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Class name lookup (COCO)
COCO_NAMES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


@dataclass
class TrackedVehicle:
    """
    All information about one tracked vehicle in the current frame.

    Attributes
    ----------
    track_id : int
        Unique ID assigned by the tracker. Stable across frames.
    x1, y1, x2, y2 : int
        Bounding box corners in pixel coordinates.
    confidence : float
        Detection confidence score.
    class_id : int
        COCO class ID (2=car, 3=moto, 5=bus, 7=truck).
    class_name : str
        Human-readable class name.
    cx, cy : int
        Bounding-box centre – used by the counter to test line crossing.
    """

    track_id:   int
    x1:         int
    y1:         int
    x2:         int
    y2:         int
    confidence: float
    class_id:   int
    class_name: str = field(init=False)
    cx:         int  = field(init=False)
    cy:         int  = field(init=False)

    def __post_init__(self):
        self.class_name = COCO_NAMES.get(self.class_id, f"cls{self.class_id}")
        self.cx = (self.x1 + self.x2) // 2
        self.cy = (self.y1 + self.y2) // 2


class VehicleTracker:
    """
    Wraps the detector's tracking mode and returns clean TrackedVehicle lists.

    Parameters
    ----------
    detector : VehicleDetector
        An already-initialised VehicleDetector instance.
    tracker_type : str
        "bytetrack" or "botsort" — must match a YAML file that Ultralytics ships.
    """

    def __init__(self, detector, tracker_type: str = "bytetrack"):
        self.detector     = detector
        self.tracker_type = tracker_type
        logger.info("Tracker initialised with '%s'.", tracker_type)

    # ──────────────────────────────────────────────────────────────────────
    def update(self, frame: np.ndarray) -> List[TrackedVehicle]:
        """
        Process one frame and return all currently tracked vehicles.

        Parameters
        ----------
        frame : np.ndarray
            BGR image (as returned by cv2.VideoCapture.read).

        Returns
        -------
        list[TrackedVehicle]
            May be empty if no vehicles are detected this frame.
        """
        try:
            results = self.detector.detect_and_track(frame, tracker=self.tracker_type)
        except Exception as exc:
            logger.error("Tracking failed on this frame: %s", exc)
            return []

        tracked: List[TrackedVehicle] = []

        for result in results:
            if result.boxes is None:
                continue

            boxes = result.boxes

            # Guard: tracking IDs are None when the tracker hasn't initialised yet
            ids = boxes.id
            if ids is None:
                continue

            for box, track_id in zip(boxes, ids):
                cls_id     = int(box.cls[0])
                conf       = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                tid        = int(track_id)

                tracked.append(
                    TrackedVehicle(
                        track_id=tid,
                        x1=x1, y1=y1, x2=x2, y2=y2,
                        confidence=conf,
                        class_id=cls_id,
                    )
                )

        return tracked
