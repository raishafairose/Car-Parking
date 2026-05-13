"""
utils.py — Utility helpers used across the project.

  * FPS calculator (rolling average)
  * Video-source resolver (file, webcam index, RTSP)
  * Model file checker / downloader hint
  * Graceful shutdown handler
"""

import logging
import os
import signal
import sys
import time
from collections import deque
from pathlib import Path
from typing import Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  FPS Calculator
# ─────────────────────────────────────────────────────────────────────────────
class FPSCounter:
    """
    Rolling-window FPS estimator.

    Keeps the last `window` frame timestamps so the returned value
    is a smooth average rather than a per-frame instantaneous reading.
    """

    def __init__(self, window: int = 30):
        self._times: deque = deque(maxlen=window)
        self._last: float  = time.perf_counter()

    def tick(self) -> float:
        """Call once per rendered frame; returns current FPS estimate."""
        now = time.perf_counter()
        self._times.append(now - self._last)
        self._last = now
        if len(self._times) < 2:
            return 0.0
        return len(self._times) / sum(self._times)


# ─────────────────────────────────────────────────────────────────────────────
#  Video source helpers
# ─────────────────────────────────────────────────────────────────────────────
def open_video_source(source: Union[str, int]) -> cv2.VideoCapture:
    """
    Open a video source (file, webcam index, or RTSP URL).

    Raises
    ------
    FileNotFoundError
        If `source` is a file path that does not exist.
    RuntimeError
        If OpenCV cannot open the source.
    """
    # If it looks like a file path (not a pure integer string, not rtsp://)
    if isinstance(source, str) and not source.startswith(("rtsp://", "http://", "https://")) \
            and not source.lstrip("-").isdigit():
        if not os.path.exists(source):
            raise FileNotFoundError(
                f"Video file not found: '{source}'\n"
                "  ▶  Place a video file at that path, or change VIDEO_SOURCE in config.py.\n"
                "  ▶  To use a webcam set VIDEO_SOURCE = 0 (or another integer index).\n"
                "  ▶  To use an IP camera set VIDEO_SOURCE = 'rtsp://user:pass@ip:port/stream'."
            )

    # Convert integer strings to int (e.g. "0" → 0)
    if isinstance(source, str) and source.lstrip("-").isdigit():
        source = int(source)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(
            f"OpenCV could not open video source: '{source}'.\n"
            "  ▶  Check the file path / camera index / RTSP URL.\n"
            "  ▶  Ensure the required codecs are installed."
        )

    logger.info("Video source opened: %s", source)
    return cap


def video_properties(cap: cv2.VideoCapture):
    """Return (width, height, fps, total_frames) for an open capture."""
    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n   = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return w, h, fps, n


# ─────────────────────────────────────────────────────────────────────────────
#  Model file helper
# ─────────────────────────────────────────────────────────────────────────────
def ensure_model(model_path: str) -> str:
    """
    Verify the model file exists.  If not, print a helpful hint and let
    Ultralytics handle the download when the YOLO() constructor is called.
    """
    p = Path(model_path)
    if not p.exists():
        logger.warning(
            "Model not found at '%s'.  "
            "Ultralytics will download it automatically on first use.  "
            "Ensure you have an internet connection.",
            model_path,
        )
    return str(p)


# ─────────────────────────────────────────────────────────────────────────────
#  Graceful shutdown
# ─────────────────────────────────────────────────────────────────────────────
_shutdown_requested = False


def request_shutdown(signum=None, frame=None):
    """Signal handler — sets a flag so the main loop can exit cleanly."""
    global _shutdown_requested
    logger.info("Shutdown requested (signal %s).", signum)
    _shutdown_requested = True


def is_shutdown_requested() -> bool:
    return _shutdown_requested


def register_signal_handlers():
    """Register SIGINT / SIGTERM to trigger a clean shutdown."""
    signal.signal(signal.SIGINT,  request_shutdown)
    signal.signal(signal.SIGTERM, request_shutdown)


# ─────────────────────────────────────────────────────────────────────────────
#  Misc
# ─────────────────────────────────────────────────────────────────────────────
def create_output_dirs(*dirs):
    """Create one or more directories if they don't already exist."""
    for d in dirs:
        if d:
            os.makedirs(d, exist_ok=True)


def setup_logging(level: int = logging.INFO):
    """Configure root logger with a readable format."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
