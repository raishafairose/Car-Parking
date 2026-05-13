#!/usr/bin/env python3
"""
main.py — Smart Parking Management System
==========================================

Entry point.  Ties together:
  1. Config      — all tunable parameters in one place
  2. Detector    — YOLOv8 vehicle detection
  3. Tracker     — ByteTrack / BotSORT persistent IDs
  4. Counter     — virtual-line crossing → enter / exit events
  5. Renderer    — all OpenCV drawing
  6. Utils       — FPS, video I/O, logging

Run
---
    python main.py                        # use paths from config.py
    python main.py --source my_video.mp4  # override source
    python main.py --source 0             # webcam
    python main.py --capacity 100         # different lot size
    python main.py --no-preview           # headless (server / Pi)
"""

import argparse
import logging
import os
import sys
import time

import cv2

# ── Project imports ──────────────────────────────────────────────────────────
import src.config as cfg
from src.detector  import VehicleDetector
from src.tracker   import VehicleTracker
from src.counter   import ParkingCounter
from src.renderer  import ParkingRenderer
from src.utils     import (
    FPSCounter,
    open_video_source,
    video_properties,
    ensure_model,
    create_output_dirs,
    register_signal_handlers,
    is_shutdown_requested,
    setup_logging,
)

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
#  CLI arguments
# ─────────────────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Smart Parking Management System")
    p.add_argument("--source",     default=None,    help="Video file / webcam index / RTSP URL")
    p.add_argument("--output",     default=None,    help="Output video path (default from config)")
    p.add_argument("--capacity",   type=int, default=None, help="Total parking capacity")
    p.add_argument("--model",      default=None,    help="Path to YOLOv8 .pt weights")
    p.add_argument("--no-preview", action="store_true", help="Disable live preview window")
    p.add_argument("--log-level",  default="INFO",  choices=["DEBUG","INFO","WARNING","ERROR"])
    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
#  Main pipeline
# ─────────────────────────────────────────────────────────────────────────────
def run(args: argparse.Namespace):
    # ── Apply CLI overrides onto config ──────────────────────────────────
    source   = args.source   or cfg.VIDEO_SOURCE
    out_path = args.output   or cfg.OUTPUT_VIDEO
    capacity = args.capacity or cfg.TOTAL_CAPACITY
    model_p  = args.model    or cfg.YOLO_MODEL
    preview  = cfg.SHOW_PREVIEW and not args.no_preview

    # ── Prepare directories ───────────────────────────────────────────────
    create_output_dirs(
        os.path.dirname(out_path)   if os.path.dirname(out_path)   else None,
        os.path.dirname(cfg.LOG_FILE) if os.path.dirname(cfg.LOG_FILE) else None,
    )

    # ── Open video source ─────────────────────────────────────────────────
    logger.info("Opening video source: %s", source)
    try:
        cap = open_video_source(source)
    except (FileNotFoundError, RuntimeError) as exc:
        logger.critical("%s", exc)
        sys.exit(1)

    frame_w, frame_h, src_fps, total_frames = video_properties(cap)
    logger.info("Video: %dx%d @ %.1f FPS | Frames: %s",
                frame_w, frame_h, src_fps,
                str(total_frames) if total_frames > 0 else "∞ (stream)")

    # ── Set up output video writer ────────────────────────────────────────
    fourcc = cv2.VideoWriter_fourcc(*cfg.VIDEO_CODEC)
    writer = cv2.VideoWriter(out_path, fourcc, src_fps, (frame_w, frame_h))
    if not writer.isOpened():
        logger.error("Could not open output video writer at '%s'.", out_path)
        # Non-fatal — we'll skip writing but continue processing
        writer = None
    else:
        logger.info("Output video → %s", out_path)

    # ── Instantiate pipeline components ──────────────────────────────────
    ensure_model(model_p)
    logger.info("Loading YOLOv8 model …")
    try:
        detector = VehicleDetector(
            model_path=model_p,
            vehicle_classes=cfg.VEHICLE_CLASSES,
            conf=cfg.CONFIDENCE_THRESHOLD,
            iou=cfg.IOU_THRESHOLD,
        )
    except RuntimeError as exc:
        logger.critical("%s", exc)
        cap.release()
        sys.exit(1)

    tracker  = VehicleTracker(detector, tracker_type=cfg.TRACKER_TYPE)

    counter  = ParkingCounter(
        total_capacity=capacity,
        line_start=cfg.LINE_START,
        line_end=cfg.LINE_END,
        log_file=cfg.LOG_FILE,
        cross_lock_frames=cfg.CROSS_LOCK_FRAMES,
        frame_width=frame_w,
        frame_height=frame_h,
        guard_bounds=cfg.MAX_OCCUPANCY_GUARD,
    )

    renderer = ParkingRenderer(frame_w, frame_h, cfg)
    fps_ctr  = FPSCounter(window=30)

    if preview:
        cv2.namedWindow("Smart Parking", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Smart Parking", min(frame_w, 1280), min(frame_h, 720))

    register_signal_handlers()

    # ── Frame loop ────────────────────────────────────────────────────────
    frame_idx    = 0
    line_flash   = 0          # frames to keep the line orange after a crossing
    prev_occ     = counter.occupancy

    logger.info("Processing started.  Press Q in the preview window to stop.")
    start_wall = time.time()

    try:
        while True:
            if is_shutdown_requested():
                logger.info("Clean shutdown requested.")
                break

            ret, frame = cap.read()
            if not ret:
                logger.info("End of video stream.")
                break

            frame_idx += 1

            # ── 1. Track vehicles ─────────────────────────────────────────
            vehicles = tracker.update(frame)

            # ── 2. Update occupancy counter ───────────────────────────────
            occupied, available, cap_total = counter.update(vehicles)

            # Flash the line briefly when occupancy changes
            if occupied != prev_occ:
                line_flash = 8
            prev_occ = occupied
            if line_flash > 0:
                line_flash -= 1

            # ── 3. Measure FPS ────────────────────────────────────────────
            fps = fps_ctr.tick()

            # ── 4. Render frame ───────────────────────────────────────────
            p1, p2 = counter.line_points
            annotated = renderer.render(
                frame, vehicles,
                occupied, available, cap_total,
                fps, p1, p2,
                line_active=(line_flash > 0),
            )

            # ── 5. Save frame ─────────────────────────────────────────────
            if writer:
                writer.write(annotated)

            # ── 6. Show preview ───────────────────────────────────────────
            if preview:
                cv2.imshow("Smart Parking", annotated)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == 27:   # Q or ESC
                    logger.info("User pressed Q — stopping.")
                    break

            # ── Progress log every 100 frames ────────────────────────────
            if frame_idx % 100 == 0:
                elapsed = time.time() - start_wall
                logger.info(
                    "Frame %d | FPS %.1f | Occupied %d/%d | Elapsed %.0fs",
                    frame_idx, fps, occupied, cap_total, elapsed,
                )

    except KeyboardInterrupt:
        logger.info("Interrupted by keyboard.")

    finally:
        # ── Clean up ──────────────────────────────────────────────────────
        cap.release()
        if writer:
            writer.release()
        counter.close()
        cv2.destroyAllWindows()

        elapsed = time.time() - start_wall
        logger.info(
            "Done. Processed %d frames in %.1fs (avg %.1f FPS). "
            "Final occupancy: %d/%d. Output: %s",
            frame_idx, elapsed,
            frame_idx / elapsed if elapsed > 0 else 0,
            counter.occupancy, capacity,
            out_path,
        )


# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    setup_logging(getattr(logging, args.log_level))
    run(args)


if __name__ == "__main__":
    main()
