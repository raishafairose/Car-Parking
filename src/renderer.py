"""
renderer.py — All OpenCV drawing lives here.

Keeps the main application loop clean by centralising every overlay,
bounding box, label, dashboard panel, and counting-line draw call.
"""

import cv2
import numpy as np
from typing import List, Tuple

from src.tracker import TrackedVehicle


# ── Fonts & sizes ─────────────────────────────────────────────────────────
FONT        = cv2.FONT_HERSHEY_DUPLEX
FONT_SMALL  = cv2.FONT_HERSHEY_SIMPLEX
FONT_BOLD   = cv2.FONT_HERSHEY_TRIPLEX


def _occupancy_color(occupancy: int, total: int,
                     warning_thresh: float, critical_thresh: float,
                     color_normal, color_warning, color_critical) -> Tuple:
    """Return the appropriate dashboard colour based on fill percentage."""
    fill = occupancy / total if total > 0 else 0
    if fill >= critical_thresh:
        return color_critical
    if fill >= warning_thresh:
        return color_warning
    return color_normal


class ParkingRenderer:
    """
    Draws all visual elements onto the video frame.

    Parameters
    ----------
    frame_width, frame_height : int
        Dimensions of the video frames (used to pre-compute layout).
    config : module
        The config module so we can read colours, thresholds, etc.
    """

    def __init__(self, frame_width: int, frame_height: int, config):
        self.w      = frame_width
        self.h      = frame_height
        self.cfg    = config

        # Pre-compute the dashboard panel region (top-left corner)
        self.panel_x = 10
        self.panel_y = 10
        self.panel_w = 310
        self.panel_h = 170

    # ── Public render method ───────────────────────────────────────────────
    def render(
        self,
        frame:     np.ndarray,
        vehicles:  List[TrackedVehicle],
        occupied:  int,
        available: int,
        capacity:  int,
        fps:       float,
        line_p1:   Tuple[int, int],
        line_p2:   Tuple[int, int],
        line_active: bool = False,
    ) -> np.ndarray:
        """
        Draw everything on `frame` and return the annotated copy.

        Does NOT modify `frame` in-place — a copy is returned so the
        original is preserved for any downstream processing.
        """
        out = frame.copy()

        self._draw_counting_line(out, line_p1, line_p2, line_active)
        self._draw_vehicles(out, vehicles)
        self._draw_dashboard(out, occupied, available, capacity, fps)

        return out

    # ── Private helpers ────────────────────────────────────────────────────
    def _draw_counting_line(
        self,
        frame:   np.ndarray,
        p1:      Tuple[int, int],
        p2:      Tuple[int, int],
        active:  bool,
    ):
        """Draw the virtual counting line with directional arrows."""
        color = (
            self.cfg.LINE_COLOR_HIT if active else self.cfg.LINE_COLOR_IDLE
        )
        cv2.line(frame, p1, p2, color, self.cfg.LINE_THICKNESS)

        # Labels at the ends
        mid_x = (p1[0] + p2[0]) // 2
        mid_y = (p1[1] + p2[1]) // 2

        # "ENTER ↓ / EXIT ↑" label above the line
        cv2.putText(
            frame, "▼ ENTER",
            (mid_x - 70, mid_y - 12),
            FONT_SMALL, 0.6, color, 2,
        )
        cv2.putText(
            frame, "▲ EXIT",
            (mid_x - 50, mid_y + 22),
            FONT_SMALL, 0.6, color, 2,
        )

    def _draw_vehicles(self, frame: np.ndarray, vehicles: List[TrackedVehicle]):
        """Draw bounding box + ID label for every tracked vehicle."""
        for v in vehicles:
            # Bounding box
            cv2.rectangle(
                frame,
                (v.x1, v.y1), (v.x2, v.y2),
                self.cfg.BOX_COLOR,
                self.cfg.BOX_THICKNESS,
            )

            # Label background pill
            label = f"#{v.track_id} {v.class_name} {v.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label, FONT_SMALL, self.cfg.ID_FONT_SCALE, 1)
            lx, ly = v.x1, v.y1 - 6
            cv2.rectangle(
                frame,
                (lx, ly - th - 4), (lx + tw + 6, ly + 2),
                self.cfg.BOX_COLOR, -1,
            )
            cv2.putText(
                frame, label,
                (lx + 3, ly - 2),
                FONT_SMALL, self.cfg.ID_FONT_SCALE,
                self.cfg.ID_FONT_COLOR, 1, cv2.LINE_AA,
            )

            # Centre dot
            cv2.circle(frame, (v.cx, v.cy), 4, (0, 0, 255), -1)

    def _draw_dashboard(
        self,
        frame:     np.ndarray,
        occupied:  int,
        available: int,
        capacity:  int,
        fps:       float,
    ):
        """
        Draw a semi-transparent dashboard panel in the top-left corner.

        Shows:
            Occupied  / Capacity
            Available / Capacity
            Fill bar
            FPS
        """
        cfg = self.cfg
        color = _occupancy_color(
            occupied, capacity,
            cfg.WARNING_THRESHOLD, cfg.CRITICAL_THRESHOLD,
            cfg.COLOR_NORMAL, cfg.COLOR_WARNING, cfg.COLOR_CRITICAL,
        )

        # ── Semi-transparent panel background ────────────────────────────
        overlay = frame.copy()
        px, py, pw, ph = self.panel_x, self.panel_y, self.panel_w, self.panel_h
        cv2.rectangle(overlay, (px, py), (px + pw, py + ph), (20, 20, 20), -1)
        cv2.addWeighted(overlay, cfg.OVERLAY_ALPHA,
                        frame,   1 - cfg.OVERLAY_ALPHA, 0, frame)

        # ── Panel border ─────────────────────────────────────────────────
        cv2.rectangle(frame, (px, py), (px + pw, py + ph), color, 2)

        # ── Title ────────────────────────────────────────────────────────
        cv2.putText(
            frame, "PARKING SYSTEM",
            (px + 10, py + 28),
            FONT_BOLD, 0.65, color, 1, cv2.LINE_AA,
        )

        # ── Occupied ─────────────────────────────────────────────────────
        cv2.putText(
            frame, f"Occupied : {occupied:>3} / {capacity}",
            (px + 10, py + 62),
            FONT, 0.58, color, 1, cv2.LINE_AA,
        )

        # ── Available ────────────────────────────────────────────────────
        avail_color = cfg.COLOR_NORMAL if available > 0 else cfg.COLOR_CRITICAL
        cv2.putText(
            frame, f"Available: {available:>3} / {capacity}",
            (px + 10, py + 90),
            FONT, 0.58, avail_color, 1, cv2.LINE_AA,
        )

        # ── Fill bar ─────────────────────────────────────────────────────
        bar_x, bar_y   = px + 10, py + 105
        bar_w, bar_h   = pw - 20, 14
        fill_ratio     = min(occupied / capacity, 1.0) if capacity > 0 else 0
        fill_px        = int(bar_w * fill_ratio)

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (60, 60, 60), -1)                       # background
        if fill_px > 0:
            cv2.rectangle(frame,
                          (bar_x, bar_y),
                          (bar_x + fill_px, bar_y + bar_h),
                          color, -1)                          # filled portion
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      (120, 120, 120), 1)                     # border

        # Percentage text inside the bar
        pct_label = f"{fill_ratio*100:.0f}%"
        cv2.putText(frame, pct_label,
                    (bar_x + bar_w // 2 - 14, bar_y + bar_h - 2),
                    FONT_SMALL, 0.42, (255, 255, 255), 1, cv2.LINE_AA)

        # ── Status text ───────────────────────────────────────────────────
        if fill_ratio >= cfg.CRITICAL_THRESHOLD:
            status, sc = "PARKING FULL", cfg.COLOR_CRITICAL
        elif fill_ratio >= cfg.WARNING_THRESHOLD:
            status, sc = "ALMOST FULL",  cfg.COLOR_WARNING
        else:
            status, sc = "SPACES AVAILABLE", cfg.COLOR_NORMAL

        cv2.putText(frame, status, (px + 10, py + 140),
                    FONT_SMALL, 0.52, sc, 1, cv2.LINE_AA)

        # ── FPS (bottom-right of frame) ───────────────────────────────────
        fps_label = f"FPS: {fps:5.1f}"
        (fw, _), _ = cv2.getTextSize(fps_label, FONT_SMALL, 0.55, 1)
        cv2.putText(
            frame, fps_label,
            (self.w - fw - 12, self.h - 12),
            FONT_SMALL, 0.55, (200, 200, 200), 1, cv2.LINE_AA,
        )

    # ── Static helper used by main.py ─────────────────────────────────────
    @staticmethod
    def draw_error(frame: np.ndarray, message: str) -> np.ndarray:
        """Stamp a red error message in the centre of the frame."""
        (tw, th), _ = cv2.getTextSize(message, FONT, 0.8, 2)
        h, w = frame.shape[:2]
        cv2.putText(
            frame, message,
            (w // 2 - tw // 2, h // 2),
            FONT, 0.8, (0, 0, 255), 2, cv2.LINE_AA,
        )
        return frame
