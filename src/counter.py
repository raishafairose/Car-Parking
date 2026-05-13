"""
counter.py — Virtual line crossing counter.

How it works
------------
A virtual counting line is drawn across the frame.  The "side" of the
line that each tracked vehicle's centre is on is recorded every frame.

When a vehicle's centre moves from one side to the other:
  * TOP → BOTTOM  →  ENTER  (occupancy + 1)
  * BOTTOM → TOP  →  EXIT   (occupancy - 1)

A per-ID "lock" prevents the same crossing from being counted multiple
times while a vehicle is momentarily hovering near the line.

The line is defined in config.py as two (x, y) tuples where values ≤ 1.0
are treated as fractions of the frame dimensions.
"""

import csv
import logging
import os
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.tracker import TrackedVehicle

logger = logging.getLogger(__name__)


def _resolve_point(pt: Tuple, width: int, height: int) -> Tuple[int, int]:
    """Convert a fractional (0–1) or pixel (>1) coordinate to integer pixels."""
    x = int(pt[0] * width)  if pt[0] <= 1.0 else int(pt[0])
    y = int(pt[1] * height) if pt[1] <= 1.0 else int(pt[1])
    return x, y


def _side_of_line(px: int, py: int,
                  lx1: int, ly1: int,
                  lx2: int, ly2: int) -> int:
    """
    Return the sign of the cross product  (L2-L1) × (P-L1).

    Positive → point is on one side of the line.
    Negative → point is on the other side.
    Zero     → point is exactly on the line.
    """
    cross = (lx2 - lx1) * (py - ly1) - (ly2 - ly1) * (px - lx1)
    if cross > 0:
        return  1
    elif cross < 0:
        return -1
    else:
        return  0


class ParkingCounter:
    """
    Maintains occupancy state and logs crossing events.

    Parameters
    ----------
    total_capacity : int
        Maximum number of parking spots.
    line_start : tuple
        (x, y) of the line's first endpoint.  Values ≤ 1 are fractions.
    line_end : tuple
        (x, y) of the line's second endpoint.
    log_file : str
        Path to the CSV log file.
    cross_lock_frames : int
        How many frames to ignore the same vehicle after a crossing.
    frame_width, frame_height : int
        Video dimensions — needed to resolve fractional coordinates.
    guard_bounds : bool
        If True, clamp occupancy to [0, total_capacity].
    """

    def __init__(
        self,
        total_capacity:    int,
        line_start:        Tuple,
        line_end:          Tuple,
        log_file:          str,
        cross_lock_frames: int  = 30,
        frame_width:       int  = 1280,
        frame_height:      int  = 720,
        guard_bounds:      bool = True,
    ):
        self.total_capacity    = total_capacity
        self.occupancy         = 0
        self.guard_bounds      = guard_bounds
        self.cross_lock_frames = cross_lock_frames

        # Resolve the line to pixel coordinates
        self.p1 = _resolve_point(line_start, frame_width, frame_height)
        self.p2 = _resolve_point(line_end,   frame_width, frame_height)

        # Per-track state  {track_id: {"side": int, "lock": int}}
        self._track_state: Dict[int, dict] = {}

        # CSV logging
        os.makedirs(os.path.dirname(log_file) if os.path.dirname(log_file) else ".", exist_ok=True)
        self._log_file = log_file
        self._init_log()

        logger.info(
            "Counter ready. Line: %s → %s | Capacity: %d",
            self.p1, self.p2, total_capacity,
        )

    # ── CSV helpers ────────────────────────────────────────────────────────
    def _init_log(self):
        """Create the CSV with headers if it doesn't already exist."""
        write_header = not os.path.exists(self._log_file) or os.path.getsize(self._log_file) == 0
        self._log_fh = open(self._log_file, "a", newline="", buffering=1)
        self._csv    = csv.writer(self._log_fh)
        if write_header:
            self._csv.writerow(["timestamp", "vehicle_id", "action", "occupancy"])
            self._log_fh.flush()

    def _log_event(self, vehicle_id: int, action: str):
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        self._csv.writerow([ts, vehicle_id, action, self.occupancy])
        self._log_fh.flush()

    # ── Core update ────────────────────────────────────────────────────────
    def update(self, vehicles: List[TrackedVehicle]) -> Tuple[int, int, int]:
        """
        Evaluate each tracked vehicle against the counting line.

        Parameters
        ----------
        vehicles : list[TrackedVehicle]
            Output from VehicleTracker.update() for the current frame.

        Returns
        -------
        (occupied, available, total_capacity)
        """
        active_ids = {v.track_id for v in vehicles}

        # Clean up tracks that have disappeared
        lost_ids = set(self._track_state.keys()) - active_ids
        for tid in lost_ids:
            del self._track_state[tid]

        for vehicle in vehicles:
            tid = vehicle.track_id
            cx, cy = vehicle.cx, vehicle.cy

            current_side = _side_of_line(cx, cy, *self.p1, *self.p2)

            if tid not in self._track_state:
                # First time we see this ID → record its side, no crossing yet
                self._track_state[tid] = {"side": current_side, "lock": 0}
                continue

            state = self._track_state[tid]

            # Count down the lock
            if state["lock"] > 0:
                state["lock"] -= 1
                continue

            prev_side = state["side"]

            if prev_side != 0 and current_side != 0 and prev_side != current_side:
                # ── A crossing happened ───────────────────────────────────
                if prev_side > 0 and current_side < 0:
                    # Crossed from positive side to negative → ENTER
                    action = "enter"
                    self.occupancy += 1
                else:
                    # Crossed from negative side to positive → EXIT
                    action = "exit"
                    self.occupancy -= 1

                if self.guard_bounds:
                    self.occupancy = max(0, min(self.occupancy, self.total_capacity))

                logger.info(
                    "Vehicle %d %s | Occupancy: %d/%d",
                    tid, action.upper(), self.occupancy, self.total_capacity,
                )
                self._log_event(tid, action)

                # Lock this vehicle to prevent duplicate counting
                state["lock"] = self.cross_lock_frames

            state["side"] = current_side

        available = self.total_capacity - self.occupancy
        return self.occupancy, available, self.total_capacity

    # ── Line geometry (for the renderer) ──────────────────────────────────
    @property
    def line_points(self) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        """Return (p1, p2) in pixel coordinates."""
        return self.p1, self.p2

    @property
    def available(self) -> int:
        return self.total_capacity - self.occupancy

    def close(self):
        """Flush and close the CSV log."""
        if hasattr(self, "_log_fh"):
            self._log_fh.close()
