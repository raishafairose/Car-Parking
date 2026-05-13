"""
config.py — Central configuration for the Smart Parking Management System.

All tunable parameters live here so you never have to hunt through
multiple files to change a setting.
"""

# ─────────────────────────────────────────────
#  Paths
# ─────────────────────────────────────────────
VIDEO_SOURCE =  "carPark.mp4"   # Path to input video (or 0 for webcam / RTSP URL for IP cam)
OUTPUT_VIDEO  = "output/processed.mp4"   # Where the annotated video is saved
LOG_FILE      = "logs/parking_log.csv"   # CSV event log
YOLO_MODEL    = "models/yolov8n.pt"      # YOLOv8 weights (auto-downloaded on first run if missing)

# ─────────────────────────────────────────────
#  Parking capacity
# ─────────────────────────────────────────────
TOTAL_CAPACITY = 50   # How many parking spots your lot has

# ─────────────────────────────────────────────
#  YOLO detection settings
# ─────────────────────────────────────────────
# COCO class IDs that represent "parking-relevant" vehicles
#   2 = car | 3 = motorcycle | 5 = bus | 7 = truck
VEHICLE_CLASSES = [2, 3, 5, 7]

CONFIDENCE_THRESHOLD = 0.40   # Minimum detection confidence (0–1)
IOU_THRESHOLD        = 0.45   # Non-max suppression IoU threshold

# ─────────────────────────────────────────────
#  Counting line
# ─────────────────────────────────────────────
# The virtual line is defined as two (x, y) points.
# Vehicles crossing from ABOVE → BELOW  = ENTER
# Vehicles crossing from BELOW → ABOVE  = EXIT
#
# Default: a horizontal line at 50% of frame height.
# Override these after you know your video resolution.
LINE_START = (0,   0.50)   # (x as fraction OR pixels, y as fraction OR pixels)
LINE_END   = (1.0, 0.50)   # fractions 0–1 are resolved against actual frame size at runtime

LINE_THICKNESS  = 3
LINE_COLOR_IDLE = (0, 255, 255)   # Cyan when no crossing happening
LINE_COLOR_HIT  = (0, 165, 255)   # Orange flash on crossing event

# How many consecutive frames to "lock" a vehicle after it crosses
# (prevents the same crossing being counted twice)
CROSS_LOCK_FRAMES = 30

# ─────────────────────────────────────────────
#  Tracking (ByteTrack / SORT via Ultralytics)
# ─────────────────────────────────────────────
TRACKER_TYPE       = "bytetrack"  # "bytetrack" or "botsort"
TRACK_HIGH_THRESH  = 0.50
TRACK_LOW_THRESH   = 0.10
TRACK_BUFFER       = 30          # Frames to keep a lost track alive
MATCH_THRESH       = 0.80

# ─────────────────────────────────────────────
#  Display / UI colours  (BGR)
# ─────────────────────────────────────────────
COLOR_NORMAL    = (0,  200,  0)    # Green  — occupancy is fine
COLOR_WARNING   = (0,  165, 255)   # Orange — >70% full
COLOR_CRITICAL  = (0,   0,  255)   # Red    — ≥90% full

BOX_COLOR       = (255, 200,   0)  # Bounding-box colour
BOX_THICKNESS   = 2
ID_FONT_SCALE   = 0.55
ID_FONT_COLOR   = (255, 255, 255)

OVERLAY_ALPHA   = 0.55   # Transparency of the dashboard panel (0=transparent 1=opaque)

WARNING_THRESHOLD  = 0.70   # Fill % above which colour turns orange
CRITICAL_THRESHOLD = 0.90   # Fill % above which colour turns red

# ─────────────────────────────────────────────
#  Output video codec
# ─────────────────────────────────────────────
VIDEO_CODEC = "mp4v"   # Use "avc1" for H.264 if available

# ─────────────────────────────────────────────
#  Miscellaneous
# ─────────────────────────────────────────────
SHOW_PREVIEW  = True    # Set False on headless servers
MAX_OCCUPANCY_GUARD = True   # Clamp occupancy to [0, TOTAL_CAPACITY]
