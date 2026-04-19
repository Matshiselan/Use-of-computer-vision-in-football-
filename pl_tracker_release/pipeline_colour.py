#!/usr/bin/env python3
"""
pipeline_colour.py  —  HSV shirt-colour tracking pipeline (pipeline 3)
=======================================================================
No YOLO, no Molmo, no GPU required.  Pure OpenCV + Kalman + homography.

How it works
------------
Per frame:
  1. Segment the grass area (HSV green mask) so pitch lines/stands are ignored
  2. Apply the shirt-colour mask (user-defined HSV range) inside the grass area
  3. Morphological clean-up → connected components → blob centroids
  4. Filter blobs by area (min_blob_px to max_blob_px) to exclude noise and merged groups
  5. Kalman tracker assigns persistent IDs via nearest-neighbour + spatial gate
  6. Homography maps pixel centroids → pitch coordinates (metres)
  7. Cumulative distance and EMA speed computed per player
  8. Annotated video + per-frame CSV + summary CSV written

Usage
-----
  # Track white shirts (default)
  python pipeline_colour.py input_videos/08fd33_4.mp4

  # Track red shirts
  python pipeline_colour.py input_videos/08fd33_4.mp4 --shirt-colour red

  # Track a custom HSV range (e.g. dark blue)
  python pipeline_colour.py input_videos/08fd33_4.mp4 \\
      --hsv-lower 100 80 40 --hsv-upper 130 255 255

  # Track two teams simultaneously
  python pipeline_colour.py input_videos/08fd33_4.mp4 \\
      --shirt-colour white --shirt-colour-2 red

  # With pitch calibration
  python pipeline_colour.py input_videos/08fd33_4.mp4 \\
      --shirt-colour white --corr-file correspondences.json

  # Tune blob size (pixels) to reject noise or merged blobs
  python pipeline_colour.py input_videos/08fd33_4.mp4 \\
      --min-blob-px 120 --max-blob-px 3000

Built-in colour presets (--shirt-colour):
  white, red, blue, dark-blue, yellow, green, orange, black, pink, purple, cyan
"""

import sys
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import argparse
import logging
import time
import colorsys
import json
from datetime import datetime, timezone
from collections import defaultdict

import cv2
import numpy as np
from filterpy.kalman import KalmanFilter

from core.calibration import PitchCalibrator
from utils.outputs    import CSVWriter, write_manifest, write_qc_report, write_summary_csv

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("pipeline_colour")


# ─────────────────────────────────────────────────────────────────────────────
#  HSV colour presets
#  Each entry: (lower_HSV, upper_HSV)
#  OpenCV HSV: H=0-179, S=0-255, V=0-255
# ─────────────────────────────────────────────────────────────────────────────

COLOUR_PRESETS = {
    # Whites / lights — wide saturation range to catch shadows on white
    "white"    : ((0,   0, 160), (179,  60, 255)),
    # Reds — two ranges needed (hue wraps at 0/179)
    "red"      : ((0,  80,  60), ( 10, 255, 255)),   # use add_red_wrap=True
    "red2"     : ((165, 80,  60), (179, 255, 255)),   # upper red wrap
    # Blues
    "blue"     : ((90,  80,  50), (130, 255, 255)),
    "dark-blue": ((100, 100,  30), (130, 255, 180)),
    "cyan"     : ((80,  80,  80), ( 95, 255, 255)),
    # Yellows / oranges
    "yellow"   : ((20,  80,  80), ( 35, 255, 255)),
    "orange"   : ((10,  80,  80), ( 25, 255, 255)),
    # Greens (distinct from grass — use narrow range)
    "green"    : ((55,  80,  60), ( 75, 255, 255)),
    # Blacks / darks
    "black"    : ((0,    0,   0), (179,  80,  60)),
    # Pinks / purples
    "pink"     : ((140,  40,  80), (175, 255, 255)),
    "purple"   : ((125,  60,  40), (155, 255, 200)),
}

# Colours where hue wraps around 0 and needs two mask ranges
_RED_WRAP_COLOURS = {"red"}

# Grass HSV range — used to build the pitch mask before applying shirt mask
_GRASS_LOWER = np.array([ 30,  35,  40], dtype=np.uint8)
_GRASS_UPPER = np.array([ 85, 255, 255], dtype=np.uint8)


def resolve_hsv(colour_name: str | None,
                lower_override: list | None,
                upper_override: list | None) -> tuple:
    """
    Return (lower_np, upper_np, needs_wrap) for the requested colour.
    Override with --hsv-lower / --hsv-upper if provided.
    """
    if lower_override and upper_override:
        return (np.array(lower_override, dtype=np.uint8),
                np.array(upper_override, dtype=np.uint8),
                False)
    name = (colour_name or "white").lower().strip()
    if name not in COLOUR_PRESETS:
        log.warning(f"Unknown colour '{name}', falling back to white. "
                    f"Available: {', '.join(COLOUR_PRESETS)}")
        name = "white"
    lo, hi  = COLOUR_PRESETS[name]
    needs_wrap = name in _RED_WRAP_COLOURS
    return (np.array(lo, dtype=np.uint8),
            np.array(hi, dtype=np.uint8),
            needs_wrap)


# ─────────────────────────────────────────────────────────────────────────────
#  Per-frame segmentation
# ─────────────────────────────────────────────────────────────────────────────

def _build_grass_mask(hsv: np.ndarray) -> np.ndarray:
    """Binary mask of the pitch grass area."""
    mask = cv2.inRange(hsv, _GRASS_LOWER, _GRASS_UPPER)
    # Dilate generously so players standing on lines are still inside pitch
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
    return cv2.dilate(mask, kernel, iterations=2)


def _build_shirt_mask(hsv: np.ndarray,
                      grass_mask: np.ndarray,
                      lo: np.ndarray, hi: np.ndarray,
                      needs_wrap: bool) -> np.ndarray:
    """
    Shirt-colour mask restricted to the grass area.
    For red (hue-wrapping colours) two ranges are OR-ed together.
    """
    shirt = cv2.inRange(hsv, lo, hi)
    if needs_wrap:
        lo2, hi2 = COLOUR_PRESETS["red2"]
        shirt = cv2.bitwise_or(shirt, cv2.inRange(
            hsv, np.array(lo2, dtype=np.uint8),
                 np.array(hi2, dtype=np.uint8)))
    # Restrict to pitch
    shirt = cv2.bitwise_and(shirt, grass_mask)
    # Morphological clean-up: close small holes, open noise
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    k_open  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    shirt   = cv2.morphologyEx(shirt, cv2.MORPH_CLOSE,  k_close)
    shirt   = cv2.morphologyEx(shirt, cv2.MORPH_OPEN,   k_open)
    return shirt


def _extract_blobs(mask: np.ndarray,
                   min_px: int, max_px: int) -> list[tuple]:
    """
    Find connected components in mask and return list of (cx, cy, area, bbox).
    Filters by area to exclude noise (too small) and merged groups (too large).
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        mask, connectivity=8)
    blobs = []
    for i in range(1, num_labels):   # skip background (label 0)
        area = int(stats[i, cv2.CC_STAT_AREA])
        if min_px <= area <= max_px:
            cx, cy = centroids[i]
            x = int(stats[i, cv2.CC_STAT_LEFT])
            y = int(stats[i, cv2.CC_STAT_TOP])
            w = int(stats[i, cv2.CC_STAT_WIDTH])
            h = int(stats[i, cv2.CC_STAT_HEIGHT])
            blobs.append((float(cx), float(cy), area, (x, y, x+w, y+h)))
    return blobs


# ─────────────────────────────────────────────────────────────────────────────
#  Lightweight Kalman track (no ReID — spatial proximity only)
# ─────────────────────────────────────────────────────────────────────────────

MAX_SPEED_MPS  = 12.0
EMA_ALPHA      = 0.30
MAX_MISS_FRAMES= 25    # frames without detection before track is dropped


class ColourTrack:
    """Single-player track using a 4-state Kalman filter [x, y, vx, vy]."""

    def __init__(self, track_id: int, pos: np.ndarray, fps: float,
                 team_id: int = 1):
        self.track_id            = track_id
        self.team_id             = team_id
        self.fps                 = fps
        self.dt                  = 1.0 / fps
        self.frames_missing      = 0
        self.update_count        = 0
        self.cumulative_distance = 0.0
        self.speed_smoothed      = 0.0
        self.occluded_frames     = 0
        self.id_switches         = 0
        self._last_pitch_pos     = None
        self.position_history    = []
        self._last_bbox          = None

        kf       = KalmanFilter(dim_x=4, dim_z=2)
        kf.F     = np.array([[1,0,self.dt,0],[0,1,0,self.dt],
                              [0,0,1,0],     [0,0,0,1]], dtype=float)
        kf.H     = np.array([[1,0,0,0],[0,1,0,0]], dtype=float)
        kf.Q     = np.diag([0.3, 0.3, 1.5, 1.5])
        kf.R     = np.diag([1.5, 1.5])
        kf.P     = np.eye(4) * 10.0
        kf.x     = np.array([[pos[0]], [pos[1]], [0.], [0.]])
        self.kf  = kf

    def predict(self):
        self.kf.predict()

    def update(self, pos: np.ndarray, bbox=None):
        self.kf.update(pos.reshape(2, 1))
        self.frames_missing = 0
        self.update_count  += 1
        if bbox is not None:
            self._last_bbox = bbox

    def mark_missing(self):
        self.frames_missing  += 1
        self.occluded_frames += 1

    @property
    def position(self) -> np.ndarray:
        return self.kf.x[:2, 0].copy()

    @property
    def is_alive(self) -> bool:
        return self.frames_missing <= MAX_MISS_FRAMES

    def record(self, frame_idx: int, pitch_pos: np.ndarray | None):
        """Compute distance/speed and snapshot for CSV."""
        if pitch_pos is not None and self._last_pitch_pos is not None:
            seg = float(np.linalg.norm(pitch_pos - self._last_pitch_pos))
            if seg <= MAX_SPEED_MPS * self.dt * 1.5:
                self.cumulative_distance += seg
                raw = min(seg / self.dt, MAX_SPEED_MPS)
                self.speed_smoothed = (EMA_ALPHA * raw
                                       + (1 - EMA_ALPHA) * self.speed_smoothed)
        if pitch_pos is not None:
            self._last_pitch_pos = pitch_pos.copy()

        self.position_history.append({
            "frame"                : frame_idx,
            "timestamp_s"          : round(frame_idx / self.fps, 3),
            "player_id"            : self.track_id,
            "team_id"              : self.team_id,
            "x_m"                  : round(float(pitch_pos[0]), 3) if pitch_pos is not None else None,
            "y_m"                  : round(float(pitch_pos[1]), 3) if pitch_pos is not None else None,
            "cumulative_distance_m": round(self.cumulative_distance, 1),
            "speed_m_s"            : round(self.speed_smoothed, 2),
            "speed_kmh"            : round(self.speed_smoothed * 3.6, 2),
            "detection_confidence" : 0.85,
            "track_confidence"     : max(0.0, 1.0 - self.frames_missing * 0.04),
        })


# ─────────────────────────────────────────────────────────────────────────────
#  Nearest-neighbour tracker
# ─────────────────────────────────────────────────────────────────────────────

class ColourTracker:
    """
    Maintains a pool of ColourTrack objects.
    Assignment: nearest predicted Kalman position to blob centroid,
    gated by max physically-plausible distance.
    """

    def __init__(self, fps: float, max_match_px: float = 80.0):
        self.fps          = fps
        self.max_match_px = max_match_px
        self._tracks  : list[ColourTrack] = []
        self._next_id : int = 1

    def update(self, blobs: list[tuple], frame_idx: int,
               calibrator, team_id: int = 1) -> list[ColourTrack]:
        """
        blobs: list of (cx, cy, area, bbox) from _extract_blobs()
        Returns list of active tracks after this frame.
        """
        for tk in self._tracks:
            tk.predict()

        if not blobs:
            for tk in self._tracks:
                tk.mark_missing()
            self._tracks = [t for t in self._tracks if t.is_alive]
            self._record_all(frame_idx, calibrator)
            return list(self._tracks)

        blob_pos  = np.array([(b[0], b[1]) for b in blobs])
        assigned  = set()

        # Match existing tracks to nearest unassigned blob
        for tk in self._tracks:
            pred = tk.position
            dists = np.linalg.norm(blob_pos - pred, axis=1)
            order = np.argsort(dists)
            matched = False
            for j in order:
                if j in assigned:
                    continue
                if dists[j] <= self.max_match_px:
                    cx, cy, _, bbox = blobs[j]
                    tk.update(np.array([cx, cy]), bbox)
                    assigned.add(j)
                    matched = True
                    break
            if not matched:
                tk.mark_missing()

        # Spawn new tracks for unmatched blobs
        for j, (cx, cy, area, bbox) in enumerate(blobs):
            if j not in assigned:
                new_tk = ColourTrack(self._next_id,
                                     np.array([cx, cy]),
                                     self.fps, team_id)
                new_tk._last_bbox = bbox
                self._next_id += 1
                self._tracks.append(new_tk)

        # Drop dead tracks
        self._tracks = [t for t in self._tracks if t.is_alive]

        self._record_all(frame_idx, calibrator)
        return [t for t in self._tracks if t.frames_missing == 0]

    def _record_all(self, frame_idx: int, calibrator):
        for tk in self._tracks:
            if tk.frames_missing == 0 or tk.update_count > 0:
                try:
                    px_pos = tk.position
                    pitch  = calibrator.pixel_to_pitch(px_pos[0], px_pos[1])
                except Exception:
                    pitch = None
                tk.record(frame_idx, pitch)

    @property
    def all_tracks(self) -> list[ColourTrack]:
        return list(self._tracks)


# ─────────────────────────────────────────────────────────────────────────────
#  Annotation helpers
# ─────────────────────────────────────────────────────────────────────────────

def _track_colour(track_id: int, team_id: int) -> tuple:
    """Stable BGR colour per track — different hue band per team."""
    offset = 0.0 if team_id == 1 else 0.5
    hue    = (offset + track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.9, 0.95)
    return (int(b*255), int(g*255), int(r*255))


def _annotate(frame: np.ndarray, active: list, frame_idx: int,
              fps: float, show_mask: np.ndarray | None = None) -> np.ndarray:
    ann  = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    if show_mask is not None:
        # Overlay mask in cyan tint
        tint = np.zeros_like(frame)
        tint[show_mask > 0] = (180, 180, 0)
        ann  = cv2.addWeighted(ann, 0.85, tint, 0.15, 0)

    for tk in active:
        col = _track_colour(tk.track_id, tk.team_id)
        pos = tk.position
        cx, cy = int(pos[0]), int(pos[1])

        # Draw blob outline from last bbox if available
        if tk._last_bbox is not None:
            x1, y1, x2, y2 = tk._last_bbox
            cv2.rectangle(ann, (x1, y1), (x2, y2), col, 2)
        else:
            cv2.circle(ann, (cx, cy), 12, col, 2)

        # Stats text above the blob
        lines = [
            f"#{tk.track_id}",
            f"Dist:{tk.cumulative_distance:.1f}m",
            f"S:{tk.speed_smoothed:.1f}m/s ({tk.speed_smoothed*3.6:.1f}km/h)",
        ]
        ty = (tk._last_bbox[1] - 4 if tk._last_bbox else cy - 16)
        for k, txt in enumerate(lines):
            y_txt = max(ty - (len(lines) - k) * 14, 14)
            cv2.putText(ann, txt, (cx - 35, y_txt),
                        font, 0.40, (0,0,0), 2, cv2.LINE_AA)
            cv2.putText(ann, txt, (cx - 35, y_txt),
                        font, 0.40, col,   1, cv2.LINE_AA)

    ts = frame_idx / fps
    cv2.putText(ann, f"{int(ts//60):02d}:{ts%60:05.2f}",
                (10, 22), font, 0.55, (220,220,220), 1, cv2.LINE_AA)
    return ann


# ─────────────────────────────────────────────────────────────────────────────
#  Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run(args):
    ts_start = datetime.now(timezone.utc).isoformat()

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        log.error(f"Cannot open {args.video}"); sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stem         = os.path.splitext(os.path.basename(args.video))[0]
    log.info(f"Video: {W}x{H} @ {fps:.1f}fps | {total_frames} frames ({total_frames/fps:.1f}s)")

    # ── Resolve shirt colours ──────────────────────────────────────────────
    lo1, hi1, wrap1 = resolve_hsv(
        args.shirt_colour,
        args.hsv_lower, args.hsv_upper)
    two_teams = args.shirt_colour_2 is not None
    if two_teams:
        lo2, hi2, wrap2 = resolve_hsv(args.shirt_colour_2, None, None)
    log.info(f"Team 1 shirt: {args.shirt_colour or 'white'}  "
             f"HSV [{lo1}] → [{hi1}]")
    if two_teams:
        log.info(f"Team 2 shirt: {args.shirt_colour_2}  "
                 f"HSV [{lo2}] → [{hi2}]")

    # ── Calibration ────────────────────────────────────────────────────────
    calibrator = PitchCalibrator(args.pitch_length, args.pitch_width)
    if args.calib_file:
        calibrator = PitchCalibrator.from_file(args.calib_file)
        log.info(f"Calibration loaded from {args.calib_file}")
    elif args.corr_file:
        with open(args.corr_file) as f:
            corr = json.load(f)
        calibrator.set_correspondences(
            corr["img_pts"], corr["pitch_pts"], method="manual_file")
    else:
        log.info("Attempting auto calibration…")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        for _ in range(min(30, total_frames)):
            ret, frame = cap.read()
            if not ret: break
            if calibrator.auto_detect(frame):
                log.info(f"Auto-calibration OK (err={calibrator.reprojection_error:.3f} m)")
                break
        else:
            log.warning("Auto-calibration failed — using identity mapping. "
                        "Provide --corr-file for accurate metre values.")
            calibrator.set_correspondences(
                [[0,0],[W,0],[W,H],[0,H]],
                [[0,0],[105,0],[105,68],[0,68]],
                method="identity_fallback")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    # ── Output setup ───────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    csv_path     = os.path.join(args.output_dir, f"{stem}_player_stats.csv")
    summary_path = os.path.join(args.output_dir, f"{stem}_player_summary.csv")
    manifest_path= os.path.join(args.output_dir, f"{stem}_manifest.json")
    qc_path      = os.path.join(args.output_dir, f"{stem}_qc_report.txt")
    vid_path     = os.path.join(args.output_dir,
                                f"{stem}_annotated_distance_speed.mp4")

    csv_w    = CSVWriter(csv_path)
    fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    vwriter  = cv2.VideoWriter(vid_path, fourcc,
                               fps / max(1, args.sample_every), (W, H))

    # ── Trackers ───────────────────────────────────────────────────────────
    tracker1 = ColourTracker(fps, max_match_px=args.max_match_px)
    tracker2 = ColourTracker(fps, max_match_px=args.max_match_px) if two_teams else None

    # ── Main loop ──────────────────────────────────────────────────────────
    frame_idx = 0
    t0        = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if (frame_idx - 1) % max(1, args.sample_every) != 0:
            continue

        hsv        = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        grass_mask = _build_grass_mask(hsv)

        # Team 1
        mask1  = _build_shirt_mask(hsv, grass_mask, lo1, hi1, wrap1)
        blobs1 = _extract_blobs(mask1, args.min_blob_px, args.max_blob_px)
        active1= tracker1.update(blobs1, frame_idx, calibrator, team_id=1)

        # Team 2 (optional)
        active2 = []
        mask2   = None
        if two_teams:
            mask2  = _build_shirt_mask(hsv, grass_mask, lo2, hi2, wrap2)
            blobs2 = _extract_blobs(mask2, args.min_blob_px, args.max_blob_px)
            active2= tracker2.update(blobs2, frame_idx, calibrator, team_id=2)

        # CSV
        for tk in active1 + active2:
            if tk.position_history:
                csv_w.write_rows([tk.position_history[-1]])

        # Annotate
        show_mask = cv2.bitwise_or(mask1, mask2) if mask2 is not None else mask1
        ann = _annotate(frame, active1 + active2, frame_idx, fps,
                        show_mask if args.show_mask else None)
        vwriter.write(ann)

        if frame_idx % 300 == 0:
            elapsed = time.time() - t0
            pct = 100.0 * frame_idx / max(total_frames, 1)
            log.info(f"  Frame {frame_idx}/{total_frames} ({pct:.0f}%) | "
                     f"tracks={len(active1)+len(active2)} | {elapsed:.0f}s")

    cap.release()
    csv_w.close()
    vwriter.release()

    # ── Outputs ────────────────────────────────────────────────────────────
    all_tracks = tracker1.all_tracks + (tracker2.all_tracks if tracker2 else [])

    write_summary_csv(summary_path, all_tracks, total_frames)
    write_manifest(manifest_path, args.video, fps, (W, H), total_frames,
                   calibrator._H, calibrator.reprojection_error,
                   {
                       "shirt_colour"  : args.shirt_colour,
                       "shirt_colour_2": args.shirt_colour_2,
                       "hsv_lower"     : lo1.tolist(),
                       "hsv_upper"     : hi1.tolist(),
                       "min_blob_px"   : args.min_blob_px,
                       "max_blob_px"   : args.max_blob_px,
                       "max_match_px"  : args.max_match_px,
                   },
                   id_switches=0, processing_ts=ts_start)
    write_qc_report(qc_path, all_tracks, total_frames, fps)

    elapsed = time.time() - t0
    log.info(f"\n{'─'*55}\n"
             f"  Players tracked : {len(all_tracks)}\n"
             f"  Time elapsed    : {elapsed:.1f}s\n"
             f"  CSV             → {csv_path}\n"
             f"  Summary CSV     → {summary_path}\n"
             f"  Annotated video → {vid_path}\n"
             f"  Manifest        → {manifest_path}\n"
             f"  QC report       → {qc_path}\n"
             f"{'─'*55}")


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="HSV shirt-colour football tracking pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)

    p.add_argument("video",
                   help="Input video file")

    # ── Colour control ──────────────────────────────────────────────────────
    colour_grp = p.add_argument_group("Colour control")
    colour_grp.add_argument("--shirt-colour", default="white",
        metavar="COLOUR",
        help="Team A shirt colour preset. "
             "Choices: white red blue dark-blue yellow green orange "
             "black pink purple cyan  (default: white)")
    colour_grp.add_argument("--shirt-colour-2", default=None,
        metavar="COLOUR",
        help="Team B shirt colour (optional). "
             "When set, both teams are tracked with separate IDs.")
    colour_grp.add_argument("--hsv-lower", nargs=3, type=int,
        metavar=("H", "S", "V"), default=None,
        help="Custom HSV lower bound for team A (overrides --shirt-colour). "
             "Example: --hsv-lower 0 0 160")
    colour_grp.add_argument("--hsv-upper", nargs=3, type=int,
        metavar=("H", "S", "V"), default=None,
        help="Custom HSV upper bound for team A. "
             "Example: --hsv-upper 179 60 255")

    # ── Blob filtering ──────────────────────────────────────────────────────
    blob_grp = p.add_argument_group("Blob filtering")
    blob_grp.add_argument("--min-blob-px", type=int, default=150,
        help="Minimum blob area in pixels — rejects noise (default: 150)")
    blob_grp.add_argument("--max-blob-px", type=int, default=4000,
        help="Maximum blob area — rejects two merged players (default: 4000)")
    blob_grp.add_argument("--max-match-px", type=float, default=90.0,
        help="Max pixel distance for Kalman-to-blob matching (default: 90)")

    # ── Pipeline options ────────────────────────────────────────────────────
    p.add_argument("--output-dir",    default="output")
    p.add_argument("--pitch-length",  type=float, default=105.0)
    p.add_argument("--pitch-width",   type=float, default=68.0)
    p.add_argument("--calib-file",    default=None)
    p.add_argument("--corr-file",     default=None)
    p.add_argument("--sample-every",  type=int, default=1,
                   help="Process every N-th frame (default: 1)")
    p.add_argument("--show-mask",     action="store_true",
                   help="Overlay the colour mask on the output video "
                        "(useful for tuning HSV ranges)")

    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())