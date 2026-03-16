"""
Annotated video renderer.
- Per-player bounding box + ID + distance + speed text overlays
- NO motion trail lines
- Leaderboard panel (top-right)
- Frame timestamp (top-left)
"""

import colorsys
import logging
import sys
import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

import numpy as np
import cv2

from core.kalman_track import KalmanTrack, TrackState

log = logging.getLogger(__name__)


def _speed_colour(speed_m_s: float, max_speed: float = 8.0) -> tuple:
    """Blue (slow) -> Green -> Red (fast). Returns BGR."""
    t   = min(speed_m_s / max_speed, 1.0)
    hue = (1.0 - t) * 0.667
    r, g, b = colorsys.hsv_to_rgb(hue, 1.0, 1.0)
    return (int(b*255), int(g*255), int(r*255))


def _track_colour(track_id: int) -> tuple:
    """Stable distinctive BGR colour per track ID."""
    hue = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(b*255), int(g*255), int(r*255))


class VideoAnnotator:
    """
    Writes annotated MP4 with per-player stats overlays.
    Trails are intentionally disabled.
    """

    def __init__(self, output_path: str, frame_size: tuple,
                 fps: float,
                 show_trails      : bool = False,   # disabled
                 show_leaderboard : bool = True,
                 units            : str  = "both",
                 trail_frames     : int  = 120):
        self.fps              = fps
        self.show_leaderboard = show_leaderboard
        self.units            = units
        self._leaderboard_cache      = []
        self._lb_update_interval     = max(1, int(fps * 3))
        self._frame_count            = 0

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        self.writer = cv2.VideoWriter(
            output_path, fourcc, fps, (frame_size[0], frame_size[1]))
        if not self.writer.isOpened():
            raise IOError(f"Cannot open VideoWriter for {output_path}")
        log.info(f"Annotated video writer opened: {output_path}")

    # ------------------------------------------------------------------
    def write_frame(self, frame: np.ndarray, tracks, calibrator=None):
        annotated = frame.copy()
        self._frame_count += 1

        # Refresh leaderboard every 3 s
        if (self._frame_count % self._lb_update_interval == 0
                or not self._leaderboard_cache):
            self._leaderboard_cache = sorted(
                [(t.track_id, t.cumulative_distance) for t in tracks
                 if t.state.name in ("ACTIVE", "PREDICTED")],
                key=lambda x: x[1], reverse=True)[:5]

        for tk in tracks:
            if tk.state.name not in ("ACTIVE", "PREDICTED"):
                continue

            colour = _track_colour(tk.track_id)
            sp_col = _speed_colour(tk.speed_smoothed)

            # ── Bounding box ──────────────────────────────────────────
            has_bbox = hasattr(tk, "_last_bbox") and tk._last_bbox is not None
            if has_bbox:
                x1, y1, x2, y2 = [int(v) for v in tk._last_bbox]
                cv2.rectangle(annotated, (x1, y1), (x2, y2), colour, 2)
                foot_px = (int((x1 + x2) / 2), y2)
                head_py = y1
            elif calibrator is not None:
                px = calibrator.pitch_to_pixel(*tk.position)
                foot_px = (int(px[0]), int(px[1]))
                head_py = int(px[1]) - 30
                cv2.circle(annotated, foot_px, 8, colour, -1)
            else:
                continue

            # ── Speed-colour dot on top of box ────────────────────────
            dot_pos = (foot_px[0], head_py)
            cv2.circle(annotated, dot_pos, 6, sp_col, -1)

            # ── Stats text block above the box ────────────────────────
            if self.units == "ms":
                spd_str = f"S:{tk.speed_smoothed:.1f}m/s"
            elif self.units == "kmh":
                spd_str = f"S:{tk.speed_smoothed*3.6:.1f}km/h"
            else:
                spd_str = (f"S:{tk.speed_smoothed:.1f}m/s "
                           f"({tk.speed_smoothed*3.6:.1f}km/h)")

            lines_text = [
                f"#{tk.track_id}",
                f"Dist:{tk.cumulative_distance:.1f}m",
                spd_str,
            ]

            line_h    = 15
            text_y0   = max(head_py - len(lines_text) * line_h - 4, line_h)
            text_x    = foot_px[0] - 35

            for k, txt in enumerate(lines_text):
                self._put_text(annotated, txt,
                               (text_x, text_y0 + k * line_h),
                               colour, font_scale=0.42, thickness=1)

        # ── Leaderboard ───────────────────────────────────────────────
        if self.show_leaderboard and self._leaderboard_cache:
            self._draw_leaderboard(annotated)

        # ── Timestamp ─────────────────────────────────────────────────
        ts = self._frame_count / self.fps
        self._put_text(annotated,
                       f"{int(ts//60):02d}:{ts%60:05.2f}",
                       (10, 22), (220, 220, 220), font_scale=0.55)

        self.writer.write(annotated)

    # ------------------------------------------------------------------
    def _draw_leaderboard(self, frame):
        x0 = frame.shape[1] - 230
        y0 = 10
        bh = 18
        panel_h = 22 + len(self._leaderboard_cache) * bh

        overlay = frame.copy()
        cv2.rectangle(overlay, (x0-5, y0-5),
                      (x0+225, y0+panel_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

        self._put_text(frame, "TOP DISTANCE", (x0, y0+13),
                       (255, 215, 0), font_scale=0.45, thickness=1)
        for rank, (tid, dist) in enumerate(self._leaderboard_cache, 1):
            col = _track_colour(tid)
            self._put_text(frame,
                           f"  {rank}. #{tid:>2}  {dist:>7.1f} m",
                           (x0, y0 + 24 + rank * bh),
                           col, font_scale=0.40, thickness=1)

    @staticmethod
    def _put_text(img, text, pos, colour, font_scale=0.45, thickness=1):
        font = cv2.FONT_HERSHEY_SIMPLEX
        # Shadow for readability
        cv2.putText(img, text, (pos[0]+1, pos[1]+1), font,
                    font_scale, (0, 0, 0), thickness+1, cv2.LINE_AA)
        cv2.putText(img, text, pos, font,
                    font_scale, colour, thickness, cv2.LINE_AA)

    def release(self):
        self.writer.release()
        log.info("VideoWriter released.")