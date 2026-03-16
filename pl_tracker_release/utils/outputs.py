"""
Output utilities: per-frame CSV, summary CSV, manifest JSON, QC report.
All file writes use explicit UTF-8 encoding (avoids Windows cp1252 errors).
"""

import csv
import json
import logging
from datetime import datetime, timezone

import numpy as np

log = logging.getLogger(__name__)

# ── Per-frame CSV ─────────────────────────────────────────────────────────────

FRAME_CSV_HEADER = [
    "frame", "timestamp_s", "player_id", "team_id",
    "x_m", "y_m", "cumulative_distance_m",
    "speed_m_s", "speed_kmh",
    "detection_confidence", "track_confidence",
]

# ── Summary CSV ───────────────────────────────────────────────────────────────

SUMMARY_CSV_HEADER = [
    "player_id", "team_id",
    "total_distance_m",
    "max_speed_m_s", "max_speed_kmh",
    "avg_speed_m_s", "avg_speed_kmh",
    "top5_speed_avg_m_s",          # average of the 5 highest speed samples
    "frames_tracked",
    "frames_occluded",
    "pct_frames_present",
    "id_switches",
    "first_seen_frame", "last_seen_frame",
]


class CSVWriter:
    def __init__(self, path: str):
        self.path = path
        self._fh  = open(path, "w", newline="", encoding="utf-8")
        self._w   = csv.DictWriter(self._fh, fieldnames=FRAME_CSV_HEADER,
                                   extrasaction="ignore")
        self._w.writeheader()

    def write_rows(self, rows: list):
        for row in rows:
            self._w.writerow({k: row.get(k, "") for k in FRAME_CSV_HEADER})

    def flush(self):
        self._fh.flush()

    def close(self):
        self._fh.close()


def write_summary_csv(path: str, all_tracks: list, total_frames: int):
    """
    One row per player with aggregated statistics:
      - Total distance (m)
      - Max speed (m/s and km/h)
      - Average speed (m/s and km/h)  [only over frames where speed > 0]
      - Top-5 speed average (m/s)     [mean of 5 highest speed observations]
      - Frames tracked / occluded / % present
      - Identity switch count
      - First and last seen frame
    """
    rows = []
    for tk in sorted(all_tracks, key=lambda t: t.track_id):
        hist = tk.position_history
        if not hist:
            continue

        speeds = [r["speed_m_s"] for r in hist if r["speed_m_s"] > 0]
        frames = [r["frame"] for r in hist]

        max_spd  = float(np.max(speeds))  if speeds else 0.0
        avg_spd  = float(np.mean(speeds)) if speeds else 0.0
        top5_avg = float(np.mean(sorted(speeds, reverse=True)[:5])) if speeds else 0.0

        # team_id: take the most common non-(-1) value from history
        team_ids = [r.get("team_id", -1) for r in hist if r.get("team_id", -1) != -1]
        team_id  = int(max(set(team_ids), key=team_ids.count)) if team_ids else -1

        pct_present = 100.0 * len(hist) / max(total_frames, 1)

        rows.append({
            "player_id"           : tk.track_id,
            "team_id"             : team_id,
            "total_distance_m"    : round(tk.cumulative_distance, 2),
            "max_speed_m_s"       : round(max_spd, 2),
            "max_speed_kmh"       : round(max_spd * 3.6, 2),
            "avg_speed_m_s"       : round(avg_spd, 2),
            "avg_speed_kmh"       : round(avg_spd * 3.6, 2),
            "top5_speed_avg_m_s"  : round(top5_avg, 2),
            "frames_tracked"      : len(hist),
            "frames_occluded"     : tk.occluded_frames,
            "pct_frames_present"  : round(pct_present, 1),
            "id_switches"         : tk.id_switches,
            "first_seen_frame"    : min(frames) if frames else 0,
            "last_seen_frame"     : max(frames) if frames else 0,
        })

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=SUMMARY_CSV_HEADER)
        w.writeheader()
        w.writerows(rows)

    log.info(f"Summary CSV written to {path}  ({len(rows)} players)")
    return rows


def write_manifest(path, video_path, fps, frame_size, total_frames,
                   homography, calib_error, params, id_switches,
                   processing_ts=None):
    data = {
        "created_at"                : processing_ts or datetime.now(timezone.utc).isoformat(),
        "video_path"                : str(video_path),
        "fps"                       : fps,
        "frame_size_wh"             : list(frame_size),
        "total_frames"              : total_frames,
        "homography_3x3"            : homography.tolist() if homography is not None else None,
        "calib_reprojection_error_m": calib_error,
        "parameters"                : params,
        "total_id_switches"         : id_switches,
        "origin_convention"         : "bottom-left corner of pitch "
                                      "(x=length 0..105m, y=width 0..68m)",
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    log.info(f"Manifest written to {path}")


def write_qc_report(path, all_tracks, total_frames, fps):
    """ASCII-only QC report, safe on all Windows code pages."""
    lines = [
        "=" * 70,
        "  PLAYER TRACKING QC REPORT",
        f"  Generated: {datetime.now(timezone.utc).isoformat()}",
        "=" * 70,
        "",
        f"Total video frames : {total_frames}",
        f"Frame rate         : {fps:.2f} fps",
        f"Video duration     : {total_frames/fps:.1f} s",
        "",
        f"{'ID':>4}  {'Total dist':>11}  {'Avg spd':>9}  "
        f"{'Max spd':>9}  {'ID sw':>5}  {'Occ fr':>7}  {'Present%':>9}",
        "-" * 70,
    ]

    anomalies = []

    for tk in sorted(all_tracks, key=lambda t: t.track_id):
        hist = tk.position_history
        if not hist:
            continue
        speeds      = [r["speed_m_s"] for r in hist if r["speed_m_s"] > 0]
        avg_spd     = float(np.mean(speeds)) if speeds else 0.0
        max_spd     = float(np.max(speeds))  if speeds else 0.0
        present_pct = 100.0 * len(hist) / max(total_frames, 1)

        lines.append(
            f"{tk.track_id:>4}  {tk.cumulative_distance:>10.1f}m  "
            f"{avg_spd:>8.2f}  {max_spd:>8.2f}  {tk.id_switches:>5}  "
            f"{tk.occluded_frames:>7}  {present_pct:>8.1f}%"
        )

        if max_spd > 12.0:
            anomalies.append(
                f"  [!] Player #{tk.track_id}: max speed {max_spd:.1f} m/s "
                f"exceeds 12 m/s -- check homography or ID switch")
        if avg_spd > 10.0:
            anomalies.append(
                f"  [!] Player #{tk.track_id}: avg speed {avg_spd:.1f} m/s exceeds 10 m/s")
        if tk.id_switches > 5:
            anomalies.append(
                f"  [!] Player #{tk.track_id}: {tk.id_switches} identity switches detected")

    if anomalies:
        lines += ["", "ANOMALIES:"] + anomalies

    lines += ["", "=" * 70]

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    log.info(f"QC report written to {path}")