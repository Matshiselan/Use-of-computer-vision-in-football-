#!/usr/bin/env python3
"""
pl_tracker/pipeline.py
─────────────────────────────────────────────────────────────────────────────
Premier League Tactical-Camera Movement Analytics Pipeline
==========================================================

Usage
-----
    python pipeline.py <video_file> [options]

Options
-------
  --output-dir      DIR    Output directory (default: ./output)
  --pitch-length    FLOAT  Pitch length in metres (default: 105.0)
  --pitch-width     FLOAT  Pitch width in metres  (default: 68.0)
  --calib-file      PATH   JSON calibration file (skips auto-detect)
  --corr-file       PATH   JSON file with manual image→pitch correspondences
  --yolo-weights    PATH   YOLO weights file (.pt or .weights)
  --yolo-config     PATH   YOLO cfg file (DNN mode only)
  --sample-every    INT    Process every N-th frame (1 = all frames)
  --no-trails                Disable motion trails in output video
  --no-leaderboard           Disable leaderboard overlay
  --units           STR    Speed units: ms | kmh | both  (default: both)
  --skip-video               Skip annotated video rendering (CSV only)
  --dry-run                  Detect + calibrate only; no full tracking

Inputs accepted via --corr-file (JSON):
    {
      "img_pts"   : [[px, py], ...],
      "pitch_pts" : [[x_m, y_m], ...]
    }
"""

import argparse
import logging
import os
import sys
import time
from datetime import datetime, timezone

import cv2
import numpy as np

# ── Local imports ────────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from core.calibration  import PitchCalibrator
from core.detector     import build_detector
from core.tracker      import MultiObjectTracker
from utils.outputs     import CSVWriter, write_manifest, write_qc_report, write_summary_csv
from utils.shot_detect import ShotSegmenter
from viz.annotator     import VideoAnnotator

# ─────────────────────────────────────────────────────────────────────────────

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger("pipeline")


# ─────────────────────────────────────────────────────────────────────────────
#  Default pipeline parameters (overridable via CLI)
# ─────────────────────────────────────────────────────────────────────────────
DEFAULTS = {
    "iou_threshold_high"  : 0.3,
    "iou_threshold_low"   : 0.1,
    "reid_cos_threshold"  : 0.40,
    "t_short_occlusion"   : 10,
    "t_long_occlusion"    : 50,
    "max_human_speed_ms"  : 12.0,
    "speed_ema_alpha"     : 0.30,
    "kalman_q_pos"        : 0.5,
    "kalman_q_vel"        : 2.0,
    "kalman_r"            : 0.8,
    "trail_seconds"       : 5,
    "leaderboard_refresh_s": 3.0,
}


# ─────────────────────────────────────────────────────────────────────────────
#  Main pipeline
# ─────────────────────────────────────────────────────────────────────────────

def run_pipeline(args: argparse.Namespace):
    ts_start = datetime.now(timezone.utc).isoformat()

    # ── 1. Open video ────────────────────────────────────────────────────────
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        log.error(f"Cannot open video: {args.video}")
        sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    log.info(f"Video: {args.video}  |  {width}×{height}  |  "
             f"{fps:.2f} fps  |  {total_frames} frames "
             f"({total_frames/fps:.1f} s)")

    # ── 2. Output paths ──────────────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    stem          = os.path.splitext(os.path.basename(args.video))[0]
    csv_path      = os.path.join(args.output_dir, f"{stem}_player_stats.csv")
    video_path    = os.path.join(args.output_dir,
                                 f"{stem}_annotated_distance_speed.mp4")
    manifest_path = os.path.join(args.output_dir, f"{stem}_manifest.json")
    qc_path       = os.path.join(args.output_dir, f"{stem}_qc_report.txt")
    summary_path  = os.path.join(args.output_dir, f"{stem}_player_summary.csv")
    calib_save    = os.path.join(args.output_dir, f"{stem}_calibration.json")
    log.info(f"Outputs → {args.output_dir}")

    # ── 3. Calibration ───────────────────────────────────────────────────────
    calibrator = PitchCalibrator(
        pitch_length = args.pitch_length,
        pitch_width  = args.pitch_width,
    )

    if args.calib_file:
        log.info(f"Loading calibration from {args.calib_file}")
        calibrator = PitchCalibrator.from_file(args.calib_file)
    elif args.corr_file:
        import json
        with open(args.corr_file) as f:
            corr = json.load(f)
        calibrator.set_correspondences(
            corr["img_pts"], corr["pitch_pts"], method="manual_file")
    else:
        # Auto-detect from first usable frame
        log.info("Attempting automatic pitch calibration from first frame…")
        for _ in range(min(30, total_frames)):
            ret, frame = cap.read()
            if not ret:
                break
            if calibrator.auto_detect(frame):
                log.info(f"Auto-calibration succeeded "
                         f"(err={calibrator.reprojection_error:.3f} m)")
                break
        else:
            log.warning(
                "Auto-calibration failed or error > 1.5 m.\n"
                "  → Provide --corr-file or --calib-file with manual "
                "correspondences for accurate metre-level measurements.\n"
                "  → Continuing with identity (pixel) coordinates as fallback."
            )
            # Identity homography: treat frame as 105×68 m linearly mapped
            src = np.array([[0,0],[width,0],[width,height],[0,height]],
                           dtype=np.float32)
            dst = np.array([[0,0],[105,0],[105,68],[0,68]],
                           dtype=np.float32)
            calibrator.set_correspondences(
                src.tolist(), dst.tolist(), method="identity_fallback")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    calibrator.save(calib_save)

    if args.dry_run:
        log.info("Dry-run complete. Exiting.")
        cap.release()
        return

    # ── 4. Initialise components ─────────────────────────────────────────────
    detector   = build_detector(
        yolo_weights = getattr(args, "yolo_weights", None),
        yolo_config  = getattr(args, "yolo_config",  None),
    )
    tracker    = MultiObjectTracker(fps=fps)
    shot_seg   = ShotSegmenter(cut_threshold=30.0)
    csv_writer = CSVWriter(csv_path)

    annotator  = None
    if not args.skip_video:
        trail_frames = int(DEFAULTS["trail_seconds"] * fps)
        annotator    = VideoAnnotator(
            output_path     = video_path,
            frame_size      = (width, height),
            fps             = fps / max(1, args.sample_every),
            show_trails     = not args.no_trails,
            show_leaderboard= not args.no_leaderboard,
            units           = args.units,
            trail_frames    = trail_frames,
        )

    # ── 5. Main processing loop ──────────────────────────────────────────────
    frame_idx      = 0
    processed      = 0
    last_H_update  = 0
    prev_frame_gray = None
    t0 = time.time()

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx += 1
        if (frame_idx - 1) % max(1, args.sample_every) != 0:
            continue
        processed += 1

        # ── Shot detection ──────────────────────────────────────────────────
        gray      = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        is_cut    = shot_seg.process(frame_idx, frame)

        # ── Moving camera: update homography via KLT ────────────────────────
        if (prev_frame_gray is not None and not is_cut
                and frame_idx - last_H_update >= 5):
            calibrator.update_homography_klt(
                cv2.cvtColor(cv2.resize(
                    cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY,60])[1],
                    cv2.IMREAD_COLOR) if False else
                    np.zeros_like(prev_frame_gray), cv2.COLOR_GRAY2BGR),  # no-op
                frame)
            # NOTE: KLT update is disabled on cuts; real update below
        if not is_cut and prev_frame_gray is not None:
            # Lightweight KLT update for gradual camera drift
            calibrator.update_homography_klt(
                cv2.cvtColor(prev_frame_gray, cv2.COLOR_GRAY2BGR), frame)
            last_H_update = frame_idx
        prev_frame_gray = gray.copy()

        # ── Detect players ──────────────────────────────────────────────────
        detections_raw = detector.detect(frame)

        # Attach pitch coords to each detection
        detections = []
        for d in detections_raw:
            fx, fy = d["foot_px"]
            try:
                pitch_pos = calibrator.pixel_to_pitch(fx, fy)
                # Clamp to pitch bounds
                pitch_pos[0] = float(np.clip(pitch_pos[0], -5, args.pitch_length + 5))
                pitch_pos[1] = float(np.clip(pitch_pos[1], -5, args.pitch_width  + 5))
            except Exception:
                continue
            d["pitch_pos"] = pitch_pos
            detections.append(d)

        # ── Track update ─────────────────────────────────────────────────────
        active = tracker.update(frame_idx, detections)

        # ── CSV: flush per-frame rows ─────────────────────────────────────────
        for tk in active:
            if tk.position_history:
                csv_writer.write_rows([tk.position_history[-1]])

        # ── Annotated frame ───────────────────────────────────────────────────
        if annotator is not None:
            annotator.write_frame(frame, active, calibrator)

        # ── Progress log ──────────────────────────────────────────────────────
        if processed % 300 == 0:
            elapsed = time.time() - t0
            pct     = 100.0 * frame_idx / max(total_frames, 1)
            log.info(f"  Frame {frame_idx}/{total_frames}  "
                     f"({pct:.1f}%)  |  "
                     f"tracks={len(active)}  |  "
                     f"elapsed={elapsed:.0f}s")

    # ── 6. Finalise ──────────────────────────────────────────────────────────
    cap.release()
    csv_writer.close()
    if annotator:
        annotator.release()

    all_tracks = tracker.all_confirmed_tracks

    write_summary_csv(
        path         = summary_path,
        all_tracks   = all_tracks,
        total_frames = total_frames,
    )

    write_manifest(
        path          = manifest_path,
        video_path    = os.path.abspath(args.video),
        fps           = fps,
        frame_size    = (width, height),
        total_frames  = total_frames,
        homography    = calibrator._H,
        calib_error   = calibrator.reprojection_error,
        params        = DEFAULTS,
        id_switches   = tracker.id_switches_total,
        processing_ts = ts_start,
    )

    write_qc_report(
        path         = qc_path,
        all_tracks   = all_tracks,
        total_frames = total_frames,
        fps          = fps,
    )

    elapsed = time.time() - t0
    log.info(
        f"\n{'─'*55}\n"
        f"  Done!  Processed {processed} frames in {elapsed:.1f}s "
        f"({processed/elapsed:.1f} fps)\n"
        f"  CSV           → {csv_path}\n"
        f"  Annotated MP4 → {video_path if not args.skip_video else 'skipped'}\n"
        f"  Manifest      → {manifest_path}\n"
        f"  Summary CSV   → {summary_path}\n"
        f"  QC report     → {qc_path}\n"
        f"  Calibration   → {calib_save}\n"
        f"{'─'*55}"
    )


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="PL tactical-camera movement analytics pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("video",              help="Input video file path")
    p.add_argument("--output-dir",       default="output",
                   help="Output directory (default: ./output)")
    p.add_argument("--pitch-length",     type=float, default=105.0)
    p.add_argument("--pitch-width",      type=float, default=68.0)
    p.add_argument("--calib-file",       default=None,
                   help="Saved calibration JSON (skips auto-detect)")
    p.add_argument("--corr-file",        default=None,
                   help="JSON with manual img_pts / pitch_pts correspondences")
    p.add_argument("--yolo-weights",     default=None)
    p.add_argument("--yolo-config",      default=None)
    p.add_argument("--sample-every",     type=int, default=1,
                   help="Process every N-th frame (1=all)")
    p.add_argument("--no-trails",        action="store_true")
    p.add_argument("--no-leaderboard",   action="store_true")
    p.add_argument("--units",            default="both",
                   choices=["ms","kmh","both"])
    p.add_argument("--skip-video",       action="store_true",
                   help="Skip annotated video output (faster, CSV only)")
    p.add_argument("--dry-run",          action="store_true",
                   help="Calibrate only, no tracking")
    return p.parse_args()


if __name__ == "__main__":
    run_pipeline(parse_args())