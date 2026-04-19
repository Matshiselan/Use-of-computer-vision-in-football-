#!/usr/bin/env python3
"""
pipeline_molmo.py — Molmo2-powered football tracking pipeline

Usage:
  python pipeline_molmo.py input_videos/08fd33_4.mp4 --mode video
  python pipeline_molmo.py input_videos/08fd33_4.mp4 --mode video --model allenai/Molmo2-4B
  python pipeline_molmo.py input_videos/08fd33_4.mp4 --mode frame --sample-every 3
  python pipeline_molmo.py input_videos/08fd33_4.mp4 --corr-file correspondences.json --mode video
"""

# ── Path setup MUST be first — before any local imports ──────────────────────
import sys
import os

# This file lives inside pl_tracker_release/ alongside core/, utils/, viz/
# Resolve the directory of THIS script regardless of where python was invoked from
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# Sanity check — tell the user exactly what paths are being used
if not os.path.isdir(os.path.join(_HERE, "core")):
    print(f"\n[ERROR] Cannot find 'core/' directory next to this script.")
    print(f"        Script location : {_HERE}")
    print(f"        Expected layout :")
    print(f"          pl_tracker_release/")
    print(f"          ├── pipeline_molmo.py   ← this file")
    print(f"          ├── core/")
    print(f"          │   ├── calibration.py")
    print(f"          │   ├── tracker_molmo.py")
    print(f"          │   └── detector_molmo.py")
    print(f"          ├── utils/")
    print(f"          └── viz/")
    sys.exit(1)

# ── Standard library ──────────────────────────────────────────────────────────
import argparse
import logging
import time
import colorsys
from datetime import datetime, timezone
from collections import defaultdict

# ── Third-party ───────────────────────────────────────────────────────────────
import cv2
import numpy as np

# ── Local — now safe to import because _HERE is on sys.path ──────────────────
from core.calibration import PitchCalibrator
from utils.outputs    import CSVWriter, write_manifest, write_qc_report, write_summary_csv

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)-8s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("pipeline_molmo")

DEFAULTS = {
    "molmo_max_fps"     : 8,
    "clip_frames"       : 200,
    "overlap_frames"    : 25,
    "max_human_speed_ms": 12.0,
    "speed_ema_alpha"   : 0.30,
}


# ─────────────────────────────────────────────────────────────────────────────
#  Calibration helper (shared by both modes)
# ─────────────────────────────────────────────────────────────────────────────

def _setup_calibration(args, cap, total_frames, W, H):
    calibrator = PitchCalibrator(args.pitch_length, args.pitch_width)

    if args.calib_file:
        calibrator = PitchCalibrator.from_file(args.calib_file)
        log.info(f"Calibration loaded from {args.calib_file}")

    elif args.corr_file:
        import json
        with open(args.corr_file) as f:
            corr = json.load(f)
        calibrator.set_correspondences(
            corr["img_pts"], corr["pitch_pts"], method="manual_file")
        log.info(f"Manual correspondences loaded from {args.corr_file} "
                 f"(err={calibrator.reprojection_error:.3f} m)")

    else:
        log.info("Attempting auto pitch calibration from first frame…")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        calibrated = False
        for _ in range(min(30, total_frames)):
            ret, frame = cap.read()
            if not ret:
                break
            if calibrator.auto_detect(frame):
                log.info(f"Auto-calibration OK (err={calibrator.reprojection_error:.3f} m)")
                calibrated = True
                break
        if not calibrated:
            log.warning("Auto-calibration failed — using identity mapping. "
                        "Provide --corr-file for accurate metre values.")
            calibrator.set_correspondences(
                [[0,0],[W,0],[W,H],[0,H]],
                [[0,0],[105,0],[105,68],[0,68]],
                method="identity_fallback")
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    return calibrator


# ─────────────────────────────────────────────────────────────────────────────
#  Output writer (shared by both modes)
# ─────────────────────────────────────────────────────────────────────────────

def _write_outputs(args, stem, all_tracks, total_frames, fps,
                   calibrator, ts_start, W, H):
    out = args.output_dir
    os.makedirs(out, exist_ok=True)

    csv_path     = os.path.join(out, f"{stem}_player_stats.csv")
    summary_path = os.path.join(out, f"{stem}_player_summary.csv")
    manifest_path= os.path.join(out, f"{stem}_manifest.json")
    qc_path      = os.path.join(out, f"{stem}_qc_report.txt")

    cw = CSVWriter(csv_path)
    for tk in all_tracks:
        cw.write_rows(tk.position_history)
    cw.close()

    write_summary_csv(summary_path, all_tracks, total_frames)
    write_manifest(manifest_path, args.video, fps, (W, H), total_frames,
                   calibrator._H, calibrator.reprojection_error,
                   DEFAULTS, id_switches=0, processing_ts=ts_start)
    write_qc_report(qc_path, all_tracks, total_frames, fps)

    log.info(f"\n{'─'*55}\n"
             f"  CSV           → {csv_path}\n"
             f"  Summary CSV   → {summary_path}\n"
             f"  Manifest      → {manifest_path}\n"
             f"  QC report     → {qc_path}\n"
             f"{'─'*55}")


def _track_colour(track_id):
    hue = (track_id * 0.618033988749895) % 1.0
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
    return (int(b*255), int(g*255), int(r*255))


# ─────────────────────────────────────────────────────────────────────────────
#  MODE A: video — Molmo2 clip-level tracking
# ─────────────────────────────────────────────────────────────────────────────

def run_video_mode(args):
    from core.tracker_molmo import MolmoVideoTracker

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

    calibrator = _setup_calibration(args, cap, total_frames, W, H)

    tracker = MolmoVideoTracker(
        model_id       = args.model,
        fps            = fps,
        team_a_colour  = args.team_a_colour,
        team_b_colour  = args.team_b_colour,
        clip_frames    = args.clip_frames,
        overlap_frames = args.overlap_frames,
        molmo_max_fps  = args.molmo_fps,
    )

    # Read all frames into memory
    log.info("Reading video into memory…")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    all_frames = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        all_frames.append(f)
    cap.release()
    log.info(f"Loaded {len(all_frames)} frames.")

    step             = max(1, args.sample_every)
    sampled_indices  = list(range(0, len(all_frames), step))
    t0               = time.time()

    # ── Clip loop ─────────────────────────────────────────────────────────
    i = 0
    while i < len(sampled_indices):
        clip_idx        = sampled_indices[i : i + args.clip_frames]
        clip_frames_data= [all_frames[j] for j in clip_idx]

        log.info(f"Clip: frames {clip_idx[0]}–{clip_idx[-1]} "
                 f"({len(clip_idx)} frames)…")
        tracker.process_clip(clip_frames_data, clip_idx[0], calibrator)

        i      += max(1, args.clip_frames - args.overlap_frames)
        elapsed = time.time() - t0
        pct     = 100.0 * clip_idx[-1] / max(len(all_frames), 1)
        log.info(f"  {pct:.0f}% done | {elapsed:.0f}s | "
                 f"{len(tracker.all_tracks)} players tracked")

    # ── Write annotated video ─────────────────────────────────────────────
    os.makedirs(args.output_dir, exist_ok=True)
    video_out = os.path.join(args.output_dir,
                             f"{stem}_annotated_distance_speed.mp4")
    fourcc  = cv2.VideoWriter_fourcc(*"mp4v")
    vwriter = cv2.VideoWriter(video_out, fourcc, fps, (W, H))

    frame_lookup = defaultdict(list)
    for tk in tracker.all_tracks:
        for rec in tk.position_history:
            fi = rec["frame"]
            if rec.get("x_m") is not None:
                try:
                    px = calibrator.pitch_to_pixel(rec["x_m"], rec["y_m"])
                    frame_lookup[fi].append({
                        "player_id": rec["player_id"],
                        "px": int(px[0]), "py": int(px[1]),
                        "dist"     : rec["cumulative_distance_m"],
                        "speed_ms" : rec["speed_m_s"],
                        "speed_kmh": rec["speed_kmh"],
                    })
                except Exception:
                    pass

    font = cv2.FONT_HERSHEY_SIMPLEX
    log.info("Writing annotated video…")
    for fi, frame in enumerate(all_frames):
        ann = frame.copy()
        for p in frame_lookup.get(fi, []):
            col = _track_colour(p["player_id"])
            cx, cy = p["px"], p["py"]
            cv2.circle(ann, (cx, cy), 10, col, -1)
            for k, txt in enumerate([
                f"#{p['player_id']}",
                f"Dist:{p['dist']:.1f}m",
                f"S:{p['speed_ms']:.1f}m/s ({p['speed_kmh']:.1f}km/h)",
            ]):
                cv2.putText(ann, txt, (cx-35, cy - 38 + k*14),
                            font, 0.4, (0,0,0), 2, cv2.LINE_AA)
                cv2.putText(ann, txt, (cx-35, cy - 38 + k*14),
                            font, 0.4, col,   1, cv2.LINE_AA)
        ts = fi / fps
        cv2.putText(ann, f"{int(ts//60):02d}:{ts%60:05.2f}",
                    (10, 22), font, 0.55, (220,220,220), 1, cv2.LINE_AA)
        vwriter.write(ann)

    vwriter.release()
    log.info(f"Annotated video → {video_out}")

    _write_outputs(args, stem, tracker.all_tracks,
                   len(all_frames), fps, calibrator, ts_start, W, H)


# ─────────────────────────────────────────────────────────────────────────────
#  MODE B: frame — Molmo as per-frame detector + Kalman tracker
# ─────────────────────────────────────────────────────────────────────────────

def run_frame_mode(args):
    from core.detector_molmo import MolmoDetector
    from core.tracker        import MultiObjectTracker
    from viz.annotator       import VideoAnnotator

    ts_start = datetime.now(timezone.utc).isoformat()
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        log.error(f"Cannot open {args.video}"); sys.exit(1)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    stem         = os.path.splitext(os.path.basename(args.video))[0]
    log.info(f"Video: {W}x{H} @ {fps:.1f}fps | {total_frames} frames")

    calibrator = _setup_calibration(args, cap, total_frames, W, H)
    detector   = MolmoDetector(
        model_id      = args.model,
        team_a_colour = args.team_a_colour,
        team_b_colour = args.team_b_colour,
    )
    tracker    = MultiObjectTracker(fps=fps)

    os.makedirs(args.output_dir, exist_ok=True)
    csv_path = os.path.join(args.output_dir, f"{stem}_player_stats.csv")
    vid_path = os.path.join(args.output_dir,
                            f"{stem}_annotated_distance_speed.mp4")
    csv_w     = CSVWriter(csv_path)
    annotator = VideoAnnotator(
        output_path=vid_path, frame_size=(W, H),
        fps=fps / max(1, args.sample_every),
        show_leaderboard=True, units="both")

    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    frame_idx = 0
    t0 = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        if (frame_idx - 1) % max(1, args.sample_every) != 0:
            continue

        detections = detector.detect(frame)
        for d in detections:
            fx, fy = d["foot_px"]
            try:
                pos = calibrator.pixel_to_pitch(fx, fy)
                pos[0] = float(np.clip(pos[0], -5, args.pitch_length + 5))
                pos[1] = float(np.clip(pos[1], -5, args.pitch_width  + 5))
                d["pitch_pos"] = pos
            except Exception:
                continue

        active = tracker.update(frame_idx, detections)
        for tk in active:
            if tk.position_history:
                csv_w.write_rows([tk.position_history[-1]])
        annotator.write_frame(frame, active, calibrator)

        if frame_idx % 50 == 0:
            log.info(f"  Frame {frame_idx}/{total_frames} | "
                     f"tracks={len(active)} | {time.time()-t0:.0f}s elapsed")

    cap.release()
    csv_w.close()
    annotator.release()

    all_tracks = tracker.all_confirmed_tracks
    _write_outputs(args, stem, all_tracks, total_frames, fps,
                   calibrator, ts_start, W, H)


# ─────────────────────────────────────────────────────────────────────────────
#  CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Molmo2-powered football tracking pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    p.add_argument("video",
                   help="Path to input video file")
    p.add_argument("--mode",           default="video",
                   choices=["video", "frame"],
                   help="video=clip-level (best quality), frame=per-frame+Kalman")
    p.add_argument("--model",          default="allenai/Molmo2-8B",
                   help="HuggingFace model ID (Molmo2-4B / Molmo2-8B / MolmoPoint-8B)")
    p.add_argument("--output-dir",     default="output")
    p.add_argument("--pitch-length",   type=float, default=105.0)
    p.add_argument("--pitch-width",    type=float, default=68.0)
    p.add_argument("--calib-file",     default=None,
                   help="Saved calibration JSON")
    p.add_argument("--corr-file",      default=None,
                   help="JSON with img_pts / pitch_pts correspondences")
    p.add_argument("--sample-every",   type=int, default=1,
                   help="Process every N-th frame")
    p.add_argument("--clip-frames",    type=int, default=200,
                   help="Frames per clip (video mode)")
    p.add_argument("--overlap-frames", type=int, default=25,
                   help="Frame overlap between clips (video mode)")
    p.add_argument("--molmo-fps",      type=int, default=8,
                   help="Max fps passed to Molmo video processor")
    p.add_argument("--team-a-colour",  default="white",
                   help="Jersey colour for team A, e.g. 'white', 'red and blue'. "
                        "Use 'all' to track every player on the pitch.")
    p.add_argument("--team-b-colour",  default=None,
                   help="Jersey colour for team B (optional). "
                        "If omitted, only team A is tracked.")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.mode == "video":
        run_video_mode(args)
    else:
        run_frame_mode(args)