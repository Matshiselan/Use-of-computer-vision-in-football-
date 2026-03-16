# PL Tactical-Camera Movement Analytics Pipeline

A production-grade Python pipeline that analyses a **tactical/overhead-angle
football match video** and produces:

| Output | Description |
|--------|-------------|
| `<name>_player_stats.csv` | Per-frame, per-player position, cumulative distance (m), speed (m/s & km/h) |
| `<name>_annotated_distance_speed.mp4` | Original video with per-player overlays: ID, distance, speed, motion trails, leaderboard |
| `<name>_manifest.json` | Homography matrix, all pipeline parameters, identity-switch count |
| `<name>_qc_report.txt` | Per-player distance totals, avg/peak speeds, occlusion stats, anomaly flags |
| `<name>_calibration.json` | Saved homography for re-use |

---

## Quick Start

```bash
# Minimal — auto-calibrate pitch from video
python pl_tracker/pipeline.py match.mp4

# With a manual calibration file (recommended for best accuracy)
python pl_tracker/pipeline.py match.mp4 \
    --corr-file correspondences.json \
    --output-dir results/

# With saved calibration from previous run
python pl_tracker/pipeline.py match.mp4 \
    --calib-file results/match_calibration.json

# CSV only, no video render (faster)
python pl_tracker/pipeline.py match.mp4 \
    --skip-video --output-dir results/

# Process every 2nd frame (2× faster, slight accuracy trade-off)
python pl_tracker/pipeline.py match.mp4 --sample-every 2
```

---

## Requirements

```
python >= 3.10
opencv-python >= 4.8
numpy >= 1.24
scipy >= 1.10
scikit-learn >= 1.2
filterpy >= 1.4
lapx >= 0.5        # Hungarian assignment
```

Optional (for best detection quality):
```
ultralytics         # YOLOv8 — install with: pip install ultralytics
```

Install all:
```bash
pip install opencv-python numpy scipy scikit-learn filterpy lapx ultralytics
```

---

## Detector Priority

The pipeline automatically selects the best available detector:

1. **YOLOv8** via `ultralytics` — best accuracy, GPU-accelerated if available
2. **OpenCV DNN + YOLO weights** — if you supply `--yolo-weights` + `--yolo-config`
3. **HOG pedestrian detector** — OpenCV built-in, no extra deps; lower recall

For YOLOv8, the model is downloaded automatically on first run (`yolov8n.pt`
≈ 6 MB).  Use `--yolo-weights yolov8m.pt` for the medium model (better).

---

## Pitch Calibration

This is the **most important step** for accurate metre-level measurements.

### Option A — Auto-detect (zero user input)
The pipeline segments the green pitch area and attempts to fit a homography
from detected boundary corners and centre-line intersections.  Works well
for clean tactical-camera shots with clear pitch markings.

Check the reprojection error in `_manifest.json`:
- `< 0.5 m` — excellent
- `0.5–1.5 m` — acceptable
- `> 1.5 m` — provide manual correspondences

### Option B — Manual correspondences (recommended)
Create `correspondences.json`:
```json
{
  "img_pts": [
    [120, 680],
    [1800, 680],
    [120,  80],
    [1800,  80],
    [960, 380]
  ],
  "pitch_pts": [
    [0.0,   0.0],
    [105.0, 0.0],
    [0.0,  68.0],
    [105.0,68.0],
    [52.5, 34.0]
  ]
}
```
**`img_pts`** — pixel (x, y) of each point in the source frame  
**`pitch_pts`** — corresponding pitch-plane coordinates in metres  
(origin = bottom-left touchline corner; x along length, y along width)

Provide **at least 4** points; **6–8** spread across the full visible pitch
gives the best reprojection accuracy.

Pass via:
```bash
python pl_tracker/pipeline.py match.mp4 --corr-file correspondences.json
```

### Option C — Load saved calibration
After a first successful run, `<name>_calibration.json` is saved.  Re-use it:
```bash
python pl_tracker/pipeline.py match.mp4 --calib-file match_calibration.json
```

### Finding pixel coordinates
Open a frame in any image editor (e.g. GIMP, Preview, paint.net) and hover
the cursor over known pitch markings to read (x, y) pixel values.

---

## CSV Output Format

```
frame, timestamp_s, player_id, team_id, x_m, y_m,
cumulative_distance_m, speed_m_s, speed_kmh,
detection_confidence, track_confidence
```

- `x_m`, `y_m` — pitch-plane position (metres); origin = bottom-left corner
- `cumulative_distance_m` — total distance run up to this frame (monotone)
- `speed_m_s` — EMA-smoothed instantaneous speed (smoothing α = 0.30)
- `speed_kmh` — same × 3.6
- `detection_confidence` — model confidence; 0 during occlusion (Kalman)
- `track_confidence` — composite reliability score [0, 1]

---

## Occlusion Handling Summary

| Duration | Strategy |
|----------|----------|
| ≤ 10 frames (~0.33 s @ 30 fps) | Kalman filter prediction; distance accumulated |
| 10–50 frames (~1.7 s) | Occluded state; ReID used on reappearance |
| > 50 frames | Track marked LOST; revived by global ReID + proximity check |
| Two merged blobs | Pause distance accumulation for affected players |

---

## Output Video Overlays

- **Coloured bounding box** per player (stable colour per track ID)
- **`#ID`** label
- **`D: XX.X m`** — cumulative distance, updating every frame
- **`S: X.X m/s (XX.X km/h)`** — smoothed speed
- **Speed dot** on top of bbox, colour-coded blue→red (slow→fast)
- **Motion trail** — last 5 s of movement (colour matches speed)
- **Leaderboard** — top-5 distances (updated every 3 s, top-right corner)

Toggle flags:
```bash
--no-trails          # disable motion trails
--no-leaderboard     # disable leaderboard panel
--units ms           # show only m/s
--units kmh          # show only km/h
--units both         # default: both
```

---

## All CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `video` | — | Input video file (required) |
| `--output-dir` | `./output` | Where to save all outputs |
| `--pitch-length` | 105.0 | Pitch length in metres |
| `--pitch-width` | 68.0 | Pitch width in metres |
| `--calib-file` | — | Load existing calibration JSON |
| `--corr-file` | — | Manual correspondences JSON |
| `--yolo-weights` | — | YOLO weights path |
| `--yolo-config` | — | YOLO cfg (DNN mode) |
| `--sample-every` | 1 | Process every N-th frame |
| `--no-trails` | off | Disable trails |
| `--no-leaderboard` | off | Disable leaderboard |
| `--units` | both | Speed units: ms / kmh / both |
| `--skip-video` | off | CSV only (no MP4 render) |
| `--dry-run` | off | Calibrate only, exit |

---

## Project Structure

```
pl_tracker/
├── pipeline.py            ← Main entry point
├── core/
│   ├── kalman_track.py    ← Single-player Kalman state machine
│   ├── tracker.py         ← Multi-object tracker (ByteTrack-style + ReID)
│   ├── detector.py        ← YOLO / HOG player detector + ReID descriptor
│   └── calibration.py     ← Pitch homography (auto + manual + KLT update)
├── viz/
│   └── annotator.py       ← Frame annotation + video writer
└── utils/
    ├── outputs.py         ← CSV, manifest, QC report writers
    └── shot_detect.py     ← Cut detection + camera motion classification
```

---

## Key Parameters (in `pipeline.py → DEFAULTS`)

| Parameter | Value | Notes |
|-----------|-------|-------|
| `iou_threshold_high` | 0.3 | Primary detection–track matching |
| `iou_threshold_low` | 0.1 | Secondary (occluded tracks) |
| `reid_cos_threshold` | 0.40 | Cosine similarity for ReID match |
| `t_short_occlusion` | 10 frames | Kalman-predict window |
| `t_long_occlusion` | 50 frames | Max before LOST |
| `max_human_speed_ms` | 12.0 m/s | Speed cap (43 km/h) |
| `speed_ema_alpha` | 0.30 | EMA smoothing (lower = smoother) |

---

## Validation Checklist

After a run, verify:
1. **`_qc_report.txt`** — no player with avg speed > 10 m/s or peak > 12 m/s
2. **Calibration error** in `_manifest.json` → `calib_reprojection_error_m < 1.5`
3. **Cumulative distances** plausible: outfield ≈ 10–13 km for a full match,
   proportionally less for clips
4. **Annotated video** — bbox labels should follow players cleanly, trails
   should trace actual movement paths across the pitch

---

## Assumptions & Known Limitations

- **Static or slowly-panning tactical camera** is assumed.  Broadcast with
  frequent cuts and replay detection works but calibration re-estimates per shot.
- **ReID is colour-histogram based** — cheap and fast, but confuses players
  with similar kit colours.  Swap `_colour_reid()` in `detector.py` for a
  deep ReID model (e.g. OSNet) for production accuracy.
- **Jersey number reading** is not implemented; track IDs are persistent
  tracker integers.  Add an OCR module (e.g. EasyOCR) to `detector.py` to
  map track IDs to shirt numbers.
- **Foot-point projection** uses the bottom-centre of the bounding box.
  Slight height offset at steep camera angles may cause ~0.5–1 m error.
  Provide accurate homography correspondences to minimise this.

---

## Licence

MIT — free to use and modify for research and commercial purposes.
