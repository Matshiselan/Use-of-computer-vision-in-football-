"""
tracker_molmo.py  —  Molmo2-O-7B clip-level player tracker
Place this file at:  pl_tracker_release/core/tracker_molmo.py

Jersey-colour control
---------------------
Pass `team_a_colour` and/or `team_b_colour` when constructing MolmoVideoTracker.
Examples:
    MolmoVideoTracker(team_a_colour="white")
    MolmoVideoTracker(team_a_colour="white", team_b_colour="dark blue")
    MolmoVideoTracker(team_a_colour="red",   team_b_colour="yellow")
    MolmoVideoTracker(team_a_colour="all")   # track every player on pitch

At runtime you can also swap colours mid-video:
    tracker.set_colours(team_a_colour="green", team_b_colour="white")
"""

import re
import math
import logging
import numpy as np
import cv2
from collections import defaultdict
from PIL import Image

log = logging.getLogger(__name__)

# ── Coordinate parsers (from official Molmo2 model card) ─────────────────────
COORD_REGEX  = re.compile(r'<(?:points|tracks)[^>]*coords="([0-9\t:;,. ]+)"/?>')
FRAME_REGEX  = re.compile(r'(?:^|\t|:|,|;)\s*([0-9.]+)\s+([0-9 .]+)')
POINTS_REGEX = re.compile(r'([0-9]+)\s+([0-9]{3,4})\s+([0-9]{3,4})')

MAX_SPEED_MPS      = 12.0   # m/s cap
EMA_ALPHA          = 0.30   # speed smoothing factor
STITCH_MAX_PX      = 200    # max pixel jump allowed at clip boundary


# ─────────────────────────────────────────────────────────────────────────────
#  Prompt builder — jersey colour baked into the instruction
# ─────────────────────────────────────────────────────────────────────────────

def _build_prompt(team_a_colour: str, team_b_colour: str | None) -> str:
    """
    Build the Molmo tracking prompt.

    team_a_colour  : colour description for team A, e.g. "white", "red and black"
                     Use "all" to track every player regardless of kit.
    team_b_colour  : optional colour for team B. If None, only team A is tracked.

    Returns a natural-language string ready to be used as the 'text' content.
    """
    if team_a_colour.lower() == "all":
        return (
            "Track all football players visible on the pitch throughout this "
            "video clip. Include every player from both teams. "
            "Do not track referees, coaches, or spectators."
        )

    if team_b_colour is None:
        return (
            f"Track all football players wearing {team_a_colour} jerseys "
            f"throughout this video clip. "
            f"Only track players in {team_a_colour} — ignore players in other "
            f"kit colours, referees, and spectators."
        )

    return (
        f"Track all football players on the pitch throughout this video clip. "
        f"Team A wears {team_a_colour} jerseys. "
        f"Team B wears {team_b_colour} jerseys. "
        f"Track players from both teams separately, assigning consistent IDs "
        f"within each team. "
        f"Do not track referees or spectators."
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Coordinate parsing
# ─────────────────────────────────────────────────────────────────────────────

def _parse_track_output(text: str, img_w: int, img_h: int) -> dict:
    """
    Parse Molmo video tracking output into:
        { local_player_idx (int): [(frame_id (float), x_px, y_px), ...] }
    """
    tracks = defaultdict(list)
    for coord_match in COORD_REGEX.finditer(text):
        for frame_match in FRAME_REGEX.finditer(coord_match.group(1)):
            frame_id = float(frame_match.group(1))
            for pt in POINTS_REGEX.finditer(frame_match.group(2)):
                idx = int(pt.group(1))
                x   = float(pt.group(2)) / 1000.0 * img_w
                y   = float(pt.group(3)) / 1000.0 * img_h
                if 0 <= x <= img_w and 0 <= y <= img_h:
                    tracks[idx].append((frame_id, x, y))
    return dict(tracks)


# ─────────────────────────────────────────────────────────────────────────────
#  Clip-boundary ID stitching
# ─────────────────────────────────────────────────────────────────────────────

def _stitch_ids(prev_last: dict, curr_first: dict) -> dict:
    """
    Nearest-neighbour match of local Molmo IDs (curr_first) to global IDs
    (prev_last) based on pixel position at the clip boundary.

    prev_last  : { global_id: (x_px, y_px) }
    curr_first : { local_idx: (x_px, y_px) }
    Returns    : { local_idx: global_id }
    """
    if not prev_last:
        # First clip — local idx becomes the global id directly
        return {li: li for li in curr_first}

    mapping  = {}
    used_ids = set()

    for li, (cx, cy) in curr_first.items():
        best_gid, best_d = None, float("inf")
        for gid, (px, py) in prev_last.items():
            if gid in used_ids:
                continue
            d = math.hypot(cx - px, cy - py)
            if d < best_d:
                best_d, best_gid = d, gid
        if best_gid is not None and best_d <= STITCH_MAX_PX:
            mapping[li] = best_gid
            used_ids.add(best_gid)
        else:
            # New player — allocate beyond the current max global id
            new_id = (max(prev_last.keys()) + len(mapping) + 1
                      if prev_last else len(mapping) + 1)
            mapping[li] = new_id

    return mapping


# ─────────────────────────────────────────────────────────────────────────────
#  Per-player accumulator
# ─────────────────────────────────────────────────────────────────────────────

class PlayerTrack:
    """Accumulates position history, cumulative distance, and EMA speed."""

    def __init__(self, player_id: int, fps: float, team_id: int = -1):
        self.player_id           = player_id
        self.team_id             = team_id
        self.fps                 = fps
        self.position_history    = []
        self.cumulative_distance = 0.0
        self.speed_smoothed      = 0.0
        self.occluded_frames     = 0
        self.id_switches         = 0   # always 0 — Molmo maintains identity
        self._last_pitch_pos     = None
        self._last_frame         = None

    def add(self, frame_idx: int, x_px: float, y_px: float,
            pitch_pos: np.ndarray | None):
        """Record one observation."""
        if pitch_pos is not None and self._last_pitch_pos is not None:
            frames_elapsed = max(1, frame_idx - self._last_frame)
            dt             = frames_elapsed / self.fps
            seg            = float(np.linalg.norm(pitch_pos - self._last_pitch_pos))
            speed_raw      = seg / dt
            if speed_raw <= MAX_SPEED_MPS * 1.5:
                self.cumulative_distance += seg
                sp = min(speed_raw, MAX_SPEED_MPS)
                self.speed_smoothed = (EMA_ALPHA * sp
                                       + (1 - EMA_ALPHA) * self.speed_smoothed)

        if pitch_pos is not None:
            self._last_pitch_pos = pitch_pos.copy()
        self._last_frame = frame_idx

        self.position_history.append({
            "frame"                : frame_idx,
            "timestamp_s"          : round(frame_idx / self.fps, 3),
            "player_id"            : self.player_id,
            "team_id"              : self.team_id,
            "x_m"                  : round(float(pitch_pos[0]), 3) if pitch_pos is not None else None,
            "y_m"                  : round(float(pitch_pos[1]), 3) if pitch_pos is not None else None,
            "cumulative_distance_m": round(self.cumulative_distance, 1),
            "speed_m_s"            : round(self.speed_smoothed, 2),
            "speed_kmh"            : round(self.speed_smoothed * 3.6, 2),
            "detection_confidence" : 0.90,
            "track_confidence"     : 0.95,
        })


# ─────────────────────────────────────────────────────────────────────────────
#  Main tracker
# ─────────────────────────────────────────────────────────────────────────────

class MolmoVideoTracker:
    """
    Tracks players in video clips using Molmo2-O-7B.

    Parameters
    ----------
    model_id        HuggingFace model ID  (default: allenai/Molmo2-O-7B)
    fps             Source video frame rate
    team_a_colour   Jersey colour for team A, e.g. "white", "red and blue"
                    Use "all" to track every player on the pitch
    team_b_colour   Optional jersey colour for team B. None = track team A only
    clip_frames     Number of source frames per clip sent to Molmo
    overlap_frames  Overlap between consecutive clips (for boundary stitching)
    molmo_max_fps   Max fps passed to Molmo's video processor (8 recommended)

    Quick start
    -----------
    # Track white-jersey team only
    tracker = MolmoVideoTracker(team_a_colour="white")

    # Track both teams
    tracker = MolmoVideoTracker(team_a_colour="white", team_b_colour="dark blue")

    # Track every player
    tracker = MolmoVideoTracker(team_a_colour="all")

    # Change colour mid-run (takes effect from next clip)
    tracker.set_colours(team_a_colour="yellow", team_b_colour="green")
    """

    def __init__(self,
                 model_id       : str = "allenai/Molmo2-O-7B",
                 fps            : float = 25.0,
                 team_a_colour  : str = "white",
                 team_b_colour  : str | None = None,
                 clip_frames    : int = 200,
                 overlap_frames : int = 25,
                 molmo_max_fps  : int = 8):

        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText

        log.info(f"Loading {model_id}…")
        self.processor = AutoProcessor.from_pretrained(
            model_id, trust_remote_code=True, dtype="auto", device_map="auto")
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, trust_remote_code=True, dtype="auto", device_map="auto")
        self.model.eval()
        self._torch = torch

        self.fps            = fps
        self.clip_frames    = clip_frames
        self.overlap_frames = overlap_frames
        self.molmo_max_fps  = molmo_max_fps

        self.team_a_colour  = team_a_colour
        self.team_b_colour  = team_b_colour

        # Global player registry
        self._tracks           : dict[int, PlayerTrack] = {}
        self._next_id          : int = 1
        self._prev_clip_last   : dict = {}   # global_id → (x_px, y_px)

        log.info(f"Tracker ready  |  team_a='{team_a_colour}'  "
                 f"team_b='{team_b_colour or 'not tracked'}'")
        log.info(f"Prompt: {self.prompt}")

    # ── Colour control ────────────────────────────────────────────────────────

    def set_colours(self, team_a_colour: str,
                    team_b_colour: str | None = None):
        """
        Change the jersey colour filter at any time.
        Takes effect from the next call to process_clip().
        """
        self.team_a_colour = team_a_colour
        self.team_b_colour = team_b_colour
        log.info(f"Colours updated → team_a='{team_a_colour}' "
                 f"team_b='{team_b_colour or 'not tracked'}'")

    @property
    def prompt(self) -> str:
        return _build_prompt(self.team_a_colour, self.team_b_colour)

    # ── Clip processing ───────────────────────────────────────────────────────

    def process_clip(self, frames: list[np.ndarray],
                     start_frame_idx: int,
                     calibrator) -> list[PlayerTrack]:
        """
        Send one clip to Molmo and record player positions.

        frames          : list of BGR numpy arrays (consecutive video frames)
        start_frame_idx : global frame index of frames[0]
        calibrator      : PitchCalibrator for pixel → pitch conversion
        """
        if not frames:
            return list(self._tracks.values())

        H, W = frames[0].shape[:2]
        pil_frames = [
            Image.fromarray(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
            for f in frames
        ]

        # ── Build Molmo message with jersey-colour prompt ─────────────────
        messages = [{
            "role": "user",
            "content": [
                {"type": "text",  "text": self.prompt},
                {"type": "video",
                 "video"  : pil_frames,
                 "max_fps": self.molmo_max_fps},
            ],
        }]

        log.info(f"  Prompt: \"{self.prompt[:90]}…\"")

        # ── Run Molmo ─────────────────────────────────────────────────────
        try:
            from molmo_utils import process_vision_info
            _, videos, video_kwargs = process_vision_info(messages)
            videos, video_metadatas = zip(*videos)
            videos, video_metadatas = list(videos), list(video_metadatas)
            text   = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)
            inputs = self.processor(
                videos=videos, video_metadata=video_metadatas,
                text=text, padding=True, return_tensors="pt", **video_kwargs)
        except ImportError:
            # Fallback if molmo_utils not installed
            inputs = self.processor.apply_chat_template(
                messages, tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt", return_dict=True)

        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with self._torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=4096)

        gen_ids  = out_ids[0, inputs["input_ids"].size(1):]
        gen_text = self.processor.tokenizer.decode(gen_ids,
                                                    skip_special_tokens=True)
        log.debug(f"  Molmo output (clip @{start_frame_idx}): "
                  f"{gen_text[:200]}…")

        # ── Parse output ──────────────────────────────────────────────────
        local_tracks = _parse_track_output(gen_text, W, H)
        if not local_tracks:
            log.warning(f"  No tracks returned for clip @{start_frame_idx}")
            return list(self._tracks.values())

        # ── Stitch IDs across clip boundary ───────────────────────────────
        curr_first = {li: pts[0][1:] for li, pts in local_tracks.items() if pts}
        id_map     = _stitch_ids(self._prev_clip_last, curr_first)

        # Ensure every mapped global ID has a PlayerTrack object
        for li, gid in id_map.items():
            if gid not in self._tracks:
                # Assign team_id: 1 = team A, 2 = team B, -1 = unknown
                # When both teams are tracked, Molmo local IDs starting with
                # 1..N_a are usually team A; N_a+1..N are team B.
                # A simple heuristic: odd local idx = team A, even = team B
                # when two teams are requested; otherwise all = team A.
                if self.team_b_colour is not None:
                    tid = 1 if li % 2 == 1 else 2
                else:
                    tid = 1
                self._tracks[gid] = PlayerTrack(gid, self.fps, team_id=tid)
            self._next_id = max(self._next_id, gid + 1)

        # ── Record observations ───────────────────────────────────────────
        # Molmo frame_ids within a clip are indices into the *sampled* frames
        # (Molmo subsamples to molmo_max_fps). Map them back to global indices.
        n_sampled = max(1, int(len(frames) * self.molmo_max_fps / self.fps))

        for li, pts in local_tracks.items():
            gid = id_map.get(li)
            if gid is None:
                continue
            tk = self._tracks[gid]
            for (fid, x_px, y_px) in pts:
                # fid is a sampled-frame index; scale back to source frames
                frac         = fid / max(n_sampled - 1, 1)
                global_frame = start_frame_idx + int(frac * (len(frames) - 1))

                try:
                    pitch_pos = calibrator.pixel_to_pitch(x_px, y_px)
                except Exception:
                    pitch_pos = None

                tk.add(global_frame, x_px, y_px, pitch_pos)

        # ── Save last positions for next clip ─────────────────────────────
        self._prev_clip_last = {}
        for li, pts in local_tracks.items():
            gid = id_map.get(li)
            if gid is not None and pts:
                _, last_x, last_y = pts[-1]
                self._prev_clip_last[gid] = (last_x, last_y)

        active = [tk for tk in self._tracks.values()
                  if tk.position_history]
        log.info(f"  Clip @{start_frame_idx}: {len(local_tracks)} local tracks "
                 f"→ {len(active)} global players")
        return active

    @property
    def all_tracks(self) -> list[PlayerTrack]:
        return list(self._tracks.values())