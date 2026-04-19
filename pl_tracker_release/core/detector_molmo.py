"""
MolmoDetector — frame-by-frame player detection using Molmo2/MolmoPoint.

Drop-in replacement for the YOLO detector in detector.py.
Returns the same detection dict format: {bbox, conf, foot_px, pitch_pos, reid}
so the existing Kalman tracker and pipeline work unchanged.

Model choice:
  allenai/Molmo2-4B  — 4B params, lighter, good for workstations with 8-12 GB VRAM
  allenai/Molmo2-8B  — 8B params, best accuracy, needs ~16 GB VRAM
  allenai/MolmoPoint-8B  — same API, better pointing accuracy (newest)

Usage:
  detector = MolmoDetector("allenai/Molmo2-4B")
  detections = detector.detect(frame_bgr)   # same as YOLO detector
"""

import re
import logging
import numpy as np
import cv2
from PIL import Image

log = logging.getLogger(__name__)

# ── Molmo coordinate parsing ─────────────────────────────────────────────────
# Molmo outputs points as <points coords="ix x y; ix x y; ..."/>
# where x,y are integers scaled 0-1000 relative to image W/H
COORD_REGEX  = re.compile(r'<(?:points|tracks)[^>]*coords="([0-9\t:;,. ]+)"/?>')
POINTS_REGEX = re.compile(r'([0-9]+)\s+([0-9]{3,4})\s+([0-9]{3,4})')

# Approximate bbox size around a detected foot-point (pixels at 1920x1080)
# Molmo returns the centre/torso point, not a bbox —
# we synthesise a fixed-size box around it.
_BBOX_HALF_W = 30   # half-width  of synthetic bbox (pixels)
_BBOX_HALF_H = 55   # half-height of synthetic bbox (pixels)


def _parse_image_points(text: str, img_w: int, img_h: int) -> list[tuple]:
    """
    Parse Molmo single-image pointing output.
    Returns list of (x_px, y_px) float tuples, one per detected player.
    """
    points = []
    for m in POINTS_REGEX.finditer(text):
        _, x_scaled, y_scaled = m.group(1), m.group(2), m.group(3)
        x = float(x_scaled) / 1000.0 * img_w
        y = float(y_scaled) / 1000.0 * img_h
        if 0 <= x <= img_w and 0 <= y <= img_h:
            points.append((x, y))
    return points


def _synthetic_bbox(cx: float, cy: float,
                    img_w: int, img_h: int) -> tuple:
    """Build a plausible bounding box from a single centre point."""
    x1 = max(0, cx - _BBOX_HALF_W)
    y1 = max(0, cy - _BBOX_HALF_H * 1.2)  # head above centre
    x2 = min(img_w, cx + _BBOX_HALF_W)
    y2 = min(img_h, cy + _BBOX_HALF_H * 0.4)  # feet below centre
    return (x1, y1, x2, y2)


class MolmoDetector:
    """
    Frame-by-frame player detector using Molmo2 VLM.

    Prompt engineering:
      The prompt asks Molmo to point to the torso/foot of each visible
      football player.  Rotary-position embeddings in MolmoPoint cause
      points to be emitted in a consistent spatial order (left-to-right,
      top-to-bottom), which gives us a weak but useful ordering signal
      for subsequent Kalman matching.
    """

    def __init__(self, model_id: str = "allenai/Molmo2-O-7B",
                 device: str = "auto",
                 max_new_tokens: int = 512,
                 team_a_colour: str = "white",
                 team_b_colour: str | None = None):
        import torch
        from transformers import AutoProcessor, AutoModelForImageTextToText

        log.info(f"Loading Molmo model: {model_id}  (device={device})")
        self.processor = AutoProcessor.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype="auto",
            device_map=device,
        )
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            trust_remote_code=True,
            dtype="auto",
            device_map=device,
        )
        self.model.eval()
        self.max_new_tokens   = max_new_tokens
        self._torch           = torch
        self.team_a_colour    = team_a_colour
        self.team_b_colour    = team_b_colour
        log.info("Molmo model loaded.")

    def _build_prompt(self) -> str:
        from core.tracker_molmo import _build_prompt
        # Convert tracking prompt to a pointing prompt
        base = _build_prompt(self.team_a_colour, self.team_b_colour)
        # Replace "Track" with "Point to" for single-frame use
        return base.replace("Track all football players", "Point to all football players") \
                   .replace("throughout this video clip", "in this image") \
                   .replace("Track players from both teams separately, assigning consistent IDs within each team.", "")

    def detect(self, frame_bgr: np.ndarray) -> list[dict]:
        """
        Run Molmo on a single BGR frame.
        Returns list of detection dicts (same schema as YOLO detector).
        pitch_pos is left as None here — filled in by pipeline.py
        after applying the homography.
        """
        h, w = frame_bgr.shape[:2]
        pil  = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))

        messages = [{
            "role": "user",
            "content": [
                {"type": "text",  "text": self._build_prompt()},
                {"type": "image", "image": pil},
            ],
        }]

        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with self._torch.inference_mode():
            out_ids = self.model.generate(**inputs,
                                          max_new_tokens=self.max_new_tokens)

        gen_ids  = out_ids[0, inputs["input_ids"].size(1):]
        gen_text = self.processor.tokenizer.decode(gen_ids,
                                                    skip_special_tokens=True)

        centres = _parse_image_points(gen_text, w, h)

        detections = []
        for cx, cy in centres:
            bbox = _synthetic_bbox(cx, cy, w, h)
            detections.append({
                "bbox"     : bbox,
                "conf"     : 0.90,   # Molmo doesn't output confidence scores;
                                     # treat all as high-confidence
                "foot_px"  : (cx, cy),
                "class_id" : 0,
                "reid"     : None,   # no colour ReID needed — Molmo order is stable
                "pitch_pos": None,   # filled in by pipeline
            })

        log.debug(f"Molmo detected {len(detections)} players")
        return detections