"""
Shot detection and camera motion classification.
Detects hard cuts (scene changes) so the pipeline can reset homography
estimation and skip replay segments.
"""

import numpy as np
import cv2
import logging

log = logging.getLogger(__name__)


def detect_hard_cut(prev_gray: np.ndarray, curr_gray: np.ndarray,
                    threshold: float = 25.0) -> bool:
    """
    Frame-difference-based hard cut detection.
    Returns True if the current frame is a new shot.
    """
    diff  = cv2.absdiff(prev_gray, curr_gray)
    score = float(diff.mean())
    return score > threshold


def classify_camera_motion(prev_gray: np.ndarray,
                            curr_gray: np.ndarray,
                            max_translation: float = 20.0) -> str:
    """
    Estimate whether camera is static, panning/tilting, or zooming.
    Returns: "static" | "pan" | "zoom" | "complex"
    """
    feat = cv2.goodFeaturesToTrack(prev_gray, maxCorners=100,
                                   qualityLevel=0.01, minDistance=10)
    if feat is None or len(feat) < 10:
        return "static"

    new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
        prev_gray, curr_gray, feat, None)

    ok   = status.flatten() == 1
    src  = feat[ok].reshape(-1, 2)
    dst  = new_pts[ok].reshape(-1, 2)
    if len(src) < 4:
        return "static"

    flow = dst - src
    mean_tx = float(np.abs(flow[:, 0]).mean())
    mean_ty = float(np.abs(flow[:, 1]).mean())
    diffs   = np.std(flow, axis=0)

    if mean_tx > max_translation or mean_ty > max_translation:
        if diffs.max() < 5.0:
            return "pan"
        return "complex"
    return "static"


class ShotSegmenter:
    """
    Iterates over video frames and yields (frame_idx, frame, is_new_shot).
    Internally tracks shot boundaries.
    """
    def __init__(self, cut_threshold: float = 30.0):
        self.cut_threshold = cut_threshold
        self._prev_gray    = None
        self.shot_id       = 0
        self.shot_starts   = [0]

    def process(self, frame_idx: int, frame: np.ndarray) -> bool:
        gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        is_cut  = False
        if self._prev_gray is not None:
            is_cut = detect_hard_cut(self._prev_gray, gray, self.cut_threshold)
            if is_cut:
                self.shot_id += 1
                self.shot_starts.append(frame_idx)
                log.info(f"Hard cut detected at frame {frame_idx} "
                         f"(shot #{self.shot_id})")
        self._prev_gray = gray
        return is_cut
