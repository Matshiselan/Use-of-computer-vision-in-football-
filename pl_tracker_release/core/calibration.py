"""
Pitch calibration — computes a homography H mapping pixel coordinates
to pitch-plane coordinates in meters.

Supports:
  1. Manual correspondences   (always available fallback)
  2. Automatic line/keypoint detection via OpenCV Hough + template matching

Standard pitch model origin: bottom-left corner of pitch.
  x → along pitch length  (0..105 m)
  y → along pitch width   (0..68 m)
"""

import json
import logging
import numpy as np
import cv2

log = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────
#  Standard pitch keypoints in meters  (origin = bottom-left touchline corner)
# ────────────────────────────────────────────────────────────────────────────
PITCH_LENGTH = 105.0
PITCH_WIDTH  = 68.0

STANDARD_PITCH_KEYPOINTS = {
    # Four corners
    "corner_bl"       : (0.0,           0.0),
    "corner_br"       : (PITCH_LENGTH,  0.0),
    "corner_tl"       : (0.0,           PITCH_WIDTH),
    "corner_tr"       : (PITCH_LENGTH,  PITCH_WIDTH),
    # Centre
    "centre"          : (PITCH_LENGTH/2, PITCH_WIDTH/2),
    "centre_left"     : (PITCH_LENGTH/2, 0.0),
    "centre_right"    : (PITCH_LENGTH/2, PITCH_WIDTH),
    # Left penalty area (18-yard box)
    "pen_area_lbl"    : (0.0,   13.85),
    "pen_area_ltl"    : (0.0,   54.15),
    "pen_area_lbr"    : (16.5,  13.85),
    "pen_area_ltr"    : (16.5,  54.15),
    # Right penalty area
    "pen_area_rbl"    : (88.5,  13.85),
    "pen_area_rtl"    : (88.5,  54.15),
    "pen_area_rbr"    : (PITCH_LENGTH, 13.85),
    "pen_area_rtr"    : (PITCH_LENGTH, 54.15),
    # Goal areas (6-yard box)
    "goal6_lbl"       : (0.0,  24.84),
    "goal6_ltl"       : (0.0,  43.16),
    "goal6_lbr"       : (5.5,  24.84),
    "goal6_ltr"       : (5.5,  43.16),
    "goal6_rbl"       : (99.5, 24.84),
    "goal6_rtl"       : (99.5, 43.16),
    "goal6_rbr"       : (PITCH_LENGTH, 24.84),
    "goal6_rtr"       : (PITCH_LENGTH, 43.16),
}


class PitchCalibrator:
    """
    Computes and stores the pitch-plane homography.

    Usage (manual):
        cal = PitchCalibrator(pitch_length=105, pitch_width=68)
        cal.set_correspondences(img_pts, pitch_pts)
        H = cal.homography

    Usage (from JSON file):
        cal = PitchCalibrator.from_file("calib.json")

    Usage (auto from frame):
        cal = PitchCalibrator(...)
        success = cal.auto_detect(frame)
        if not success: cal.set_correspondences(...)   # manual fallback
    """

    def __init__(self, pitch_length: float = PITCH_LENGTH,
                 pitch_width: float = PITCH_WIDTH):
        self.pitch_length = pitch_length
        self.pitch_width  = pitch_width
        self._H           : np.ndarray | None = None
        self._H_inv        : np.ndarray | None = None
        self._reprojection_error: float = float("inf")
        self._method      = "unset"

    # ------------------------------------------------------------------ #
    #  Public interface                                                    #
    # ------------------------------------------------------------------ #
    @property
    def homography(self) -> np.ndarray:
        if self._H is None:
            raise RuntimeError("Homography not computed yet. "
                               "Call set_correspondences() or auto_detect().")
        return self._H

    @property
    def reprojection_error(self) -> float:
        return self._reprojection_error

    def set_correspondences(self,
                            img_pts  : list[tuple],
                            pitch_pts: list[tuple],
                            method   : str = "manual"):
        """
        Compute homography from >= 4 point pairs.
        img_pts   : [(px, py), ...]  — pixel coords in the source image
        pitch_pts : [(x_m, y_m), ...] — pitch-plane coords (meters)
        """
        if len(img_pts) < 4:
            raise ValueError("Need at least 4 correspondences for homography.")
        src = np.array(img_pts,   dtype=np.float32)
        dst = np.array(pitch_pts, dtype=np.float32)
        H, mask = cv2.findHomography(src, dst, cv2.RANSAC, ransacReprojThreshold=2.0)
        if H is None:
            raise RuntimeError("cv2.findHomography failed — check input points.")
        self._H      = H
        self._H_inv  = np.linalg.inv(H)
        self._method = method
        self._reprojection_error = self._compute_reproj_error(src, dst, mask)
        log.info(f"Homography set ({method}), mean reprojection error: "
                 f"{self._reprojection_error:.3f} m")
        if self._reprojection_error > 1.5:
            log.warning("Reprojection error > 1.5 m — consider providing more "
                        "or better correspondences.")

    def pixel_to_pitch(self, px: float, py: float) -> np.ndarray:
        """Map a single pixel (px, py) → pitch coords [x_m, y_m]."""
        if self._H is None:
            raise RuntimeError("Homography not set.")
        pt  = np.array([[[px, py]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self._H)
        return out[0, 0]

    def batch_pixel_to_pitch(self, pts: np.ndarray) -> np.ndarray:
        """pts: (N, 2) pixel coords → (N, 2) pitch coords."""
        pts_in = pts.reshape(-1, 1, 2).astype(np.float32)
        out    = cv2.perspectiveTransform(pts_in, self._H)
        return out.reshape(-1, 2)

    def pitch_to_pixel(self, x_m: float, y_m: float) -> np.ndarray:
        """Inverse: pitch coords → pixel."""
        pt  = np.array([[[x_m, y_m]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self._H_inv)
        return out[0, 0]

    # ------------------------------------------------------------------ #
    #  Auto-detection (best-effort; falls back gracefully)                #
    # ------------------------------------------------------------------ #
    def auto_detect(self, frame: np.ndarray) -> bool:
        """
        Attempt to auto-detect pitch boundary and key lines using
        green-channel segmentation + Hough line detection.
        Returns True if homography was set with reprojError < 1.5 m.

        This is a lightweight implementation; for production accuracy
        use a dedicated field-registration CNN (e.g., TVCalib, SoccerNet).
        """
        img_pts, pitch_pts = self._detect_pitch_keypoints(frame)
        if len(img_pts) >= 4:
            try:
                self.set_correspondences(img_pts, pitch_pts, method="auto")
                return self._reprojection_error < 1.5
            except Exception as e:
                log.warning(f"Auto homography failed: {e}")
        log.warning("Auto pitch detection insufficient — manual "
                    "correspondences required.")
        return False

    def _detect_pitch_keypoints(self, frame: np.ndarray):
        """
        Segment grass, detect major lines, and estimate 4+ pitch corners.
        Returns (img_pts, pitch_pts) — may be empty if detection fails.
        """
        img_pts   = []
        pitch_pts = []

        # --- Grass mask via HSV green segmentation ---
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (30, 40, 40), (85, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((15, 15), np.uint8))

        # --- Contour-based pitch boundary ---
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img_pts, pitch_pts

        largest = max(contours, key=cv2.contourArea)
        hull    = cv2.convexHull(largest)
        area    = cv2.contourArea(hull)
        if area < 0.1 * frame.shape[0] * frame.shape[1]:
            return img_pts, pitch_pts   # too small

        # Approximate to quadrilateral
        peri  = cv2.arcLength(hull, True)
        approx = cv2.approxPolyDP(hull, 0.02 * peri, True)

        if len(approx) == 4:
            # Sort corners: TL, TR, BR, BL
            pts = approx.reshape(4, 2).astype(float)
            pts = self._sort_corners(pts)
            for p, label in zip(pts,
                ["corner_tl", "corner_tr", "corner_br", "corner_bl"]):
                img_pts.append(tuple(p))
                pitch_pts.append(STANDARD_PITCH_KEYPOINTS[label])

        # --- Hough line intersections for centre line ---
        edges = cv2.Canny(
            cv2.bitwise_and(
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), mask),
            50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 100,
                                minLineLength=100, maxLineGap=20)
        if lines is not None:
            # Find near-vertical lines that could be centre line
            for line in lines:
                x1, y1, x2, y2 = line[0]
                angle = abs(np.degrees(np.arctan2(y2-y1, x2-x1)))
                if 75 < angle < 105:   # roughly vertical (top-down view)
                    cx = (x1 + x2) // 2
                    cy = frame.shape[0] // 2
                    img_pts.append((cx, int(frame.shape[0]*0.1)))
                    pitch_pts.append(STANDARD_PITCH_KEYPOINTS["centre_right"])
                    img_pts.append((cx, int(frame.shape[0]*0.9)))
                    pitch_pts.append(STANDARD_PITCH_KEYPOINTS["centre_left"])
                    break

        return img_pts, pitch_pts

    @staticmethod
    def _sort_corners(pts: np.ndarray) -> np.ndarray:
        """Sort 4 points as TL, TR, BR, BL."""
        center  = pts.mean(axis=0)
        angles  = np.arctan2(pts[:, 1] - center[1], pts[:, 0] - center[0])
        order   = np.argsort(angles)
        sorted_ = pts[order]
        # Re-order: left-top, right-top, right-bottom, left-bottom
        left  = sorted_[sorted_[:, 0] < center[0]]
        right = sorted_[sorted_[:, 0] >= center[0]]
        tl = left[left[:, 1].argmin()]   if len(left) >= 1 else sorted_[0]
        bl = left[left[:, 1].argmax()]   if len(left) >= 1 else sorted_[1]
        tr = right[right[:, 1].argmin()] if len(right) >= 1 else sorted_[2]
        br = right[right[:, 1].argmax()] if len(right) >= 1 else sorted_[3]
        return np.array([tl, tr, br, bl])

    # ------------------------------------------------------------------ #
    #  Tracking-mode: time-varying homography via KLT feature tracking    #
    # ------------------------------------------------------------------ #
    def update_homography_klt(self, prev_frame: np.ndarray,
                               curr_frame: np.ndarray):
        """
        Update homography for a moving camera using KLT optical flow
        on pitch-area features + RANSAC.
        """
        gray_prev = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        gray_curr = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        feat_pts = cv2.goodFeaturesToTrack(
            gray_prev, maxCorners=200, qualityLevel=0.01, minDistance=10)
        if feat_pts is None or len(feat_pts) < 10:
            return   # not enough features, keep existing H

        new_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            gray_prev, gray_curr, feat_pts, None)

        ok = status.flatten() == 1
        src_pts = feat_pts[ok].reshape(-1, 2)
        dst_pts = new_pts[ok].reshape(-1, 2)

        if len(src_pts) < 4:
            return

        M, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 3.0)
        if M is not None:
            # Compose with existing H: new_H = H * M_inv
            try:
                self._H = self._H @ np.linalg.inv(M)
                self._H_inv = np.linalg.inv(self._H)
            except np.linalg.LinAlgError:
                pass  # singular, skip

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #
    def save(self, path: str):
        data = {
            "homography"           : self._H.tolist() if self._H is not None else None,
            "pitch_length_m"       : self.pitch_length,
            "pitch_width_m"        : self.pitch_width,
            "method"               : self._method,
            "reprojection_error_m" : self._reprojection_error,
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)

    @classmethod
    def from_file(cls, path: str) -> "PitchCalibrator":
        with open(path) as f:
            data = json.load(f)
        cal = cls(data["pitch_length_m"], data["pitch_width_m"])
        if data.get("homography"):
            cal._H   = np.array(data["homography"])
            cal._H_inv = np.linalg.inv(cal._H)
            cal._method = data.get("method", "loaded")
            cal._reprojection_error = data.get("reprojection_error_m", 0.0)
        return cal

    # ------------------------------------------------------------------ #
    #  Internal helpers                                                    #
    # ------------------------------------------------------------------ #
    def _compute_reproj_error(self, src: np.ndarray, dst: np.ndarray,
                               mask: np.ndarray) -> float:
        pts_in   = src.reshape(-1, 1, 2)
        pts_out  = cv2.perspectiveTransform(pts_in, self._H).reshape(-1, 2)
        errs = np.linalg.norm(pts_out - dst, axis=1)
        if mask is not None:
            m = mask.flatten().astype(bool)
            errs = errs[m]
        return float(np.mean(errs)) if len(errs) > 0 else 0.0
