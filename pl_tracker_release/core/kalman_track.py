"""
Single-player Kalman track with permanent ID locking.

Key design decisions for ID stability:
  - T_SHORT = 20 frames (~0.8s)  : Kalman prediction with distance accumulation
  - T_LONG  = 250 frames (~10s)  : Keep track alive and searchable for a full 10s
  - LOST state is never truly lost — the track object remains in the pool
    indefinitely with its ID locked. No other player can ever claim that ID.
"""

import numpy as np
from filterpy.kalman import KalmanFilter
from enum import Enum, auto


class TrackState(Enum):
    ACTIVE     = auto()   # detection matched this frame
    PREDICTED  = auto()   # short occlusion: Kalman predicting
    OCCLUDED   = auto()   # medium occlusion: no detection, searching
    LOST       = auto()   # long occlusion: in reserve pool, ID locked
    TERMINATED = auto()   # manually closed (not used in normal flow)


T_SHORT   = 20    # frames before switching ACTIVE → PREDICTED
T_LONG    = 250   # frames before switching to LOST (10 s @ 25 fps)
MAX_SPEED = 12.0  # m/s hard cap


class KalmanTrack:
    """
    Per-player Kalman track.  Once created with a track_id, that ID is
    permanently bound to this object and is never reused.
    """

    def __init__(self, track_id: int, init_pos: np.ndarray,
                 fps: float, reid_vec=None):
        self.track_id        = track_id
        self.fps             = fps
        self.dt              = 1.0 / fps
        self.state           = TrackState.ACTIVE
        self.frames_missing  = 0
        self.id_switches     = 0       # should stay 0 with permanent locking
        self.occluded_frames = 0
        self.update_count    = 0       # how many real detections matched

        # ReID embedding history (rolling mean kept separately)
        self.reid_history: list = []
        self._reid_mean: np.ndarray | None = None
        if reid_vec is not None:
            self._absorb_reid(reid_vec)

        # ── Kalman filter: state = [x, y, vx, vy] in pitch metres ──────
        self.kf = KalmanFilter(dim_x=4, dim_z=2)
        self.kf.F = np.array([[1, 0, self.dt, 0],
                               [0, 1, 0, self.dt],
                               [0, 0, 1,        0],
                               [0, 0, 0,        1]], dtype=float)
        self.kf.H = np.array([[1, 0, 0, 0],
                               [0, 1, 0, 0]], dtype=float)
        self.kf.Q = np.diag([0.3, 0.3, 1.5, 1.5])   # process noise
        self.kf.R = np.diag([0.8, 0.8])               # measurement noise
        self.kf.P = np.eye(4) * 8.0
        self.kf.x = np.array([[init_pos[0]], [init_pos[1]], [0.], [0.]])

        # ── Accumulators ────────────────────────────────────────────────
        self.cumulative_distance = 0.0
        self.last_valid_pos      = init_pos.copy()
        self.speed_smoothed      = 0.0
        self._alpha              = 0.3    # EMA factor

        # Per-frame snapshot list (written to CSV)
        self.position_history: list = []
        self.detection_conf  = 1.0
        self.track_conf      = 1.0

        # Last known bounding box in pixel coords (for IoU matching)
        self._last_bbox = None

    # ── ReID ────────────────────────────────────────────────────────────

    def _absorb_reid(self, vec: np.ndarray):
        """EMA-blend a new embedding into the rolling mean."""
        if vec is None:
            return
        if self._reid_mean is None:
            self._reid_mean = vec.copy()
        else:
            a = 0.25
            self._reid_mean = a * vec + (1 - a) * self._reid_mean
            norm = np.linalg.norm(self._reid_mean)
            if norm > 0:
                self._reid_mean /= norm

    @property
    def reid_mean(self):
        return self._reid_mean

    # ── Kalman steps ────────────────────────────────────────────────────

    def predict(self):
        self.kf.predict()

    def update(self, pos: np.ndarray, det_conf: float = 1.0, reid_vec=None):
        """Called when this track is matched to a detection."""
        displacement = np.linalg.norm(pos - self.last_valid_pos)
        speed_raw    = displacement / (self.dt + 1e-9)

        if speed_raw > MAX_SPEED * 2.0:
            # Wildly implausible — likely a detection error; soft-reject
            det_conf       = min(det_conf, 0.2)
            self.track_conf = 0.2
        else:
            self.track_conf = min(1.0, det_conf * 0.9 + 0.1)

        self.kf.update(pos.reshape(2, 1))
        fused = self.kf.x[:2, 0]

        seg = np.linalg.norm(fused - self.last_valid_pos)
        if seg <= MAX_SPEED * self.dt * 1.5:
            self.cumulative_distance += seg
        self.last_valid_pos = fused.copy()

        self.speed_smoothed = (self._alpha * min(seg / self.dt, MAX_SPEED)
                               + (1 - self._alpha) * self.speed_smoothed)
        self.detection_conf  = det_conf
        self.frames_missing  = 0
        self.update_count   += 1
        self.state           = TrackState.ACTIVE

        if reid_vec is not None:
            self._absorb_reid(reid_vec)

    def mark_missing(self):
        """Called when no detection is assigned this frame."""
        self.frames_missing  += 1
        self.occluded_frames += 1
        fused = self.kf.x[:2, 0]

        if self.frames_missing <= T_SHORT:
            seg = np.linalg.norm(fused - self.last_valid_pos)
            if seg <= MAX_SPEED * self.dt:
                self.cumulative_distance += seg
            self.last_valid_pos = fused.copy()
            self.state = TrackState.PREDICTED
            self.speed_smoothed *= 0.85
        elif self.frames_missing <= T_LONG:
            self.state = TrackState.OCCLUDED
        else:
            self.state = TrackState.LOST

        self.detection_conf  = 0.0
        self.track_conf      = max(0.0, self.track_conf - 0.02)

    # ── Properties ──────────────────────────────────────────────────────

    @property
    def position(self) -> np.ndarray:
        return self.kf.x[:2, 0].copy()

    @property
    def velocity(self) -> np.ndarray:
        return self.kf.x[2:, 0].copy()

    @property
    def is_active(self) -> bool:
        return self.state in (TrackState.ACTIVE, TrackState.PREDICTED)

    @property
    def is_confirmed(self) -> bool:
        """A track is confirmed after 3 real detections."""
        return self.update_count >= 3

    def record(self, frame: int, team_id: int = -1):
        """Snapshot current state for CSV output."""
        pos = self.position
        self.position_history.append({
            "frame"                : frame,
            "timestamp_s"          : round(frame / self.fps, 3),
            "player_id"            : self.track_id,
            "team_id"              : team_id,
            "x_m"                  : round(float(pos[0]), 3),
            "y_m"                  : round(float(pos[1]), 3),
            "cumulative_distance_m": round(self.cumulative_distance, 1),
            "speed_m_s"            : round(self.speed_smoothed, 2),
            "speed_kmh"            : round(self.speed_smoothed * 3.6, 2),
            "detection_confidence" : round(self.detection_conf, 3),
            "track_confidence"     : round(self.track_conf, 3),
        })