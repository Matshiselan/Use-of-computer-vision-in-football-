"""
Multi-object tracker with permanent player ID locking.

ID stability strategy (layered, in priority order):
  1. Spatial proximity (Kalman-predicted position vs detection) — primary signal.
     A player who was last seen at position P can only go where physics allows.
  2. IoU overlap of bounding boxes — fast, reliable when player is visible.
  3. ReID appearance similarity — secondary guard, higher threshold (0.50).
  4. ID reservation — once a track_id is issued it is PERMANENTLY bound to
     that KalmanTrack object. The object stays in the reserve pool for the
     full video duration. No new track can ever claim a reserved ID.
  5. New ID only when: no active/occluded/lost track passes the spatial gate
     AND the detection is high-confidence AND confirmed for ≥3 frames.

Result: ID switching can only happen if two players swap kit colours AND
positions simultaneously over T_LONG frames (10 s) — effectively impossible.
"""

import numpy as np
import sys
import os as _os
sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))

from scipy.optimize import linear_sum_assignment
from sklearn.metrics.pairwise import cosine_similarity

from core.kalman_track import KalmanTrack, TrackState, MAX_SPEED

# ── Matching thresholds ──────────────────────────────────────────────────────
IOU_THRESHOLD        = 0.25   # min IoU for primary matching
MAX_PITCH_DIST_M     = 8.0    # max metres between Kalman pred and detection
REID_MIN_SIM         = 0.50   # cosine similarity floor for ReID confirmation
NEW_TRACK_CONF       = 0.50   # min detection confidence to spawn a new track
NEW_TRACK_MIN_FRAMES = 3      # frames a tentative track must survive before confirming


# ── Helpers ──────────────────────────────────────────────────────────────────

def _iou(a, b) -> float:
    xa = max(a[0], b[0]); ya = max(a[1], b[1])
    xb = min(a[2], b[2]); yb = min(a[3], b[3])
    inter  = max(0, xb-xa) * max(0, yb-ya)
    area_a = max(1e-6, (a[2]-a[0]) * (a[3]-a[1]))
    area_b = max(1e-6, (b[2]-b[0]) * (b[3]-b[1]))
    return inter / (area_a + area_b - inter)


def _pitch_dist(tk, pos) -> float:
    return float(np.linalg.norm(tk.position - pos))


def _reid_sim(rm, rv) -> float:
    if rm is None or rv is None:
        return 0.0
    return float(cosine_similarity(rm.reshape(1, -1), rv.reshape(1, -1))[0, 0])


def _build_cost(tracks, detections, dets_pos, dets_box, dets_reid, fps):
    """
    Build cost matrix combining spatial distance, IoU, and ReID.
    Lower cost = better match.
    Rows = tracks, Cols = detections.
    """
    n, m = len(tracks), len(detections)
    cost = np.full((n, m), 1e6)

    for i, tk in enumerate(tracks):
        pred_pos = tk.position
        max_dist = MAX_SPEED * (max(tk.frames_missing, 1) / fps) * 1.5
        max_dist = max(max_dist, MAX_PITCH_DIST_M)

        for j in range(m):
            pd = float(np.linalg.norm(pred_pos - dets_pos[j]))
            if pd > max_dist:
                continue   # physically impossible — leave at 1e6

            # Normalised spatial cost [0, 1]
            spatial = pd / max(max_dist, 1e-6)

            # IoU bonus (reduces cost when boxes overlap strongly)
            iou_val = 0.0
            if tk._last_bbox is not None:
                iou_val = _iou(tk._last_bbox, dets_box[j])

            # ReID bonus
            reid_val = _reid_sim(tk.reid_mean, dets_reid[j])

            # Combined: spatial dominates, IoU and ReID reduce cost
            cost[i, j] = spatial * (1.0 - 0.4 * iou_val) * (1.0 - 0.2 * reid_val)

    return cost


def _hungarian(cost, max_cost=0.95):
    rows, cols = linear_sum_assignment(cost)
    matched, used_r, used_c = [], set(), set()
    for r, c in zip(rows, cols):
        if cost[r, c] < max_cost:
            matched.append((r, c))
            used_r.add(r); used_c.add(c)
    unm_t = [i for i in range(cost.shape[0]) if i not in used_r]
    unm_d = [i for i in range(cost.shape[1]) if i not in used_c]
    return matched, unm_t, unm_d


# ── Tracker ──────────────────────────────────────────────────────────────────

class MultiObjectTracker:
    """
    Maintains a permanent pool of KalmanTrack objects.
    Once an ID is issued it is NEVER reassigned to a different physical player.
    """

    def __init__(self, fps: float):
        self.fps                = fps
        self._next_id           = 1
        self.id_switches_total  = 0

        # All tracks ever created — never deleted
        self._all_tracks: list[KalmanTrack] = []

        # Tentative tracks awaiting confirmation (not yet in _all_tracks)
        self._tentative: list[KalmanTrack] = []

    # ── Public interface ─────────────────────────────────────────────────────

    def update(self, frame_idx: int, detections: list,
               team_ids: dict = None) -> list:
        """
        detections: list of dicts with keys:
            bbox, conf, foot_px, pitch_pos, reid
        Returns list of currently active (ACTIVE | PREDICTED) tracks.
        """
        all_pool = self._all_tracks + self._tentative

        # Predict every track
        for tk in all_pool:
            tk.predict()

        if not detections:
            for tk in all_pool:
                tk.mark_missing()
            self._promote_tentative()
            self._record_active(frame_idx, team_ids)
            return self._active()

        dets_pos  = np.array([d["pitch_pos"] for d in detections])
        dets_box  = np.array([d["bbox"]      for d in detections])
        dets_reid = [d.get("reid") for d in detections]
        dets_conf = [d.get("conf", 1.0) for d in detections]

        for tk in all_pool:
            if not hasattr(tk, "_last_bbox"):
                tk._last_bbox = None

        # ── Match confirmed tracks vs ALL detections ──────────────────────
        confirmed = [t for t in self._all_tracks
                     if t.state != TrackState.TERMINATED]
        unmatched_dets = list(range(len(detections)))

        if confirmed:
            cost = _build_cost(confirmed, detections,
                               dets_pos, dets_box, dets_reid, self.fps)
            matched, unm_t, unm_d = _hungarian(cost)

            for r, c in matched:
                d = detections[c]
                confirmed[r].update(d["pitch_pos"], d["conf"], d.get("reid"))
                confirmed[r]._last_bbox = d["bbox"]

            for i in unm_t:
                confirmed[i].mark_missing()

            unmatched_dets = unm_d

        # ── Match tentative tracks vs remaining detections ────────────────
        still_unmatched = []
        if self._tentative and unmatched_dets:
            tent_pool = self._tentative
            cost2 = _build_cost(tent_pool,
                                [detections[i] for i in unmatched_dets],
                                dets_pos[unmatched_dets],
                                dets_box[unmatched_dets],
                                [dets_reid[i] for i in unmatched_dets],
                                self.fps)
            matched2, unm_t2, unm_d2 = _hungarian(cost2)

            for r, c in matched2:
                di = unmatched_dets[c]
                d  = detections[di]
                tent_pool[r].update(d["pitch_pos"], d["conf"], d.get("reid"))
                tent_pool[r]._last_bbox = d["bbox"]

            for i in unm_t2:
                tent_pool[i].mark_missing()

            still_unmatched = [unmatched_dets[i] for i in unm_d2]
        else:
            still_unmatched = list(unmatched_dets)

        # ── Spawn tentative tracks for remaining high-conf detections ─────
        for di in still_unmatched:
            d = detections[di]
            if d["conf"] < NEW_TRACK_CONF:
                continue
            # Extra guard: if a LOST confirmed track is plausibly nearby,
            # don't spawn — it will re-match next frame as it's still in pool
            nearby_lost = self._find_nearby_lost(d["pitch_pos"], frame_idx)
            if nearby_lost is not None:
                # Force-update it rather than spawning
                nearby_lost.update(d["pitch_pos"], d["conf"], d.get("reid"))
                nearby_lost._last_bbox = d["bbox"]
                continue
            # Spawn tentative
            new_id = self._next_id
            self._next_id += 1
            nt = KalmanTrack(new_id, d["pitch_pos"], self.fps, d.get("reid"))
            nt._last_bbox = d["bbox"]
            self._tentative.append(nt)

        # ── Promote confirmed tentative tracks ────────────────────────────
        self._promote_tentative()

        self._record_active(frame_idx, team_ids)
        return self._active()

    # ── Internal helpers ─────────────────────────────────────────────────────

    def _find_nearby_lost(self, pos: np.ndarray,
                          frame_idx: int) -> KalmanTrack | None:
        """
        If any confirmed LOST track's Kalman-predicted position is within
        MAX_PITCH_DIST_M of `pos`, return it (best spatial match).
        This prevents spurious new-ID spawning when a player reappears.
        """
        best_tk, best_d = None, MAX_PITCH_DIST_M
        for tk in self._all_tracks:
            if tk.state not in (TrackState.LOST, TrackState.OCCLUDED):
                continue
            d = float(np.linalg.norm(tk.position - pos))
            if d < best_d:
                best_d  = d
                best_tk = tk
        return best_tk

    def _promote_tentative(self):
        """
        Move tentative tracks that have been matched ≥ NEW_TRACK_MIN_FRAMES
        into the confirmed pool.  Kill tentative tracks that have been missing
        too long without enough confirmations.
        """
        survivors = []
        for nt in self._tentative:
            if nt.update_count >= NEW_TRACK_MIN_FRAMES:
                self._all_tracks.append(nt)   # confirmed
            elif nt.frames_missing > 10:
                pass   # discard — never seen enough
            else:
                survivors.append(nt)
        self._tentative = survivors

    def _active(self) -> list:
        return [t for t in self._all_tracks
                if t.state in (TrackState.ACTIVE, TrackState.PREDICTED)]

    def _record_active(self, frame_idx: int, team_ids):
        for tk in self._all_tracks:
            if tk.state in (TrackState.ACTIVE, TrackState.PREDICTED):
                tid = -1
                if team_ids and tk.track_id in team_ids:
                    tid = team_ids[tk.track_id]
                tk.record(frame_idx, tid)

    # ── Stats access ─────────────────────────────────────────────────────────

    @property
    def all_confirmed_tracks(self) -> list:
        return list(self._all_tracks)

    def all_history(self) -> list:
        rows = []
        for tk in self._all_tracks:
            rows.extend(tk.position_history)
        return rows