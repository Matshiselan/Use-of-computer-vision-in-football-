"""
Player Detection Module
-----------------------
Tries to load YOLOv8 via `ultralytics`.  If unavailable, falls back to
OpenCV's HOG pedestrian detector.  Returns a normalised list of detections
per frame, each with:
    {
        bbox      : (x1, y1, x2, y2)  pixel coords
        conf      : float
        foot_px   : (cx, y2)           bottom-centre of bbox
        class_id  : int (0 = person)
        reid      : np.ndarray | None  (128-d appearance vector)
    }

Lightweight ReID is computed as a colour histogram in HSV space
over the torso region of each bounding box (upper 60% of bbox height),
divided into top/bottom halves and each into 8×8×4 histogram bins → 128-d.
"""

import logging
import numpy as np
import cv2

log = logging.getLogger(__name__)

CONF_THRESHOLD    = 0.35
NMS_IOU_THRESHOLD = 0.45


# ─────────────────────────────────────────────────────────────────────────────
#  ReID: colour histogram appearance descriptor (no deep net needed)
# ─────────────────────────────────────────────────────────────────────────────

def _colour_reid(frame: np.ndarray, bbox: tuple, n_bins: int = 16) -> np.ndarray:
    """
    64-d HSV colour histogram over the torso region.
    Cheap, rotation-invariant enough for ReID at short occlusion durations.
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1 = max(0, x1); y1 = max(0, y1)
    x2 = min(frame.shape[1]-1, x2); y2 = min(frame.shape[0]-1, y2)
    h   = y2 - y1
    # Torso: middle 40% vertically, inner 60% horizontally
    ty1 = y1 + int(h * 0.15)
    ty2 = y1 + int(h * 0.70)
    cx  = (x1 + x2) // 2
    tw  = (x2 - x1) // 2
    tx1 = max(0, cx - tw // 2)
    tx2 = min(frame.shape[1]-1, cx + tw // 2)
    crop = frame[ty1:ty2, tx1:tx2]
    if crop.size == 0:
        return np.zeros(n_bins * 4, dtype=np.float32)
    hsv  = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    desc = []
    for channel, bins in [(0, n_bins), (1, n_bins//2), (2, n_bins//2)]:
        hist = cv2.calcHist([hsv], [channel], None, [bins],
                            [0, 180 if channel == 0 else 256])
        hist = hist.flatten()
        s    = hist.sum()
        if s > 0:
            hist /= s
        desc.append(hist)
    vec = np.concatenate(desc).astype(np.float32)
    # L2-normalise
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


# ─────────────────────────────────────────────────────────────────────────────
#  YOLO detector (ultralytics)
# ─────────────────────────────────────────────────────────────────────────────

class YOLODetector:
    def __init__(self, model_path: str = "yolov8n.pt"):
        from ultralytics import YOLO
        self.model = YOLO(model_path)
        log.info(f"YOLOv8 loaded from {model_path}")

    def detect(self, frame: np.ndarray) -> list[dict]:
        results = self.model(frame, verbose=False, conf=CONF_THRESHOLD,
                             iou=NMS_IOU_THRESHOLD, classes=[0])
        detections = []
        for r in results:
            for box in r.boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf            = float(box.conf[0])
                reid            = _colour_reid(frame, (x1, y1, x2, y2))
                detections.append({
                    "bbox"    : (float(x1), float(y1), float(x2), float(y2)),
                    "conf"    : conf,
                    "foot_px" : ((x1 + x2) / 2, float(y2)),
                    "class_id": 0,
                    "reid"    : reid,
                })
        return detections


# ─────────────────────────────────────────────────────────────────────────────
#  OpenCV DNN — YOLO via weights file (no ultralytics)
# ─────────────────────────────────────────────────────────────────────────────

class CVDNNDetector:
    """
    Loads a YOLO network from weights + config files via cv2.dnn.
    Set weights_path / config_path to your local YOLO files.
    Falls back to HOG if no weights available.
    """
    def __init__(self, weights_path: str | None = None,
                 config_path : str | None = None):
        self.net = None
        if weights_path and config_path:
            try:
                self.net    = cv2.dnn.readNet(weights_path, config_path)
                self.layers = self.net.getUnconnectedOutLayersNames()
                log.info("OpenCV DNN YOLO loaded.")
            except Exception as e:
                log.warning(f"OpenCV DNN load failed: {e}")

    def detect(self, frame: np.ndarray) -> list[dict]:
        if self.net is not None:
            return self._dnn_detect(frame)
        return self._hog_detect(frame)

    def _dnn_detect(self, frame: np.ndarray) -> list[dict]:
        h, w = frame.shape[:2]
        blob  = cv2.dnn.blobFromImage(frame, 1/255.0, (416, 416),
                                      swapRB=True, crop=False)
        self.net.setInput(blob)
        outs  = self.net.forward(self.layers)
        boxes, confs = [], []
        for out in outs:
            for det in out:
                scores = det[5:]
                cls    = np.argmax(scores)
                conf   = float(scores[cls])
                if cls == 0 and conf > CONF_THRESHOLD:
                    cx, cy, bw, bh = det[:4] * np.array([w, h, w, h])
                    x1 = cx - bw / 2; y1 = cy - bh / 2
                    boxes.append([x1, y1, x1+bw, y1+bh])
                    confs.append(conf)
        if not boxes:
            return []
        indices = cv2.dnn.NMSBoxes(
            [[b[0], b[1], b[2]-b[0], b[3]-b[1]] for b in boxes],
            confs, CONF_THRESHOLD, NMS_IOU_THRESHOLD)
        dets = []
        for i in (indices.flatten() if len(indices) else []):
            x1, y1, x2, y2 = boxes[i]
            dets.append({
                "bbox"    : (float(x1), float(y1), float(x2), float(y2)),
                "conf"    : confs[i],
                "foot_px" : ((x1+x2)/2, float(y2)),
                "class_id": 0,
                "reid"    : _colour_reid(frame, (x1, y1, x2, y2)),
            })
        return dets

    def _hog_detect(self, frame: np.ndarray) -> list[dict]:
        """HOG pedestrian detector — lower quality, used only as fallback."""
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        rects, weights = hog.detectMultiScale(
            frame, winStride=(8,8), padding=(4,4), scale=1.05)
        dets = []
        for (x, y, bw, bh), w in zip(rects, weights):
            conf = float(min(w, 1.0))
            if conf < CONF_THRESHOLD:
                continue
            x1, y1, x2, y2 = x, y, x+bw, y+bh
            dets.append({
                "bbox"    : (float(x1), float(y1), float(x2), float(y2)),
                "conf"    : conf,
                "foot_px" : ((x1+x2)/2, float(y2)),
                "class_id": 0,
                "reid"    : _colour_reid(frame, (x1, y1, x2, y2)),
            })
        return dets


# ─────────────────────────────────────────────────────────────────────────────
#  Factory
# ─────────────────────────────────────────────────────────────────────────────

def build_detector(yolo_weights: str | None = None,
                   yolo_config : str | None = None) -> object:
    """
    Return the best available detector.
    Priority: ultralytics YOLO → OpenCV DNN YOLO → HOG fallback.
    """
    try:
        import importlib
        importlib.import_module("ultralytics")
        model_path = yolo_weights or "yolov8n.pt"
        return YOLODetector(model_path)
    except (ImportError, Exception) as e:
        log.info(f"ultralytics not available ({e}); using OpenCV DNN / HOG.")
        return CVDNNDetector(yolo_weights, yolo_config)
