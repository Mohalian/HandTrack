#!/usr/bin/env python3
"""
Volleyball Spike Timing Analyzer

Install:
    pip install opencv-python numpy mediapipe ultralytics

Example:
    python3 spike_timing_analyzer.py --input input.mov --output-video annotated.mov --output-json summary.json --display
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision
from ultralytics import YOLO


# =========================================================
# Configuration
# =========================================================

@dataclass
class Config:
    # General
    display_scale: float = 1.0
    yolo_model_name: str = "yolov8n.pt"
    sports_ball_class_name: str = "sports ball"

    # Person detection / tracking
    person_detect_stride: int = 2
    person_match_dist_px: float = 140.0
    person_box_expand: float = 0.10
    max_person_missed: int = 12

    # Ball candidate detection
    yolo_conf: float = 0.08
    motion_thresh: int = 20
    min_ball_area: float = 18.0
    max_ball_area: float = 5000.0
    min_circularity: float = 0.30
    max_motion_candidate_radius: float = 90.0

    # Ball identity tracking
    max_lost_frames: int = 18
    max_jump_px: float = 160.0
    reacquire_expand_per_lost: float = 12.0
    floor_penalty_start_frac: float = 0.74
    switch_margin: float = 30.0
    velocity_penalty_weight: float = 1.5
    prediction_penalty_weight: float = 2.0
    previous_penalty_weight: float = 1.0
    hand_bonus_weight: float = 2.0
    yolo_bonus_weight: float = 1.5
    airborne_bonus: float = 18.0
    floor_penalty: float = 120.0
    implausible_velocity_threshold: float = 180.0

    # Palm estimation
    palm_scale_px: float = 18.0

    # Contact detection
    contact_window_radius: int = 3
    contact_distance_threshold_px: float = 70.0
    velocity_change_weight: float = 0.35

    # Net estimation
    hough_rho: float = 1.0
    hough_theta: float = np.pi / 180
    hough_threshold: int = 80
    min_line_length_frac: float = 0.35
    max_line_gap: int = 20

    # Confidence thresholds
    hitter_prompt_threshold: float = 0.45
    ball_prompt_threshold: float = 0.45
    contact_good_threshold: float = 0.55

    # Timing thresholds
    on_time_frame_tol: int = 2
    late_contact_height_drop_px: float = 24.0

    # Trail
    trail_len: int = 18


# =========================================================
# Data containers
# =========================================================

@dataclass
class CandidateBall:
    center: Tuple[float, float]
    radius: float
    bbox: Tuple[int, int, int, int]
    source: str
    yolo_conf: float = 0.0


@dataclass
class PersonTrack:
    track_id: int
    bbox: Tuple[int, int, int, int]
    center: Tuple[float, float]
    pose_landmarks: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    score_history: List[float] = field(default_factory=list)
    total_score: float = 0.0
    missed: int = 0
    last_center: Optional[Tuple[float, float]] = None
    last_wrist: Optional[Tuple[float, float]] = None
    last_shoulder_mid: Optional[Tuple[float, float]] = None
    jump_velocity: float = 0.0
    arm_swing_velocity: float = 0.0
    height_gain: float = 0.0
    active: bool = True

    def update_state_metrics(self) -> None:
        shoulder_mid = compute_shoulder_mid(self.pose_landmarks)
        hit_wrist = choose_highest_wrist(self.pose_landmarks)

        if self.last_shoulder_mid is not None and shoulder_mid is not None:
            self.jump_velocity = self.last_shoulder_mid[1] - shoulder_mid[1]
            self.height_gain = max(0.0, self.last_shoulder_mid[1] - shoulder_mid[1])
        else:
            self.jump_velocity = 0.0
            self.height_gain = 0.0

        if self.last_wrist is not None and hit_wrist is not None:
            self.arm_swing_velocity = l2(self.last_wrist, hit_wrist)
        else:
            self.arm_swing_velocity = 0.0

        self.last_shoulder_mid = shoulder_mid
        self.last_wrist = hit_wrist


@dataclass
class BallTrackerState:
    center: Optional[Tuple[float, float]]
    radius: Optional[float]
    bbox: Optional[Tuple[int, int, int, int]]
    state: str
    confidence: float
    was_detected: bool
    was_predicted: bool
    matched_candidate_count: int


@dataclass
class FrameRecord:
    frame_index: int
    timestamp_sec: float
    hitter_center: Optional[Tuple[float, float]]
    hitter_bbox: Optional[Tuple[int, int, int, int]]
    hitter_confidence: float
    ball_center: Optional[Tuple[float, float]]
    ball_radius_or_box: Optional[Any]
    ball_confidence: float
    state: str
    was_detected: bool
    was_predicted: bool
    matched_candidate_count: int
    peak_marker: bool
    contact_marker: bool


# =========================================================
# Utilities
# =========================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automated volleyball spike timing analyzer")
    parser.add_argument("--input", required=True, help="Input video path")
    parser.add_argument("--output-video", default="annotated_spike.mp4", help="Output annotated video path")
    parser.add_argument("--output-json", default="spike_summary.json", help="Output JSON summary path")
    parser.add_argument("--start-frame", type=int, default=0, help="Start frame")
    parser.add_argument("--end-frame", type=int, default=-1, help="End frame inclusive; -1 means full video")
    parser.add_argument("--display", action="store_true", help="Display live visualization")
    parser.add_argument("--no-prompts", action="store_true", help="Disable fallback prompts and run best-effort automatic mode")
    parser.add_argument("--manual-hitter-click", nargs=2, type=int, default=None, metavar=("X", "Y"))
    parser.add_argument("--manual-ball-click", nargs=2, type=int, default=None, metavar=("X", "Y"))
    parser.add_argument("--max-lost-frames", type=int, default=None)
    parser.add_argument("--save-debug-csv", default=None, help="Optional CSV export path")
    return parser.parse_args()


def l2(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return float(math.hypot(a[0] - b[0], a[1] - b[1]))


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def safe_int(v: float) -> int:
    return int(round(v))


def bbox_center(b: Tuple[int, int, int, int]) -> Tuple[float, float]:
    x1, y1, x2, y2 = b
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def expand_bbox(b: Tuple[int, int, int, int], w: int, h: int, frac: float) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = b
    bw = x2 - x1
    bh = y2 - y1
    dx = int(round(bw * frac))
    dy = int(round(bh * frac))
    return (
        max(0, x1 - dx),
        max(0, y1 - dy),
        min(w - 1, x2 + dx),
        min(h - 1, y2 + dy),
    )


def crop_from_bbox(frame: np.ndarray, b: Tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = b
    return frame[y1:y2, x1:x2]


def normalize(vx: float, vy: float) -> Tuple[float, float]:
    mag = math.hypot(vx, vy)
    if mag < 1e-6:
        return 0.0, 0.0
    return vx / mag, vy / mag


def get_device_string() -> str:
    try:
        count = cv2.cuda.getCudaEnabledDeviceCount()
        if count and count > 0:
            return "cuda:0"
    except Exception:
        pass
    return "cpu"


def compute_shoulder_mid(landmarks: Dict[str, Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    ls = landmarks.get("left_shoulder")
    rs = landmarks.get("right_shoulder")
    if ls is None or rs is None:
        return None
    return ((ls[0] + rs[0]) / 2.0, (ls[1] + rs[1]) / 2.0)


def compute_torso_mid(landmarks: Dict[str, Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    lh = landmarks.get("left_hip")
    rh = landmarks.get("right_hip")
    if lh is None or rh is None:
        return None
    return ((lh[0] + rh[0]) / 2.0, (lh[1] + rh[1]) / 2.0)


def choose_highest_wrist(landmarks: Dict[str, Tuple[float, float]]) -> Optional[Tuple[float, float]]:
    lw = landmarks.get("left_wrist")
    rw = landmarks.get("right_wrist")
    if lw is None and rw is None:
        return None
    if lw is None:
        return rw
    if rw is None:
        return lw
    return lw if lw[1] < rw[1] else rw


def estimate_palm(landmarks: Dict[str, Tuple[float, float]], config: Config) -> Optional[Tuple[float, float]]:
    lw = landmarks.get("left_wrist")
    le = landmarks.get("left_elbow")
    rw = landmarks.get("right_wrist")
    re = landmarks.get("right_elbow")

    candidates: List[Tuple[Tuple[float, float], float]] = []

    if lw is not None and le is not None:
        ux, uy = normalize(lw[0] - le[0], lw[1] - le[1])
        palm = (lw[0] + ux * config.palm_scale_px, lw[1] + uy * config.palm_scale_px)
        candidates.append((palm, lw[1]))

    if rw is not None and re is not None:
        ux, uy = normalize(rw[0] - re[0], rw[1] - re[1])
        palm = (rw[0] + ux * config.palm_scale_px, rw[1] + uy * config.palm_scale_px)
        candidates.append((palm, rw[1]))

    if not candidates:
        return choose_highest_wrist(landmarks)

    candidates.sort(key=lambda x: x[1])
    return candidates[0][0]


def angle_between(v1: Tuple[float, float], v2: Tuple[float, float]) -> float:
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    dot = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    dot = clamp(dot, -1.0, 1.0)
    return float(math.degrees(math.acos(dot)))


def local_minimum(values: List[Optional[float]], idx: int, radius: int = 1) -> bool:
    if idx - radius < 0 or idx + radius >= len(values):
        return False
    val = values[idx]
    if val is None:
        return False
    for j in range(idx - radius, idx + radius + 1):
        if j == idx:
            continue
        other = values[j]
        if other is not None and other < val:
            return False
    return True


# =========================================================
# Video
# =========================================================

def load_video(path: str, start_frame: int = 0, end_frame: int = -1) -> Tuple[cv2.VideoCapture, Dict[str, Any]]:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if end_frame < 0 or end_frame >= frame_count:
        end_frame = frame_count - 1
    start_frame = max(0, min(start_frame, end_frame))

    meta = {
        "fps": fps,
        "width": width,
        "height": height,
        "frame_count_total": frame_count,
        "start_frame": start_frame,
        "end_frame": end_frame,
    }
    return cap, meta


# =========================================================
# Person detection / pose
# =========================================================

class HOGPersonDetector:
    def __init__(self) -> None:
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        rects, _ = self.hog.detectMultiScale(frame, winStride=(8, 8), padding=(8, 8), scale=1.05)
        boxes: List[Tuple[int, int, int, int]] = []
        for (x, y, w, h) in rects:
            boxes.append((int(x), int(y), int(x + w), int(y + h)))
        return non_max_suppression_boxes(boxes, 0.35)


def non_max_suppression_boxes(boxes: List[Tuple[int, int, int, int]], iou_thresh: float) -> List[Tuple[int, int, int, int]]:
    if not boxes:
        return []

    arr = np.array(boxes, dtype=np.float32)
    x1 = arr[:, 0]
    y1 = arr[:, 1]
    x2 = arr[:, 2]
    y2 = arr[:, 3]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = areas.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0, xx2 - xx1 + 1)
        h = np.maximum(0, yy2 - yy1 + 1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]

    return [boxes[i] for i in keep]


class PoseWrapper:
    def __init__(self) -> None:
        model_path = Path(__file__).resolve().parent / "pose_landmarker_heavy.task"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing MediaPipe task model: {model_path}")

        options = vision.PoseLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=str(model_path),
                delegate=BaseOptions.Delegate.CPU,
            ),
            running_mode=vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.35,
            min_pose_presence_confidence=0.35,
            min_tracking_confidence=0.35,
        )
        self.pose = vision.PoseLandmarker.create_from_options(options)
        self.idx_map = {
            "left_shoulder": 11,
            "right_shoulder": 12,
            "left_elbow": 13,
            "right_elbow": 14,
            "left_wrist": 15,
            "right_wrist": 16,
            "left_hip": 23,
            "right_hip": 24,
        }

    def infer(self, roi_bgr: np.ndarray, roi_box: Tuple[int, int, int, int]) -> Dict[str, Tuple[float, float]]:
        if roi_bgr.size == 0:
            return {}
        rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = self.pose.detect(image)
        out: Dict[str, Tuple[float, float]] = {}
        if not res.pose_landmarks:
            return out

        x1, y1, x2, y2 = roi_box
        rw = max(1, x2 - x1)
        rh = max(1, y2 - y1)
        lms = res.pose_landmarks[0]
        for name, idx in self.idx_map.items():
            lm = lms[idx]
            px = x1 + lm.x * rw
            py = y1 + lm.y * rh
            out[name] = (float(px), float(py))
        return out

    def close(self) -> None:
        self.pose.close()


def detect_people(frame: np.ndarray, detector: HOGPersonDetector) -> List[Tuple[int, int, int, int]]:
    return detector.detect(frame)


def update_person_tracks(
    boxes: List[Tuple[int, int, int, int]],
    person_tracks: Dict[int, PersonTrack],
    next_id: int,
    pose_wrapper: PoseWrapper,
    frame: np.ndarray,
    config: Config,
) -> Tuple[Dict[int, PersonTrack], int]:
    width = frame.shape[1]
    height = frame.shape[0]

    detections = [expand_bbox(b, width, height, config.person_box_expand) for b in boxes]
    assigned_tracks: set[int] = set()
    assigned_dets: set[int] = set()

    # Nearest neighbor assignment by bbox center
    track_ids = list(person_tracks.keys())
    for det_idx, det in enumerate(detections):
        dc = bbox_center(det)
        best_tid = None
        best_dist = 1e9
        for tid in track_ids:
            if tid in assigned_tracks:
                continue
            tc = person_tracks[tid].center
            d = l2(dc, tc)
            if d < best_dist and d < config.person_match_dist_px:
                best_dist = d
                best_tid = tid
        if best_tid is not None:
            assigned_tracks.add(best_tid)
            assigned_dets.add(det_idx)
            roi = crop_from_bbox(frame, det)
            landmarks = pose_wrapper.infer(roi, det)
            tr = person_tracks[best_tid]
            tr.bbox = det
            tr.center = dc
            tr.pose_landmarks = landmarks
            tr.missed = 0
            tr.active = True
            tr.update_state_metrics()

    # Create new tracks
    for det_idx, det in enumerate(detections):
        if det_idx in assigned_dets:
            continue
        dc = bbox_center(det)
        roi = crop_from_bbox(frame, det)
        landmarks = pose_wrapper.infer(roi, det)
        tr = PersonTrack(track_id=next_id, bbox=det, center=dc, pose_landmarks=landmarks)
        tr.update_state_metrics()
        person_tracks[next_id] = tr
        next_id += 1

    # Age unassigned
    for tid, tr in list(person_tracks.items()):
        if tid not in assigned_tracks and tid in track_ids:
            tr.missed += 1
            if tr.missed > config.max_person_missed:
                tr.active = False

    # Keep recently active
    person_tracks = {tid: tr for tid, tr in person_tracks.items() if tr.active or tr.missed <= config.max_person_missed}
    return person_tracks, next_id


def select_hitter(
    person_tracks: Dict[int, PersonTrack],
    active_ball_center: Optional[Tuple[float, float]],
) -> Tuple[Optional[int], float]:
    if not person_tracks:
        return None, 0.0

    person_scores: Dict[int, float] = {}
    for tid, tr in person_tracks.items():
        proximity = 0.0
        palm = estimate_palm(tr.pose_landmarks, Config())
        if active_ball_center is not None and palm is not None:
            d = l2(active_ball_center, palm)
            proximity = max(0.0, 220.0 - d) / 220.0

        score = (
            max(0.0, tr.jump_velocity) * 0.30
            + tr.arm_swing_velocity * 0.012
            + proximity * 2.5
            + tr.height_gain * 0.06
        )
        tr.score_history.append(score)
        tr.total_score += score
        person_scores[tid] = tr.total_score

    sorted_items = sorted(person_scores.items(), key=lambda x: x[1], reverse=True)
    best_id, best_score = sorted_items[0]
    second_score = sorted_items[1][1] if len(sorted_items) > 1 else 0.0
    conf = float(best_score / (best_score + second_score + 1e-6))
    return best_id, conf


# =========================================================
# Ball detection / tracking
# =========================================================

class YOLOBallDetector:
    def __init__(self, config: Config) -> None:
        self.config = config
        self.device = get_device_string()
        self.model = YOLO(config.yolo_model_name)
        try:
            self.model.to(self.device)
        except Exception:
            self.device = "cpu"
        self.class_names = self.model.names if hasattr(self.model, "names") else {}

    def detect(self, frame: np.ndarray) -> List[CandidateBall]:
        out: List[CandidateBall] = []
        try:
            results = self.model.predict(frame, verbose=False, conf=self.config.yolo_conf, device=self.device)
            if not results:
                return out
            r = results[0]
            boxes = getattr(r, "boxes", None)
            if boxes is None:
                return out
            for box in boxes:
                cls_id = int(box.cls[0].item())
                cls_name = self.class_names.get(cls_id, str(cls_id))
                if cls_name != self.config.sports_ball_class_name:
                    continue
                conf = float(box.conf[0].item())
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                radius = max(2.0, 0.25 * ((x2 - x1) + (y2 - y1)))
                out.append(CandidateBall(center=(cx, cy), radius=radius, bbox=(x1, y1, x2, y2), source="yolo", yolo_conf=conf))
        except Exception:
            return out
        return out


def motion_candidates(prev_gray: np.ndarray, gray: np.ndarray, config: Config) -> List[CandidateBall]:
    diff = cv2.absdiff(gray, prev_gray)
    blur = cv2.GaussianBlur(diff, (5, 5), 0)
    _, th = cv2.threshold(blur, config.motion_thresh, 255, cv2.THRESH_BINARY)
    th = cv2.morphologyEx(th, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    th = cv2.dilate(th, None, iterations=1)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out: List[CandidateBall] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < config.min_ball_area or area > config.max_ball_area:
            continue
        peri = cv2.arcLength(c, True)
        if peri < 1e-6:
            continue
        circ = 4.0 * math.pi * area / (peri * peri)
        if circ < config.min_circularity:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(c)
        if radius > config.max_motion_candidate_radius:
            continue
        x, y, w, h = cv2.boundingRect(c)
        out.append(CandidateBall(center=(float(cx), float(cy)), radius=float(radius), bbox=(x, y, x + w, y + h), source="motion", yolo_conf=0.0))
    return out


def merge_candidates(yolo_cands: List[CandidateBall], motion_cands: List[CandidateBall]) -> List[CandidateBall]:
    out = list(yolo_cands)
    for mc in motion_cands:
        duplicate = False
        for yc in yolo_cands:
            if l2(mc.center, yc.center) < max(10.0, yc.radius + mc.radius):
                duplicate = True
                break
        if not duplicate:
            out.append(mc)
    return out


class BallIdentityTracker:
    def __init__(self, init_center: Optional[Tuple[float, float]], config: Config) -> None:
        self.config = config
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], dtype=np.float32)
        self.kf.transitionMatrix = np.array([[1, 0, 1, 0],
                                             [0, 1, 0, 1],
                                             [0, 0, 1, 0],
                                             [0, 0, 0, 1]], dtype=np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 0.03
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 0.6
        self.kf.errorCovPost = np.eye(4, dtype=np.float32)

        c = init_center if init_center is not None else (0.0, 0.0)
        st = np.array([[c[0]], [c[1]], [0.0], [0.0]], dtype=np.float32)
        self.kf.statePre = st.copy()
        self.kf.statePost = st.copy()

        self.center: Optional[Tuple[float, float]] = init_center
        self.radius: Optional[float] = None
        self.bbox: Optional[Tuple[int, int, int, int]] = None
        self.confidence: float = 0.5 if init_center is not None else 0.0
        self.lost_frames: int = 0
        self.history: List[Tuple[float, float]] = []
        self.reacquisitions: int = 0
        self.lost_segments: int = 0
        self.last_velocity: Tuple[float, float] = (0.0, 0.0)
        self.active: bool = init_center is not None

    def predict_next_ball_state(self) -> Tuple[float, float, float, float]:
        pred = np.asarray(self.kf.predict()).reshape(-1)
        return float(pred[0]), float(pred[1]), float(pred[2]), float(pred[3])

    def score_ball_candidate_identity(
        self,
        candidate: CandidateBall,
        predicted_xy: Tuple[float, float],
        predicted_v: Tuple[float, float],
        hitter_hand: Optional[Tuple[float, float]],
        frame_h: int,
    ) -> float:
        cx, cy = candidate.center
        px, py = predicted_xy
        pvx, pvy = predicted_v

        d_pred = l2(candidate.center, predicted_xy)
        vx = cx - (self.center[0] if self.center is not None else px)
        vy = cy - (self.center[1] if self.center is not None else py)
        vel_diff = l2((vx, vy), (pvx, pvy))
        prev_dist = l2(candidate.center, self.center) if self.center is not None else 0.0
        hand_dist = l2(candidate.center, hitter_hand) if hitter_hand is not None else 999.0

        floor_y = frame_h * self.config.floor_penalty_start_frac
        height_penalty = self.config.floor_penalty if cy > floor_y else 0.0
        hand_bonus = max(0.0, 240.0 - hand_dist) / 240.0 * 60.0
        yolo_bonus = candidate.yolo_conf * 40.0
        airborne_bonus = self.config.airborne_bonus if cy < floor_y else 0.0

        score = (
            - d_pred * self.config.prediction_penalty_weight
            - vel_diff * self.config.velocity_penalty_weight
            - prev_dist * self.config.previous_penalty_weight
            - height_penalty
            + hand_bonus * self.config.hand_bonus_weight
            + yolo_bonus * self.config.yolo_bonus_weight
            + airborne_bonus
        )
        return float(score)

    def associate_target_ball(
        self,
        candidates: List[CandidateBall],
        hitter_hand: Optional[Tuple[float, float]],
        frame_h: int,
    ) -> Tuple[Optional[CandidateBall], int, Tuple[float, float]]:
        px, py, pvx, pvy = self.predict_next_ball_state()
        predicted_xy = (px, py)
        predicted_v = (pvx, pvy)

        if not candidates:
            return None, 0, predicted_xy

        best_cand = None
        best_score = -1e9
        second_score = -1e9

        max_allow = self.config.max_jump_px + self.lost_frames * self.config.reacquire_expand_per_lost
        for c in candidates:
            d = l2(c.center, predicted_xy)
            if d > max_allow:
                continue

            vx = c.center[0] - (self.center[0] if self.center is not None else predicted_xy[0])
            vy = c.center[1] - (self.center[1] if self.center is not None else predicted_xy[1])
            if l2((vx, vy), predicted_v) > self.config.implausible_velocity_threshold:
                continue

            score = self.score_ball_candidate_identity(c, predicted_xy, predicted_v, hitter_hand, frame_h)
            if score > best_score:
                second_score = best_score
                best_score = score
                best_cand = c
            elif score > second_score:
                second_score = score

        if best_cand is None:
            return None, 0, predicted_xy

        if best_score - second_score < self.config.switch_margin and self.lost_frames == 0:
            # Preserve identity stability if evidence is weak
            return None, len(candidates), predicted_xy

        return best_cand, len(candidates), predicted_xy

    def update_tracker(
        self,
        candidates: List[CandidateBall],
        hitter_hand: Optional[Tuple[float, float]],
        frame_h: int,
    ) -> BallTrackerState:
        best_cand, candidate_count, predicted_xy = self.associate_target_ball(candidates, hitter_hand, frame_h)

        if best_cand is not None:
            meas = np.array([[best_cand.center[0]], [best_cand.center[1]]], dtype=np.float32)
            self.kf.correct(meas)
            self.center = best_cand.center
            self.radius = best_cand.radius
            self.bbox = best_cand.bbox
            self.last_velocity = (
                best_cand.center[0] - self.history[-1][0] if self.history else 0.0,
                best_cand.center[1] - self.history[-1][1] if self.history else 0.0,
            )
            if self.lost_frames > 0:
                self.reacquisitions += 1
                state = "REACQUIRED"
            else:
                state = "DETECTED"
            self.lost_frames = 0
            self.confidence = min(1.0, self.confidence * 0.92 + 0.16)
            self.active = True
            was_detected = True
            was_predicted = False
        else:
            if self.active:
                if self.lost_frames == 0:
                    self.lost_segments += 1
                self.lost_frames += 1
                self.center = predicted_xy
                self.bbox = None
                state = "PREDICTED" if self.lost_frames <= self.config.max_lost_frames else "LOST"
                self.confidence = max(0.0, self.confidence * 0.90 - 0.03)
                was_detected = False
                was_predicted = True
                if self.lost_frames > self.config.max_lost_frames:
                    self.active = False
            else:
                state = "LOST"
                was_detected = False
                was_predicted = True

        if self.center is not None:
            self.history.append(self.center)
            if len(self.history) > 500:
                self.history = self.history[-500:]

        return BallTrackerState(
            center=self.center,
            radius=self.radius,
            bbox=self.bbox,
            state=state,
            confidence=self.confidence,
            was_detected=was_detected,
            was_predicted=was_predicted,
            matched_candidate_count=candidate_count,
        )


def detect_ball_candidates(
    frame: np.ndarray,
    prev_gray: Optional[np.ndarray],
    yolo_detector: YOLOBallDetector,
    config: Config,
) -> List[CandidateBall]:
    yolo_cands = yolo_detector.detect(frame)
    motion_cands: List[CandidateBall] = []
    if prev_gray is not None:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        motion_cands = motion_candidates(prev_gray, gray, config)
    return merge_candidates(yolo_cands, motion_cands)


# =========================================================
# Manual prompt helpers
# =========================================================

_clicked_point: Optional[Tuple[int, int]] = None


def _mouse_click(event, x, y, flags, param) -> None:
    global _clicked_point
    if event == cv2.EVENT_LBUTTONDOWN:
        _clicked_point = (x, y)


def maybe_prompt_for_click(frame: np.ndarray, title: str, no_prompts: bool) -> Optional[Tuple[int, int]]:
    global _clicked_point
    if no_prompts:
        return None

    _clicked_point = None
    try:
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(title, _mouse_click)
        while True:
            vis = frame.copy()
            cv2.putText(vis, f"{title}: click target, Enter to confirm, q to skip", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            if _clicked_point is not None:
                cv2.circle(vis, _clicked_point, 10, (0, 255, 0), 2)
            cv2.imshow(title, vis)
            key = cv2.waitKey(20) & 0xFF
            if key in (13, 32) and _clicked_point is not None:
                cv2.destroyWindow(title)
                return _clicked_point
            if key == ord("q"):
                cv2.destroyWindow(title)
                return None
    except cv2.error:
        return None


# =========================================================
# Analysis functions
# =========================================================

def compute_peak_frame(
    hitter_landmarks_by_frame: List[Optional[Dict[str, Tuple[float, float]]]]
) -> Tuple[Optional[int], float]:
    reach_scores: List[Optional[float]] = []
    for lm in hitter_landmarks_by_frame:
        if lm is None:
            reach_scores.append(None)
            continue
        wrist = choose_highest_wrist(lm)
        shoulder = compute_shoulder_mid(lm)
        torso = compute_torso_mid(lm)
        if wrist is None or shoulder is None or torso is None:
            reach_scores.append(None)
            continue
        score = -(0.5 * wrist[1] + 0.3 * shoulder[1] + 0.2 * torso[1])
        reach_scores.append(score)

    best_idx = None
    best_score = -1e9
    valid_scores = [s for s in reach_scores if s is not None]
    if not valid_scores:
        return None, 0.0

    for i, s in enumerate(reach_scores):
        if s is not None and s > best_score:
            best_score = s
            best_idx = i

    conf = float((best_score - np.median(valid_scores)) / (np.std(valid_scores) + 1e-6))
    conf = float(clamp((conf + 1.0) / 3.0, 0.0, 1.0))
    return best_idx, conf


def compute_contact_frame(
    hitter_landmarks_by_frame: List[Optional[Dict[str, Tuple[float, float]]]],
    ball_centers: List[Optional[Tuple[float, float]]],
    peak_idx: Optional[int],
    config: Config,
) -> Tuple[Optional[int], float, List[Optional[float]]]:
    distances: List[Optional[float]] = []
    for lm, bc in zip(hitter_landmarks_by_frame, ball_centers):
        if lm is None or bc is None:
            distances.append(None)
            continue
        palm = estimate_palm(lm, config)
        if palm is None:
            distances.append(None)
            continue
        distances.append(l2(palm, bc))

    if peak_idx is None:
        return None, 0.0, distances

    start = max(1, peak_idx - 10)
    end = min(len(ball_centers) - 2, peak_idx + 10)

    best_idx = None
    best_score = 1e9
    candidates = 0
    for i in range(start, end + 1):
        d = distances[i]
        if d is None or d > config.contact_distance_threshold_px:
            continue
        if not local_minimum(distances, i, radius=1):
            continue

        v_change_bonus = 0.0
        if ball_centers[i - 1] is not None and ball_centers[i] is not None and ball_centers[i + 1] is not None:
            v1 = (ball_centers[i][0] - ball_centers[i - 1][0], ball_centers[i][1] - ball_centers[i - 1][1])
            v2 = (ball_centers[i + 1][0] - ball_centers[i][0], ball_centers[i + 1][1] - ball_centers[i][1])
            ang = angle_between(v1, v2)
            v_change_bonus = ang * config.velocity_change_weight

        score = d - v_change_bonus + abs(i - peak_idx) * 3.0
        candidates += 1
        if score < best_score:
            best_score = score
            best_idx = i

    if best_idx is None:
        return None, 0.0, distances

    conf = 1.0 / (1.0 + best_score / 50.0)
    if candidates > 1:
        conf *= 0.9
    return best_idx, float(clamp(conf, 0.0, 1.0)), distances


def estimate_net_height(
    frame: np.ndarray,
    ball_centers: List[Optional[Tuple[float, float]]],
    meta: Dict[str, Any],
    config: Config,
) -> Tuple[Optional[int], float]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 70, 150)
    min_len = int(meta["width"] * config.min_line_length_frac)
    lines = cv2.HoughLinesP(
        edges,
        config.hough_rho,
        config.hough_theta,
        threshold=config.hough_threshold,
        minLineLength=min_len,
        maxLineGap=config.max_line_gap,
    )

    candidates: List[int] = []
    if lines is not None:
        for ln in lines[:, 0]:
            x1, y1, x2, y2 = map(int, ln.tolist())
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            if dx < min_len:
                continue
            if dy > 12:
                continue
            candidates.append(int((y1 + y2) / 2))

    if candidates:
        y = int(np.median(candidates))
        return y, 0.85

    valid_ball_y = [c[1] for c in ball_centers if c is not None]
    if valid_ball_y:
        y = int(np.median(valid_ball_y) - meta["height"] * 0.08)
        y = int(clamp(y, 0, meta["height"] - 1))
        return y, 0.35

    return None, 0.0


def classify_timing(
    peak_idx: Optional[int],
    contact_idx: Optional[int],
    hitter_landmarks_by_frame: List[Optional[Dict[str, Tuple[float, float]]]],
    ball_centers: List[Optional[Tuple[float, float]]],
    net_y: Optional[int],
    net_conf: float,
    config: Config,
) -> Tuple[str, Dict[str, Any], float]:
    if peak_idx is None or contact_idx is None:
        return "UNCERTAIN", {"reason": "missing peak or contact frame"}, 0.0

    delta = contact_idx - peak_idx
    peak_ball = ball_centers[peak_idx] if peak_idx < len(ball_centers) else None
    contact_ball = ball_centers[contact_idx] if contact_idx < len(ball_centers) else None

    peak_lm = hitter_landmarks_by_frame[peak_idx] if peak_idx < len(hitter_landmarks_by_frame) else None
    contact_lm = hitter_landmarks_by_frame[contact_idx] if contact_idx < len(hitter_landmarks_by_frame) else None
    peak_palm = estimate_palm(peak_lm, config) if peak_lm else None
    contact_palm = estimate_palm(contact_lm, config) if contact_lm else None

    details: Dict[str, Any] = {"delta_frames": delta}
    confidence = 0.7

    if peak_ball is None or contact_ball is None or peak_palm is None or contact_palm is None:
        return "UNCERTAIN", {"reason": "missing ball/palm geometry", "delta_frames": delta}, 0.25

    ball_above_peak_window = peak_ball[1] < peak_palm[1] - 18.0
    ball_near_palm_at_contact = abs(contact_ball[1] - contact_palm[1]) <= 18.0
    peak_contact_height = peak_palm[1]
    contact_height = contact_palm[1]
    contact_drop = contact_height - peak_contact_height
    details["ball_above_peak_window"] = bool(ball_above_peak_window)
    details["ball_near_palm_at_contact"] = bool(ball_near_palm_at_contact)
    details["contact_height_drop_px"] = float(contact_drop)

    late_by_net = False
    if net_y is not None:
        late_by_net = contact_ball[1] >= net_y - 3
        details["net_y"] = int(net_y)
        details["ball_near_or_below_net"] = bool(late_by_net)
        confidence *= 0.8 + 0.2 * net_conf

    if delta < -config.on_time_frame_tol or ball_above_peak_window:
        label = "EARLY"
    elif abs(delta) <= config.on_time_frame_tol and ball_near_palm_at_contact:
        label = "ON_TIME"
    elif delta > config.on_time_frame_tol or late_by_net or contact_drop > config.late_contact_height_drop_px:
        label = "LATE"
    else:
        label = "UNCERTAIN"
        confidence *= 0.55

    if label == "LATE" and late_by_net:
        confidence *= 1.05
    if label == "EARLY" and ball_above_peak_window:
        confidence *= 1.05

    confidence = float(clamp(confidence, 0.0, 1.0))
    return label, details, confidence


# =========================================================
# Output
# =========================================================

def render_output(
    frame: np.ndarray,
    hitter_track: Optional[PersonTrack],
    ball_state: BallTrackerState,
    peak_idx: Optional[int],
    contact_idx: Optional[int],
    frame_idx: int,
    net_y: Optional[int],
    classification: str,
    hitter_conf: float,
    contact_conf: float,
    timing_conf: float,
    config: Config,
    trail: List[Tuple[float, float]],
) -> np.ndarray:
    vis = frame.copy()

    # Hitter skeleton / box
    if hitter_track is not None:
        x1, y1, x2, y2 = hitter_track.bbox
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 180), 2)
        lm = hitter_track.pose_landmarks
        pairs = [
            ("left_shoulder", "right_shoulder"),
            ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"),
            ("left_shoulder", "left_hip"),
            ("right_shoulder", "right_hip"),
            ("left_hip", "right_hip"),
        ]
        for a, b in pairs:
            if a in lm and b in lm:
                pa = (safe_int(lm[a][0]), safe_int(lm[a][1]))
                pb = (safe_int(lm[b][0]), safe_int(lm[b][1]))
                cv2.line(vis, pa, pb, (0, 255, 180), 2)
        for p in lm.values():
            cv2.circle(vis, (safe_int(p[0]), safe_int(p[1])), 4, (255, 255, 255), -1)
        palm = estimate_palm(lm, config)
        if palm is not None:
            cv2.circle(vis, (safe_int(palm[0]), safe_int(palm[1])), 6, (0, 255, 60), -1)

    # Ball
    if ball_state.center is not None:
        cx, cy = safe_int(ball_state.center[0]), safe_int(ball_state.center[1])
        r = max(4, safe_int(ball_state.radius or 8))
        color = (0, 255, 0) if ball_state.was_detected else (0, 200, 255)
        cv2.circle(vis, (cx, cy), r, color, 2)
        cv2.circle(vis, (cx, cy), 2, color, -1)
        cv2.putText(vis, "TARGET BALL", (cx + 10, cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    # Trail
    if len(trail) >= 2:
        recent = trail[-config.trail_len:]
        for i in range(1, len(recent)):
            p1 = (safe_int(recent[i - 1][0]), safe_int(recent[i - 1][1]))
            p2 = (safe_int(recent[i][0]), safe_int(recent[i][1]))
            cv2.line(vis, p1, p2, (255, 180, 0), 2)

    # Net line
    if net_y is not None:
        cv2.line(vis, (0, int(net_y)), (vis.shape[1] - 1, int(net_y)), (255, 0, 255), 2)
        cv2.putText(vis, "NET", (10, int(net_y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 255), 2)

    # Mark peak/contact frames
    if peak_idx is not None and frame_idx == peak_idx:
        cv2.putText(vis, "PEAK", (20, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 3)
    if contact_idx is not None and frame_idx == contact_idx:
        cv2.putText(vis, "CONTACT", (20, 140), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

    # HUD
    cv2.rectangle(vis, (10, 10), (430, 150), (20, 20, 20), -1)
    cv2.rectangle(vis, (10, 10), (430, 150), (255, 255, 255), 1)
    cv2.putText(vis, f"State: {ball_state.state}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"Ball conf: {ball_state.confidence:.2f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"Hitter conf: {hitter_conf:.2f}", (20, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"Contact conf: {contact_conf:.2f}", (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(vis, f"Timing: {classification} ({timing_conf:.2f})", (20, 135),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 255, 0) if classification == "ON_TIME" else ((0, 180, 255) if classification == "EARLY" else (0, 80, 255)),
                2)
    return vis


def save_json(
    path: str,
    metadata: Dict[str, Any],
    settings: Dict[str, Any],
    results: Dict[str, Any],
    per_frame: List[FrameRecord],
) -> None:
    payload = {
        "metadata": metadata,
        "settings": settings,
        "results": results,
        "per_frame": [asdict(r) for r in per_frame],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def save_debug_csv(path: str, records: List[FrameRecord]) -> None:
    fieldnames = list(asdict(records[0]).keys()) if records else []
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in records:
            writer.writerow(asdict(r))


# =========================================================
# Main
# =========================================================

def main() -> None:
    args = parse_args()
    config = Config()
    if args.max_lost_frames is not None:
        config.max_lost_frames = args.max_lost_frames

    input_path = args.input
    if not Path(input_path).exists():
        print(f"Input not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    cap, meta = load_video(input_path, args.start_frame, args.end_frame)
    width = meta["width"]
    height = meta["height"]
    fps = meta["fps"]
    start_frame = meta["start_frame"]
    end_frame = meta["end_frame"]

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    yolo_detector = YOLOBallDetector(config)
    person_detector = HOGPersonDetector()
    pose_wrapper = PoseWrapper()

    writer = cv2.VideoWriter(
        args.output_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open output video for writing: {args.output_video}")

    prev_gray: Optional[np.ndarray] = None
    person_tracks: Dict[int, PersonTrack] = {}
    next_person_id = 1

    hitter_lock_id: Optional[int] = None
    hitter_confidence: float = 0.0
    hitter_prompted = False
    ball_prompted = False

    manual_hitter_click = tuple(args.manual_hitter_click) if args.manual_hitter_click is not None else None
    manual_ball_click = tuple(args.manual_ball_click) if args.manual_ball_click is not None else None

    ball_tracker = BallIdentityTracker(manual_ball_click, config)
    initialized_ball_method = "manual" if manual_ball_click is not None else "automatic"
    initialized_hitter_method = "manual" if manual_hitter_click is not None else "automatic"

    per_frame_records: List[FrameRecord] = []
    hitter_landmarks_by_frame: List[Optional[Dict[str, Tuple[float, float]]]] = []
    ball_centers_by_frame: List[Optional[Tuple[float, float]]] = []
    ball_trail: List[Tuple[float, float]] = []
    first_frame_for_prompt: Optional[np.ndarray] = None

    processed = 0
    frame_idx = start_frame

    while frame_idx <= end_frame:
        ret, frame = cap.read()
        if not ret:
            break

        if first_frame_for_prompt is None:
            first_frame_for_prompt = frame.copy()

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Detect people and update tracks
        if processed % config.person_detect_stride == 0:
            person_boxes = detect_people(frame, person_detector)
            person_tracks, next_person_id = update_person_tracks(
                person_boxes, person_tracks, next_person_id, pose_wrapper, frame, config
            )

        # Candidate balls
        candidates = detect_ball_candidates(frame, prev_gray, yolo_detector, config)

        # Current provisional ball center for hitter scoring
        provisional_ball_center = ball_tracker.center if ball_tracker.center is not None else (
            candidates[0].center if candidates else None
        )

        # Select hitter automatically until lock
        selected_hitter_id, auto_hitter_conf = select_hitter(person_tracks, provisional_ball_center)

        if hitter_lock_id is None and selected_hitter_id is not None:
            hitter_lock_id = selected_hitter_id
            hitter_confidence = auto_hitter_conf

        # Manual hitter override if provided
        if manual_hitter_click is not None and hitter_lock_id is None:
            best_tid = None
            best_dist = 1e9
            for tid, tr in person_tracks.items():
                d = l2(tr.center, manual_hitter_click)
                if d < best_dist:
                    best_dist = d
                    best_tid = tid
            if best_tid is not None:
                hitter_lock_id = best_tid
                hitter_confidence = 1.0

        # Prompt if truly unsure
        if (
            hitter_lock_id is None or hitter_confidence < config.hitter_prompt_threshold
        ) and not args.no_prompts and not hitter_prompted and first_frame_for_prompt is not None:
            click = maybe_prompt_for_click(first_frame_for_prompt, "Select hitter", args.no_prompts)
            hitter_prompted = True
            if click is not None:
                initialized_hitter_method = "prompted"
                best_tid = None
                best_dist = 1e9
                for tid, tr in person_tracks.items():
                    d = l2(tr.center, click)
                    if d < best_dist:
                        best_dist = d
                        best_tid = tid
                if best_tid is not None:
                    hitter_lock_id = best_tid
                    hitter_confidence = 0.9

        hitter_track = person_tracks.get(hitter_lock_id) if hitter_lock_id is not None else None
        hitter_hand = estimate_palm(hitter_track.pose_landmarks, config) if hitter_track is not None else None

        # Prompt for ball if uncertain and no initial lock
        if (
            (ball_tracker.center is None or ball_tracker.confidence < config.ball_prompt_threshold)
            and not args.no_prompts
            and not ball_prompted
            and first_frame_for_prompt is not None
        ):
            click = maybe_prompt_for_click(first_frame_for_prompt, "Select active ball", args.no_prompts)
            ball_prompted = True
            if click is not None:
                initialized_ball_method = "prompted"
                ball_tracker = BallIdentityTracker(click, config)
                ball_tracker.confidence = 0.9

        # Update ball tracker
        ball_state = ball_tracker.update_tracker(candidates, hitter_hand, height)

        if ball_state.center is not None:
            ball_trail.append(ball_state.center)
            ball_centers_by_frame.append(ball_state.center)
        else:
            ball_centers_by_frame.append(None)

        if len(ball_trail) > 500:
            ball_trail = ball_trail[-500:]

        hitter_landmarks_by_frame.append(hitter_track.pose_landmarks if hitter_track is not None else None)

        prev_gray = gray
        processed += 1
        frame_idx += 1

        # Placeholder markers; actual peak/contact computed later
        rec = FrameRecord(
            frame_index=frame_idx - 1,
            timestamp_sec=(frame_idx - 1) / fps,
            hitter_center=hitter_track.center if hitter_track is not None else None,
            hitter_bbox=hitter_track.bbox if hitter_track is not None else None,
            hitter_confidence=float(hitter_confidence),
            ball_center=ball_state.center,
            ball_radius_or_box=ball_state.radius if ball_state.radius is not None else ball_state.bbox,
            ball_confidence=float(ball_state.confidence),
            state=ball_state.state,
            was_detected=ball_state.was_detected,
            was_predicted=ball_state.was_predicted,
            matched_candidate_count=ball_state.matched_candidate_count,
            peak_marker=False,
            contact_marker=False,
        )
        per_frame_records.append(rec)

    cap.release()
    pose_wrapper.close()

    # Post analysis
    peak_idx_local, peak_conf = compute_peak_frame(hitter_landmarks_by_frame)
    contact_idx_local, contact_conf, distance_series = compute_contact_frame(
        hitter_landmarks_by_frame, ball_centers_by_frame, peak_idx_local, config
    )

    # Net estimation from middle analysis frame if available
    mid_index = len(per_frame_records) // 2 if per_frame_records else 0
    # reload representative frame
    cap2 = cv2.VideoCapture(input_path)
    cap2.set(cv2.CAP_PROP_POS_FRAMES, start_frame + mid_index)
    ret, rep_frame = cap2.read()
    cap2.release()
    if not ret or rep_frame is None:
        rep_frame = np.zeros((height, width, 3), dtype=np.uint8)

    net_y, net_conf = estimate_net_height(rep_frame, ball_centers_by_frame, meta, config)
    classification, class_details, timing_conf = classify_timing(
        peak_idx_local,
        contact_idx_local,
        hitter_landmarks_by_frame,
        ball_centers_by_frame,
        net_y,
        net_conf,
        config,
    )

    # Mark records
    if peak_idx_local is not None and 0 <= peak_idx_local < len(per_frame_records):
        per_frame_records[peak_idx_local].peak_marker = True
    if contact_idx_local is not None and 0 <= contact_idx_local < len(per_frame_records):
        per_frame_records[contact_idx_local].contact_marker = True

    # Re-render annotated video with final markers
    cap3 = cv2.VideoCapture(input_path)
    cap3.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    writer_final = cv2.VideoWriter(
        args.output_video,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer_final.isOpened():
        raise RuntimeError(f"Could not open output video for final writing: {args.output_video}")

    idx_local = 0
    while idx_local < len(per_frame_records):
        ret, frame = cap3.read()
        if not ret:
            break

        hitter_track_render: Optional[PersonTrack] = None
        rec = per_frame_records[idx_local]
        if rec.hitter_bbox is not None:
            hitter_track_render = PersonTrack(
                track_id=-1,
                bbox=rec.hitter_bbox,
                center=rec.hitter_center if rec.hitter_center is not None else bbox_center(rec.hitter_bbox),
                pose_landmarks=hitter_landmarks_by_frame[idx_local] or {},
            )

        ball_state_render = BallTrackerState(
            center=rec.ball_center,
            radius=rec.ball_radius_or_box if isinstance(rec.ball_radius_or_box, (int, float)) else None,
            bbox=rec.ball_radius_or_box if isinstance(rec.ball_radius_or_box, tuple) and len(rec.ball_radius_or_box) == 4 else None,
            state=rec.state,
            confidence=rec.ball_confidence,
            was_detected=rec.was_detected,
            was_predicted=rec.was_predicted,
            matched_candidate_count=rec.matched_candidate_count,
        )

        vis = render_output(
            frame=frame,
            hitter_track=hitter_track_render,
            ball_state=ball_state_render,
            peak_idx=peak_idx_local,
            contact_idx=contact_idx_local,
            frame_idx=idx_local,
            net_y=net_y,
            classification=classification,
            hitter_conf=hitter_confidence,
            contact_conf=contact_conf,
            timing_conf=timing_conf,
            config=config,
            trail=ball_centers_by_frame[: idx_local + 1] if idx_local < len(ball_centers_by_frame) else [],
        )

        writer_final.write(vis)

        if args.display:
            cv2.imshow("Spike Timing Analyzer", vis)
            if cv2.waitKey(1) & 0xFF == 27:
                break

        idx_local += 1

    cap3.release()
    writer_final.release()
    if args.display:
        cv2.destroyAllWindows()

    # Summary results
    tracked_frames = sum(1 for r in per_frame_records if r.ball_center is not None)
    avg_ball_conf = float(np.mean([r.ball_confidence for r in per_frame_records])) if per_frame_records else 0.0
    avg_hitter_conf = float(np.mean([r.hitter_confidence for r in per_frame_records])) if per_frame_records else 0.0

    results = {
        "automatic_mode_succeeded": not hitter_prompted and not ball_prompted,
        "prompted_for_hitter": hitter_prompted,
        "prompted_for_ball": ball_prompted,
        "hitter_initialization_method": initialized_hitter_method,
        "ball_initialization_method": initialized_ball_method,
        "hitter_confidence": float(hitter_confidence),
        "ball_average_confidence": avg_ball_conf,
        "peak_frame": peak_idx_local,
        "peak_frame_confidence": peak_conf,
        "contact_frame": contact_idx_local,
        "contact_confidence": contact_conf,
        "delta_frames": class_details.get("delta_frames") if isinstance(class_details, dict) else None,
        "estimated_net_y": net_y,
        "net_confidence": net_conf,
        "classification": classification,
        "classification_details": class_details,
        "timing_confidence": timing_conf,
        "total_tracked_frames": tracked_frames,
        "lost_segments": ball_tracker.lost_segments,
        "reacquisitions": ball_tracker.reacquisitions,
        "average_hitter_confidence": avg_hitter_conf,
    }

    settings = {
        "config": asdict(config),
        "args": vars(args),
        "device": yolo_detector.device,
    }

    save_json(args.output_json, meta, settings, results, per_frame_records)
    if args.save_debug_csv:
        save_debug_csv(args.save_debug_csv, per_frame_records)

    # Console summary
    print("=== Volleyball Spike Timing Analyzer Summary ===")
    print(f"Input: {input_path}")
    print(f"Frames analyzed: {len(per_frame_records)}")
    print(f"Hitter init method: {initialized_hitter_method}")
    print(f"Ball init method: {initialized_ball_method}")
    print(f"Prompts used: hitter={hitter_prompted}, ball={ball_prompted}")
    print(f"Tracked frames: {tracked_frames}")
    print(f"Lost segments: {ball_tracker.lost_segments}")
    print(f"Reacquisitions: {ball_tracker.reacquisitions}")
    print(f"Peak frame: {peak_idx_local} (conf={peak_conf:.2f})")
    print(f"Contact frame: {contact_idx_local} (conf={contact_conf:.2f})")
    print(f"Timing classification: {classification} (conf={timing_conf:.2f})")
    print(f"Average hitter confidence: {avg_hitter_conf:.2f}")
    print(f"Average ball confidence: {avg_ball_conf:.2f}")
    print(f"Output video: {args.output_video}")
    print(f"Output JSON: {args.output_json}")
    if args.save_debug_csv:
        print(f"Debug CSV: {args.save_debug_csv}")


if __name__ == "__main__":
    main()
