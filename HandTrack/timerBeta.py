import cv2
import base64
import json
import math
import numpy as np
import os
from pathlib import Path
import urllib.error
import urllib.request

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")


def load_local_env(env_path):
    if not env_path.exists():
        return

    for raw_line in env_path.read_text().splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        os.environ.setdefault(key, value)

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions
from ultralytics import YOLO

# -----------------------------
# FILES
# -----------------------------
MODEL_PATH = Path(__file__).resolve().parent / "pose_landmarker_heavy.task"
YOLO_MODEL_PATH = Path(__file__).resolve().parent / "yolo11m.pt"
ENV_PATH = Path(__file__).resolve().parent / ".env"
INPUT_VIDEO = "formatt.mov"
OUTPUT_VIDEO = "output_spike_timer_fixed3.mp4"
OPENAI_RESPONSES_URL = "https://api.openai.com/v1/responses"

load_local_env(ENV_PATH)

# -----------------------------
# POSE LANDMARK INDICES
# -----------------------------
NOSE = 0
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16

# -----------------------------
# TUNING
# -----------------------------
BALL_CONFIDENCE_THRESHOLD = 0.10
MAX_CONTACT_WINDOW_FRAMES = 14
SMOOTHING_ALPHA = 0.35
BALL_SMOOTHING_ALPHA = 0.5
NON_YOLO_TEMPLATE_BOX_SIZE = 36
NON_YOLO_TRACK_WINDOW_PAD = 18
NON_YOLO_SEARCH_RADIUS = 55
NON_YOLO_TEMPLATE_MATCH_THRESHOLD = 0.58
NON_YOLO_SCALE_FACTORS = (0.90, 1.00, 1.10)
BALL_MIN_DIRECTION_CHANGE_DEG = 35.0
BALL_MIN_SPEED_RATIO = 1.25
BALL_CONTACT_DIST_FRAC = 0.12
CONTACT_VERIFICATION_RADIUS = 10
CONTACT_VERIFY_NORM_DIST = 2.2
PALM_EXTEND_FRAC = 0.35
PALM_EXTEND_MIN_PX = 10.0
NET_DETECTION_SAMPLE_COUNT = 12
NET_SEARCH_TOP_FRAC = 0.20
NET_SEARCH_BOTTOM_FRAC = 0.75
NET_MIN_LINE_WIDTH_FRAC = 0.35
NET_MAX_LINE_TILT_DEG = 8.0
NET_CLUSTER_TOLERANCE_PX = 18
NET_Y_FALLBACK_FRACTION = 0.50

UNDER_BALL_THRESHOLD = 0.35
LOW_CONTACT_PX = 18
VERY_LOW_CONTACT_PX = 30
EARLY_FRAME_THRESHOLD = -3
LATE_FRAME_THRESHOLD = 3

YOLO_IMG_SIZE = 960  # lower than 1280 for speed
OPENAI_VISION_MODEL = os.getenv("OPENAI_VISION_MODEL", "gpt-4.1-mini")
OPENAI_REQUEST_TIMEOUT_SEC = 90


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def pt_from_landmark(lm, width, height):
    return int(lm.x * width), int(lm.y * height)


def angle_degrees(a, b, c):
    """Returns angle ABC in degrees."""
    bax = a[0] - b[0]
    bay = a[1] - b[1]
    bcx = c[0] - b[0]
    bcy = c[1] - b[1]

    mag_ba = math.hypot(bax, bay)
    mag_bc = math.hypot(bcx, bcy)
    if mag_ba == 0 or mag_bc == 0:
        return None

    dot = bax * bcx + bay * bcy
    cos_theta = clamp(dot / (mag_ba * mag_bc), -1.0, 1.0)
    return math.degrees(math.acos(cos_theta))


def smooth_point(prev, curr, alpha):
    if curr is None:
        return prev
    if prev is None:
        return curr
    x = int(alpha * curr[0] + (1 - alpha) * prev[0])
    y = int(alpha * curr[1] + (1 - alpha) * prev[1])
    return x, y


def point_dist(a, b):
    if a is None or b is None:
        return float("inf")
    return math.hypot(a[0] - b[0], a[1] - b[1])


def point_speed(a, b):
    if a is None or b is None:
        return 0.0
    return math.hypot(b[0] - a[0], b[1] - a[1])


def local_minimum(values, idx):
    if idx <= 0 or idx >= len(values) - 1:
        return False
    a = values[idx - 1]
    b = values[idx]
    c = values[idx + 1]
    if a is None or b is None or c is None:
        return False
    return b <= a and b <= c


def make_box_from_center(center, box_size, width, height):
    if center is None:
        return None
    x, y = center
    x1 = clamp(int(x - box_size // 2), 0, width - 1)
    y1 = clamp(int(y - box_size // 2), 0, height - 1)
    w = min(box_size, width - x1)
    h = min(box_size, height - y1)
    if w <= 1 or h <= 1:
        return None
    return x1, y1, w, h


def extract_patch(frame, center, box_size):
    box = make_box_from_center(center, box_size, frame.shape[1], frame.shape[0])
    if box is None:
        return None
    x1, y1, w, h = box
    patch = frame[y1:y1 + h, x1:x1 + w]
    if patch.size == 0:
        return None
    return patch.copy()


def preprocess_ball_template_image(image_bgr):
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    gray = cv2.equalizeHist(gray)
    edges = cv2.Canny(gray, 60, 140)
    return gray, edges


def detect_ball_by_template(frame, template_gray, expected_points, box_size, search_radius):
    if template_gray is None:
        return None, None, None

    if isinstance(template_gray, tuple):
        template_gray_img, template_edge_img = template_gray
    else:
        template_gray_img = template_gray
        template_edge_img = None

    frame_gray, frame_edges = preprocess_ball_template_image(frame)
    best_center = None
    best_score = -1.0

    for point in expected_points:
        if point is None:
            continue

        cx, cy = point
        for scale in NON_YOLO_SCALE_FACTORS:
            scaled_w = max(8, int(round(template_gray_img.shape[1] * scale)))
            scaled_h = max(8, int(round(template_gray_img.shape[0] * scale)))
            scaled_gray = cv2.resize(template_gray_img, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)
            scaled_edges = None
            if template_edge_img is not None:
                scaled_edges = cv2.resize(template_edge_img, (scaled_w, scaled_h), interpolation=cv2.INTER_LINEAR)

            x1 = clamp(int(cx - search_radius), 0, max(0, frame_gray.shape[1] - scaled_w))
            y1 = clamp(int(cy - search_radius), 0, max(0, frame_gray.shape[0] - scaled_h))
            x2 = clamp(int(cx + search_radius), scaled_w, frame_gray.shape[1])
            y2 = clamp(int(cy + search_radius), scaled_h, frame_gray.shape[0])

            gray_search = frame_gray[y1:y2, x1:x2]
            edge_search = frame_edges[y1:y2, x1:x2]
            if gray_search.shape[0] < scaled_h or gray_search.shape[1] < scaled_w:
                continue

            gray_result = cv2.matchTemplate(gray_search, scaled_gray, cv2.TM_CCOEFF_NORMED)
            _, gray_val, _, gray_loc = cv2.minMaxLoc(gray_result)

            combined_val = gray_val
            top_left = gray_loc
            if scaled_edges is not None:
                edge_result = cv2.matchTemplate(edge_search, scaled_edges, cv2.TM_CCOEFF_NORMED)
                _, edge_val, _, edge_loc = cv2.minMaxLoc(edge_result)
                combined_val = 0.7 * gray_val + 0.3 * edge_val
                if edge_val > gray_val:
                    top_left = edge_loc

            if combined_val > best_score:
                best_score = combined_val
                top_left_x = x1 + top_left[0]
                top_left_y = y1 + top_left[1]
                best_center = (top_left_x + scaled_w // 2, top_left_y + scaled_h // 2)

    if best_center is None or best_score < NON_YOLO_TEMPLATE_MATCH_THRESHOLD:
        return None, None, best_score

    best_box = make_box_from_center(best_center, box_size, frame.shape[1], frame.shape[0])
    if best_box is None:
        return None, None, best_score
    x1, y1, w, h = best_box
    return best_center, (x1, y1, x1 + w, y1 + h), best_score


def frame_to_data_url(frame, max_side=768, jpeg_quality=85):
    h, w = frame.shape[:2]
    scale = min(1.0, float(max_side) / float(max(h, w)))
    if scale < 1.0:
        resized = cv2.resize(frame, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        resized = frame

    ok, encoded = cv2.imencode(".jpg", resized, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality])
    if not ok:
        return None

    b64 = base64.b64encode(encoded.tobytes()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def ball_radius_from_box(ball_box):
    if ball_box is None:
        return 12.0
    x1, y1, x2, y2 = ball_box
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)
    return 0.25 * (bw + bh)


def normalize(vx, vy):
    mag = math.hypot(vx, vy)
    if mag < 1e-6:
        return 0.0, 0.0
    return vx / mag, vy / mag


def estimate_palm_point(d, side):
    elbow = d.get(f"{side}_elbow")
    wrist = d.get(f"{side}_wrist")
    if wrist is None:
        return None
    if elbow is None:
        return wrist

    vx = wrist[0] - elbow[0]
    vy = wrist[1] - elbow[1]
    ux, uy = normalize(vx, vy)

    ext = PALM_EXTEND_MIN_PX
    ball_box = d.get("ball_box")
    if ball_box is not None:
        x1, y1, x2, y2 = ball_box
        ext = max(PALM_EXTEND_MIN_PX, PALM_EXTEND_FRAC * max(x2 - x1, y2 - y1))

    return (int(wrist[0] + ux * ext), int(wrist[1] + uy * ext))


def find_apex_frame(frames_data):
    """
    Old jump apex metric kept for display only.
    Uses shoulder midpoint.
    """
    best_idx = None
    best_y = float("inf")

    for i, d in enumerate(frames_data):
        if d["shoulder_mid"] is None:
            continue
        y = d["shoulder_mid"][1]
        if y < best_y:
            best_y = y
            best_idx = i

    return best_idx


def choose_hitting_side_better(frames_data, reference_idx=None):
    """
    Better handedness detection:
    score each arm by:
    - minimum wrist-to-ball distance near swing window
    - wrist speed
    - elbow extension
    """
    n = len(frames_data)
    if n == 0:
        return "right"

    if reference_idx is None:
        start = 1
        end = n - 2
    else:
        start = max(1, reference_idx - MAX_CONTACT_WINDOW_FRAMES)
        end = min(n - 2, reference_idx + MAX_CONTACT_WINDOW_FRAMES)

    scores = {"left": 0.0, "right": 0.0}

    for side in ("left", "right"):
        wrist_key = f"{side}_wrist"
        elbow_key = f"{side}_elbow"
        shoulder_key = f"{side}_shoulder"

        min_ball_dist = float("inf")
        max_wrist_speed = 0.0
        best_extension = 0.0

        for i in range(start, end + 1):
            d_prev = frames_data[i - 1]
            d = frames_data[i]

            wrist = d[wrist_key]
            ball = d["ball_center"]
            elbow = d[elbow_key]
            shoulder = d[shoulder_key]

            if wrist is not None and ball is not None:
                min_ball_dist = min(min_ball_dist, point_dist(wrist, ball))

            prev_wrist = d_prev[wrist_key]
            max_wrist_speed = max(max_wrist_speed, point_speed(prev_wrist, wrist))

            if shoulder and elbow and wrist:
                ang = angle_degrees(shoulder, elbow, wrist)
                if ang is not None:
                    best_extension = max(best_extension, ang)

        if min_ball_dist != float("inf"):
            scores[side] += max(0.0, 300.0 - min_ball_dist) * 2.0
        scores[side] += max_wrist_speed * 1.5
        scores[side] += best_extension * 1.0

    return "left" if scores["left"] > scores["right"] else "right"


def choose_hitting_side_pose_only(frames_data):
    left_idx = find_peak_reach_frame(frames_data, "left")
    right_idx = find_peak_reach_frame(frames_data, "right")

    left_score = -float("inf")
    right_score = -float("inf")

    if left_idx is not None:
        d = frames_data[left_idx]
        wrist = d.get("left_wrist")
        elbow = d.get("left_elbow")
        shoulder = d.get("left_shoulder")
        if wrist and elbow and shoulder:
            left_score = (-wrist[1] * 2.0) + (angle_degrees(shoulder, elbow, wrist) or 0.0)

    if right_idx is not None:
        d = frames_data[right_idx]
        wrist = d.get("right_wrist")
        elbow = d.get("right_elbow")
        shoulder = d.get("right_shoulder")
        if wrist and elbow and shoulder:
            right_score = (-wrist[1] * 2.0) + (angle_degrees(shoulder, elbow, wrist) or 0.0)

    return "left" if left_score > right_score else "right"


def find_peak_reach_frame(frames_data, side):
    """
    Peak reachable contact frame:
    not just jump apex, but best hittable reach.
    Rewards:
    - high wrist
    - high shoulder
    - straighter elbow
    """
    wrist_key = f"{side}_wrist"
    elbow_key = f"{side}_elbow"
    shoulder_key = f"{side}_shoulder"

    best_idx = None
    best_score = -float("inf")

    for i, d in enumerate(frames_data):
        wrist = d[wrist_key]
        elbow = d[elbow_key]
        shoulder = d[shoulder_key]

        if wrist is None or elbow is None or shoulder is None:
            continue

        wrist_height_score = -wrist[1]
        shoulder_height_score = -shoulder[1]

        elbow_angle = angle_degrees(shoulder, elbow, wrist)
        extension_score = elbow_angle if elbow_angle is not None else 0.0

        score = (
            wrist_height_score * 2.5
            + shoulder_height_score * 1.0
            + extension_score * 1.2
        )

        if score > best_score:
            best_score = score
            best_idx = i

    return best_idx


def find_contact_frame(frames_data, side, peak_reach_idx):
    """
    Find contact using actual ball tracking:
    - detect abrupt ball trajectory change or speed-up
    - require ball to be close to hitting wrist
    fallback: closest ball-to-wrist frame near peak reach window
    """
    if not frames_data:
        return None

    if peak_reach_idx is None:
        start = 1
        end = len(frames_data) - 2
    else:
        start = max(1, peak_reach_idx - MAX_CONTACT_WINDOW_FRAMES)
        end = min(len(frames_data) - 2, peak_reach_idx + MAX_CONTACT_WINDOW_FRAMES)

    side_wrist_key = f"{side}_wrist"
    frame_height = max(d["frame_h"] for d in frames_data if d.get("frame_h"))
    frame_width = max(d["frame_w"] for d in frames_data if d.get("frame_w"))
    base_dist_limit = BALL_CONTACT_DIST_FRAC * min(frame_width, frame_height)

    best_event_idx = None
    best_event_score = -float("inf")

    for i in range(start, end + 1):
        d_prev = frames_data[i - 1]
        d_curr = frames_data[i]
        d_next = frames_data[i + 1]

        p_prev = d_prev["ball_center"]
        p_curr = d_curr["ball_center"]
        p_next = d_next["ball_center"]
        wrist = d_curr[side_wrist_key]

        if p_prev is None or p_curr is None or p_next is None or wrist is None:
            continue

        v1 = (p_curr[0] - p_prev[0], p_curr[1] - p_prev[1])
        v2 = (p_next[0] - p_curr[0], p_next[1] - p_curr[1])
        speed1 = math.hypot(v1[0], v1[1])
        speed2 = math.hypot(v2[0], v2[1])

        if speed1 < 0.5 or speed2 < 0.5:
            continue

        dot = v1[0] * v2[0] + v1[1] * v2[1]
        cos_theta = clamp(dot / (speed1 * speed2), -1.0, 1.0)
        direction_change_deg = math.degrees(math.acos(cos_theta))
        speed_ratio = speed2 / (speed1 + 1e-6)

        dist = point_dist(p_curr, wrist)
        ball_box = d_curr["ball_box"]
        adaptive_dist_limit = base_dist_limit
        if ball_box is not None:
            bw = max(1, ball_box[2] - ball_box[0])
            bh = max(1, ball_box[3] - ball_box[1])
            adaptive_dist_limit = max(adaptive_dist_limit, 1.8 * max(bw, bh))

        if dist > adaptive_dist_limit:
            continue

        is_impact_like = (
            direction_change_deg >= BALL_MIN_DIRECTION_CHANGE_DEG
            or speed_ratio >= BALL_MIN_SPEED_RATIO
        )
        if not is_impact_like:
            continue

        event_strength = direction_change_deg + max(0.0, (speed_ratio - 1.0) * 60.0)
        proximity_bonus = max(0.0, adaptive_dist_limit - dist)
        peak_penalty = abs(i - peak_reach_idx) * 1.5 if peak_reach_idx is not None else 0.0
        score = event_strength + 0.5 * proximity_bonus - peak_penalty

        if score > best_event_score:
            best_event_score = score
            best_event_idx = i

    if best_event_idx is not None:
        return best_event_idx

    # fallback: closest ball-to-wrist frame near peak reach window
    best_idx = None
    best_dist = float("inf")
    for i in range(start, end + 1):
        d = frames_data[i]
        wrist = d[side_wrist_key]
        ball = d["ball_center"]
        if wrist is None or ball is None:
            continue
        dist = point_dist(wrist, ball)
        if dist < best_dist:
            best_dist = dist
            best_idx = i

    return best_idx


def detect_ball_with_yolo(yolo_model, frame, width, height, prev_center=None, wrist_hint=None, contact_zone=False):
    candidates = []

    yolo_results = yolo_model(
        frame,
        imgsz=YOLO_IMG_SIZE,
        conf=BALL_CONFIDENCE_THRESHOLD,
        verbose=False,
    )

    for yolo_result in yolo_results:
        boxes = yolo_result.boxes
        if boxes is None:
            continue
        for box in boxes:
            cls_id = int(box.cls[0].item())
            class_name = yolo_model.names[cls_id]
            conf = float(box.conf[0].item())
            if class_name != "sports ball":
                continue

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            ball_box = (
                clamp(int(x1), 0, width - 1),
                clamp(int(y1), 0, height - 1),
                clamp(int(x2), 0, width - 1),
                clamp(int(y2), 0, height - 1),
            )
            center = ((ball_box[0] + ball_box[2]) // 2, (ball_box[1] + ball_box[3]) // 2)
            candidates.append((ball_box, center, conf))

    if not candidates:
        return None, None, 0.0

    best = None
    best_score = -float("inf")
    for ball_box, center, conf in candidates:
        score = conf * 170.0
        if prev_center is not None:
            score -= point_dist(center, prev_center) * 0.10
        if wrist_hint is not None:
            wrist_weight = 0.18 if contact_zone else 0.08
            score -= point_dist(center, wrist_hint) * wrist_weight
        score += max(0.0, (height * 0.75 - center[1])) * 0.08
        if score > best_score:
            best_score = score
            best = (ball_box, center, conf)

    return best


def find_non_yolo_seed_frame(frames, frames_data, yolo_model, width, height, peak_reach_idx, side):
    if peak_reach_idx is None:
        return None, None, None, 0.0

    start = max(0, peak_reach_idx - NON_YOLO_TRACK_WINDOW_PAD)
    end = min(len(frames) - 1, peak_reach_idx + NON_YOLO_TRACK_WINDOW_PAD)

    best = None
    best_score = -float("inf")
    prev_center = None

    for i in range(start, end + 1):
        palm_hint = estimate_palm_point(frames_data[i], side)
        ball_box, center, conf = detect_ball_with_yolo(
            yolo_model,
            frames[i],
            width,
            height,
            prev_center=prev_center,
            wrist_hint=palm_hint,
            contact_zone=True,
        )
        if center is None:
            continue

        prev_center = center
        palm_dist = point_dist(center, palm_hint)
        score = conf * 240.0 - palm_dist * 0.20 - abs(i - peak_reach_idx) * 1.0
        if score > best_score:
            best_score = score
            best = (i, center, ball_box, conf)

    if best is None:
        return None, None, None, 0.0

    return best


def track_ball_non_yolo(frames, frames_data, side, seed_idx, seed_center, seed_box):
    if seed_idx is None or seed_center is None:
        return

    template = extract_patch(frames[seed_idx], seed_center, NON_YOLO_TEMPLATE_BOX_SIZE)
    if template is None:
        return
    template_repr = preprocess_ball_template_image(template)

    frames_data[seed_idx]["ball_center"] = seed_center
    frames_data[seed_idx]["ball_box"] = seed_box
    frames_data[seed_idx]["ball_conf"] = 1.0
    frames_data[seed_idx]["ball_source"] = "non_yolo_seed"

    track_start = max(0, seed_idx - NON_YOLO_TRACK_WINDOW_PAD)
    track_end = min(len(frames) - 1, seed_idx + NON_YOLO_TRACK_WINDOW_PAD)

    for direction in (1, -1):
        prev_center = seed_center
        prev_box = seed_box
        if direction == 1:
            indices = range(seed_idx + 1, track_end + 1)
        else:
            indices = range(seed_idx - 1, track_start - 1, -1)

        for i in indices:
            expected_points = [prev_center]
            if prev_box is not None:
                expected_points.append(((prev_box[0] + prev_box[2]) // 2, (prev_box[1] + prev_box[3]) // 2))

            center, ball_box, score = detect_ball_by_template(
                frames[i],
                template_repr,
                expected_points,
                NON_YOLO_TEMPLATE_BOX_SIZE,
                NON_YOLO_SEARCH_RADIUS,
            )
            if center is None:
                continue

            frames_data[i]["ball_center"] = center
            frames_data[i]["ball_box"] = ball_box
            frames_data[i]["ball_conf"] = float(score or 0.0)
            frames_data[i]["ball_source"] = "non_yolo_track"
            prev_center = center
            prev_box = ball_box


def find_contact_frame_non_yolo(frames_data, side, peak_reach_idx):
    if not frames_data or peak_reach_idx is None:
        return None

    start = max(1, peak_reach_idx - MAX_CONTACT_WINDOW_FRAMES)
    end = min(len(frames_data) - 2, peak_reach_idx + MAX_CONTACT_WINDOW_FRAMES)

    norm_dists = [None] * len(frames_data)
    for i in range(start, end + 1):
        d = frames_data[i]
        palm = estimate_palm_point(d, side)
        ball = d.get("ball_center")
        if palm is None or ball is None:
            continue
        norm_dists[i] = point_dist(palm, ball) / max(ball_radius_from_box(d.get("ball_box")), 1.0)

    best_idx = None
    best_score = float("inf")
    for i in range(start, end + 1):
        d_prev = frames_data[i - 1]
        d = frames_data[i]
        d_next = frames_data[i + 1]

        norm_dist = norm_dists[i]
        ball = d.get("ball_center")
        palm = estimate_palm_point(d, side)
        if norm_dist is None or ball is None or palm is None:
            continue

        impact_bonus = 0.0
        ball_prev = d_prev.get("ball_center")
        ball_next = d_next.get("ball_center")
        if ball_prev is not None and ball_next is not None:
            v1 = (ball[0] - ball_prev[0], ball[1] - ball_prev[1])
            v2 = (ball_next[0] - ball[0], ball_next[1] - ball[1])
            speed1 = math.hypot(v1[0], v1[1])
            speed2 = math.hypot(v2[0], v2[1])
            if speed1 > 0.5 and speed2 > 0.5:
                dot = v1[0] * v2[0] + v1[1] * v2[1]
                cos_theta = clamp(dot / (speed1 * speed2), -1.0, 1.0)
                direction_change_deg = math.degrees(math.acos(cos_theta))
                speed_ratio = speed2 / (speed1 + 1e-6)
                if direction_change_deg >= BALL_MIN_DIRECTION_CHANGE_DEG:
                    impact_bonus += direction_change_deg * 0.28
                if speed_ratio >= BALL_MIN_SPEED_RATIO:
                    impact_bonus += (speed_ratio - 1.0) * 22.0

        post_sep = 0.0
        if i + 1 < len(norm_dists) and norm_dists[i + 1] is not None:
            post_sep = max(post_sep, norm_dists[i + 1] - norm_dist)
        if i + 2 < len(norm_dists) and norm_dists[i + 2] is not None:
            post_sep = max(post_sep, (norm_dists[i + 2] - norm_dist) * 0.75)

        separation_bonus = min(18.0, post_sep * 20.0) if post_sep >= 0.16 else -4.0
        local_min_bonus = 18.0 if local_minimum(norm_dists, i) else 0.0
        peak_penalty = abs(i - peak_reach_idx) * 1.5

        score = norm_dist * 22.0 - impact_bonus - local_min_bonus - separation_bonus + peak_penalty
        if best_idx is None or score < best_score or (abs(score - best_score) <= 0.4 and i > best_idx):
            best_score = score
            best_idx = i

    return best_idx


def arm_extension_length(d, side):
    shoulder = d.get(f"{side}_shoulder")
    wrist = d.get(f"{side}_wrist")
    if shoulder is None or wrist is None:
        return 0.0
    return point_dist(shoulder, wrist)


def choose_hitting_side_from_contact_window(frames_data, peak_reach_idx, contact_idx):
    if contact_idx is None:
        return "right"

    start = max(1, min(peak_reach_idx, contact_idx) - 3)
    end = min(len(frames_data) - 2, max(peak_reach_idx, contact_idx) + 3)
    side_scores = {"left": 0.0, "right": 0.0}

    for side in ("left", "right"):
        min_ball_dist = float("inf")
        max_wrist_speed = 0.0
        max_elbow_angle = 0.0
        max_reach = 0.0

        for i in range(start, end + 1):
            d_prev = frames_data[i - 1]
            d = frames_data[i]

            palm = estimate_palm_point(d, side)
            ball = d.get("ball_center")
            wrist = d.get(f"{side}_wrist")
            prev_wrist = d_prev.get(f"{side}_wrist")
            elbow = d.get(f"{side}_elbow")
            shoulder = d.get(f"{side}_shoulder")

            if palm is not None and ball is not None:
                min_ball_dist = min(min_ball_dist, point_dist(palm, ball))

            max_wrist_speed = max(max_wrist_speed, point_speed(prev_wrist, wrist))

            if shoulder is not None and elbow is not None and wrist is not None:
                ang = angle_degrees(shoulder, elbow, wrist)
                if ang is not None:
                    max_elbow_angle = max(max_elbow_angle, ang)

            max_reach = max(max_reach, arm_extension_length(d, side))

        score = 0.0
        if min_ball_dist != float("inf"):
            score += max(0.0, 260.0 - min_ball_dist) * 2.0
        score += max_wrist_speed * 1.8
        score += max_elbow_angle * 1.2
        score += max_reach * 0.8
        if max_elbow_angle < 150:
            score -= 100.0

        side_scores[side] = score

    return "left" if side_scores["left"] > side_scores["right"] else "right"


def contact_frame_score(frames_data, side, peak_reach_idx, idx):
    if idx is None:
        return float("inf")

    d = frames_data[idx]
    palm = estimate_palm_point(d, side)
    ball = d.get("ball_center")
    if palm is None or ball is None:
        return float("inf")

    dist = point_dist(palm, ball)
    radius = ball_radius_from_box(d.get("ball_box"))
    norm_dist = dist / max(radius, 1.0)
    peak_penalty = abs(idx - peak_reach_idx) * 1.2
    return (norm_dist * 10.0) + peak_penalty


def yolo_contact_score(frames, frames_data, yolo_model, width, height, frame_idx, side):
    if frame_idx <= 0 or frame_idx >= len(frames_data) - 1:
        return None

    palm = estimate_palm_point(frames_data[frame_idx], side)
    prev_center = frames_data[frame_idx].get("ball_center")
    ball_box, center, conf = detect_ball_with_yolo(
        yolo_model,
        frames[frame_idx],
        width,
        height,
        prev_center=prev_center,
        wrist_hint=palm,
        contact_zone=True,
    )
    if center is None or palm is None:
        return None

    radius = ball_radius_from_box(ball_box)
    norm_dist = point_dist(center, palm) / max(radius, 1.0)
    return {
        "idx": frame_idx,
        "box": ball_box,
        "center": center,
        "conf": conf,
        "norm_dist": norm_dist,
        "score": conf * 50.0 - norm_dist * 18.0,
    }


def verify_or_adjust_contact_with_yolo(frames, frames_data, yolo_model, width, height, side, contact_idx):
    if contact_idx is None:
        return None

    candidate = yolo_contact_score(frames, frames_data, yolo_model, width, height, contact_idx, side)
    if candidate is not None and candidate["norm_dist"] <= CONTACT_VERIFY_NORM_DIST:
        frames_data[contact_idx]["ball_center"] = candidate["center"]
        frames_data[contact_idx]["ball_box"] = candidate["box"]
        frames_data[contact_idx]["ball_conf"] = candidate["conf"]
        frames_data[contact_idx]["ball_source"] = "yolo_verified"
        return contact_idx

    curr_dist = point_dist(estimate_palm_point(frames_data[contact_idx], side), frames_data[contact_idx].get("ball_center"))
    prev_dist = point_dist(estimate_palm_point(frames_data[contact_idx - 1], side), frames_data[contact_idx - 1].get("ball_center")) if contact_idx > 0 else float("inf")
    next_dist = point_dist(estimate_palm_point(frames_data[contact_idx + 1], side), frames_data[contact_idx + 1].get("ball_center")) if contact_idx + 1 < len(frames_data) else float("inf")

    if next_dist < curr_dist:
        primary_dir = 1
    elif prev_dist < curr_dist:
        primary_dir = -1
    else:
        primary_dir = -1 if prev_dist <= next_dist else 1

    best = candidate
    directions = (primary_dir, -primary_dir)

    for direction in directions:
        for offset in range(1, CONTACT_VERIFICATION_RADIUS + 1):
            idx = contact_idx + direction * offset
            if idx <= 0 or idx >= len(frames_data) - 1:
                break

            result = yolo_contact_score(frames, frames_data, yolo_model, width, height, idx, side)
            if result is None:
                continue

            if best is None or result["score"] > best["score"]:
                best = result

            if result["norm_dist"] <= CONTACT_VERIFY_NORM_DIST:
                frames_data[idx]["ball_center"] = result["center"]
                frames_data[idx]["ball_box"] = result["box"]
                frames_data[idx]["ball_conf"] = result["conf"]
                frames_data[idx]["ball_source"] = "yolo_adjusted"
                return idx

    if best is not None:
        idx = best["idx"]
        frames_data[idx]["ball_center"] = best["center"]
        frames_data[idx]["ball_box"] = best["box"]
        frames_data[idx]["ball_conf"] = best["conf"]
        frames_data[idx]["ball_source"] = "yolo_best_effort"
        return idx

    return contact_idx


def analyze_contact_geometry(frames_data, contact_idx, side):
    """
    Measure hand relative to ball at contact.
    Positive vertical_norm means hand is below the ball.
    """
    if contact_idx is None:
        return None

    d = frames_data[contact_idx]
    wrist = d[f"{side}_wrist"]
    elbow = d[f"{side}_elbow"]
    shoulder = d[f"{side}_shoulder"]
    ball = d["ball_center"]
    box = d["ball_box"]

    if wrist is None or ball is None:
        return None

    ball_radius = 12.0
    if box is not None:
        bw = max(1, box[2] - box[0])
        bh = max(1, box[3] - box[1])
        ball_radius = 0.25 * (bw + bh)

    dx = wrist[0] - ball[0]
    dy = wrist[1] - ball[1]

    elbow_angle = None
    if shoulder and elbow and wrist:
        elbow_angle = angle_degrees(shoulder, elbow, wrist)

    return {
        "dx": dx,
        "dy": dy,
        "vertical_norm": dy / max(ball_radius, 1.0),
        "horizontal_norm": dx / max(ball_radius, 1.0),
        "elbow_angle": elbow_angle,
        "ball_radius": ball_radius,
    }


def rate_timing_advanced(frames_data, contact_idx, peak_reach_idx, side):
    """
    Timing classification based on:
    - frame timing vs peak reachable contact
    - contact height vs ideal height
    - hand-vs-ball geometry
    """
    if contact_idx is None or peak_reach_idx is None:
        return "No Rating", {}

    frame_diff = contact_idx - peak_reach_idx

    contact = frames_data[contact_idx]
    peak = frames_data[peak_reach_idx]

    wrist_key = f"{side}_wrist"
    contact_wrist = contact[wrist_key]
    peak_wrist = peak[wrist_key]

    height_drop = 0.0
    if contact_wrist is not None and peak_wrist is not None:
        # positive means contact lower than best reach
        height_drop = contact_wrist[1] - peak_wrist[1]

    geom = analyze_contact_geometry(frames_data, contact_idx, side)
    reasons = []

    under_ball = geom is not None and geom["vertical_norm"] > UNDER_BALL_THRESHOLD
    low_contact = height_drop > LOW_CONTACT_PX
    very_low_contact = height_drop > VERY_LOW_CONTACT_PX
    early_frame = frame_diff <= EARLY_FRAME_THRESHOLD
    late_frame = frame_diff >= LATE_FRAME_THRESHOLD

    # Early: before peak reach OR too far under the ball
    if early_frame or under_ball:
        label = "Very Early" if frame_diff <= -6 or (under_ball and frame_diff <= -2) else "Early"
        if early_frame:
            reasons.append("contacted before peak reachable height")
        if under_ball:
            reasons.append("hand was below the ball at contact")
        return label, {
            "frame_diff": frame_diff,
            "height_drop": height_drop,
            "geometry": geom,
            "reasons": reasons,
        }

    # Late: after peak reach OR too low at contact
    if late_frame or low_contact:
        label = "Very Late" if frame_diff >= 6 or very_low_contact else "Late"
        if late_frame:
            reasons.append("contacted after peak reachable height")
        if low_contact:
            reasons.append("contact height was below ideal")
        return label, {
            "frame_diff": frame_diff,
            "height_drop": height_drop,
            "geometry": geom,
            "reasons": reasons,
        }

    if abs(frame_diff) <= 1 and height_drop <= 10 and not under_ball:
        reasons.append("contact near peak reachable height")
        return "Perfect", {
            "frame_diff": frame_diff,
            "height_drop": height_drop,
            "geometry": geom,
            "reasons": reasons,
        }

    reasons.append("contact close to ideal window")
    return "Good", {
        "frame_diff": frame_diff,
        "height_drop": height_drop,
        "geometry": geom,
        "reasons": reasons,
    }


def collect_ai_review_frames(frames, peak_reach_idx, contact_idx):
    if not frames:
        return []

    candidate_idxs = [
        peak_reach_idx,
        contact_idx - 2 if contact_idx is not None else None,
        contact_idx - 1 if contact_idx is not None else None,
        contact_idx,
        contact_idx + 1 if contact_idx is not None else None,
        contact_idx + 2 if contact_idx is not None else None,
    ]

    seen = set()
    ordered = []
    for idx in candidate_idxs:
        if idx is None or idx < 0 or idx >= len(frames) or idx in seen:
            continue
        seen.add(idx)
        ordered.append(idx)

    return ordered


def build_ai_timing_prompt(side, rating, timing_info, peak_reach_idx, contact_idx, fps, contact_source):
    frame_diff = timing_info.get("frame_diff") if timing_info else None
    height_drop = timing_info.get("height_drop") if timing_info else None
    geometry = timing_info.get("geometry") if timing_info else None
    reasons = timing_info.get("reasons") if timing_info else None
    timing_ms = (frame_diff / fps) * 1000.0 if frame_diff is not None and fps > 0 else None

    metrics = {
        "hitting_arm": side,
        "cv_timing_rating": rating,
        "peak_reach_frame": peak_reach_idx,
        "contact_frame": contact_idx,
        "frame_diff_from_peak": frame_diff,
        "timing_ms_from_peak": round(timing_ms, 1) if timing_ms is not None else None,
        "contact_height_drop_px": round(height_drop, 1) if height_drop is not None else None,
        "contact_source": contact_source,
        "geometry": geometry,
        "cv_reasons": reasons or [],
    }

    return (
        "You are a volleyball timing coach reviewing a spike contact sequence. "
        "You will receive several frames around peak reach and contact plus computer-vision metrics. "
        "Decide whether the hitter contacted the ball Very Early, Early, Good, Perfect, Late, or Very Late. "
        "Base your answer on the image sequence first, then use the metrics as supporting evidence.\n\n"
        "Return strict JSON with this schema:\n"
        "{"
        "\"timing_label\": string,"
        "\"confidence\": integer,"
        "\"summary\": string,"
        "\"evidence\": [string, string],"
        "\"advice\": [string, string]"
        "}\n\n"
        f"Metrics:\n{json.dumps(metrics, indent=2)}"
    )


def request_ai_timing_review(frames, frames_data, peak_reach_idx, contact_idx, side, rating, timing_info, fps, contact_source):
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None, "Skipped AI review: OPENAI_API_KEY not set."

    review_frame_idxs = collect_ai_review_frames(frames, peak_reach_idx, contact_idx)
    if not review_frame_idxs:
        return None, "Skipped AI review: no frames available for review."

    content = [{
        "type": "input_text",
        "text": build_ai_timing_prompt(side, rating, timing_info, peak_reach_idx, contact_idx, fps, contact_source),
    }]

    for idx in review_frame_idxs:
        frame = frames[idx].copy()
        cv2.putText(
            frame,
            f"Frame {idx}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )
        data_url = frame_to_data_url(frame)
        if data_url is None:
            continue
        content.append({
            "type": "input_text",
            "text": (
                f"This frame is index {idx}. "
                f"{'This is peak reach.' if idx == peak_reach_idx else ''} "
                f"{'This is the current contact frame.' if idx == contact_idx else ''}"
            ).strip(),
        })
        content.append({
            "type": "input_image",
            "image_url": data_url,
        })

    payload = {
        "model": OPENAI_VISION_MODEL,
        "input": [{
            "role": "user",
            "content": content,
        }],
    }

    req = urllib.request.Request(
        OPENAI_RESPONSES_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(req, timeout=OPENAI_REQUEST_TIMEOUT_SEC) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        try:
            detail = exc.read().decode("utf-8")
        except Exception:
            detail = str(exc)
        return None, f"AI review failed: HTTP {exc.code} {detail}"
    except Exception as exc:
        return None, f"AI review failed: {exc}"

    try:
        response_json = json.loads(raw)
    except json.JSONDecodeError:
        return None, "AI review failed: non-JSON response from API."

    output_text = response_json.get("output_text")
    if not output_text:
        return None, "AI review failed: empty model output."

    try:
        parsed = json.loads(output_text)
        return parsed, None
    except json.JSONDecodeError:
        return {"raw_text": output_text}, None


def crop_snapshot(frame, center, size=220):
    if frame is None or center is None:
        return None

    h, w = frame.shape[:2]
    half = size // 2
    cx, cy = center
    x1 = max(0, cx - half)
    y1 = max(0, cy - half)
    x2 = min(w, cx + half)
    y2 = min(h, cy + half)
    crop = frame[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    return crop.copy()


def wrap_text_lines(text, max_chars=34):
    if not text:
        return []

    words = str(text).split()
    lines = []
    current = ""
    for word in words:
        candidate = word if not current else f"{current} {word}"
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


def build_timing_lines(rating, ai_timing_label, frame_diff, fps, height_drop, timing_info):
    lines = [f"CV timing: {rating}"]
    if ai_timing_label:
        lines.append(f"AI timing: {ai_timing_label}")
    if frame_diff is not None:
        timing_ms = (frame_diff / fps) * 1000.0 if fps > 0 else 0.0
        lines.append(f"Offset: {frame_diff:+d} fr ({timing_ms:+.0f} ms)")
    if height_drop is not None:
        lines.append(f"Height drop: {height_drop:+.1f}px")
    if timing_info and timing_info.get("reasons"):
        for reason in timing_info["reasons"][:2]:
            lines.extend(wrap_text_lines(reason, max_chars=30))
    return lines


def build_advice_lines(ai_review, ai_review_error, timing_info):
    if isinstance(ai_review, dict):
        advice = ai_review.get("advice")
        summary = ai_review.get("summary")
        if advice:
            lines = []
            for item in advice[:3]:
                lines.extend(wrap_text_lines(item, max_chars=30))
            return lines
        if summary:
            return wrap_text_lines(summary, max_chars=30)[:4]

    fallback = []
    if timing_info and timing_info.get("reasons"):
        reasons = timing_info["reasons"]
        joined = " ".join(reasons).lower()
        if "before peak" in joined or "under the ball" in joined:
            fallback.extend(wrap_text_lines("Start your swing slightly later and meet the ball higher.", max_chars=30))
        elif "after peak" in joined or "below ideal" in joined:
            fallback.extend(wrap_text_lines("Start your swing earlier and contact at full reach.", max_chars=30))
        else:
            fallback.extend(wrap_text_lines("Repeat the same swing rhythm and meet the ball at peak reach.", max_chars=30))
    elif ai_review_error:
        fallback.extend(wrap_text_lines("AI advice unavailable. Review contact frame and peak reach spacing.", max_chars=30))
    return fallback[:4]


def draw_split_overview_panel(frame, timing_lines, advice_lines):
    h, w = frame.shape[:2]
    panel_w = min(360, max(260, w // 3))
    x1 = w - panel_w - 20
    y1 = 20
    y2 = min(h - 20, 360)
    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (w - 20, y2), (20, 20, 20), -1)
    frame[:] = cv2.addWeighted(overlay, 0.42, frame, 0.58, 0.0)
    cv2.rectangle(frame, (x1, y1), (w - 20, y2), (245, 245, 245), 2)

    cv2.putText(frame, "Overview", (x1 + 16, y1 + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.line(frame, (x1 + 12, y1 + 42), (w - 32, y1 + 42), (180, 180, 180), 1)

    cv2.putText(frame, "Timing", (x1 + 16, y1 + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (120, 240, 255), 2)
    y = y1 + 98
    for line in timing_lines[:5]:
        cv2.putText(frame, f"- {line}", (x1 + 16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        y += 24

    y += 8
    cv2.putText(frame, "Advice", (x1 + 16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (120, 255, 170), 2)
    y += 26
    for line in advice_lines[:5]:
        cv2.putText(frame, f"- {line}", (x1 + 16, y), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        y += 24


def build_full_overview_card(width, height, side, rating, ai_timing_label, frame_diff, height_drop,
                             contact_source, peak_crop, contact_crop, timing_lines, advice_lines):
    card = np.full((height, width, 3), 244, dtype=np.uint8)

    cv2.rectangle(card, (18, 18), (width - 18, height - 18), (25, 25, 25), 2)
    cv2.putText(card, "Spike Timing Overview", (36, 56), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (20, 20, 20), 2)

    cv2.putText(card, f"Arm: {side}", (40, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 35, 35), 2)
    cv2.putText(card, f"CV timing: {rating}", (190, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 35, 35), 2)
    if ai_timing_label:
        cv2.putText(card, f"AI timing: {ai_timing_label}", (400, 102), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (35, 35, 35), 2)
    if frame_diff is not None:
        cv2.putText(card, f"Offset: {frame_diff:+d} fr", (40, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (55, 55, 55), 2)
    if height_drop is not None:
        cv2.putText(card, f"Height drop: {height_drop:+.1f}px", (220, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (55, 55, 55), 2)
    if contact_source:
        cv2.putText(card, f"Contact source: {contact_source}", (460, 136), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (55, 55, 55), 2)

    panel_top = 180
    photo_h = min(240, height - panel_top - 40)
    photo_w = max(180, (width - 120) // 4)
    gap = 20
    x_peak = 40
    x_contact = x_peak + photo_w + gap
    x_timing = x_contact + photo_w + gap
    x_advice = x_timing + photo_w + gap

    sections = [
        (x_peak, "Peak Reach", peak_crop),
        (x_contact, "Contact", contact_crop),
    ]
    for x, title, crop in sections:
        cv2.putText(card, title, (x, panel_top - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2)
        cv2.rectangle(card, (x, panel_top), (x + photo_w, panel_top + photo_h), (255, 255, 255), -1)
        cv2.rectangle(card, (x, panel_top), (x + photo_w, panel_top + photo_h), (30, 30, 30), 2)
        if crop is not None:
            resized = cv2.resize(crop, (photo_w, photo_h))
            card[panel_top:panel_top + photo_h, x:x + photo_w] = resized

    text_sections = [
        (x_timing, "Timing", timing_lines, (120, 240, 255)),
        (x_advice, "Advice", advice_lines, (120, 255, 170)),
    ]
    for x, title, lines, color in text_sections:
        cv2.putText(card, title, (x, panel_top - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (25, 25, 25), 2)
        cv2.rectangle(card, (x, panel_top), (x + photo_w, panel_top + photo_h), (255, 255, 255), -1)
        cv2.rectangle(card, (x, panel_top), (x + photo_w, panel_top + photo_h), (30, 30, 30), 2)
        cv2.line(card, (x + 12, panel_top + 18), (x + photo_w - 12, panel_top + 18), color, 3)
        y = panel_top + 50
        for line in lines[:7]:
            cv2.putText(card, f"- {line}", (x + 12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (35, 35, 35), 2)
            y += 26

    return card


def detect_net_line_candidates(frame):
    height, width = frame.shape[:2]
    roi_top = clamp(int(round(height * NET_SEARCH_TOP_FRAC)), 0, height - 1)
    roi_bottom = clamp(int(round(height * NET_SEARCH_BOTTOM_FRAC)), roi_top + 1, height)
    roi = frame[roi_top:roi_bottom]
    if roi.size == 0:
        return []

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 50, 150)

    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180.0,
        threshold=80,
        minLineLength=max(40, int(round(width * NET_MIN_LINE_WIDTH_FRAC))),
        maxLineGap=20,
    )
    if lines is None:
        return []

    candidates = []
    frame_mid_y = height * 0.5
    frame_half_h = max(height * 0.5, 1.0)

    for raw_line in lines[:, 0, :]:
        x1, y1, x2, y2 = [int(v) for v in raw_line]
        dx = x2 - x1
        dy = y2 - y1
        length = math.hypot(dx, dy)
        if length <= 0:
            continue

        angle_deg = abs(math.degrees(math.atan2(dy, dx)))
        if not (angle_deg <= NET_MAX_LINE_TILT_DEG or angle_deg >= 180.0 - NET_MAX_LINE_TILT_DEG):
            continue

        y1_abs = y1 + roi_top
        y2_abs = y2 + roi_top
        mid_y = 0.5 * (y1_abs + y2_abs)
        center_bias = 1.0 - min(1.0, abs(mid_y - frame_mid_y) / frame_half_h)
        score = length * (0.65 + 0.35 * center_bias)

        candidates.append({
            "y": mid_y,
            "score": score,
            "length": length,
        })

    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[:8]


def choose_consensus_net_y(candidates):
    if not candidates:
        return None, None

    clusters = []
    for cand in sorted(candidates, key=lambda item: item["y"]):
        placed = False
        for cluster in clusters:
            if abs(cand["y"] - cluster["y_mean"]) <= NET_CLUSTER_TOLERANCE_PX:
                cluster["members"].append(cand)
                total_score = sum(m["score"] for m in cluster["members"])
                cluster["score_sum"] = total_score
                cluster["y_mean"] = sum(m["y"] * m["score"] for m in cluster["members"]) / total_score
                placed = True
                break
        if not placed:
            clusters.append({
                "members": [cand],
                "score_sum": cand["score"],
                "y_mean": cand["y"],
            })

    best_cluster = max(
        clusters,
        key=lambda cluster: (cluster["score_sum"], len(cluster["members"])),
    )
    return int(round(best_cluster["y_mean"])), best_cluster


def estimate_net_y_from_frames(frames):
    if not frames:
        return None, {"method": "no_frames"}

    sample_count = min(len(frames), NET_DETECTION_SAMPLE_COUNT)
    sample_idxs = np.linspace(0, len(frames) - 1, sample_count, dtype=int)
    all_candidates = []

    for idx in sample_idxs:
        frame_candidates = detect_net_line_candidates(frames[int(idx)])
        for cand in frame_candidates[:3]:
            all_candidates.append({
                "frame_idx": int(idx),
                "y": cand["y"],
                "score": cand["score"],
                "length": cand["length"],
            })

    net_y, cluster = choose_consensus_net_y(all_candidates)
    if net_y is None:
        fallback_y = int(round(frames[0].shape[0] * NET_Y_FALLBACK_FRACTION))
        return fallback_y, {
            "method": "fallback",
            "sample_count": sample_count,
            "candidate_count": 0,
        }

    return net_y, {
        "method": "detected",
        "sample_count": sample_count,
        "candidate_count": len(all_candidates),
        "support_count": len(cluster["members"]),
        "score_sum": cluster["score_sum"],
    }


def main():
    if not MODEL_PATH.exists():
        print(f"Missing model file: {MODEL_PATH}")
        print("Put pose_landmarker_heavy.task in the same folder as this script.")
        return
    if not YOLO_MODEL_PATH.exists():
        print(f"Missing YOLO model file: {YOLO_MODEL_PATH}")
        print("Put yolo11m.pt in the same folder as this script.")
        return

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"Could not open input video: {INPUT_VIDEO}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 30.0

    frames = []
    frames_data = []

    yolo_model = YOLO(str(YOLO_MODEL_PATH))

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(
            model_asset_path=str(MODEL_PATH),
            delegate=BaseOptions.Delegate.CPU,
        ),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )

    prev_points = {
        "left_shoulder": None,
        "right_shoulder": None,
        "left_elbow": None,
        "right_elbow": None,
        "left_wrist": None,
        "right_wrist": None,
        "nose": None,
    }
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frames.append(frame.copy())

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((frame_idx / fps) * 1000)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            data = {
                "frame_w": width,
                "frame_h": height,
                "nose": None,
                "left_shoulder": None,
                "right_shoulder": None,
                "left_elbow": None,
                "right_elbow": None,
                "left_wrist": None,
                "right_wrist": None,
                "shoulder_mid": None,
                "ball_center": None,
                "ball_box": None,
                "ball_conf": 0.0,
                "ball_source": None,
            }

            if result.pose_landmarks and len(result.pose_landmarks) > 0:
                pose = result.pose_landmarks[0]

                idx_map = {
                    "nose": NOSE,
                    "left_shoulder": LEFT_SHOULDER,
                    "right_shoulder": RIGHT_SHOULDER,
                    "left_elbow": LEFT_ELBOW,
                    "right_elbow": RIGHT_ELBOW,
                    "left_wrist": LEFT_WRIST,
                    "right_wrist": RIGHT_WRIST,
                }

                for name, idx in idx_map.items():
                    if idx < len(pose):
                        p = pt_from_landmark(pose[idx], width, height)
                        p = (clamp(p[0], 0, width - 1), clamp(p[1], 0, height - 1))
                        p = smooth_point(prev_points[name], p, SMOOTHING_ALPHA)
                        prev_points[name] = p
                        data[name] = p

                if data["left_shoulder"] and data["right_shoulder"]:
                    sx = (data["left_shoulder"][0] + data["right_shoulder"][0]) // 2
                    sy = (data["left_shoulder"][1] + data["right_shoulder"][1]) // 2
                    data["shoulder_mid"] = (sx, sy)

            frames_data.append(data)
            frame_idx += 1

    cap.release()

    if not frames:
        print("No frames found.")
        return

    net_y, net_detection = estimate_net_y_from_frames(frames)

    # Keep old apex only as reference
    apex_idx = find_apex_frame(frames_data)

    side = choose_hitting_side_pose_only(frames_data)
    peak_reach_idx = find_peak_reach_frame(frames_data, side)
    seed_idx, seed_center, seed_box, _seed_conf = find_non_yolo_seed_frame(
        frames,
        frames_data,
        yolo_model,
        width,
        height,
        peak_reach_idx,
        side,
    )
    if seed_idx is not None:
        track_ball_non_yolo(frames, frames_data, side, seed_idx, seed_center, seed_box)

    contact_left = find_contact_frame_non_yolo(frames_data, "left", peak_reach_idx)
    contact_right = find_contact_frame_non_yolo(frames_data, "right", peak_reach_idx)
    score_left = contact_frame_score(frames_data, "left", peak_reach_idx, contact_left)
    score_right = contact_frame_score(frames_data, "right", peak_reach_idx, contact_right)

    rough_side = "left" if score_left < score_right else "right"
    rough_contact_idx = contact_left if rough_side == "left" else contact_right
    side = choose_hitting_side_from_contact_window(frames_data, peak_reach_idx, rough_contact_idx)
    peak_reach_idx = find_peak_reach_frame(frames_data, side)

    contact_idx = find_contact_frame_non_yolo(frames_data, side, peak_reach_idx)
    if contact_idx is None:
        contact_idx = rough_contact_idx if rough_contact_idx is not None else peak_reach_idx
    contact_idx = verify_or_adjust_contact_with_yolo(
        frames,
        frames_data,
        yolo_model,
        width,
        height,
        side,
        contact_idx,
    )

    rating, timing_info = rate_timing_advanced(
        frames_data,
        contact_idx,
        peak_reach_idx,
        side,
    )

    frame_diff = timing_info.get("frame_diff") if timing_info else None
    height_drop = timing_info.get("height_drop") if timing_info else None
    contact_source = (
        frames_data[contact_idx].get("ball_source")
        if contact_idx is not None and 0 <= contact_idx < len(frames_data)
        else None
    )
    ai_review, ai_review_error = request_ai_timing_review(
        frames,
        frames_data,
        peak_reach_idx,
        contact_idx,
        side,
        rating,
        timing_info,
        fps,
        contact_source,
    )
    ai_timing_label = ai_review.get("timing_label") if isinstance(ai_review, dict) else None
    ai_summary = ai_review.get("summary") if isinstance(ai_review, dict) else None
    if ai_timing_label is None and isinstance(ai_review, dict) and ai_review.get("raw_text"):
        ai_summary = ai_review["raw_text"]
    timing_lines = build_timing_lines(rating, ai_timing_label, frame_diff, fps, height_drop, timing_info)
    advice_lines = build_advice_lines(ai_review, ai_review_error, timing_info)
    peak_snapshot = None
    contact_snapshot = None

    out = cv2.VideoWriter(
        OUTPUT_VIDEO,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    arm_color = (0, 255, 255)
    apex_color = (255, 0, 255)
    peak_reach_color = (255, 255, 0)
    contact_color = (0, 255, 0)
    ball_color = (255, 0, 0)
    net_line_color = (0, 255, 0)
    net_y = clamp(net_y if net_y is not None else int(round(height * NET_Y_FALLBACK_FRACTION)), 0, height - 1)

    for i, frame in enumerate(frames):
        d = frames_data[i]

        cv2.line(frame, (0, net_y), (width - 1, net_y), net_line_color, 3)
        cv2.putText(
            frame,
            "Net",
            (20, max(30, net_y - 12)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            net_line_color,
            2,
        )

        # draw joints
        for key in [
            "left_shoulder", "right_shoulder",
            "left_elbow", "right_elbow",
            "left_wrist", "right_wrist"
        ]:
            if d[key] is not None:
                cv2.circle(frame, d[key], 5, (255, 255, 255), -1)

        # draw both arms
        for a, b in [
            ("left_shoulder", "left_elbow"),
            ("left_elbow", "left_wrist"),
            ("right_shoulder", "right_elbow"),
            ("right_elbow", "right_wrist"),
        ]:
            if d[a] is not None and d[b] is not None:
                cv2.line(frame, d[a], d[b], arm_color, 2)

        # display jump apex
        if apex_idx is not None and i == apex_idx and d["shoulder_mid"] is not None:
            cv2.circle(frame, d["shoulder_mid"], 8, apex_color, -1)
            cv2.putText(
                frame,
                "Jump Apex",
                (d["shoulder_mid"][0] + 10, d["shoulder_mid"][1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                apex_color,
                2,
            )

        # display peak reach
        if peak_reach_idx is not None and i == peak_reach_idx:
            pw = d[f"{side}_wrist"]
            if pw is not None:
                cv2.circle(frame, pw, 10, peak_reach_color, -1)
                peak_snapshot = crop_snapshot(frame, pw, size=220)
                cv2.putText(
                    frame,
                    "Peak Reach",
                    (pw[0] + 10, pw[1] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    peak_reach_color,
                    2,
                )

        # draw detected ball
        if d["ball_box"] is not None:
            x1, y1, x2, y2 = d["ball_box"]
            cv2.rectangle(frame, (x1, y1), (x2, y2), ball_color, 2)
        if d["ball_center"] is not None:
            cv2.circle(frame, d["ball_center"], 5, ball_color, -1)

        # mark contact
        if contact_idx is not None and i == contact_idx and d["ball_center"] is not None:
            cv2.circle(frame, d["ball_center"], 10, contact_color, -1)
            contact_snapshot = crop_snapshot(frame, d["ball_center"], size=220)
            cv2.putText(
                frame,
                "Ball Contact",
                (d["ball_center"][0] + 10, d["ball_center"][1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                contact_color,
                2,
            )

        # HUD
        cv2.putText(
            frame,
            f"Hitting arm: {side}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2,
        )

        cv2.putText(
            frame,
            f"Timing: {rating}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 0) if rating in ("Perfect", "Good") else (0, 165, 255),
            3,
        )

        draw_split_overview_panel(frame, timing_lines, advice_lines)

        out.write(frame)

    summary_card = build_full_overview_card(
        width,
        height,
        side,
        rating,
        ai_timing_label,
        frame_diff,
        height_drop,
        contact_source,
        peak_snapshot,
        contact_snapshot,
        timing_lines,
        advice_lines,
    )
    hold_frames = max(1, int(round(fps * 2.0)))
    for _ in range(hold_frames):
        out.write(summary_card.copy())

    out.release()

    print(f"Output saved to: {OUTPUT_VIDEO}")
    print(f"Hitting arm: {side}")
    print(f"Jump apex frame: {apex_idx}")
    print(f"Peak reach frame: {peak_reach_idx}")
    print(f"Ball contact frame: {contact_idx}")
    if contact_source is not None:
        print(f"Contact source: {contact_source}")
    print(f"Timing rating: {rating}")
    print(f"Net line y: {net_y} ({net_detection.get('method', 'unknown')})")
    if ai_timing_label is not None:
        print(f"AI timing: {ai_timing_label}")
    if ai_summary:
        print(f"AI summary: {ai_summary}")
    if ai_review_error is not None:
        print(ai_review_error)
    if isinstance(ai_review, dict):
        evidence = ai_review.get("evidence")
        advice = ai_review.get("advice")
        if evidence:
            print("AI evidence:")
            for item in evidence:
                print(f" - {item}")
        if advice:
            print("AI advice:")
            for item in advice:
                print(f" - {item}")

    if frame_diff is not None:
        print(f"Offset from peak reach: {frame_diff:+d} frames ({(frame_diff / fps) * 1000.0:+.0f} ms)")
    if height_drop is not None:
        print(f"Contact height drop: {height_drop:+.1f}px")
    if timing_info and timing_info.get("reasons"):
        print("Reasons:")
        for reason in timing_info["reasons"]:
            print(f" - {reason}")


if __name__ == "__main__":
    main()
