import cv2
import os
from pathlib import Path

os.environ.setdefault("MEDIAPIPE_DISABLE_GPU", "1")

import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

"""
hitter_pose_tracker_single.py

Tracks pose for one automatically detected hitter.
Pipeline:
1) MediaPipe finds the main hitter in frame 0
2) CSRT tracks that hitter ROI through the clip
3) MediaPipe pose runs only inside the tracked ROI
"""

MODEL_PATH = Path(__file__).resolve().parent / "pose_landmarker_heavy.task"
INPUT_VIDEO = "formatt.mov"
OUTPUT_VIDEO = "hitter_pose_output.mp4"

LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24
LEFT_KNEE = 25
RIGHT_KNEE = 26
LEFT_ANKLE = 27
RIGHT_ANKLE = 28

INIT_BOX_W = 180
INIT_BOX_H = 300
POSE_SMOOTHING_ALPHA = 0.35
ROI_SMOOTHING_ALPHA = 0.45
FALLBACK_EXPAND_X = 70
FALLBACK_EXPAND_Y = 90

def clamp(v, lo, hi):
    return max(lo, min(hi, v))

def smooth_point(prev, curr, alpha):
    if curr is None:
        return prev
    if prev is None:
        return curr
    x = int(alpha * curr[0] + (1 - alpha) * prev[0])
    y = int(alpha * curr[1] + (1 - alpha) * prev[1])
    return x, y

def create_tracker():
    return cv2.TrackerCSRT_create()

def scale_landmark_to_frame(lm, roi_box, frame_w, frame_h):
    x, y, w, h = roi_box
    px = int(x + lm.x * w)
    py = int(y + lm.y * h)
    return (clamp(px, 0, frame_w - 1), clamp(py, 0, frame_h - 1))

def draw_skeleton(frame, pts):
    pairs = [
        ("left_shoulder", "right_shoulder"),
        ("left_shoulder", "left_elbow"),
        ("left_elbow", "left_wrist"),
        ("right_shoulder", "right_elbow"),
        ("right_elbow", "right_wrist"),
        ("left_shoulder", "left_hip"),
        ("right_shoulder", "right_hip"),
        ("left_hip", "right_hip"),
        ("left_hip", "left_knee"),
        ("left_knee", "left_ankle"),
        ("right_hip", "right_knee"),
        ("right_knee", "right_ankle"),
    ]
    for a, b in pairs:
        if pts.get(a) is not None and pts.get(b) is not None:
            cv2.line(frame, pts[a], pts[b], (0, 220, 255), 2)
    for _, pt in pts.items():
        if pt is not None:
            cv2.circle(frame, pt, 4, (255, 255, 255), -1)


def copy_points(pts):
    return {k: v for k, v in pts.items()}


def smooth_box(prev_box, curr_box, alpha):
    if curr_box is None:
        return prev_box
    if prev_box is None:
        return curr_box
    px, py, pw, ph = prev_box
    cx, cy, cw, ch = curr_box
    x = int(alpha * cx + (1 - alpha) * px)
    y = int(alpha * cy + (1 - alpha) * py)
    w = int(alpha * cw + (1 - alpha) * pw)
    h = int(alpha * ch + (1 - alpha) * ph)
    return x, y, w, h


def normalize_box(box, frame_w, frame_h):
    if box is None:
        return None
    x, y, w, h = box
    x = clamp(int(x), 0, frame_w - 1)
    y = clamp(int(y), 0, frame_h - 1)
    w = clamp(int(w), 1, frame_w - x)
    h = clamp(int(h), 1, frame_h - y)
    return x, y, w, h


def expand_box(box, frame_w, frame_h, pad_x, pad_y):
    if box is None:
        return None
    x, y, w, h = box
    x1 = clamp(x - pad_x, 0, frame_w - 1)
    y1 = clamp(y - pad_y, 0, frame_h - 1)
    x2 = clamp(x + w + pad_x, 0, frame_w - 1)
    y2 = clamp(y + h + pad_y, 0, frame_h - 1)
    return normalize_box((x1, y1, max(1, x2 - x1), max(1, y2 - y1)), frame_w, frame_h)


def build_roi_from_pose(pose, frame_w, frame_h, pad_x=40, pad_y=40):
    xs = []
    ys = []
    for lm in pose:
        px = int(lm.x * frame_w)
        py = int(lm.y * frame_h)
        if 0 <= px < frame_w and 0 <= py < frame_h:
            xs.append(px)
            ys.append(py)

    if not xs or not ys:
        return None

    x1 = clamp(min(xs) - pad_x, 0, frame_w - 1)
    y1 = clamp(min(ys) - pad_y, 0, frame_h - 1)
    x2 = clamp(max(xs) + pad_x, 0, frame_w - 1)
    y2 = clamp(max(ys) + pad_y, 0, frame_h - 1)
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    return (x1, y1, w, h)


def build_roi_from_points(pts, frame_w, frame_h, pad_x=40, pad_y=40):
    valid = [pt for pt in pts.values() if pt is not None]
    if not valid:
        return None
    xs = [pt[0] for pt in valid]
    ys = [pt[1] for pt in valid]
    x1 = clamp(min(xs) - pad_x, 0, frame_w - 1)
    y1 = clamp(min(ys) - pad_y, 0, frame_h - 1)
    x2 = clamp(max(xs) + pad_x, 0, frame_w - 1)
    y2 = clamp(max(ys) + pad_y, 0, frame_h - 1)
    w = max(1, x2 - x1)
    h = max(1, y2 - y1)
    if w < INIT_BOX_W:
        x1 = clamp(x1 - (INIT_BOX_W - w) // 2, 0, frame_w - 1)
        w = min(INIT_BOX_W, frame_w - x1)
    if h < INIT_BOX_H:
        y1 = clamp(y1 - (INIT_BOX_H - h) // 2, 0, frame_h - 1)
        h = min(INIT_BOX_H, frame_h - y1)
    return normalize_box((x1, y1, w, h), frame_w, frame_h)


def choose_main_pose(poses, frame_w, frame_h):
    best_pose = None
    best_score = -float("inf")

    for pose in poses:
        roi = build_roi_from_pose(pose, frame_w, frame_h, pad_x=0, pad_y=0)
        if roi is None:
            continue
        x, y, w, h = roi
        area_score = w * h
        center_x = x + w / 2.0
        center_bias = abs(center_x - frame_w / 2.0)
        score = area_score - center_bias * 120.0
        if score > best_score:
            best_score = score
            best_pose = pose

    return best_pose

def main():
    if not MODEL_PATH.exists():
        print(f"Missing model file: {MODEL_PATH}")
        return

    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"Could not open {INPUT_VIDEO}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()

    if not frames:
        print("No frames found.")
        return

    options = vision.PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH), delegate=BaseOptions.Delegate.CPU),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=3,
    )

    prev_pts = {
        "left_shoulder": None, "right_shoulder": None,
        "left_elbow": None, "right_elbow": None,
        "left_wrist": None, "right_wrist": None,
        "left_hip": None, "right_hip": None,
        "left_knee": None, "right_knee": None,
        "left_ankle": None, "right_ankle": None,
    }

    out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        first_rgb = cv2.cvtColor(frames[0], cv2.COLOR_BGR2RGB)
        first_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=first_rgb)
        init_result = landmarker.detect_for_video(first_image, 0)
        if not init_result.pose_landmarks:
            print("Could not automatically detect a hitter in frame 0.")
            out.release()
            return

        main_pose = choose_main_pose(init_result.pose_landmarks, width, height)
        if main_pose is None:
            print("Could not choose a hitter pose from frame 0.")
            out.release()
            return

        init_box = build_roi_from_pose(main_pose, width, height)
        if init_box is None:
            print("Could not build a hitter box from the detected pose.")
            out.release()
            return

        x1, y1, w, h = init_box
        if w < INIT_BOX_W:
            x1 = clamp(x1 - (INIT_BOX_W - w) // 2, 0, width - 1)
            w = min(INIT_BOX_W, width - x1)
        if h < INIT_BOX_H:
            y1 = clamp(y1 - (INIT_BOX_H - h) // 2, 0, height - 1)
            h = min(INIT_BOX_H, height - y1)
        init_box = (x1, y1, w, h)

        tracker = create_tracker()
        tracker.init(frames[0], init_box)
        last_good_roi_box = init_box

        for i, frame in enumerate(frames):
            ok, box = tracker.update(frame)
            vis = frame.copy()

            if ok:
                roi_box = normalize_box(box, width, height)
            else:
                roi_box = expand_box(last_good_roi_box, width, height, FALLBACK_EXPAND_X, FALLBACK_EXPAND_Y)

            if roi_box is None:
                draw_skeleton(vis, prev_pts)
                cv2.putText(vis, "Hitter lost", (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                out.write(vis)
                continue

            x, y, w, h = roi_box
            crop = frame[y:y+h, x:x+w]
            if crop.size == 0:
                cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 180, 255), 2)
                draw_skeleton(vis, prev_pts)
                out.write(vis)
                continue

            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int(((i + 1) / fps) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            pts = copy_points(prev_pts)
            has_fresh_pose = False
            if result.pose_landmarks and len(result.pose_landmarks) > 0:
                pose = result.pose_landmarks[0]
                idx_map = {
                    "left_shoulder": LEFT_SHOULDER,
                    "right_shoulder": RIGHT_SHOULDER,
                    "left_elbow": LEFT_ELBOW,
                    "right_elbow": RIGHT_ELBOW,
                    "left_wrist": LEFT_WRIST,
                    "right_wrist": RIGHT_WRIST,
                    "left_hip": LEFT_HIP,
                    "right_hip": RIGHT_HIP,
                    "left_knee": LEFT_KNEE,
                    "right_knee": RIGHT_KNEE,
                    "left_ankle": LEFT_ANKLE,
                    "right_ankle": RIGHT_ANKLE,
                }

                for name, idx in idx_map.items():
                    if idx < len(pose):
                        pt = scale_landmark_to_frame(pose[idx], roi_box, width, height)
                        pt = smooth_point(prev_pts[name], pt, POSE_SMOOTHING_ALPHA)
                        prev_pts[name] = pt
                        pts[name] = pt
                        has_fresh_pose = True

            if has_fresh_pose:
                pose_box = build_roi_from_points(pts, width, height, pad_x=45, pad_y=55)
                pose_box = smooth_box(last_good_roi_box, pose_box, ROI_SMOOTHING_ALPHA)
                pose_box = normalize_box(pose_box, width, height)
                if pose_box is not None:
                    last_good_roi_box = pose_box
                    tracker = create_tracker()
                    tracker.init(frame, pose_box)
                    x, y, w, h = pose_box
                    roi_box = pose_box
            elif roi_box is not None:
                last_good_roi_box = roi_box

            box_color = (0, 255, 0) if has_fresh_pose else (0, 180, 255)
            label = "Pose-anchored follow" if has_fresh_pose else "Using last known pose"
            cv2.rectangle(vis, (x, y), (x + w, y + h), box_color, 2)
            draw_skeleton(vis, pts)
            cv2.putText(vis, label, (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            out.write(vis)

    out.release()
    print(f"Saved: {OUTPUT_VIDEO}")

if __name__ == "__main__":
    main()
