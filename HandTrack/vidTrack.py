import cv2
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python import BaseOptions

MODEL_PATH = Path(__file__).resolve().parent / "holistic_landmarker.task"
INPUT_VIDEO = "input.mov"
OUTPUT_VIDEO = "output_head_tracking.mp4"

NOSE_IDX = 0
SMOOTHING_ALPHA = 0.2


def clamp_point(x, y, width, height):
    x = max(0, min(width - 1, x))
    y = max(0, min(height - 1, y))
    return x, y


def main():
    if not MODEL_PATH.exists():
        print(f"Missing model file: {MODEL_PATH}")
        print("Put holistic_landmarker.task in the same folder as this script.")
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

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (width, height))

    options = vision.HolisticLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=vision.RunningMode.VIDEO,
    )

    path_points = []
    smoothed_x = None
    smoothed_y = None

    with vision.HolisticLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            timestamp_ms = int((frame_idx / fps) * 1000)
            result = landmarker.detect_for_video(mp_image, timestamp_ms)

            if result.pose_landmarks:
                pose = result.pose_landmarks

                if len(pose) > NOSE_IDX:
                    nose = pose[NOSE_IDX]

                    raw_x = int(nose.x * width)
                    raw_y = int(nose.y * height)
                    raw_x, raw_y = clamp_point(raw_x, raw_y, width, height)

                    if smoothed_x is None or smoothed_y is None:
                        smoothed_x, smoothed_y = raw_x, raw_y
                    else:
                        smoothed_x = int(
                            SMOOTHING_ALPHA * raw_x + (1 - SMOOTHING_ALPHA) * smoothed_x
                        )
                        smoothed_y = int(
                            SMOOTHING_ALPHA * raw_y + (1 - SMOOTHING_ALPHA) * smoothed_y
                        )

                    path_points.append((smoothed_x, smoothed_y))

                    cv2.circle(frame, (smoothed_x, smoothed_y), 6, (0, 255, 0), -1)
                    cv2.putText(
                        frame,
                        "Head",
                        (smoothed_x + 8, smoothed_y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                    )

            for i in range(1, len(path_points)):
                cv2.line(frame, path_points[i - 1], path_points[i], (0, 0, 255), 3)

            out.write(frame)
            frame_idx += 1

        cap.release()
        out.release()

    print(f"Done. Saved output to: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()