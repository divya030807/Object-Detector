"""Run pretrained object detection on a live webcam."""

import argparse
import json
import math
from typing import Any


def _detections(result: Any) -> list[dict[str, object]]:
    detections = []
    boxes = result.boxes
    if boxes is not None:
        for box in boxes:
            class_id = int(box.cls.item())
            detections.append(
                {
                    "class_id": class_id,
                    "label": result.names[class_id],
                    "confidence": float(box.conf.item()),
                    "bbox_xyxy": box.xyxy[0].tolist(),
                }
            )
    return detections


def _print_frame(result: Any, source: str, frame: int) -> None:
    print(
        json.dumps(
            {
                "source": source,
                "frame": frame,
                "detections": _detections(result),
            }
        ),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "camera",
        nargs="?",
        type=int,
        default=0,
        help="webcam index (default: 0)",
    )
    parser.add_argument("--model", default="yolo11n.pt", help="model weights")
    parser.add_argument("--conf", type=float, default=0.25, help="confidence threshold")
    args = parser.parse_args()

    if args.camera < 0:
        parser.error("camera index must be zero or greater")
    if not math.isfinite(args.conf) or not 0 < args.conf <= 1:
        parser.error("--conf must be greater than 0 and at most 1")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Ultralytics is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    model = YOLO(args.model)

    try:
        import cv2
    except ImportError as exc:
        raise SystemExit(
            "OpenCV is not installed. Run: python -m pip install -r requirements.txt"
        ) from exc

    capture = cv2.VideoCapture(args.camera)
    if not capture.isOpened():
        capture.release()
        raise SystemExit(f"Could not open webcam {args.camera}")

    source_name = f"webcam:{args.camera}"
    frame_number = 0
    window_name = "Object detection - press q or Esc to quit"
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(
            window_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
        )
        print("Live detections are shown full-screen. Press q or Esc to quit.")
        while True:
            success, frame = capture.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)

            frame_number += 1
            result = model.predict(
                source=frame,
                conf=args.conf,
                verbose=False,
            )[0]
            _print_frame(result, source_name, frame_number)
            cv2.imshow(window_name, result.plot())
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    if frame_number == 0:
        raise SystemExit(f"No frames could be read from webcam {args.camera}")


if __name__ == "__main__":
    main()
