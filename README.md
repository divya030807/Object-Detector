# Simple Object Detection

This Python project uses a pretrained YOLO model to recognize common objects
in a live, mirrored webcam feed. It displays detections with their labels,
confidence scores, and bounding boxes. It only uses a webcam; image and video
files are not supported. No model training or custom dataset is required.

## Setup

Open this folder in VS Code, then open **Terminal → New Terminal**. In
PowerShell, run:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If `.venv` does not exist yet, create it first:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run live webcam detection

From the project folder, run:

```powershell
python quick_detect.py
```

The webcam opens full-screen with detections drawn on the mirrored live feed.
Press **q** or **Esc** in the window to stop. Detected labels, confidence
scores, and bounding boxes are also printed in the terminal.

```powershell
python quick_detect.py --conf 0.4
```

The default webcam is camera `0`; select another camera with a numeric index,
such as `python quick_detect.py 1`. The model recognizes the 80 object
categories it was trained on and may not identify objects outside those
categories. For a potentially more accurate model, try `--model yolo11s.pt`;
it may run slower than the default `yolo11n.pt`.
