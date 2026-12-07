# Autonomous Driver Drowsiness & Distraction Detection System

Real-time computer vision and deep learning system for monitoring driver alertness using **OpenCV**, **MediaPipe Face Mesh**, **3D PnP Head Pose Estimation**, and a trained **PyTorch ResNet18** eye-state classifier.

## Features
- **Eye Closure & PERCLOS Tracking**: Computes Eye Aspect Ratio (EAR) from MediaPipe Face Mesh landmarks and tracks consecutive closed-eye frames, closure duration, and rolling 60-second PERCLOS.
- **Yawning Frequency Detection**: Computes Mouth Aspect Ratio (MAR), detects sustained yawns, and counts yawns inside a rolling 60-second window.
- **3D Head Posture & Distraction Detection**: Solves 3D head pose (`pitch`, `yaw`, `roll`) via `cv2.solvePnP` to detect **looking away** (yaw / upward pitch) and **nodding off** (downward pitch).
- **Pretrained ResNet18 Eye-State Classifier + EAR Fusion**: Automatically loads `weights/resnet18_eye.pth` on startup, crops padded square eye ROIs from MediaPipe Face Mesh contours, and fuses ResNet18 closed-eye probabilities with EAR (gracefully falling back to landmark-only detection if weights are removed).
- **Real-Time HUD & Non-Blocking Audio Alarm**: Renders facial landmark overlays, 3D gaze axes, live EAR/MAR/angles/PERCLOS/yawn count/FPS, status badge (`ALERT` / `DISTRACTED` / `DROWSY`), flashing border warning, and a background-thread WAV alarm.

## Trained ResNet18 Eye Classifier Performance
Trained via ImageNet transfer learning (`layer3`, `layer4`, and classification head fine-tuned with AdamW + CosineAnnealingLR) on a balanced, face-level stratified split of `MichalMlodawski/closed-open-eyes` (**4,779** padded square eye ROI crops: 3,346 train / 719 val / 714 test; zero face leakage across splits).

| Metric | Validation (n=719) | Held-Out Test (n=714) |
| --- | ---: | ---: |
| **Accuracy** | **99.58%** | **99.30%** |
| **Precision (`closed`)** | 100.00% | 99.16% |
| **Recall (`closed`)** | 99.16% | 99.44% |
| **F1 Score (`closed`)** | 99.58% | 99.30% |

- **Test Confusion Matrix** (`rows=true [closed, open]`, `cols=pred [closed, open]`): `[[353, 2], [3, 356]]`
- **Artifacts**:
  - Model checkpoint: `weights/resnet18_eye.pth`
  - Evaluation JSON: `outputs/eval_metrics.json`
  - Confusion matrix plot: `outputs/confusion_matrix.png`

## Architecture
```text
driver-drowsiness-detection/
├── config.py                  # Centralized thresholds, landmark indices, camera & model settings
├── main.py                    # DriverMonitoringPipeline, CLI, live loop & headless dry-run
├── train_cnn.py               # HF dataset downloader, eye ROI preparer, ResNet18 trainer & evaluator
├── weights/
│   └── resnet18_eye.pth       # Trained ResNet18 eye-state classifier checkpoint
├── outputs/
│   ├── eval_metrics.json      # Validation/test metrics and training history
│   ├── confusion_matrix.png   # Held-out test confusion matrix plot
│   └── sample_test_eyes/      # Held-out test eye crops for automated verification
├── core/
│   ├── landmarks.py           # MediaPipe Face Mesh wrapper & padded eye ROI cropper
│   ├── metrics.py             # EAR, MAR, PERCLOSTracker, YawnTracker, cv2.solvePnP head pose
│   ├── state_machine.py       # Alert state machine & ResNet18 + EAR score fusion
│   ├── audio_alert.py         # Cross-platform WAV generator & non-blocking background player
│   └── hud.py                 # OpenCV HUD dashboard, landmark overlays & alert border
├── models/
│   └── eye_classifier.py      # EyeStateResNet (ResNet18) & EyeClassifierWrapper
└── tests/                     # Pytest suite verifying geometry, pose, state machine, CNN & pipeline
```

## Quick Start

### 1. Clone & Install Dependencies (Python 3.10–3.12)
```powershell
git clone https://github.com/Narayan736/driver-drowsiness-detection.git
cd driver-drowsiness-detection
python -m venv .venv
.\.venv\Scripts\pip.exe install -r requirements.txt
```

### 2. Run the Live Webcam Demo (ResNet18 + EAR Fusion Enabled Automatically)
```powershell
.\.venv\Scripts\python.exe main.py
```
Controls while running:
- `c`: Switch between connected webcams
- `r`: Reset PERCLOS, yawn count, and timers
- `q` or `ESC`: Quit

Optional flags:
- `--source <index_or_video_path>`: Choose webcam index (default `0`) or a video file
- `--weights <path>`: Specify custom ResNet18 eye weights (default `weights/resnet18_eye.pth`)
- `--no-audio`: Mute warning alarm
- `--headless`: Run without an OpenCV window

### Retrain the ResNet18 Eye Classifier
Auto-detects CUDA, Apple MPS, or CPU, downloads `MichalMlodawski/closed-open-eyes` (no login required), trains, evaluates, and saves `weights/resnet18_eye.pth` plus `outputs/`:
```powershell
.\.venv\Scripts\python.exe train_cnn.py
```

## Verification & Testing
Run the full automated test suite (including checkpoint verification on sample test eye images) and headless dry-run:
```powershell
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe main.py --dry-run
```
