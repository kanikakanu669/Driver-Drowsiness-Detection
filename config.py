"""Centralized configuration for the Autonomous Driver Drowsiness & Distraction Detection System."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


BASE_DIR = Path(__file__).resolve().parent
WEIGHTS_DIR = BASE_DIR / "weights"
OUTPUTS_DIR = BASE_DIR / "outputs"
DEFAULT_EYE_WEIGHTS_PATH = WEIGHTS_DIR / "resnet18_eye.pth"
DEFAULT_ALARM_WAV_PATH = BASE_DIR / "assets" / "alarm.wav"


# ---------------------------------------------------------------------------
# MediaPipe Face Mesh Landmark Indices (468 / 478 topology)
# ---------------------------------------------------------------------------
# 6-point eye landmark ordering for EAR: [p1(outer/left), p2(upper1), p3(upper2), p4(inner/right), p5(lower2), p6(lower1)]
LEFT_EYE_EAR_INDICES: Tuple[int, ...] = (33, 160, 158, 133, 153, 144)
RIGHT_EYE_EAR_INDICES: Tuple[int, ...] = (362, 385, 387, 263, 373, 380)

# Full eye contours for ROI cropping & HUD visualization
LEFT_EYE_CONTOUR_INDICES: Tuple[int, ...] = (
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246
)
RIGHT_EYE_CONTOUR_INDICES: Tuple[int, ...] = (
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398
)

# 8-point inner mouth landmarks for MAR:
# horizontal: (78, 308); vertical pairs: (81, 178), (13, 14), (311, 402)
MOUTH_MAR_INDICES: Tuple[int, ...] = (78, 81, 13, 311, 308, 402, 14, 178)

# Outer mouth contour for HUD visualization
MOUTH_CONTOUR_INDICES: Tuple[int, ...] = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
)

# 6-point canonical landmarks for 3D Head Pose via cv2.solvePnP
# Order: Nose tip, Chin, Left eye outer corner, Right eye outer corner, Left mouth corner, Right mouth corner
HEAD_POSE_LANDMARK_INDICES: Tuple[int, ...] = (1, 152, 33, 263, 61, 291)

# Canonical 3D face model points in millimeters (OpenCV camera coordinates: +X right, +Y down, +Z forward)
HEAD_POSE_3D_MODEL_POINTS: Tuple[Tuple[float, float, float], ...] = (
    (0.0, 0.0, 0.0),         # Nose tip
    (0.0, 63.6, 12.5),       # Chin
    (-43.3, -32.7, 26.0),    # Left eye outer corner
    (43.3, -32.7, 26.0),     # Right eye outer corner
    (-28.9, 28.9, 24.1),     # Left mouth corner
    (28.9, 28.9, 24.1),      # Right mouth corner
)


@dataclass
class CameraConfig:
    """Video capture and frame preprocessing settings."""

    source: int | str = 0
    width: int = 1280
    height: int = 720
    fps: int = 30
    mirror_frame: bool = True


@dataclass
class FaceMeshConfig:
    """MediaPipe Face Mesh detector settings."""

    max_num_faces: int = 1
    refine_landmarks: bool = True
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5


@dataclass
class ThresholdConfig:
    """Thresholds and timing windows for drowsiness and distraction detection."""

    # Eye closure (EAR & PERCLOS)
    ear_threshold: float = 0.23
    ear_closed_ref: float = 0.16
    ear_open_ref: float = 0.30
    eye_closed_consec_frames: int = 15
    eye_closed_duration_sec: float = 1.2
    perclos_window_sec: float = 60.0
    perclos_drowsy_threshold: float = 0.40
    perclos_min_samples: int = 30

    # Yawning (MAR)
    mar_yawn_threshold: float = 0.55
    yawn_min_duration_sec: float = 0.8
    yawn_cooldown_sec: float = 1.5
    yawn_window_sec: float = 60.0
    yawn_count_drowsy_threshold: int = 3

    # Head pose (degrees)
    head_yaw_distracted_deg: float = 25.0
    head_pitch_down_drowsy_deg: float = 20.0
    head_pitch_up_distracted_deg: float = 25.0
    distraction_duration_sec: float = 2.0
    nodding_duration_sec: float = 1.5

    # CNN + EAR score fusion
    cnn_fusion_weight: float = 0.60
    fused_closed_threshold: float = 0.50


@dataclass
class ModelConfig:
    """PyTorch ResNet18 eye classifier settings."""

    weights_path: Path = DEFAULT_EYE_WEIGHTS_PATH
    input_size: Tuple[int, int] = (64, 64)
    eye_roi_padding_ratio: float = 0.35
    device: str = "auto"  # "auto", "cuda", "mps", or "cpu"


@dataclass
class AlertConfig:
    """Audio and visual alerting settings."""

    enable_audio: bool = True
    audio_cooldown_sec: float = 2.5
    alarm_wav_path: Path = DEFAULT_ALARM_WAV_PATH
    alarm_freq_hz: int = 880
    alarm_secondary_freq_hz: int = 1320
    alarm_duration_sec: float = 0.45
    window_title: str = "Autonomous Driver Drowsiness & Distraction Detection"
    border_thickness: int = 12


@dataclass
class AppConfig:
    """Top-level application configuration container."""

    camera: CameraConfig = field(default_factory=CameraConfig)
    face_mesh: FaceMeshConfig = field(default_factory=FaceMeshConfig)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)
