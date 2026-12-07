"""Main entry point for the Autonomous Driver Drowsiness & Distraction Detection System."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import platform
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

from config import AppConfig
from core.audio_alert import AudioAlertManager
from core.hud import HUDRenderer
from core.landmarks import FaceMeshDetector, crop_eye_roi
from core.metrics import compute_ear, compute_mar, estimate_head_pose
from core.state_machine import DriverStateMachine, FrameMetrics
from models.eye_classifier import EyeClassifierWrapper

logger = logging.getLogger(__name__)


class DriverMonitoringPipeline:
    """End-to-end frame processing pipeline combining MediaPipe, ResNet18, and alerting."""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self.config = config or AppConfig()
        self.detector = FaceMeshDetector(self.config.face_mesh)
        self.eye_classifier = EyeClassifierWrapper(self.config.model)
        self.state_machine = DriverStateMachine(self.config.thresholds)
        self.audio = AudioAlertManager(self.config.alert)
        self.hud = HUDRenderer(self.config.alert)

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp: Optional[float] = None,
        fps: float = 0.0,
    ) -> Tuple[np.ndarray, FrameMetrics]:
        """Run full detection, metric calculation, alerting, and HUD rendering on one frame."""
        now = time.monotonic() if timestamp is None else float(timestamp)
        landmarks = self.detector.detect(frame_bgr)

        if landmarks is None:
            metrics = self.state_machine.update_no_face(timestamp=now)
            rendered = self.hud.render(
                frame_bgr,
                metrics=metrics,
                landmarks=None,
                head_pose=None,
                fps=fps,
                cnn_enabled=self.eye_classifier.is_loaded,
            )
            return rendered, metrics

        left_ear = compute_ear(landmarks.left_eye_ear)
        right_ear = compute_ear(landmarks.right_eye_ear)
        avg_ear = 0.5 * (left_ear + right_ear)
        mar = compute_mar(landmarks.mouth_mar)
        head_pose = estimate_head_pose(landmarks.head_pose_2d, frame_bgr.shape)

        cnn_closed_prob: Optional[float] = None
        if self.eye_classifier.is_loaded:
            pad = self.config.model.eye_roi_padding_ratio
            left_roi = crop_eye_roi(frame_bgr, landmarks.left_eye_contour, padding_ratio=pad)
            right_roi = crop_eye_roi(frame_bgr, landmarks.right_eye_contour, padding_ratio=pad)
            cnn_closed_prob = self.eye_classifier.predict_both_eyes(left_roi, right_roi)

        metrics = self.state_machine.update(
            ear=avg_ear,
            mar=mar,
            head_pose=head_pose,
            cnn_closed_prob=cnn_closed_prob,
            left_ear=left_ear,
            right_ear=right_ear,
            timestamp=now,
        )

        if metrics.alert_active:
            self.audio.trigger(now=now)

        rendered = self.hud.render(
            frame_bgr,
            metrics=metrics,
            landmarks=landmarks,
            head_pose=head_pose,
            fps=fps,
            cnn_enabled=self.eye_classifier.is_loaded,
        )
        return rendered, metrics

    def reset(self) -> None:
        self.state_machine.reset()

    def close(self) -> None:
        self.detector.close()
        self.audio.close()

    def __enter__(self) -> "DriverMonitoringPipeline":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def run_dry_run(config: AppConfig, num_frames: int = 10) -> int:
    """Execute a headless end-to-end smoke check using synthetic frames (no webcam needed)."""
    config.alert.enable_audio = False
    logger.info("Starting headless dry-run (%d synthetic frames)...", num_frames)

    h, w = config.camera.height, config.camera.width
    with DriverMonitoringPipeline(config) as pipeline:
        t0 = time.monotonic()
        last_metrics: Optional[FrameMetrics] = None
        for idx in range(num_frames):
            frame = np.zeros((h, w, 3), dtype=np.uint8)
            frame[:, :] = (28, 32, 40)
            cv2.circle(frame, (w // 2, h // 2), min(h, w) // 5, (180, 190, 200), -1)
            now = t0 + idx * (1.0 / 30.0)
            rendered, last_metrics = pipeline.process_frame(frame, timestamp=now, fps=30.0)
            if rendered.shape != frame.shape:
                raise RuntimeError(f"Rendered frame shape mismatch: {rendered.shape} != {frame.shape}")

        mode = "ResNet18+EAR Fusion" if pipeline.eye_classifier.is_loaded else "Landmark Fallback"
        logger.info(
            "Dry-run PASSED: processed %d frames cleanly | mode=%s | last_status=%s",
            num_frames,
            mode,
            last_metrics.status.value if last_metrics else "N/A",
        )
    return 0


def _open_capture(source: int | str, config: AppConfig) -> cv2.VideoCapture:
    """Open a webcam or video file using fast DirectShow on Windows for camera indices."""
    if isinstance(source, int) and platform.system() == "Windows":
        cap = cv2.VideoCapture(source, cv2.CAP_DSHOW)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height)
            cap.set(cv2.CAP_PROP_FPS, config.camera.fps)
            return cap
        cap.release()

    cap = cv2.VideoCapture(source)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.camera.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.camera.height)
        cap.set(cv2.CAP_PROP_FPS, config.camera.fps)
    return cap


def _select_best_camera(config: AppConfig, max_index: int = 3) -> int:
    """Probe camera indices and select the one with the richest visual contrast."""
    best_idx = 0
    best_score = -1.0
    for idx in range(max_index):
        cap = _open_capture(idx, config)
        if not cap.isOpened():
            cap.release()
            continue
        ok, frame = False, None
        for _ in range(3):
            ok, frame = cap.read()
        cap.release()
        if ok and frame is not None and frame.size > 0:
            score = float(frame.std())
            logger.info("Camera probe index=%d -> shape=%s std=%.1f", idx, frame.shape, score)
            if score > best_score:
                best_score = score
                best_idx = idx
    logger.info("Auto-selected camera index=%d (contrast std=%.1f)", best_idx, best_score)
    return best_idx


def run_live(config: AppConfig, headless: bool = False, max_frames: Optional[int] = None) -> int:
    """Run real-time monitoring on a webcam or video file source."""
    source = config.camera.source
    if source == "auto":
        source = _select_best_camera(config)
        config.camera.source = source

    cap = _open_capture(source, config)
    if not cap.isOpened():
        logger.error("Unable to open video source: %r", source)
        return 1

    logger.info(
        "Started monitoring on source=%r (press 'q'/ESC to quit, 'r' to reset, 'c' to switch camera).",
        source,
    )

    frame_count = 0
    ema_fps = 0.0
    prev_time = time.monotonic()
    window_initialized = False

    try:
        with DriverMonitoringPipeline(config) as pipeline:
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    logger.info("End of video stream reached.")
                    break

                if config.camera.mirror_frame and isinstance(source, int):
                    frame = cv2.flip(frame, 1)

                now = time.monotonic()
                dt = max(now - prev_time, 1e-6)
                inst_fps = 1.0 / dt
                ema_fps = inst_fps if frame_count == 0 else (0.9 * ema_fps + 0.1 * inst_fps)
                prev_time = now

                rendered, _ = pipeline.process_frame(frame, timestamp=now, fps=ema_fps)
                frame_count += 1

                if not headless:
                    if not window_initialized:
                        cv2.namedWindow(config.alert.window_title, cv2.WINDOW_NORMAL)
                        cv2.resizeWindow(
                            config.alert.window_title,
                            min(1280, rendered.shape[1]),
                            min(720, rendered.shape[0]),
                        )
                        try:
                            cv2.setWindowProperty(
                                config.alert.window_title, cv2.WND_PROP_TOPMOST, 1
                            )
                        except cv2.error:
                            pass
                        cv2.imshow(config.alert.window_title, rendered)
                        try:
                            cv2.setWindowProperty(
                                config.alert.window_title, cv2.WND_PROP_TOPMOST, 0
                            )
                        except cv2.error:
                            pass
                        window_initialized = True
                    else:
                        cv2.imshow(config.alert.window_title, rendered)

                    key = cv2.waitKey(1) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key == ord("r"):
                        pipeline.reset()
                        logger.info("Reset driver monitoring counters.")
                    if key == ord("c") and isinstance(source, int):
                        next_source = (source + 1) % 3
                        new_cap = _open_capture(next_source, config)
                        if not new_cap.isOpened():
                            new_cap.release()
                            next_source = 0
                            new_cap = _open_capture(next_source, config)
                        if new_cap.isOpened():
                            cap.release()
                            cap = new_cap
                            source = next_source
                            pipeline.reset()
                            logger.info("Switched active camera to index=%d.", source)
                        else:
                            new_cap.release()

                if max_frames is not None and frame_count >= max_frames:
                    break
    finally:
        cap.release()
        if not headless:
            cv2.destroyAllWindows()

    return 0


def _parse_source(raw: str) -> int | str:
    if raw.strip().lower() == "auto":
        return "auto"
    try:
        return int(raw)
    except ValueError:
        return raw


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Autonomous Driver Drowsiness & Distraction Detection System"
    )
    parser.add_argument(
        "--source",
        type=str,
        default="auto",
        help="Camera index (e.g. 0, 1), 'auto' to pick the active camera, or path to a video file.",
    )
    parser.add_argument(
        "--weights",
        type=str,
        default=None,
        help="Optional path to trained ResNet18 eye classifier weights (.pth).",
    )
    parser.add_argument("--no-audio", action="store_true", help="Disable audio alarm playback.")
    parser.add_argument("--no-mirror", action="store_true", help="Disable webcam horizontal mirror flip.")
    parser.add_argument("--headless", action="store_true", help="Process frames without displaying an OpenCV window.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame limit before exiting.")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a headless synthetic-frame verification check without requiring a webcam.",
    )
    parser.add_argument(
        "--dry-run-frames",
        type=int,
        default=10,
        help="Number of synthetic frames to process during --dry-run.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    args = parse_args(argv)
    config = AppConfig()
    config.camera.source = _parse_source(args.source)
    config.camera.mirror_frame = not args.no_mirror
    config.alert.enable_audio = not args.no_audio
    if args.weights:
        config.model.weights_path = Path(args.weights)

    if args.dry_run:
        return run_dry_run(config, num_frames=args.dry_run_frames)
    return run_live(config, headless=args.headless, max_frames=args.max_frames)


if __name__ == "__main__":
    sys.exit(main())
