"""YOLO object detection and first-reliable-detection search."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from . import config


def weights_path(model_name: str = config.MODEL_NAME) -> str:
    """Absolute path for the weights file, cached outside the project folder."""
    if os.path.isabs(model_name):
        return model_name
    cache_dir = Path(config.WEIGHTS_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)
    return str(cache_dir / model_name)


def load_model(model_name: str = config.MODEL_NAME):
    """Load a pretrained Ultralytics YOLO model (downloads weights on first use)."""
    from ultralytics import YOLO

    return YOLO(weights_path(model_name))


def probe_video(video_path: str) -> dict:
    """Read basic video properties. Raises ValueError when the file cannot be read."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open this video. Check the file format and codec.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    finally:
        cap.release()
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("The video frame rate is missing or zero.")
    return {
        "fps": fps,
        "frame_count": frame_count,
        "width": width,
        "height": height,
        "duration_s": frame_count / fps if frame_count > 0 else 0.0,
    }


@dataclass
class DetectionResult:
    found: bool
    target: str
    frames_required: int
    frames_scanned: int
    frame_index: Optional[int] = None
    time_s: Optional[float] = None
    confidence: Optional[float] = None
    boxes: list = field(default_factory=list)
    frame_bgr: Optional[np.ndarray] = None


def _numpy(value):
    return value.cpu().numpy() if hasattr(value, "cpu") else np.asarray(value)


def find_first_reliable_detection(
    video_path: str,
    target: str,
    model,
    frames_required: int = config.RELIABLE_FRAMES,
    confidence: float = config.CONF_THRESHOLD,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    max_frames: Optional[int] = None,
) -> DetectionResult:
    """Scan frames until the target class appears in `frames_required` consecutive frames.

    The returned frame is the one that completes the run (the confirming frame),
    with its timestamp and the target boxes drawn on a copy of the frame.
    """
    if target not in config.TARGET_CLASSES:
        raise ValueError(f"Unsupported target: {target}")
    if int(frames_required) < 1:
        raise ValueError("frames_required must be 1 or more.")
    class_id = config.TARGET_CLASSES[target]

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot open this video. Check the file format and codec.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("The video frame rate is missing or zero.")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if max_frames is not None:
            total = min(total, int(max_frames)) if total > 0 else int(max_frames)

        result = DetectionResult(found=False, target=target, frames_required=int(frames_required), frames_scanned=0)
        streak = 0
        idx = -1
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            idx += 1
            if max_frames is not None and idx >= max_frames:
                break
            result.frames_scanned = idx + 1

            predictions = model.predict(frame, conf=float(confidence), classes=[class_id], verbose=False)
            boxes_xyxy = []
            best_conf = 0.0
            for pred in predictions:
                boxes = getattr(pred, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    continue
                xyxy = _numpy(boxes.xyxy)
                confs = _numpy(boxes.conf)
                for box, conf in zip(xyxy, confs):
                    boxes_xyxy.append([float(x) for x in box])
                    best_conf = max(best_conf, float(conf))

            if boxes_xyxy:
                streak += 1
                if streak >= frames_required:
                    result.found = True
                    result.frame_index = idx
                    result.time_s = idx / fps
                    result.confidence = best_conf
                    result.boxes = boxes_xyxy
                    result.frame_bgr = frame.copy()
                    if progress_cb is not None:
                        progress_cb(idx, total)
                    break
            else:
                streak = 0

            if progress_cb is not None:
                progress_cb(idx, total)
        return result
    finally:
        cap.release()


def annotate_frame(frame_bgr: np.ndarray, boxes, label: str) -> np.ndarray:
    """Draw target boxes and a label on a copy of the frame (BGR)."""
    out = frame_bgr.copy()
    for box in boxes:
        x1, y1, x2, y2 = [int(round(float(v))) for v in box]
        cv2.rectangle(out, (x1, y1), (x2, y2), (0, 215, 255), 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        y_text = max(y1 - 6, th + 6)
        cv2.rectangle(out, (x1, y_text - th - 5), (x1 + tw + 8, y_text + 5), (0, 215, 255), -1)
        cv2.putText(out, label, (x1 + 4, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return out
