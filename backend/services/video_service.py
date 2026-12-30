"""
Video frame-based inspection service using OpenCV + FFmpeg (via imageio-ffmpeg).

IMPORTANT:
- Performs frame-based YOLO26 classification at a configurable sampling interval.
- Does NOT claim temporal understanding or object tracking.
- Does NOT count every repeated frame prediction as a separate physical defect.
- Re-encodes processed video to H.264 MP4 when FFmpeg is available so browsers play it smoothly.
"""
from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from backend.services.model_service import model_service
from backend.utils.priority import compute_video_overall_priority

ROOT_DIR = Path(__file__).resolve().parent.parent.parent


def format_timestamp(seconds: float) -> str:
    mins = int(seconds // 60)
    secs = seconds - mins * 60
    return f"{mins:02d}:{secs:05.2f}"


def get_ffmpeg_executable() -> Optional[str]:
    sys_ffmpeg = shutil.which("ffmpeg")
    if sys_ffmpeg:
        return sys_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def transcode_to_h264(src_path: Path, dst_path: Path) -> bool:
    """Convert OpenCV mp4v output into browser-compatible H.264 (yuv420p) MP4."""
    ffmpeg = get_ffmpeg_executable()
    if not ffmpeg:
        return False
    cmd = [
        ffmpeg,
        "-y",
        "-i", str(src_path),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-preset", "veryfast",
        "-crf", "24",
        "-an",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    return proc.returncode == 0 and dst_path.exists() and dst_path.stat().st_size > 0


def draw_prediction_overlay(frame: np.ndarray, pred: dict, frame_idx: int, ts_str: str) -> np.ndarray:
    """Overlay clean frame-level classification label bar (NO fake bounding boxes)."""
    out = frame.copy()
    h, w = out.shape[:2]
    bar_h = max(46, min(68, int(h * 0.11)))
    overlay = out.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_h), (15, 23, 42), -1)
    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

    priority_color = {
        "High": (68, 68, 239),     # BGR red
        "Medium": (11, 158, 245),  # BGR amber
        "Low": (129, 185, 16),     # BGR green
    }.get(pred["priority"], (226, 232, 240))

    # Colored priority accent strip on left
    cv2.rectangle(out, (0, 0), (8, bar_h), priority_color, -1)

    status_tag = " [UNCERTAIN]" if pred["is_uncertain"] else ""
    line1 = f"F{frame_idx} ({ts_str}) | {pred['predicted_class']}{status_tag} {pred['confidence_percentage']:.1f}% | {pred['priority']}"
    line2 = "Frame-based classification only (no tracking or bounding-box localization)"
    font_scale = min(0.68, max(0.30, (w - 32) / max(len(line1) * 12.2, 1.0)))
    sub_scale = min(0.45, max(0.28, (w - 32) / max(len(line2) * 10.6, 1.0)))
    thickness = 2 if font_scale >= 0.52 else 1
    cv2.putText(out, line1, (16, int(bar_h * 0.48)), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (248, 250, 252), thickness, cv2.LINE_AA)
    cv2.putText(out, line2, (16, int(bar_h * 0.84)), cv2.FONT_HERSHEY_SIMPLEX, sub_scale, (148, 163, 184), 1, cv2.LINE_AA)
    return out


def inspect_video(
    video_path: Path,
    original_filename: str,
    sample_interval: int = 10,
    max_sampled_frames: int = 120,
    inspection_id: Optional[str] = None,
) -> dict:
    """Process an uploaded video, sample frames, run YOLO26 classification, save annotated MP4."""
    iid = inspection_id or f"vid_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Unable to open video file. Ensure it is a valid MP4, AVI, or MOV video.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0 or np.isnan(fps):
        fps = 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    duration_sec = (total_frames / fps) if total_frames > 0 else 0.0

    # Ensure output dimensions are even for H.264 yuv420p compatibility
    out_w = min(width, 960)
    out_h = int(round(height * (out_w / max(width, 1))))
    if out_w % 2 != 0:
        out_w -= 1
    if out_h % 2 != 0:
        out_h -= 1
    out_w = max(out_w, 2)
    out_h = max(out_h, 2)

    videos_dir = ROOT_DIR / "outputs" / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    raw_out = videos_dir / f"{iid}_raw.mp4"
    final_out = videos_dir / f"{iid}_processed.mp4"
    orig_browser_out = videos_dir / f"{iid}_orig_browser.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_out), fourcc, fps, (out_w, out_h))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Failed to initialize OpenCV VideoWriter for output video.")

    sample_interval = max(1, int(sample_interval))
    # Auto-widen sampling if video is very long so processing finishes promptly on CPU
    if total_frames > 0 and (total_frames // sample_interval) > max_sampled_frames:
        sample_interval = max(sample_interval, int(np.ceil(total_frames / max_sampled_frames)))

    t0 = time.perf_counter()
    frame_idx = 0
    last_pred = None
    frame_predictions: List[dict] = []
    class_counter: Counter = Counter()
    priorities: List[str] = []
    confidences: List[float] = []
    uncertain_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if (frame_idx % sample_interval == 0) and (len(frame_predictions) < max_sampled_frames):
                pred = model_service.predict_frame_rgb(frame)
                last_pred = pred
                ts_sec = frame_idx / fps
                ts_str = format_timestamp(ts_sec)
                class_counter[pred["predicted_class"]] += 1
                priorities.append(pred["priority"])
                confidences.append(pred["confidence"])
                if pred["is_uncertain"]:
                    uncertain_count += 1
                frame_predictions.append({
                    "frame_number": frame_idx,
                    "timestamp_sec": round(ts_sec, 2),
                    "timestamp_formatted": ts_str,
                    "predicted_class": pred["predicted_class"],
                    "confidence": pred["confidence"],
                    "confidence_percentage": pred["confidence_percentage"],
                    "is_uncertain": pred["is_uncertain"],
                    "status": pred["status"],
                    "priority": pred["priority"],
                })

            resized = cv2.resize(frame, (out_w, out_h))
            if last_pred is not None:
                ts_str_cur = format_timestamp(frame_idx / fps)
                annotated = draw_prediction_overlay(resized, last_pred, frame_idx, ts_str_cur)
            else:
                annotated = resized
            writer.write(annotated)
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    if frame_idx == 0 or not frame_predictions:
        raise ValueError("Video contained no readable frames.")

    duration_sec = duration_sec if duration_sec > 0 else round(frame_idx / fps, 2)

    # Transcode processed video to browser-compatible H.264 MP4
    video_codec = "mp4v"
    if transcode_to_h264(raw_out, final_out):
        video_codec = "h264"
        try:
            raw_out.unlink()
        except OSError:
            pass
    else:
        raw_out.rename(final_out)

    # Ensure original video is also browser-playable if AVI/MOV uploaded
    orig_url = f"/outputs/videos/{video_path.name}"
    if video_path.suffix.lower() in {".avi", ".mov"}:
        if transcode_to_h264(video_path, orig_browser_out):
            orig_url = f"/outputs/videos/{orig_browser_out.name}"

    elapsed_sec = time.perf_counter() - t0
    dominant_class = class_counter.most_common(1)[0][0]
    mean_conf = float(np.mean(confidences))
    unc_ratio = uncertain_count / len(frame_predictions)
    overall_priority, priority_reason = compute_video_overall_priority(priorities, unc_ratio)

    return {
        "inspection_id": iid,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "input_type": "video",
        "filename": original_filename,
        "duration_sec": round(duration_sec, 2),
        "fps": round(fps, 2),
        "total_video_frames": frame_idx,
        "sample_interval_frames": sample_interval,
        "sampled_frames_count": len(frame_predictions),
        "processing_time_sec": round(elapsed_sec, 2),
        "dominant_class": dominant_class,
        "mean_confidence": round(mean_conf, 4),
        "uncertain_frames_count": uncertain_count,
        "overall_priority": overall_priority,
        "priority_reason": priority_reason,
        "class_frame_counts": dict(class_counter),
        "frames": frame_predictions,
        "original_video_url": orig_url,
        "processed_video_url": f"/outputs/videos/{final_out.name}",
        "video_codec": video_codec,
        "warning": (
            "Model predictions may degrade significantly on videos captured with a different camera, "
            "track geometry, lighting, speed, or weather than the training recordings. "
            "Repeated frame predictions do NOT represent separate physical defects."
        ),
        "disclaimer": (
            "Frame-based classification only — no temporal understanding, defect counting, "
            "object tracking, or engineering safety certification."
        ),
    }
