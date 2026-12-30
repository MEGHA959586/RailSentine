"""
Singleton YOLO26 classification model service.
Loads models/best.pt ONCE and reuses it across all requests.
"""
from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from backend.services.gradcam import generate_gradcam
from backend.utils.priority import classify_confidence_status, compute_inspection_priority

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
CONFIG_PATH = ROOT_DIR / "config" / "project_config.json"


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class ModelService:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.cfg = load_config()
        self.class_names: List[str] = self.cfg["class_names"]
        self.cls_to_canon_idx = {c: i for i, c in enumerate(self.class_names)}
        self.model = None
        self.model_loaded = False
        self.model_error: Optional[str] = None
        self.metadata: dict = {}
        self.img_size: int = 224
        self.model_idx_to_canon: Dict[int, int] = {}
        self.canon_to_model_idx: Dict[int, int] = {}

    def get_model_path(self) -> Path:
        return ROOT_DIR / self.cfg["models_dir"] / "best.pt"

    def get_metadata_path(self) -> Path:
        return ROOT_DIR / self.cfg["models_dir"] / "model_metadata.json"

    def load(self, force_reload: bool = False) -> bool:
        with self._lock:
            if self.model_loaded and not force_reload:
                return True
            self.cfg = load_config()
            model_path = self.get_model_path()
            meta_path = self.get_metadata_path()
            if meta_path.exists():
                with open(meta_path, "r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
                self.img_size = int(self.metadata.get("img_size", 224))
            else:
                self.metadata = {}

            if not model_path.exists():
                self.model = None
                self.model_loaded = False
                self.model_error = (
                    f"Trained model checkpoint not found at {model_path.relative_to(ROOT_DIR)}. "
                    "Complete model training first."
                )
                return False

            try:
                from ultralytics import YOLO

                m = YOLO(str(model_path))
                self.model = m
                self.model_idx_to_canon = {}
                self.canon_to_model_idx = {}
                for m_idx, m_name in m.names.items():
                    if m_name in self.cls_to_canon_idx:
                        c_idx = self.cls_to_canon_idx[m_name]
                        self.model_idx_to_canon[int(m_idx)] = c_idx
                        self.canon_to_model_idx[c_idx] = int(m_idx)
                self.model_loaded = True
                self.model_error = None
                return True
            except Exception as exc:
                self.model = None
                self.model_loaded = False
                self.model_error = f"Failed to load YOLO26 model: {exc}"
                return False

    def ensure_loaded(self):
        if not self.model_loaded:
            self.load()
        if not self.model_loaded or self.model is None:
            raise RuntimeError(self.model_error or "Model is not loaded.")
        return self.model

    def predict_frame_rgb(self, frame_bgr: np.ndarray) -> dict:
        """Fast single-frame classification for video processing (no disk I/O or Grad-CAM)."""
        model = self.ensure_loaded()
        with self._lock:
            res = model.predict(source=frame_bgr, imgsz=self.img_size, verbose=False)[0]
        raw_probs = res.probs.data.cpu().numpy()
        canon_probs = np.zeros(len(self.class_names), dtype=np.float32)
        for m_idx, val in enumerate(raw_probs):
            if m_idx in self.model_idx_to_canon:
                canon_probs[self.model_idx_to_canon[m_idx]] = float(val)

        order = np.argsort(canon_probs)[::-1]
        top1_idx = int(order[0])
        top2_idx = int(order[1]) if len(order) > 1 else top1_idx
        top1_prob = float(canon_probs[top1_idx])
        top2_prob = float(canon_probs[top2_idx])
        pred_class = self.class_names[top1_idx]

        th = self.cfg["thresholds"]
        status, is_uncertain = classify_confidence_status(
            top1_prob,
            top2_prob,
            uncertain_threshold=th["uncertain_confidence"],
            high_threshold=th["high_confidence"],
            margin_threshold=th["top2_margin_uncertain"],
        )
        priority, priority_reason = compute_inspection_priority(
            pred_class, top1_prob, is_uncertain, self.cfg["priority_rules"]["defect_severity_tier"]
        )
        return {
            "predicted_class": pred_class,
            "predicted_class_index": top1_idx,
            "confidence": round(top1_prob, 4),
            "confidence_percentage": round(top1_prob * 100.0, 2),
            "top2_margin": round(top1_prob - top2_prob, 4),
            "status": status,
            "is_uncertain": is_uncertain,
            "priority": priority,
            "priority_reason": priority_reason,
            "probs": canon_probs.tolist(),
        }

    def inspect_image(self, image_path: Path, original_filename: str, inspection_id: Optional[str] = None) -> dict:
        """Full image inspection: validation, YOLO26 inference, Grad-CAM, annotated download card."""
        # Validate image readability
        try:
            with Image.open(image_path) as img:
                img.verify()
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Invalid or corrupted image file: {exc}")

        iid = inspection_id or f"img_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        model = self.ensure_loaded()

        t0 = time.perf_counter()
        with self._lock:
            res = model.predict(source=str(image_path), imgsz=self.img_size, verbose=False)[0]
        raw_probs = res.probs.data.cpu().numpy()
        canon_probs = np.zeros(len(self.class_names), dtype=np.float32)
        for m_idx, val in enumerate(raw_probs):
            if m_idx in self.model_idx_to_canon:
                canon_probs[self.model_idx_to_canon[m_idx]] = float(val)

        order = np.argsort(canon_probs)[::-1]
        top1_idx = int(order[0])
        top2_idx = int(order[1]) if len(order) > 1 else top1_idx
        top1_prob = float(canon_probs[top1_idx])
        top2_prob = float(canon_probs[top2_idx])
        pred_class = self.class_names[top1_idx]
        target_model_idx = self.canon_to_model_idx.get(top1_idx, top1_idx)

        th = self.cfg["thresholds"]
        status, is_uncertain = classify_confidence_status(
            top1_prob,
            top2_prob,
            uncertain_threshold=th["uncertain_confidence"],
            high_threshold=th["high_confidence"],
            margin_threshold=th["top2_margin_uncertain"],
        )
        priority, priority_reason = compute_inspection_priority(
            pred_class, top1_prob, is_uncertain, self.cfg["priority_rules"]["defect_severity_tier"]
        )

        # Real Grad-CAM generation
        heatmaps_dir = ROOT_DIR / "outputs" / "heatmaps"
        heatmap_path = heatmaps_dir / f"{iid}_heatmap.png"
        overlay_path = heatmaps_dir / f"{iid}_overlay.png"
        gradcam_info = {"available": False, "layer": None, "note": "Grad-CAM not available."}
        try:
            with self._lock:
                gradcam_info = generate_gradcam(
                    ultra_model=model,
                    image_path=image_path,
                    target_model_class_idx=target_model_idx,
                    img_size=self.img_size,
                    heatmap_out=heatmap_path,
                    overlay_out=overlay_path,
                )
        except Exception as exc:
            gradcam_info = {
                "available": False,
                "layer": None,
                "note": f"Grad-CAM generation failed on this model/image: {exc}",
            }

        # Create clean annotated result image (NO fake bounding boxes — banner label only!)
        annotated_path = ROOT_DIR / "outputs" / "images" / f"{iid}_result.png"
        self._save_annotated_card(
            src_path=image_path,
            overlay_path=overlay_path if gradcam_info["available"] else None,
            dst_path=annotated_path,
            pred_class=pred_class,
            conf_pct=top1_prob * 100.0,
            status=status,
            priority=priority,
        )

        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        scores = [
            {
                "class_index": i,
                "class_name": name,
                "score": round(float(canon_probs[i]), 4),
                "percentage": round(float(canon_probs[i]) * 100.0, 2),
            }
            for i, name in enumerate(self.class_names)
        ]

        return {
            "inspection_id": iid,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "input_type": "image",
            "filename": original_filename,
            "predicted_class": pred_class,
            "predicted_class_index": top1_idx,
            "confidence": round(top1_prob, 4),
            "confidence_percentage": round(top1_prob * 100.0, 2),
            "top2_margin": round(top1_prob - top2_prob, 4),
            "status": status,
            "is_uncertain": is_uncertain,
            "priority": priority,
            "priority_reason": priority_reason,
            "processing_time_ms": round(elapsed_ms, 2),
            "scores": scores,
            "image_url": f"/outputs/images/{image_path.name}",
            "heatmap_url": f"/outputs/heatmaps/{heatmap_path.name}" if gradcam_info["available"] else None,
            "overlay_url": f"/outputs/heatmaps/{overlay_path.name}" if gradcam_info["available"] else None,
            "annotated_url": f"/outputs/images/{annotated_path.name}",
            "gradcam_available": gradcam_info["available"],
            "gradcam_layer": gradcam_info.get("layer"),
            "gradcam_note": gradcam_info["note"],
            "disclaimer": (
                "Image-level classification only (no bounding-box localization). "
                "Grad-CAM highlights influential regions, not certified defect boundaries. "
                "Preliminary prototype model — not certified for railway safety decisions."
            ),
        }

    def _save_annotated_card(
        self,
        src_path: Path,
        overlay_path: Optional[Path],
        dst_path: Path,
        pred_class: str,
        conf_pct: float,
        status: str,
        priority: str,
    ) -> None:
        orig = cv2.imread(str(src_path))
        if orig is None:
            return
        h, w = orig.shape[:2]
        # Scale down overly huge images for compact downloadable preview
        if max(h, w) > 960:
            scale = 960.0 / max(h, w)
            orig = cv2.resize(orig, (int(w * scale), int(h * scale)))
            h, w = orig.shape[:2]

        if overlay_path and overlay_path.exists():
            ov = cv2.imread(str(overlay_path))
            if ov is not None:
                ov = cv2.resize(ov, (w, h))
                canvas = np.hstack([orig, ov])
            else:
                canvas = orig
        else:
            canvas = orig

        cw = canvas.shape[1]
        banner_h = 68
        banner = np.full((banner_h, cw, 3), (15, 23, 42), dtype=np.uint8)
        label = f"Predicted: {pred_class} ({conf_pct:.1f}%) | {status} | Priority: {priority}"
        sub = "Left: Original | Right: YOLO26 Grad-CAM (influential regions, NOT defect boundary)"

        # Dynamically scale font so text always fits within banner width using exact text width
        font_scale_1 = min(0.62, max(0.30, (cw - 32) / max(len(label) * 12.6, 1.0)))
        font_scale_2 = min(0.45, max(0.28, (cw - 32) / max(len(sub) * 10.6, 1.0)))
        thick_1 = 2 if font_scale_1 >= 0.50 else 1
        cv2.putText(banner, label, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, font_scale_1, (248, 250, 252), thick_1, cv2.LINE_AA)
        cv2.putText(banner, sub, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, font_scale_2, (148, 163, 184), 1, cv2.LINE_AA)
        out = np.vstack([banner, canvas])
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(dst_path), out)


model_service = ModelService()
