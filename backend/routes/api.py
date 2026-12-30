"""FastAPI route handlers for RailwayInspectionAI."""
from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse

from backend.schemas.models import ReportRequest
from backend.services.model_service import load_config, model_service
from backend.services.report_service import generate_pdf_report
from backend.services.video_service import get_ffmpeg_executable, inspect_video
from backend.utils.db import (
    delete_inspection,
    get_dashboard_stats,
    get_inspection,
    list_inspections,
    save_inspection,
    update_report_url,
)

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov"}
MAX_IMAGE_BYTES = 25 * 1024 * 1024   # 25 MB
MAX_VIDEO_BYTES = 250 * 1024 * 1024  # 250 MB

router = APIRouter(prefix="/api")


def _safe_ext(filename: str) -> str:
    return Path(filename or "").suffix.lower()


@router.get("/health")
def health_check():
    cfg = load_config()
    return {
        "status": "ok",
        "project": cfg["project_name"],
        "model_loaded": model_service.model_loaded,
        "model_error": model_service.model_error,
        "ffmpeg_available": get_ffmpeg_executable() is not None,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


@router.get("/dashboard")
def get_dashboard():
    cfg = load_config()
    stats = get_dashboard_stats(cfg["class_names"])
    recent = list_inspections(limit=10)

    eval_path = ROOT_DIR / "outputs" / "training" / "evaluation_metrics.json"
    eval_summary = None
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            ev = json.load(f)
        eval_summary = {
            "validation": ev.get("validation"),
            "test": ev.get("test"),
            "metadata": ev.get("metadata"),
        }

    return {
        "stats": stats,
        "recent_inspections": recent,
        "model_loaded": model_service.model_loaded,
        "model_error": model_service.model_error,
        "evaluation": eval_summary,
        "class_names": cfg["class_names"],
    }


@router.post("/inspect/image")
async def predict_image(file: UploadFile = File(...)):
    ext = _safe_ext(file.filename)
    if ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported image format '{ext}'. Allowed formats: JPG, JPEG, PNG.",
        )

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(content) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image exceeds 25 MB size limit.")

    iid = f"img_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    images_dir = ROOT_DIR / "outputs" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    saved_path = images_dir / f"{iid}_input{ext}"
    with open(saved_path, "wb") as f:
        f.write(content)

    try:
        result = model_service.inspect_image(saved_path, file.filename or saved_path.name, inspection_id=iid)
        save_inspection(result)
        return result
    except ValueError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Image inspection failed: {exc}")


@router.post("/inspect/image/gradcam")
def regenerate_gradcam(req: ReportRequest):
    record = get_inspection(req.inspection_id)
    if not record or record.get("input_type") != "image":
        raise HTTPException(status_code=404, detail="Image inspection record not found.")
    return {
        "inspection_id": req.inspection_id,
        "gradcam_available": record.get("gradcam_available", False),
        "heatmap_url": record.get("heatmap_url"),
        "overlay_url": record.get("overlay_url"),
        "gradcam_layer": record.get("gradcam_layer"),
        "gradcam_note": record.get("gradcam_note"),
    }


@router.post("/inspect/video")
async def predict_video(
    file: UploadFile = File(...),
    sample_interval: int = Form(10),
    max_sampled_frames: int = Form(120),
):
    ext = _safe_ext(file.filename)
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed formats: MP4, AVI, MOV.",
        )

    iid = f"vid_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    videos_dir = ROOT_DIR / "outputs" / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    saved_path = videos_dir / f"{iid}_input{ext}"

    total_written = 0
    try:
        with open(saved_path, "wb") as out_f:
            while True:
                chunk = await file.read(1024 * 1024)
                if not chunk:
                    break
                total_written += len(chunk)
                if total_written > MAX_VIDEO_BYTES:
                    out_f.close()
                    saved_path.unlink(missing_ok=True)
                    raise HTTPException(status_code=400, detail="Video exceeds 250 MB size limit.")
                out_f.write(chunk)

        if total_written == 0:
            saved_path.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

        sample_interval = max(1, min(int(sample_interval), 120))
        max_sampled_frames = max(5, min(int(max_sampled_frames), 300))

        result = inspect_video(
            video_path=saved_path,
            original_filename=file.filename or saved_path.name,
            sample_interval=sample_interval,
            max_sampled_frames=max_sampled_frames,
            inspection_id=iid,
        )
        save_inspection(result)
        return result
    except HTTPException:
        raise
    except ValueError as exc:
        saved_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Video inspection failed: {exc}")


@router.get("/inspections")
def get_history(limit: int = 100):
    return {"items": list_inspections(limit=min(max(limit, 1), 500))}


@router.get("/inspections/{inspection_id}")
def get_inspection_detail(inspection_id: str):
    rec = get_inspection(inspection_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return rec


@router.get("/inspections/{inspection_id}/frames")
def get_video_frames(inspection_id: str):
    rec = get_inspection(inspection_id)
    if not rec or rec.get("input_type") != "video":
        raise HTTPException(status_code=404, detail="Video inspection not found.")
    return {
        "inspection_id": inspection_id,
        "frames": rec.get("frames", []),
        "sample_interval_frames": rec.get("sample_interval_frames"),
        "sampled_frames_count": rec.get("sampled_frames_count"),
    }


@router.delete("/inspections/{inspection_id}")
def remove_inspection(inspection_id: str):
    ok = delete_inspection(inspection_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    return {"deleted": True, "inspection_id": inspection_id}


@router.post("/reports/generate")
def create_report(req: ReportRequest):
    rec = get_inspection(req.inspection_id)
    if not rec:
        raise HTTPException(status_code=404, detail="Inspection not found.")
    try:
        pdf_path = generate_pdf_report(rec, model_service.metadata)
        report_url = f"/outputs/reports/{pdf_path.name}"
        update_report_url(req.inspection_id, report_url)
        return {
            "inspection_id": req.inspection_id,
            "report_url": report_url,
            "filename": pdf_path.name,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"PDF report generation failed: {exc}")


@router.get("/reports")
def list_reports():
    reports_dir = ROOT_DIR / "outputs" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    history = {it["inspection_id"]: it for it in list_inspections(limit=500)}
    items = []
    for p in sorted(reports_dir.glob("*.pdf"), key=lambda x: x.stat().st_mtime, reverse=True):
        iid = p.stem.replace("_report", "")
        meta = history.get(iid, {})
        items.append({
            "filename": p.name,
            "inspection_id": iid,
            "report_url": f"/outputs/reports/{p.name}",
            "size_kb": round(p.stat().st_size / 1024.0, 1),
            "created_at": datetime.fromtimestamp(p.stat().st_mtime).isoformat(timespec="seconds"),
            "input_filename": meta.get("filename", "Unknown"),
            "input_type": meta.get("input_type", "unknown"),
            "predicted_class": meta.get("predicted_class", "Unknown"),
            "priority": meta.get("priority", "Medium"),
        })
    return {"reports": items}


@router.get("/reports/download/{filename}")
def download_report(filename: str):
    if ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    p = ROOT_DIR / "outputs" / "reports" / filename
    if not p.exists():
        raise HTTPException(status_code=404, detail="Report file not found.")
    return FileResponse(path=str(p), filename=filename, media_type="application/pdf")


@router.get("/dataset/info")
def get_dataset_info():
    analysis_path = ROOT_DIR / "outputs" / "training" / "dataset_analysis.json"
    split_path = ROOT_DIR / "outputs" / "training" / "split_manifest.json"
    if not analysis_path.exists():
        raise HTTPException(status_code=404, detail="Dataset analysis has not been generated yet.")
    with open(analysis_path, "r", encoding="utf-8") as f:
        analysis = json.load(f)
    split_manifest = None
    if split_path.exists():
        with open(split_path, "r", encoding="utf-8") as f:
            split_manifest = json.load(f)
    return {"analysis": analysis, "split_manifest": split_manifest}


@router.get("/model/info")
def get_model_info():
    cfg = load_config()
    eval_path = ROOT_DIR / "outputs" / "training" / "evaluation_metrics.json"
    evaluation = None
    if eval_path.exists():
        with open(eval_path, "r", encoding="utf-8") as f:
            evaluation = json.load(f)

    charts_dir = ROOT_DIR / "outputs" / "training" / "charts"
    charts = []
    if charts_dir.exists():
        for p in sorted(charts_dir.glob("*.png")):
            charts.append({
                "name": p.stem.replace("_", " ").title(),
                "filename": p.name,
                "url": f"/outputs/training/charts/{p.name}",
            })

    return {
        "model_loaded": model_service.model_loaded,
        "model_error": model_service.model_error,
        "metadata": model_service.metadata,
        "config": {
            "base_weights": cfg["model_base_weights"],
            "classes": cfg["classes"],
            "thresholds": cfg["thresholds"],
            "priority_rules": cfg["priority_rules"],
        },
        "evaluation": evaluation,
        "charts": charts,
    }
