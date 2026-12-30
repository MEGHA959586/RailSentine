"""
FastAPI entrypoint for RailwayInspectionAI.
Serves REST API under /api and static generated artifacts under /outputs.
"""
from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.routes.api import router as api_router
from backend.services.model_service import model_service
from backend.utils.db import init_db

ROOT_DIR = Path(__file__).resolve().parent.parent
OUTPUTS_DIR = ROOT_DIR / "outputs"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    for sub in ("images", "videos", "heatmaps", "reports", "training", "training/charts"):
        (OUTPUTS_DIR / sub).mkdir(parents=True, exist_ok=True)
    init_db()
    # Load trained YOLO26 model ONCE at startup (if weights exist)
    loaded = model_service.load()
    if loaded:
        print(f"[RailwayInspectionAI] Loaded YOLO26 model: {model_service.get_model_path()}")
    else:
        print(f"[RailwayInspectionAI] Model not loaded yet: {model_service.model_error}")
    yield


app = FastAPI(
    title="RailwayInspectionAI API",
    description="AI-Powered Railway Track Surface Defect Classification and Video Inspection (YOLO26)",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/outputs", StaticFiles(directory=str(OUTPUTS_DIR)), name="outputs")
app.include_router(api_router)


@app.get("/")
def root():
    return {
        "name": "RailwayInspectionAI",
        "docs": "/docs",
        "health": "/api/health",
    }
