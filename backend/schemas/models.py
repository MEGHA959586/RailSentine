"""Pydantic schemas for RailwayInspectionAI API."""
from __future__ import annotations

from typing import Dict, List, Optional
from pydantic import BaseModel


class ClassScore(BaseModel):
    class_index: int
    class_name: str
    score: float
    percentage: float


class ImageInspectionResult(BaseModel):
    inspection_id: str
    timestamp: str
    input_type: str = "image"
    filename: str
    predicted_class: str
    predicted_class_index: int
    confidence: float
    confidence_percentage: float
    top2_margin: float
    status: str  # "Confident", "Moderate Confidence", "Uncertain / Low Confidence"
    is_uncertain: bool
    priority: str  # "Low", "Medium", "High"
    priority_reason: str
    processing_time_ms: float
    scores: List[ClassScore]
    image_url: str
    heatmap_url: Optional[str] = None
    overlay_url: Optional[str] = None
    annotated_url: Optional[str] = None
    gradcam_available: bool = False
    gradcam_layer: Optional[str] = None
    gradcam_note: str
    disclaimer: str


class VideoFramePrediction(BaseModel):
    frame_number: int
    timestamp_sec: float
    timestamp_formatted: str
    predicted_class: str
    confidence: float
    confidence_percentage: float
    is_uncertain: bool
    status: str
    priority: str


class VideoInspectionResult(BaseModel):
    inspection_id: str
    timestamp: str
    input_type: str = "video"
    filename: str
    duration_sec: float
    fps: float
    total_video_frames: int
    sample_interval_frames: int
    sampled_frames_count: int
    processing_time_sec: float
    dominant_class: str
    mean_confidence: float
    uncertain_frames_count: int
    overall_priority: str
    priority_reason: str
    class_frame_counts: Dict[str, int]
    frames: List[VideoFramePrediction]
    original_video_url: str
    processed_video_url: str
    video_codec: str
    warning: str
    disclaimer: str


class InspectionHistoryItem(BaseModel):
    inspection_id: str
    timestamp: str
    input_type: str
    filename: str
    predicted_class: str
    confidence: float
    is_uncertain: bool
    status: str
    priority: str
    processing_time_ms: float
    report_url: Optional[str] = None


class ReportRequest(BaseModel):
    inspection_id: str
