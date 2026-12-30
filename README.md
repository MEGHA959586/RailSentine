# RailwayInspectionAI

AI-Powered Railway Track Surface Defect Classification and Video Inspection using **Ultralytics YOLO26 Classification** (`yolo26n-cls.pt`), **FastAPI**, **OpenCV / FFmpeg**, **Grad-CAM**, **ReportLab**, and **React + Vite + Tailwind CSS + Recharts**.

> **Important Prototype Disclaimer:**  
> This application is a prototype computer-vision screening tool trained on the supplied `Railway Track Surface Faults Dataset`. It performs **image/frame-level classification only** (no bounding-box localization, defect dimensions, or temporal object tracking). It is **not** certified for operational railway safety decisions.

## Seven Defect Classes

| Index | Class Name |
| :---: | :--- |
| 0 | Cracks |
| 1 | Flakings |
| 2 | Grooves |
| 3 | Joints |
| 4 | Shellings |
| 5 | Spallings |
| 6 | Squats |

## Project Structure

```
RailwayInspectionAI/
├── datasets/Railway Track Surface Faults Dataset/   # Original images (never modified)
├── processed_data/                                  # Leakage-aware train/val/test copies
├── training/                                        # Dataset analysis, splitting & YOLO26 training
├── models/                                          # best.pt, last.pt, model_metadata.json
├── backend/                                         # FastAPI REST API, Grad-CAM, video, PDF, SQLite
├── frontend/                                        # React + Vite + Tailwind + Recharts dashboard
├── outputs/                                         # Images, videos, heatmaps, PDF reports, charts
├── documentation/                                   # Dataset analysis & model evaluation reports
├── config/project_config.json                       # Canonical class mapping & triage rules
├── requirements.txt
└── README.md
```

## Quick Start (Windows PowerShell)

### 1. Start the Backend API
```powershell
.\start_backend.ps1
```
Backend runs at `http://127.0.0.1:8000` (interactive API docs: `http://127.0.0.1:8000/docs`).

### 2. Start the Frontend Dashboard
In a second PowerShell window:
```powershell
.\start_frontend.ps1
```
Dashboard runs at `http://localhost:5173`.

## Pipeline Commands

```powershell
# Dataset quality & leakage analysis
.\.venv\Scripts\python.exe -m training.analyze_dataset

# Leakage-aware preprocessing & splitting into processed_data/
.\.venv\Scripts\python.exe -m training.prepare_dataset

# Verify YOLO26 support
.\.venv\Scripts\python.exe -m training.train_yolo26 --verify-only

# Train & evaluate YOLO26n classification model
.\.venv\Scripts\python.exe -m training.train_yolo26 --epochs 10 --img-size 224 --batch-size 16
```

## Documentation

- [Dataset Analysis Report](documentation/dataset_analysis_report.md)
- [Model Evaluation Report](documentation/model_evaluation_report.md)
