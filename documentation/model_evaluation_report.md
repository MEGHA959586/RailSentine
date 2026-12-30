# Model Evaluation Report — YOLO26 Classification (`yolo26n-cls.pt`)

**Evaluated:** 2026-12-29T20:56:29  
**Base weights:** `yolo26n-cls.pt` (Ultralytics 8.4.265)  
**Trained checkpoint:** `models/best.pt`  
**Hardware:** CPU (Intel64 Family 6 Model 142 Stepping 9, GenuineIntel, 2 torch threads)  
**Training duration:** 409.0 s (10 epochs, imgsz=224, batch=16)

> **PRELIMINARY EVALUATION NOTICE**  
> As documented in `documentation/dataset_analysis_report.md`, all seven classes originate from a small set of `.MOV` recordings. `Cracks` (40 images) and `Grooves` (8 images) each come from a **single recording**, and `Joints` (11 images) comes from 2 recordings. Therefore, these metrics represent **preliminary prototype performance** under a conservative burst/block split — **not** an independent multi-track safety benchmark.

## 1. Summary Metrics (Validation vs. Held-Out Test)

| Metric | Validation Split | Held-Out Test Split |
| :--- | ---: | ---: |
| Samples Evaluated | 191 | 197 |
| Top-1 Accuracy | 67.54% | 55.84% |
| Top-5 Accuracy | 100.00% | 100.00% |
| Precision (Macro) | 84.53% | 52.06% |
| Recall (Macro) | 70.93% | 41.79% |
| F1-Score (Macro) | 74.64% | 39.84% |
| Precision (Weighted) | 70.85% | 57.30% |
| Recall (Weighted) | 67.54% | 55.84% |
| F1-Score (Weighted) | 67.27% | 50.23% |
| Avg Inference Time / Image | 18.7 ms | 25.3 ms |

## 2. Per-Class Performance (Held-Out Test Split)

| Class Index | Class Name | Precision | Recall | F1-Score | Test Support |
| :---: | :--- | ---: | ---: | ---: | ---: |
| 0 | Cracks | 0.00% | 0.00% | 0.00% | 6 |
| 1 | Flakings | 50.56% | 75.00% | 60.40% | 60 |
| 2 | Grooves | 100.00% | 100.00% | 100.00% | 1 |
| 3 | Joints | 0.00% | 0.00% | 0.00% | 4 |
| 4 | Shellings | 100.00% | 4.76% | 9.09% | 21 |
| 5 | Spallings | 51.85% | 31.11% | 38.89% | 45 |
| 6 | Squats | 62.03% | 81.67% | 70.50% | 60 |

## 3. Confusion Matrix (Held-Out Test Split)

Rows = True Class, Columns = Predicted Class.

| True \ Pred | Cracks | Flakings | Grooves | Joints | Shellings | Spallings | Squats |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cracks** | 0 | 6 | 0 | 0 | 0 | 0 | 0 |
| **Flakings** | 0 | 45 | 0 | 0 | 0 | 10 | 5 |
| **Grooves** | 0 | 0 | 1 | 0 | 0 | 0 | 0 |
| **Joints** | 0 | 0 | 0 | 0 | 0 | 0 | 4 |
| **Shellings** | 0 | 19 | 0 | 0 | 1 | 0 | 1 |
| **Spallings** | 0 | 11 | 0 | 0 | 0 | 14 | 20 |
| **Squats** | 0 | 8 | 0 | 0 | 0 | 3 | 49 |

## 4. Training Curves & Visual Artifacts

Generated inside `outputs/training/charts/`:

- `training_loss.png`
- `validation_loss.png`
- `accuracy_curve.png`
- `confusion_matrix.png`
- `per_class_performance.png`

## 5. Epoch-by-Epoch Log (from Ultralytics `results.csv`)

| Epoch | Train Loss | Val Loss | Val Top-1 Acc | Val Top-5 Acc |
| :---: | ---: | ---: | ---: | ---: |
| 1 | 1.4564 | 1.2979 | 47.64% | 99.48% |
| 2 | 0.9931 | 1.2174 | 49.21% | 100.00% |
| 3 | 0.7368 | 1.0616 | 55.50% | 100.00% |
| 4 | 0.6057 | 1.2293 | 56.02% | 100.00% |
| 5 | 0.4742 | 0.8951 | 67.02% | 100.00% |
| 6 | 0.4211 | 1.0576 | 54.97% | 100.00% |
| 7 | 0.3660 | 0.9499 | 61.78% | 100.00% |
| 8 | 0.3266 | 1.1126 | 60.73% | 100.00% |
| 9 | 0.2773 | 1.0747 | 58.12% | 100.00% |
| 10 | 0.2689 | 1.0318 | 59.69% | 100.00% |

## 6. Key Limitations & Interpretation

- **Tiny test support for rare classes:** `Grooves`, `Joints`, and `Cracks` have very few held-out test images, so a single misclassified image shifts their recall/F1 dramatically.
- **Same recording environment:** Background, rail perspective, and camera lighting may correlate with defect classes.
- **Image classification only:** This model assigns one label to the whole image; it does not produce certified bounding-box defect coordinates or physical crack dimensions.
- **Next steps for higher reliability:** Collect independent multi-track recordings with balanced representation across all seven defect classes before any real-world deployment.
