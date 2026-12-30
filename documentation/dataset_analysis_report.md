# Dataset Analysis Report — Railway Track Surface Faults Dataset

**Generated:** 2026-12-29T20:45:58  
**Dataset path:** `datasets/Railway Track Surface Faults Dataset`  
**Original images modified:** No (read-only analysis performed)

## 1. Executive Summary

- **Total image files:** 5,153
- **Valid readable images:** 5,153
- **Corrupted / unreadable images:** 0
- **Number of classes:** 7
- **Unique source video recordings detected:** 8
- **Class imbalance ratio (largest / smallest):** 353.62:1
- **Exact MD5 duplicate extra files:** 2 (cross-class exact duplicate groups: 0)
- **Same source video + same frame number appearing in multiple classes:** 0

> **CRITICAL DATA LEAKAGE & LIMITATION WARNING**  
> Every class in this dataset consists of sequential frame bursts extracted from only **8 source `.MOV` recordings**. Several classes are severely under-represented and come from **1–2 recordings only** (`Cracks`: 1 recording, `Grooves`: 1 recording, `Joints`: 2 recordings). A random image-level split would put adjacent video frames into both training and test sets, causing severe data leakage and unrealistically inflated accuracy. Any evaluation on this dataset must therefore be treated as **preliminary**, not as proof of generalization to unseen railway tracks, cameras, lighting, or operating environments.

## 2. Per-Class Image Counts & Source Grouping

| Class Index | Class Name | Image Count | % of Dataset | Source Recordings | Contiguous Bursts (gap ≤ 10) | Mean Brightness | Texture Std |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | Cracks | 40 | 0.78% | 1 | 1 | 127.7 | 43.1 |
| 1 | Flakings | 2,829 | 54.90% | 6 | 70 | 123.7 | 57.3 |
| 2 | Grooves | 8 | 0.16% | 1 | 1 | 128.6 | 64.1 |
| 3 | Joints | 11 | 0.21% | 2 | 2 | 131.8 | 48.5 |
| 4 | Shellings | 130 | 2.52% | 4 | 22 | 121.4 | 58.7 |
| 5 | Spallings | 291 | 5.65% | 6 | 29 | 122.5 | 58.9 |
| 6 | Squats | 1,844 | 35.78% | 8 | 215 | 125.2 | 58.1 |

### Class Imbalance Observations

- **Majority classes:** `Flakings` (2,829, 54.9%) and `Squats` (1,844, 35.8%) together account for **90.7%** of the entire dataset.
- **Severely minority classes:** `Grooves` (8 images), `Joints` (11 images), and `Cracks` (40 images) together make up only **1.14%** of the dataset.
- Without balancing/capping and class-aware augmentation, a classifier will heavily favor `Flakings` and `Squats` and miss rare defects like `Grooves`, `Joints`, and `Cracks`.

## 3. Image Formats, Color Modes, and Dimensions

- **Formats:** {"JPEG": 5153}
- **Color modes:** {"RGB": 5153}
- **Unique image dimensions:** 1

| Dimensions (W×H) | Count |
| :--- | ---: |
| 1280x720 | 5,153 |

## 4. Corrupted Images

- **Total corrupted / unreadable files:** 0
- All images opened and decoded cleanly with PIL.

## 5. Duplicate & Near-Duplicate Analysis

- **Exact MD5 duplicate groups:** 2
- **Extra exact duplicate files (MD5):** 2 (2 within-class)
- **Cross-class exact MD5 duplicate groups:** 0
- **Exact perceptual dHash (64-bit) extra files:** 21
- **Cross-class exact dHash groups:** 2

## 6. Source-Video Grouping & Sequential Frame Analysis

Filenames follow the pattern `<index>.MOV_<timestamp>_<frame_number>.JPEG`, confirming that images were extracted directly from video recordings.

- **Adjacent sequential frame pairs (`frame_n` and `frame_n+1` in same source/class):** 4,705
- **Mean dHash Hamming distance between consecutive frames (0–64):** 9.0
- **Consecutive pairs with Hamming ≤ 8 (high visual similarity):** 2,331 (49.5%)
- **Consecutive pairs with Hamming ≤ 4 (near-identical):** 614 (13.1%)
- **Exact `(source_id, frame_number)` appearing in multiple class folders:** 0

### Recordings Shared Across Classes

| Source Recording ID | Cracks | Flakings | Grooves | Joints | Shellings | Spallings | Squats | Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1.MOV_20201221091849` | 0 | 1284 | 0 | 7 | 67 | 36 | 242 | 1636 |
| `1.MOV_20201221091849_8194-GI6khr` | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| `1.MOV_20201221091849_8387-49TCA6` | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 |
| `3.MOV_20201221130147` | 0 | 196 | 0 | 0 | 17 | 40 | 100 | 353 |
| `4.MOV_20201222164809` | 0 | 80 | 8 | 0 | 0 | 8 | 37 | 133 |
| `5.MOV_20201223130541` | 0 | 933 | 0 | 0 | 43 | 154 | 778 | 1908 |
| `6.MOV_20201227192101` | 0 | 18 | 0 | 0 | 0 | 48 | 432 | 498 |
| `7.MOV_20201228114152` | 40 | 318 | 0 | 4 | 3 | 5 | 253 | 623 |

### Per-Class Source Recording Details

- **Cracks** (40 images, 1 bursts): `7.MOV_20201228114152` (40)
- **Flakings** (2829 images, 70 bursts): `1.MOV_20201221091849` (1284), `3.MOV_20201221130147` (196), `4.MOV_20201222164809` (80), `5.MOV_20201223130541` (933), `6.MOV_20201227192101` (18), `7.MOV_20201228114152` (318)
- **Grooves** (8 images, 1 bursts): `4.MOV_20201222164809` (8)
- **Joints** (11 images, 2 bursts): `1.MOV_20201221091849` (7), `7.MOV_20201228114152` (4)
- **Shellings** (130 images, 22 bursts): `1.MOV_20201221091849` (67), `3.MOV_20201221130147` (17), `5.MOV_20201223130541` (43), `7.MOV_20201228114152` (3)
- **Spallings** (291 images, 29 bursts): `1.MOV_20201221091849` (36), `3.MOV_20201221130147` (40), `4.MOV_20201222164809` (8), `5.MOV_20201223130541` (154), `6.MOV_20201227192101` (48), `7.MOV_20201228114152` (5)
- **Squats** (1844 images, 215 bursts): `1.MOV_20201221091849` (242), `1.MOV_20201221091849_8194-GI6khr` (1), `1.MOV_20201221091849_8387-49TCA6` (1), `3.MOV_20201221130147` (100), `4.MOV_20201222164809` (37), `5.MOV_20201223130541` (778), `6.MOV_20201227192101` (432), `7.MOV_20201228114152` (253)

## 7. Conservative Splitting Strategy & Limitations

Because `Cracks` (1 recording, 1 burst of 40 frames) and `Grooves` (1 recording, 1 burst of 8 frames) cannot be split by independent source video without removing those classes completely from training or evaluation:

1. **Primary rule — Leakage-aware block splitting:** Never perform a random image-level shuffle split across sequential frames. Group frames by contiguous burst (`source_id` + frame gap > 10).
2. **Multi-burst classes (`Flakings`, `Squats`, `Spallings`, `Shellings`, `Joints`):** Assign whole bursts to `train`, `val`, and `test` whenever possible so adjacent frames stay in the same split.
3. **Single-burst classes (`Cracks`, `Grooves`):** Split sequentially by **time-ordered blocks with a small buffer gap** (discarding/holding boundary frames between blocks where feasible) so at least 1–2 frames exist in `val` and `test` while maximizing temporal separation from `train`. Explicitly note that these splits are **NOT** from independent videos and are statistically unreliable due to tiny sample size (`Grooves`: 8 total, `Joints`: 11 total, `Cracks`: 40 total).
4. **Same-source cross-class observation:** All classes share the same underlying `.MOV` recordings captured on the same camera/track session(s). Therefore, the classifier may partially learn background cues (lighting, ballast, rail angle, timestamp region) rather than purely generalizable defect morphology.
5. **Class balancing:** Cap/subsample redundant consecutive frames from majority classes (`Flakings`, `Squats`) in `train` (and keep validation/test representative without synthetic oversampling) so minority classes are not completely overwhelmed during training, while ensuring fast CPU training on the Intel Core i5-7200U.

## 8. Suitability for Model Training

- **Suitable for:** Building and validating an end-to-end **prototype** YOLO26 classification pipeline (`yolo26n-cls.pt`) and demonstrating real inference, Grad-CAM explainability, video frame inspection, and reporting.
- **NOT suitable for:** Claiming production railway safety performance, engineering certification, or strong generalization to unseen tracks/cameras. Independent multi-track recordings and significantly more samples for `Grooves`, `Joints`, `Cracks`, and `Shellings` are required before any real-world deployment.
