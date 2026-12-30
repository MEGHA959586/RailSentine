"""
Ultralytics YOLO26 Classification training and independent-test evaluation pipeline.

Uses pretrained yolo26n-cls.pt (NEVER silently replaces with YOLOv8/YOLO11).
Verifies Ultralytics YOLO26 support before starting.
Saves:
- models/best.pt (best checkpoint)
- models/last.pt (final checkpoint)
- models/model_metadata.json (class mapping, hyperparams, hardware, timestamps)
- outputs/training/evaluation_metrics.json (real val + test metrics)
- outputs/training/charts/*.png (loss, accuracy, confusion matrix, per-class metrics)
- documentation/model_evaluation_report.md
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from training.analyze_dataset import load_config

ROOT_DIR = Path(__file__).resolve().parent.parent


def verify_yolo26_support() -> str:
    import ultralytics
    from ultralytics import YOLO

    ver = ultralytics.__version__
    print(f"Ultralytics version: {ver}")
    print(f"PyTorch version: {torch.__version__} | CUDA available: {torch.cuda.is_available()}")
    # Verify YOLO26 weights can be loaded directly (will download once if absent)
    weights_name = "yolo26n-cls.pt"
    print(f"Verifying YOLO26 classification checkpoint: {weights_name} ...")
    model = YOLO(weights_name)
    task = getattr(model, "task", None)
    print(f"Loaded {weights_name} successfully (task={task}, model_type={type(model.model).__name__})")
    if task != "classify":
        raise RuntimeError(f"Expected classify task for {weights_name}, got: {task}")
    return ver


def evaluate_split(model, split_dir: Path, class_names: List[str], img_size: int, split_label: str) -> dict:
    """Evaluate trained YOLO26 classifier on a processed_data/{split} directory."""
    y_true: List[int] = []
    y_pred: List[int] = []
    y_probs: List[List[float]] = []
    per_image_paths: List[str] = []

    cls_to_idx = {name: i for i, name in enumerate(class_names)}
    model_names = model.names  # dict index -> name (alphabetical order from folder names)
    # Build mapping from model output index -> project canonical class index
    model_idx_to_canon = {}
    for m_idx, m_name in model_names.items():
        if m_name in cls_to_idx:
            model_idx_to_canon[int(m_idx)] = cls_to_idx[m_name]

    image_entries = []
    for cls in class_names:
        cdir = split_dir / cls
        if not cdir.exists():
            continue
        for p in sorted(cdir.glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                image_entries.append((p, cls_to_idx[cls]))

    if not image_entries:
        raise RuntimeError(f"No evaluation images found in {split_dir}")

    t0 = time.perf_counter()
    for p, true_idx in image_entries:
        res = model.predict(source=str(p), imgsz=img_size, verbose=False)[0]
        raw_probs = res.probs.data.cpu().numpy()
        canon_probs = np.zeros(len(class_names), dtype=np.float32)
        for m_idx, val in enumerate(raw_probs):
            if m_idx in model_idx_to_canon:
                canon_probs[model_idx_to_canon[m_idx]] = float(val)
        pred_idx = int(np.argmax(canon_probs))
        y_true.append(true_idx)
        y_pred.append(pred_idx)
        y_probs.append(canon_probs.tolist())
        per_image_paths.append(str(p.relative_to(ROOT_DIR)).replace("\\", "/"))

    elapsed = time.perf_counter() - t0
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    y_probs_arr = np.array(y_probs)

    top1 = float(accuracy_score(y_true_arr, y_pred_arr))
    # Top-5 accuracy
    top5_hits = 0
    k = min(5, len(class_names))
    for i, true_i in enumerate(y_true_arr):
        top_k = np.argsort(y_probs_arr[i])[::-1][:k]
        if true_i in top_k:
            top5_hits += 1
    top5 = float(top5_hits / len(y_true_arr))

    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, average="weighted", zero_division=0
    )

    labels_all = list(range(len(class_names)))
    p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(
        y_true_arr, y_pred_arr, labels=labels_all, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=labels_all)

    per_class = []
    for i, name in enumerate(class_names):
        per_class.append({
            "class_index": i,
            "class_name": name,
            "precision": round(float(p_cls[i]), 4),
            "recall": round(float(r_cls[i]), 4),
            "f1_score": round(float(f_cls[i]), 4),
            "support": int(sup_cls[i]),
        })

    return {
        "split": split_label,
        "num_samples": len(y_true),
        "inference_time_sec": round(elapsed, 2),
        "avg_ms_per_image": round(1000.0 * elapsed / len(y_true), 2),
        "top1_accuracy": round(top1, 4),
        "top5_accuracy": round(top5, 4),
        "precision_macro": round(float(prec_macro), 4),
        "recall_macro": round(float(rec_macro), 4),
        "f1_macro": round(float(f1_macro), 4),
        "precision_weighted": round(float(prec_w), 4),
        "recall_weighted": round(float(rec_w), 4),
        "f1_weighted": round(float(f1_w), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def generate_charts(results_csv: Path, val_metrics: dict, test_metrics: dict, class_names: List[str], charts_dir: Path) -> List[str]:
    charts_dir.mkdir(parents=True, exist_ok=True)
    generated = []

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "#f8fafc",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "font.size": 10,
    })

    # 1 & 2 & 3: Training curves from results.csv
    if results_csv.exists():
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        epochs = df["epoch"].values if "epoch" in df.columns else np.arange(1, len(df) + 1)

        if "train/loss" in df.columns:
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            ax.plot(epochs, df["train/loss"], marker="o", linewidth=2, color="#1d4ed8", label="Training Loss")
            ax.set_title("YOLO26 Classification — Training Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend()
            p = charts_dir / "training_loss.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            generated.append(p.name)

        if "val/loss" in df.columns:
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            ax.plot(epochs, df["val/loss"], marker="s", linewidth=2, color="#dc2626", label="Validation Loss")
            if "train/loss" in df.columns:
                ax.plot(epochs, df["train/loss"], linestyle="--", alpha=0.65, color="#1d4ed8", label="Training Loss (ref)")
            ax.set_title("YOLO26 Classification — Validation Loss")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Loss")
            ax.legend()
            p = charts_dir / "validation_loss.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            generated.append(p.name)

        if "metrics/accuracy_top1" in df.columns:
            fig, ax = plt.subplots(figsize=(7.5, 4.5))
            ax.plot(epochs, df["metrics/accuracy_top1"] * 100.0, marker="o", linewidth=2, color="#059669", label="Top-1 Accuracy (%)")
            if "metrics/accuracy_top5" in df.columns:
                ax.plot(epochs, df["metrics/accuracy_top5"] * 100.0, marker="^", linewidth=2, color="#0284c7", label="Top-5 Accuracy (%)")
            ax.set_title("YOLO26 Classification — Validation Accuracy")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Accuracy (%)")
            ax.set_ylim(0, 105)
            ax.legend()
            p = charts_dir / "accuracy_curve.png"
            fig.tight_layout()
            fig.savefig(p, dpi=140)
            plt.close(fig)
            generated.append(p.name)

    # 4: Confusion matrix (test split)
    cm = np.array(test_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(7.5, 6.2))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set(
        xticks=np.arange(len(class_names)),
        yticks=np.arange(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        ylabel="True Defect Class",
        xlabel="Predicted Defect Class",
        title="Confusion Matrix — Held-Out Test Split (Preliminary)",
    )
    plt.setp(ax.get_xticklabels(), rotation=35, ha="right", rotation_mode="anchor")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 1.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"), ha="center", va="center", color="white" if cm[i, j] > thresh else "#0f172a")
    p = charts_dir / "confusion_matrix.png"
    fig.tight_layout()
    fig.savefig(p, dpi=140)
    plt.close(fig)
    generated.append(p.name)

    # 5: Per-class F1 / Precision / Recall chart (test split)
    pc = test_metrics["per_class"]
    x = np.arange(len(class_names))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    ax.bar(x - width, [d["precision"] for d in pc], width, label="Precision", color="#2563eb")
    ax.bar(x, [d["recall"] for d in pc], width, label="Recall", color="#059669")
    ax.bar(x + width, [d["f1_score"] for d in pc], width, label="F1-Score", color="#f59e0b")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d['class_name']}\n(n={d['support']})" for d in pc], fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score (0–1)")
    ax.set_title("Per-Class Performance — Held-Out Test Split (Preliminary)")
    ax.legend()
    p = charts_dir / "per_class_performance.png"
    fig.tight_layout()
    fig.savefig(p, dpi=140)
    plt.close(fig)
    generated.append(p.name)

    return generated


def write_evaluation_report(metadata: dict, val_m: dict, test_m: dict, charts: List[str], training_history: List[dict]) -> None:
    report_path = ROOT_DIR / "documentation" / "model_evaluation_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Model Evaluation Report — YOLO26 Classification (`yolo26n-cls.pt`)",
        "",
        f"**Evaluated:** {metadata['trained_at']}  ",
        f"**Base weights:** `{metadata['base_weights']}` (Ultralytics {metadata['ultralytics_version']})  ",
        f"**Trained checkpoint:** `{metadata['model_path']}`  ",
        f"**Hardware:** {metadata['device_info']}  ",
        f"**Training duration:** {metadata['training_duration_sec']:.1f} s ({metadata['epochs']} epochs, imgsz={metadata['img_size']}, batch={metadata['batch_size']})",
        "",
        "> **PRELIMINARY EVALUATION NOTICE**  ",
        "> As documented in `documentation/dataset_analysis_report.md`, all seven classes originate from a small set of `.MOV` recordings. "
        "`Cracks` (40 images) and `Grooves` (8 images) each come from a **single recording**, and `Joints` (11 images) comes from 2 recordings. "
        "Therefore, these metrics represent **preliminary prototype performance** under a conservative burst/block split — **not** an independent multi-track safety benchmark.",
        "",
        "## 1. Summary Metrics (Validation vs. Held-Out Test)",
        "",
        "| Metric | Validation Split | Held-Out Test Split |",
        "| :--- | ---: | ---: |",
        f"| Samples Evaluated | {val_m['num_samples']} | {test_m['num_samples']} |",
        f"| Top-1 Accuracy | {val_m['top1_accuracy']*100:.2f}% | {test_m['top1_accuracy']*100:.2f}% |",
        f"| Top-5 Accuracy | {val_m['top5_accuracy']*100:.2f}% | {test_m['top5_accuracy']*100:.2f}% |",
        f"| Precision (Macro) | {val_m['precision_macro']*100:.2f}% | {test_m['precision_macro']*100:.2f}% |",
        f"| Recall (Macro) | {val_m['recall_macro']*100:.2f}% | {test_m['recall_macro']*100:.2f}% |",
        f"| F1-Score (Macro) | {val_m['f1_macro']*100:.2f}% | {test_m['f1_macro']*100:.2f}% |",
        f"| Precision (Weighted) | {val_m['precision_weighted']*100:.2f}% | {test_m['precision_weighted']*100:.2f}% |",
        f"| Recall (Weighted) | {val_m['recall_weighted']*100:.2f}% | {test_m['recall_weighted']*100:.2f}% |",
        f"| F1-Score (Weighted) | {val_m['f1_weighted']*100:.2f}% | {test_m['f1_weighted']*100:.2f}% |",
        f"| Avg Inference Time / Image | {val_m['avg_ms_per_image']:.1f} ms | {test_m['avg_ms_per_image']:.1f} ms |",
        "",
        "## 2. Per-Class Performance (Held-Out Test Split)",
        "",
        "| Class Index | Class Name | Precision | Recall | F1-Score | Test Support |",
        "| :---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for d in test_m["per_class"]:
        lines.append(
            f"| {d['class_index']} | {d['class_name']} | {d['precision']*100:.2f}% | {d['recall']*100:.2f}% | {d['f1_score']*100:.2f}% | {d['support']} |"
        )

    lines += [
        "",
        "## 3. Confusion Matrix (Held-Out Test Split)",
        "",
        "Rows = True Class, Columns = Predicted Class.",
        "",
    ]
    names = metadata["class_names"]
    lines.append("| True \\ Pred | " + " | ".join(names) + " |")
    lines.append("| :--- | " + " | ".join([":---:"] * len(names)) + " |")
    for i, row in enumerate(test_m["confusion_matrix"]):
        lines.append(f"| **{names[i]}** | " + " | ".join(str(v) for v in row) + " |")

    lines += [
        "",
        "## 4. Training Curves & Visual Artifacts",
        "",
        "Generated inside `outputs/training/charts/`:",
        "",
    ]
    for c in charts:
        lines.append(f"- `{c}`")

    if training_history:
        lines += [
            "",
            "## 5. Epoch-by-Epoch Log (from Ultralytics `results.csv`)",
            "",
            "| Epoch | Train Loss | Val Loss | Val Top-1 Acc | Val Top-5 Acc |",
            "| :---: | ---: | ---: | ---: | ---: |",
        ]
        for row in training_history:
            lines.append(
                f"| {row.get('epoch', '')} | {row.get('train_loss', 0):.4f} | {row.get('val_loss', 0):.4f} | "
                f"{row.get('top1', 0)*100:.2f}% | {row.get('top5', 0)*100:.2f}% |"
            )

    lines += [
        "",
        "## 6. Key Limitations & Interpretation",
        "",
        "- **Tiny test support for rare classes:** `Grooves`, `Joints`, and `Cracks` have very few held-out test images, so a single misclassified image shifts their recall/F1 dramatically.",
        "- **Same recording environment:** Background, rail perspective, and camera lighting may correlate with defect classes.",
        "- **Image classification only:** This model assigns one label to the whole image; it does not produce certified bounding-box defect coordinates or physical crack dimensions.",
        "- **Next steps for higher reliability:** Collect independent multi-track recordings with balanced representation across all seven defect classes before any real-world deployment.",
        "",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def train_and_evaluate(
    epochs: int = 12,
    img_size: int = 224,
    batch_size: int = 16,
    lr0: float = 0.001,
    workers: int = 2,
    patience: int = 6,
) -> dict:
    from ultralytics import YOLO

    cfg = load_config()
    class_names: List[str] = cfg["class_names"]
    data_dir = ROOT_DIR / cfg["processed_data_dir"]
    models_dir = ROOT_DIR / cfg["models_dir"]
    out_training = ROOT_DIR / cfg["outputs_dir"] / "training"
    models_dir.mkdir(parents=True, exist_ok=True)
    out_training.mkdir(parents=True, exist_ok=True)

    if not (data_dir / "train").exists() or not (data_dir / "val").exists():
        raise FileNotFoundError(f"Processed dataset missing at {data_dir}. Run training/prepare_dataset.py first.")

    ultra_ver = verify_yolo26_support()
    device = "0" if torch.cuda.is_available() else "cpu"
    device_info = (
        f"CUDA GPU: {torch.cuda.get_device_name(0)}"
        if torch.cuda.is_available()
        else f"CPU ({platform.processor() or platform.machine()}, {torch.get_num_threads()} torch threads)"
    )

    print(f"\nStarting YOLO26 Classification training on {device_info}")
    print(f"  epochs={epochs}, imgsz={img_size}, batch={batch_size}, lr0={lr0}, workers={workers}")

    model = YOLO(cfg["model_base_weights"])
    run_name = "yolo26n_cls_run"
    t_start = time.perf_counter()

    model.train(
        data=str(data_dir),
        epochs=epochs,
        imgsz=img_size,
        batch=batch_size,
        device=device,
        workers=workers,
        patience=patience,
        optimizer="AdamW",
        lr0=lr0,
        lrf=0.05,
        weight_decay=0.0005,
        pretrained=True,
        project=str(out_training),
        name=run_name,
        exist_ok=True,
        seed=42,
        deterministic=True,
        plots=True,
        # Reasonable augmentations for railway surface photos
        fliplr=0.5,
        flipud=0.1,
        degrees=10.0,
        translate=0.08,
        scale=0.2,
        hsv_h=0.015,
        hsv_s=0.35,
        hsv_v=0.3,
        erasing=0.15,
        verbose=True,
    )
    train_duration = time.perf_counter() - t_start

    run_dir = out_training / run_name
    best_src = run_dir / "weights" / "best.pt"
    last_src = run_dir / "weights" / "last.pt"
    best_dst = models_dir / "best.pt"
    last_dst = models_dir / "last.pt"

    if best_src.exists():
        shutil.copy2(best_src, best_dst)
    if last_src.exists():
        shutil.copy2(last_src, last_dst)
    if not best_dst.exists():
        raise FileNotFoundError(f"Expected trained model weights not found at {best_src}")

    print("\nLoading best trained model for independent validation & test evaluation...")
    best_model = YOLO(str(best_dst))

    val_metrics = evaluate_split(best_model, data_dir / "val", class_names, img_size, "val")
    test_metrics = evaluate_split(best_model, data_dir / "test", class_names, img_size, "test")

    # Parse training history from results.csv
    results_csv = run_dir / "results.csv"
    training_history = []
    if results_csv.exists():
        df = pd.read_csv(results_csv)
        df.columns = [c.strip() for c in df.columns]
        for _, row in df.iterrows():
            training_history.append({
                "epoch": int(row["epoch"]) if "epoch" in df.columns else len(training_history) + 1,
                "train_loss": round(float(row.get("train/loss", 0.0)), 4),
                "val_loss": round(float(row.get("val/loss", 0.0)), 4),
                "top1": round(float(row.get("metrics/accuracy_top1", 0.0)), 4),
                "top5": round(float(row.get("metrics/accuracy_top5", 0.0)), 4),
            })

    charts = generate_charts(results_csv, val_metrics, test_metrics, class_names, out_training / "charts")

    metadata = {
        "model_name": "YOLO26n Classification",
        "architecture": type(best_model.model).__name__,
        "base_weights": cfg["model_base_weights"],
        "model_path": "models/best.pt",
        "ultralytics_version": ultra_ver,
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "device_info": device_info,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "training_duration_sec": round(train_duration, 2),
        "epochs": epochs,
        "epochs_completed": len(training_history),
        "img_size": img_size,
        "batch_size": batch_size,
        "learning_rate": lr0,
        "class_names": class_names,
        "class_index_mapping": cfg["classes"],
        "model_internal_names": {str(k): v for k, v in best_model.names.items()},
        "preliminary_notice": True,
    }

    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    eval_payload = {
        "metadata": metadata,
        "validation": val_metrics,
        "test": test_metrics,
        "training_history": training_history,
        "charts": charts,
    }
    with open(out_training / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    write_evaluation_report(metadata, val_metrics, test_metrics, charts, training_history)

    print("\n=== Evaluation Complete ===")
    print(f"  Val Top-1 Accuracy : {val_metrics['top1_accuracy']*100:.2f}% | Macro F1: {val_metrics['f1_macro']*100:.2f}%")
    print(f"  Test Top-1 Accuracy: {test_metrics['top1_accuracy']*100:.2f}% | Macro F1: {test_metrics['f1_macro']*100:.2f}%")
    print(f"  Best weights saved : {best_dst}")
    print(f"  Report saved       : {ROOT_DIR / 'documentation' / 'model_evaluation_report.md'}")
    return eval_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate YOLO26 classification model.")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr0", type=float, default=0.001)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        verify_yolo26_support()
    else:
        train_and_evaluate(
            epochs=args.epochs,
            img_size=args.img_size,
            batch_size=args.batch_size,
            lr0=args.lr0,
            workers=args.workers,
            patience=args.patience,
        )
