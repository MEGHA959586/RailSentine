"""
Comprehensive dataset quality, duplicate, and video-frame leakage analyzer
for the Railway Track Surface Faults Dataset.

Outputs:
- outputs/training/dataset_analysis.json (machine-readable stats for API & UI)
- documentation/dataset_analysis_report.md (human-readable report)
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, UnidentifiedImageError

ROOT_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = ROOT_DIR / "config" / "project_config.json"


def load_config() -> dict:
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_source_and_frame(filename: str) -> Tuple[str, Optional[int]]:
    """
    Parse filenames like '7.MOV_20201228114152_10038.JPEG' into:
      source_id = '7.MOV_20201228114152'
      frame_num = 10038
    Falls back to stem if pattern does not match.
    """
    stem = Path(filename).stem
    m = re.match(r"^(.+\.(?:MOV|MP4|AVI)_[0-9]+)_([0-9]+)$", stem, flags=re.IGNORECASE)
    if m:
        return m.group(1), int(m.group(2))
    m2 = re.match(r"^(.+?)_([0-9]+)$", stem)
    if m2:
        return m2.group(1), int(m2.group(2))
    return stem, None


def compute_dhash(img: Image.Image, hash_size: int = 8) -> int:
    """Compute a 64-bit difference hash (dHash) for near-duplicate detection."""
    gray = img.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    bits = 0
    for b in diff.flatten():
        bits = (bits << 1) | int(b)
    return bits


def hamming_distance(h1: int, h2: int) -> int:
    return (h1 ^ h2).bit_count()


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def find_frame_bursts(frame_nums: List[int], gap_threshold: int = 10) -> List[Tuple[int, int, int]]:
    """Group sorted frame numbers into contiguous bursts separated by > gap_threshold frames."""
    if not frame_nums:
        return []
    nums = sorted(frame_nums)
    bursts = []
    start = prev = nums[0]
    count = 1
    for n in nums[1:]:
        if n - prev <= gap_threshold:
            prev = n
            count += 1
        else:
            bursts.append((start, prev, count))
            start = prev = n
            count = 1
    bursts.append((start, prev, count))
    return bursts


def analyze_dataset() -> dict:
    cfg = load_config()
    ds_dir = ROOT_DIR / cfg["dataset_dir"]
    class_names: List[str] = cfg["class_names"]

    if not ds_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {ds_dir}")

    records = []
    class_counts: Dict[str, int] = {}
    corrupted: List[dict] = []
    formats = Counter()
    modes = Counter()
    dimensions = Counter()
    source_to_classes: Dict[str, Counter] = defaultdict(Counter)
    class_to_sources: Dict[str, Counter] = defaultdict(Counter)
    class_source_frames: Dict[str, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    md5_map: Dict[str, List[dict]] = defaultdict(list)
    dhash_records: List[dict] = []

    brightness_by_class: Dict[str, List[float]] = defaultdict(list)
    edge_var_by_class: Dict[str, List[float]] = defaultdict(list)
    unmapped_dirs = [p.name for p in ds_dir.iterdir() if p.is_dir() and p.name not in class_names]

    # Walk each expected class folder
    for cls in class_names:
        cls_dir = ds_dir / cls
        if not cls_dir.exists():
            class_counts[cls] = 0
            continue
        files = sorted(p for p in cls_dir.rglob("*") if p.is_file())
        class_counts[cls] = len(files)

        for f in files:
            source_id, frame_num = parse_source_and_frame(f.name)
            file_hash = md5_file(f)
            size_bytes = f.stat().st_size
            source_to_classes[source_id][cls] += 1
            class_to_sources[cls][source_id] += 1
            if frame_num is not None:
                class_source_frames[cls][source_id].append(frame_num)

            try:
                with Image.open(f) as img:
                    img.load()
                    fmt = img.format or f.suffix.upper().lstrip(".")
                    w, h = img.size
                    mode = img.mode
                    formats[fmt] += 1
                    modes[mode] += 1
                    dimensions[f"{w}x{h}"] += 1
                    dh = compute_dhash(img)

                    # Lightweight diversity stats on small grayscale thumb
                    thumb = np.asarray(img.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
                    brightness_by_class[cls].append(float(thumb.mean()))
                    # Gradient magnitude variance as rough sharpness/texture indicator
                    gx = np.diff(thumb, axis=1)
                    gy = np.diff(thumb, axis=0)
                    edge_var_by_class[cls].append(float(gx.std() + gy.std()))

                rec = {
                    "class": cls,
                    "filename": f.name,
                    "rel_path": str(f.relative_to(ROOT_DIR)).replace("\\", "/"),
                    "source_id": source_id,
                    "frame_num": frame_num,
                    "width": w,
                    "height": h,
                    "format": fmt,
                    "mode": mode,
                    "size_bytes": size_bytes,
                    "md5": file_hash,
                    "dhash": f"{dh:016x}",
                }
                records.append(rec)
                md5_map[file_hash].append(rec)
                dhash_records.append({"class": cls, "filename": f.name, "source_id": source_id, "frame_num": frame_num, "dhash": dh})
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupted.append({
                    "class": cls,
                    "filename": f.name,
                    "rel_path": str(f.relative_to(ROOT_DIR)).replace("\\", "/"),
                    "error": str(exc),
                })

    # Exact duplicate analysis (MD5)
    exact_dup_groups = {k: v for k, v in md5_map.items() if len(v) > 1}
    exact_dup_extra_files = sum(len(v) - 1 for v in exact_dup_groups.values())
    cross_class_exact_dups = []
    within_class_exact_dups = 0
    for md5_key, items in exact_dup_groups.items():
        classes_in_group = sorted({it["class"] for it in items})
        if len(classes_in_group) > 1:
            cross_class_exact_dups.append({
                "md5": md5_key,
                "classes": classes_in_group,
                "files": [f"{it['class']}/{it['filename']}" for it in items],
            })
        else:
            within_class_exact_dups += len(items) - 1

    # Near-duplicate analysis (dHash Hamming distance <= 4)
    # Use bucketed prefix check for speed while also checking exact dHash matches
    exact_dhash_groups: Dict[int, List[dict]] = defaultdict(list)
    for r in dhash_records:
        exact_dhash_groups[r["dhash"]].append(r)

    exact_dhash_extra = sum(len(v) - 1 for v in exact_dhash_groups.values() if len(v) > 1)
    cross_class_dhash_exact = 0
    for dh_val, items in exact_dhash_groups.items():
        if len({it["class"] for it in items}) > 1:
            cross_class_dhash_exact += 1

    # Consecutive-frame similarity (visual redundancy from video extraction)
    consec_pairs = 0
    consec_near_dup = 0  # hamming <= 8
    consec_very_similar = 0  # hamming <= 4
    consec_distances = []
    by_class_src = defaultdict(list)
    for r in dhash_records:
        if r["frame_num"] is not None:
            by_class_src[(r["class"], r["source_id"])].append(r)
    for key, items in by_class_src.items():
        items.sort(key=lambda x: x["frame_num"])
        for a, b in zip(items, items[1:]):
            if b["frame_num"] - a["frame_num"] == 1:
                dist = hamming_distance(a["dhash"], b["dhash"])
                consec_pairs += 1
                consec_distances.append(dist)
                if dist <= 8:
                    consec_near_dup += 1
                if dist <= 4:
                    consec_very_similar += 1

    # Burst analysis per class & source
    burst_summary = {}
    for cls in class_names:
        cls_bursts = []
        total_bursts = 0
        for src, fnums in sorted(class_source_frames[cls].items()):
            bursts = find_frame_bursts(fnums, gap_threshold=10)
            total_bursts += len(bursts)
            for s, e, cnt in bursts:
                cls_bursts.append({"source_id": src, "start_frame": s, "end_frame": e, "count": cnt})
        burst_summary[cls] = {
            "num_sources": len(class_to_sources[cls]),
            "sources": dict(sorted(class_to_sources[cls].items())),
            "num_bursts_gap10": total_bursts,
            "bursts": cls_bursts,
        }

    # Same-recording frame overlap across different classes (cross-class exact frame check)
    frame_to_classes: Dict[Tuple[str, int], List[str]] = defaultdict(list)
    for r in records:
        if r["frame_num"] is not None:
            frame_to_classes[(r["source_id"], r["frame_num"])].append(r["class"])
    cross_class_same_frame = [
        {"source_id": k[0], "frame_num": k[1], "classes": sorted(set(v))}
        for k, v in frame_to_classes.items()
        if len(set(v)) > 1
    ]

    # Summary stats
    total_files = sum(class_counts.values())
    valid_count = len(records)
    max_cls_count = max(class_counts.values()) if class_counts else 0
    min_cls_count = min((v for v in class_counts.values() if v > 0), default=0)
    imbalance_ratio = round(max_cls_count / min_cls_count, 2) if min_cls_count > 0 else None

    diversity_stats = {}
    for cls in class_names:
        b = brightness_by_class.get(cls, [])
        e = edge_var_by_class.get(cls, [])
        diversity_stats[cls] = {
            "brightness_mean": round(float(np.mean(b)), 2) if b else 0.0,
            "brightness_std": round(float(np.std(b)), 2) if b else 0.0,
            "texture_mean": round(float(np.mean(e)), 2) if e else 0.0,
            "texture_std": round(float(np.std(e)), 2) if e else 0.0,
        }

    # Source video breakdown across all classes
    source_matrix = {
        src: dict(sorted(cls_cnts.items()))
        for src, cls_cnts in sorted(source_to_classes.items())
    }

    analysis = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "dataset_path": cfg["dataset_dir"],
        "unmapped_directories": unmapped_dirs,
        "total_files": total_files,
        "valid_images": valid_count,
        "corrupted_count": len(corrupted),
        "corrupted_files": corrupted,
        "class_names": class_names,
        "class_counts": class_counts,
        "imbalance_ratio_max_to_min": imbalance_ratio,
        "formats": dict(formats.most_common()),
        "color_modes": dict(modes.most_common()),
        "dimensions_top10": dict(dimensions.most_common(10)),
        "unique_dimensions_count": len(dimensions),
        "duplicates": {
            "exact_md5_groups": len(exact_dup_groups),
            "exact_md5_extra_files": exact_dup_extra_files,
            "within_class_exact_dups": within_class_exact_dups,
            "cross_class_exact_dups_count": len(cross_class_exact_dups),
            "cross_class_exact_dups": cross_class_exact_dups[:25],
            "exact_dhash_extra_files": exact_dhash_extra,
            "cross_class_exact_dhash_groups": cross_class_dhash_exact,
        },
        "video_sequence_analysis": {
            "unique_source_recordings": len(source_to_classes),
            "source_to_class_matrix": source_matrix,
            "consecutive_frame_pairs": consec_pairs,
            "consecutive_mean_dhash_distance": round(float(np.mean(consec_distances)), 2) if consec_distances else None,
            "consecutive_near_dup_le8_count": consec_near_dup,
            "consecutive_near_dup_le8_pct": round(100.0 * consec_near_dup / consec_pairs, 2) if consec_pairs else 0.0,
            "consecutive_very_similar_le4_count": consec_very_similar,
            "consecutive_very_similar_le4_pct": round(100.0 * consec_very_similar / consec_pairs, 2) if consec_pairs else 0.0,
            "cross_class_same_source_frame_count": len(cross_class_same_frame),
            "cross_class_same_source_frame_samples": cross_class_same_frame[:20],
            "per_class_bursts": burst_summary,
        },
        "diversity_stats": diversity_stats,
    }

    out_json = ROOT_DIR / "outputs" / "training" / "dataset_analysis.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(analysis, f, indent=2)

    # Save markdown report
    write_markdown_report(analysis)
    print(f"Analysis saved to: {out_json}")
    print(f"Report saved to:   {ROOT_DIR / 'documentation' / 'dataset_analysis_report.md'}")
    return analysis


def write_markdown_report(a: dict) -> None:
    report_path = ROOT_DIR / "documentation" / "dataset_analysis_report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    cls_names = a["class_names"]
    counts = a["class_counts"]
    total = a["total_files"]
    vsa = a["video_sequence_analysis"]
    dup = a["duplicates"]

    lines = [
        "# Dataset Analysis Report — Railway Track Surface Faults Dataset",
        "",
        f"**Generated:** {a['generated_at']}  ",
        f"**Dataset path:** `{a['dataset_path']}`  ",
        "**Original images modified:** No (read-only analysis performed)",
        "",
        "## 1. Executive Summary",
        "",
        f"- **Total image files:** {total:,}",
        f"- **Valid readable images:** {a['valid_images']:,}",
        f"- **Corrupted / unreadable images:** {a['corrupted_count']}",
        f"- **Number of classes:** {len(cls_names)}",
        f"- **Unique source video recordings detected:** {vsa['unique_source_recordings']}",
        f"- **Class imbalance ratio (largest / smallest):** {a['imbalance_ratio_max_to_min']}:1",
        f"- **Exact MD5 duplicate extra files:** {dup['exact_md5_extra_files']} (cross-class exact duplicate groups: {dup['cross_class_exact_dups_count']})",
        f"- **Same source video + same frame number appearing in multiple classes:** {vsa['cross_class_same_source_frame_count']}",
        "",
        "> **CRITICAL DATA LEAKAGE & LIMITATION WARNING**  ",
        "> Every class in this dataset consists of sequential frame bursts extracted from only "
        f"**{vsa['unique_source_recordings']} source `.MOV` recordings**. "
        "Several classes are severely under-represented and come from **1–2 recordings only** "
        "(`Cracks`: 1 recording, `Grooves`: 1 recording, `Joints`: 2 recordings). "
        "A random image-level split would put adjacent video frames into both training and test sets, "
        "causing severe data leakage and unrealistically inflated accuracy. "
        "Any evaluation on this dataset must therefore be treated as **preliminary**, not as proof of "
        "generalization to unseen railway tracks, cameras, lighting, or operating environments.",
        "",
        "## 2. Per-Class Image Counts & Source Grouping",
        "",
        "| Class Index | Class Name | Image Count | % of Dataset | Source Recordings | Contiguous Bursts (gap ≤ 10) | Mean Brightness | Texture Std |",
        "| :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for idx, cls in enumerate(cls_names):
        cnt = counts.get(cls, 0)
        pct = (100.0 * cnt / total) if total else 0.0
        bs = vsa["per_class_bursts"][cls]
        ds = a["diversity_stats"][cls]
        lines.append(
            f"| {idx} | {cls} | {cnt:,} | {pct:.2f}% | {bs['num_sources']} | {bs['num_bursts_gap10']} | {ds['brightness_mean']:.1f} | {ds['texture_mean']:.1f} |"
        )

    lines += [
        "",
        "### Class Imbalance Observations",
        "",
        f"- **Majority classes:** `Flakings` ({counts['Flakings']:,}, {100*counts['Flakings']/total:.1f}%) and `Squats` ({counts['Squats']:,}, {100*counts['Squats']/total:.1f}%) together account for **{100*(counts['Flakings']+counts['Squats'])/total:.1f}%** of the entire dataset.",
        f"- **Severely minority classes:** `Grooves` ({counts['Grooves']} images), `Joints` ({counts['Joints']} images), and `Cracks` ({counts['Cracks']} images) together make up only **{100*(counts['Grooves']+counts['Joints']+counts['Cracks'])/total:.2f}%** of the dataset.",
        f"- Without balancing/capping and class-aware augmentation, a classifier will heavily favor `Flakings` and `Squats` and miss rare defects like `Grooves`, `Joints`, and `Cracks`.",
        "",
        "## 3. Image Formats, Color Modes, and Dimensions",
        "",
        f"- **Formats:** {json.dumps(a['formats'])}",
        f"- **Color modes:** {json.dumps(a['color_modes'])}",
        f"- **Unique image dimensions:** {a['unique_dimensions_count']}",
        "",
        "| Dimensions (W×H) | Count |",
        "| :--- | ---: |",
    ]
    for dim, cnt in a["dimensions_top10"].items():
        lines.append(f"| {dim} | {cnt:,} |")

    lines += [
        "",
        "## 4. Corrupted Images",
        "",
        f"- **Total corrupted / unreadable files:** {a['corrupted_count']}",
    ]
    if a["corrupted_files"]:
        lines.append("")
        for cf in a["corrupted_files"][:20]:
            lines.append(f"- `{cf['rel_path']}` — {cf['error']}")
    else:
        lines.append("- All images opened and decoded cleanly with PIL.")

    lines += [
        "",
        "## 5. Duplicate & Near-Duplicate Analysis",
        "",
        f"- **Exact MD5 duplicate groups:** {dup['exact_md5_groups']}",
        f"- **Extra exact duplicate files (MD5):** {dup['exact_md5_extra_files']} ({dup['within_class_exact_dups']} within-class)",
        f"- **Cross-class exact MD5 duplicate groups:** {dup['cross_class_exact_dups_count']}",
        f"- **Exact perceptual dHash (64-bit) extra files:** {dup['exact_dhash_extra_files']}",
        f"- **Cross-class exact dHash groups:** {dup['cross_class_exact_dhash_groups']}",
        "",
    ]
    if dup["cross_class_exact_dups"]:
        lines.append("### Cross-Class Exact Duplicate Samples (label conflict risk)")
        lines.append("")
        for g in dup["cross_class_exact_dups"][:10]:
            lines.append(f"- Classes `{g['classes']}`: {', '.join(f'`{f}`' for f in g['files'])}")
        lines.append("")

    lines += [
        "## 6. Source-Video Grouping & Sequential Frame Analysis",
        "",
        "Filenames follow the pattern `<index>.MOV_<timestamp>_<frame_number>.JPEG`, confirming that images were extracted directly from video recordings.",
        "",
        f"- **Adjacent sequential frame pairs (`frame_n` and `frame_n+1` in same source/class):** {vsa['consecutive_frame_pairs']:,}",
        f"- **Mean dHash Hamming distance between consecutive frames (0–64):** {vsa['consecutive_mean_dhash_distance']}",
        f"- **Consecutive pairs with Hamming ≤ 8 (high visual similarity):** {vsa['consecutive_near_dup_le8_count']:,} ({vsa['consecutive_near_dup_le8_pct']:.1f}%)",
        f"- **Consecutive pairs with Hamming ≤ 4 (near-identical):** {vsa['consecutive_very_similar_le4_count']:,} ({vsa['consecutive_very_similar_le4_pct']:.1f}%)",
        f"- **Exact `(source_id, frame_number)` appearing in multiple class folders:** {vsa['cross_class_same_source_frame_count']}",
        "",
    ]
    if vsa["cross_class_same_source_frame_samples"]:
        lines.append("### Same Source Frame Assigned to Multiple Classes (samples)")
        lines.append("")
        for item in vsa["cross_class_same_source_frame_samples"][:10]:
            lines.append(f"- `{item['source_id']}` frame `{item['frame_num']}` → classes `{item['classes']}`")
        lines.append("")

    lines += [
        "### Recordings Shared Across Classes",
        "",
        "| Source Recording ID | Cracks | Flakings | Grooves | Joints | Shellings | Spallings | Squats | Total |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for src, cls_map in vsa["source_to_class_matrix"].items():
        row_total = sum(cls_map.values())
        vals = " | ".join(str(cls_map.get(c, 0)) for c in cls_names)
        lines.append(f"| `{src}` | {vals} | {row_total} |")

    lines += [
        "",
        "### Per-Class Source Recording Details",
        "",
    ]
    for cls in cls_names:
        bs = vsa["per_class_bursts"][cls]
        src_str = ", ".join(f"`{s}` ({n})" for s, n in bs["sources"].items())
        lines.append(f"- **{cls}** ({counts[cls]} images, {bs['num_bursts_gap10']} bursts): {src_str}")

    lines += [
        "",
        "## 7. Conservative Splitting Strategy & Limitations",
        "",
        "Because `Cracks` (1 recording, 1 burst of 40 frames) and `Grooves` (1 recording, 1 burst of 8 frames) cannot be split by independent source video without removing those classes completely from training or evaluation:",
        "",
        "1. **Primary rule — Leakage-aware block splitting:** Never perform a random image-level shuffle split across sequential frames. Group frames by contiguous burst (`source_id` + frame gap > 10).",
        "2. **Multi-burst classes (`Flakings`, `Squats`, `Spallings`, `Shellings`, `Joints`):** Assign whole bursts to `train`, `val`, and `test` whenever possible so adjacent frames stay in the same split.",
        "3. **Single-burst classes (`Cracks`, `Grooves`):** Split sequentially by **time-ordered blocks with a small buffer gap** (discarding/holding boundary frames between blocks where feasible) so at least 1–2 frames exist in `val` and `test` while maximizing temporal separation from `train`. Explicitly note that these splits are **NOT** from independent videos and are statistically unreliable due to tiny sample size (`Grooves`: 8 total, `Joints`: 11 total, `Cracks`: 40 total).",
        "4. **Same-source cross-class observation:** All classes share the same underlying `.MOV` recordings captured on the same camera/track session(s). Therefore, the classifier may partially learn background cues (lighting, ballast, rail angle, timestamp region) rather than purely generalizable defect morphology.",
        "5. **Class balancing:** Cap/subsample redundant consecutive frames from majority classes (`Flakings`, `Squats`) in `train` (and keep validation/test representative without synthetic oversampling) so minority classes are not completely overwhelmed during training, while ensuring fast CPU training on the Intel Core i5-7200U.",
        "",
        "## 8. Suitability for Model Training",
        "",
        "- **Suitable for:** Building and validating an end-to-end **prototype** YOLO26 classification pipeline (`yolo26n-cls.pt`) and demonstrating real inference, Grad-CAM explainability, video frame inspection, and reporting.",
        "- **NOT suitable for:** Claiming production railway safety performance, engineering certification, or strong generalization to unseen tracks/cameras. Independent multi-track recordings and significantly more samples for `Grooves`, `Joints`, `Cracks`, and `Shellings` are required before any real-world deployment.",
        "",
    ]

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    analyze_dataset()
