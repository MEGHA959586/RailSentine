"""
Safe, leakage-aware dataset preprocessing and splitting for RailwayInspectionAI.

Rules:
- Never modify, rename, delete, or overwrite original images in datasets/.
- Write processed copies to processed_data/{train,val,test}/{class_name}/.
- Group sequential frames from the same source video into contiguous bursts
  (gap threshold = 10 frames) so adjacent frames never leak across splits.
- For single-burst classes (Cracks, Grooves), use time-ordered block splitting
  with a small buffer gap to maximize temporal separation (and explicitly record
  that evaluation for those classes is NOT from independent videos).
- Remove exact MD5 duplicates within processed copies (preferring the first occurrence;
  if an exact duplicate exists across multiple classes, flag and exclude from val/test).
- Apply conservative majority-class subsampling (evenly spaced across bursts) in `train`
  only, plus deterministic preprocessing (RGB conversion + resize cap).
- Save full split manifest to outputs/training/split_manifest.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple

from PIL import Image, UnidentifiedImageError

from training.analyze_dataset import find_frame_bursts, load_config, parse_source_and_frame

ROOT_DIR = Path(__file__).resolve().parent.parent


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def assign_bursts_to_splits(
    bursts: List[dict],
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> Dict[str, List[dict]]:
    """
    Assign whole bursts to train / val / test.
    Uses a greedy block assignment trying to respect target ratios while guaranteeing
    at least 1 burst in train, and when >= 3 bursts exist, at least 1 in val and 1 in test.
    """
    # Sort descending by count for stable greedy packing, tie-break deterministically by key
    ordered = sorted(bursts, key=lambda b: (-b["count"], b["source_id"], b["start_frame"]))
    total = sum(b["count"] for b in ordered)
    targets = {
        "train": total * (1.0 - val_ratio - test_ratio),
        "val": total * val_ratio,
        "test": total * test_ratio,
    }
    assigned = {"train": [], "val": [], "test": []}
    counts = {"train": 0, "val": 0, "test": 0}

    # Ensure largest burst always goes to train
    if ordered:
        first = ordered[0]
        assigned["train"].append(first)
        counts["train"] += first["count"]
        remaining = ordered[1:]
    else:
        remaining = []

    # Assign next bursts to keep val/test filled if >= 3 bursts exist
    if len(ordered) >= 3:
        # Sort remaining ascending or pick smallest suitable for val/test first so large bursts stay in train
        rem_small = sorted(remaining, key=lambda b: (b["count"], b["source_id"], b["start_frame"]))
        assigned["val"].append(rem_small[0])
        counts["val"] += rem_small[0]["count"]
        assigned["test"].append(rem_small[1])
        counts["test"] += rem_small[1]["count"]
        remaining = rem_small[2:]
        remaining.sort(key=lambda b: (-b["count"], b["source_id"], b["start_frame"]))
    elif len(ordered) == 2:
        assigned["val"].append(remaining[0])
        counts["val"] += remaining[0]["count"]
        remaining = []

    for b in remaining:
        # Pick split with largest deficit (target - current)
        best_split = max(
            ("train", "val", "test"),
            key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1.0),
        )
        assigned[best_split].append(b)
        counts[best_split] += b["count"]

    return assigned


def split_single_burst_temporal(items: List[dict], buffer_frames: int = 1) -> Tuple[Dict[str, List[dict]], List[dict]]:
    """
    Time-ordered block split for classes with only 1-2 bursts (e.g., Cracks=40, Grooves=8).
    Places early block in train, optional buffer gap excluded, middle in val,
    optional buffer gap excluded, end in test (or adapts for very tiny n <= 12).
    """
    items = sorted(items, key=lambda x: (x["source_id"], x["frame_num"] if x["frame_num"] is not None else 0, x["filename"]))
    n = len(items)
    dropped_buffer: List[dict] = []

    if n < 3:
        return {"train": items, "val": [], "test": []}, []

    if n <= 10:
        # E.g. Grooves (n=8): 5 train, 1 buffer, 1 val, 1 test (conserves frames while avoiding adjacency to train)
        if n == 8:
            return {
                "train": items[:5],
                "val": [items[6]],
                "test": [items[7]],
            }, [items[5]]
        val_idx = n - 2
        test_idx = n - 1
        return {
            "train": items[: max(1, val_idx - 1)],
            "val": [items[val_idx]],
            "test": [items[test_idx]],
        }, items[max(1, val_idx - 1) : val_idx]

    # Larger single burst (e.g., Cracks n=40): 70% train / buffer / 15% val / buffer / 15% test
    buf = min(buffer_frames, max(1, n // 15))
    usable = n - 2 * buf
    n_train = max(1, int(round(usable * 0.70)))
    n_val = max(1, int(round(usable * 0.15)))
    n_test = max(1, usable - n_train - n_val)
    if n_train + buf + n_val + buf + n_test > n:
        n_train = n - 2 * buf - n_val - n_test

    t_end = n_train
    v_start = t_end + buf
    v_end = v_start + n_val
    te_start = v_end + buf

    dropped_buffer.extend(items[t_end:v_start])
    dropped_buffer.extend(items[v_end:te_start])
    return {
        "train": items[:t_end],
        "val": items[v_start:v_end],
        "test": items[te_start:],
    }, dropped_buffer


def evenly_subsample(items: List[dict], max_count: int) -> List[dict]:
    """Deterministically subsample evenly spaced items across ordered frames/bursts."""
    if max_count <= 0 or len(items) <= max_count:
        return items
    items_sorted = sorted(items, key=lambda x: (x["source_id"], x["frame_num"] if x["frame_num"] is not None else 0, x["filename"]))
    step = len(items_sorted) / max_count
    chosen = []
    seen = set()
    for i in range(max_count):
        idx = min(len(items_sorted) - 1, int(math.floor(i * step)))
        if idx not in seen:
            seen.add(idx)
            chosen.append(items_sorted[idx])
    return chosen


def save_processed_image(src_path: Path, dst_path: Path, img_size: int = 224) -> None:
    """Copy image as clean RGB JPEG resized with aspect-preserving pad/center crop not needed —
    use direct max-edge resize keeping aspect ratio so YOLO's classify transforms work cleanly."""
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(src_path) as img:
        rgb = img.convert("RGB")
        # Keep slightly larger than target img_size so RandomResizedCrop/augmentation has margin
        target_max = max(img_size, 320)
        w, h = rgb.size
        if max(w, h) > target_max:
            scale = target_max / max(w, h)
            rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BILINEAR)
        rgb.save(dst_path, format="JPEG", quality=92, optimize=True)


def prepare_dataset(
    img_size: int = 224,
    max_train_per_class: int = 300,
    max_eval_per_class: int = 120,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    gap_threshold: int = 10,
    oversample_min_train: int = 0,
    clean: bool = True,
) -> dict:
    cfg = load_config()
    ds_dir = ROOT_DIR / cfg["dataset_dir"]
    out_dir = ROOT_DIR / cfg["processed_data_dir"]
    class_names: List[str] = cfg["class_names"]

    if clean and out_dir.exists():
        shutil.rmtree(out_dir)
    for split in ("train", "val", "test"):
        for cls in class_names:
            (out_dir / split / cls).mkdir(parents=True, exist_ok=True)

    # 1. Scan and validate all files (never modify originals)
    valid_by_class: Dict[str, List[dict]] = defaultdict(list)
    corrupted_skipped: List[dict] = []
    md5_seen_by_class: Dict[str, Dict[str, dict]] = defaultdict(dict)
    md5_classes: Dict[str, set] = defaultdict(set)
    within_dups_removed = 0

    all_scanned = []
    for cls in class_names:
        cls_dir = ds_dir / cls
        if not cls_dir.exists():
            continue
        for f in sorted(p for p in cls_dir.rglob("*") if p.is_file()):
            file_hash = md5_file(f)
            try:
                with Image.open(f) as img:
                    img.verify()
                source_id, frame_num = parse_source_and_frame(f.name)
                rec = {
                    "class": cls,
                    "filename": f.name,
                    "src_path": f,
                    "rel_path": str(f.relative_to(ROOT_DIR)).replace("\\", "/"),
                    "source_id": source_id,
                    "frame_num": frame_num,
                    "md5": file_hash,
                }
                all_scanned.append(rec)
                md5_classes[file_hash].add(cls)
            except (UnidentifiedImageError, OSError, ValueError) as exc:
                corrupted_skipped.append({"rel_path": str(f.relative_to(ROOT_DIR)), "error": str(exc)})

    cross_class_dups_md5 = {h for h, cs in md5_classes.items() if len(cs) > 1}
    cross_class_dups_excluded = 0

    for rec in all_scanned:
        cls = rec["class"]
        h = rec["md5"]
        if h in cross_class_dups_md5:
            cross_class_dups_excluded += 1
            continue
        if h in md5_seen_by_class[cls]:
            within_dups_removed += 1
            continue
        md5_seen_by_class[cls][h] = rec
        valid_by_class[cls].append(rec)

    # 2. Leakage-aware splitting per class
    split_records: Dict[str, Dict[str, List[dict]]] = {"train": {}, "val": {}, "test": {}}
    class_split_notes: Dict[str, dict] = {}
    buffer_dropped_total = 0

    for cls in class_names:
        items = valid_by_class.get(cls, [])
        # Group by source_id then bursts
        by_src = defaultdict(list)
        for it in items:
            by_src[it["source_id"]].append(it)

        bursts = []
        for src, sitems in sorted(by_src.items()):
            fnums = [x["frame_num"] for x in sitems if x["frame_num"] is not None]
            if len(fnums) == len(sitems) and fnums:
                src_bursts = find_frame_bursts(fnums, gap_threshold=gap_threshold)
                frame_map = {x["frame_num"]: x for x in sitems}
                for start_f, end_f, _ in src_bursts:
                    b_items = [frame_map[fn] for fn in sorted(frame_map) if start_f <= fn <= end_f]
                    bursts.append({
                        "source_id": src,
                        "start_frame": start_f,
                        "end_frame": end_f,
                        "count": len(b_items),
                        "items": b_items,
                    })
            else:
                bursts.append({
                    "source_id": src,
                    "start_frame": 0,
                    "end_frame": len(sitems),
                    "count": len(sitems),
                    "items": sitems,
                })

        unique_sources = sorted(by_src.keys())
        if len(bursts) >= 3:
            b_assign = assign_bursts_to_splits(bursts, val_ratio=val_ratio, test_ratio=test_ratio)
            raw_train = [x for b in b_assign["train"] for x in b["items"]]
            raw_val = [x for b in b_assign["val"] for x in b["items"]]
            raw_test = [x for b in b_assign["test"] for x in b["items"]]
            strategy = "burst_grouped"
            independent_sources = {
                "train": sorted({x["source_id"] for x in raw_train}),
                "val": sorted({x["source_id"] for x in raw_val}),
                "test": sorted({x["source_id"] for x in raw_test}),
            }
            buffer_dropped = []
        else:
            # Single- or double-burst class (e.g., Cracks=1 burst, Grooves=1 burst, Joints=2 bursts)
            if len(bursts) == 2:
                # Keep whole bursts separated if feasible, else split largest burst temporally
                all_items = sorted(items, key=lambda x: (x["source_id"], x["frame_num"] or 0))
                b_large, b_small = sorted(bursts, key=lambda b: -b["count"])
                # Put largest burst in train & test split? Better: b_large temporal train+val, b_small in test (truly different source!)
                if b_small["source_id"] != b_large["source_id"] and b_large["count"] >= 6:
                    t_split, dropped = split_single_burst_temporal(b_large["items"], buffer_frames=1)
                    raw_train = t_split["train"] + t_split["test"]
                    raw_val = t_split["val"]
                    raw_test = b_small["items"]
                    buffer_dropped = dropped
                    strategy = "hybrid_source_test_plus_temporal_val"
                else:
                    t_split, buffer_dropped = split_single_burst_temporal(all_items, buffer_frames=1)
                    raw_train, raw_val, raw_test = t_split["train"], t_split["val"], t_split["test"]
                    strategy = "temporal_block_with_buffer"
            else:
                t_split, buffer_dropped = split_single_burst_temporal(items, buffer_frames=2)
                raw_train, raw_val, raw_test = t_split["train"], t_split["val"], t_split["test"]
                strategy = "temporal_block_with_buffer"
            independent_sources = {
                "train": sorted({x["source_id"] for x in raw_train}),
                "val": sorted({x["source_id"] for x in raw_val}),
                "test": sorted({x["source_id"] for x in raw_test}),
            }

        buffer_dropped_total += len(buffer_dropped)

        # Even subsampling on majority classes to reduce consecutive-frame redundancy & balance CPU training
        train_final = evenly_subsample(raw_train, max_train_per_class) if max_train_per_class else raw_train
        val_final = evenly_subsample(raw_val, max_eval_per_class) if max_eval_per_class else raw_val
        test_final = evenly_subsample(raw_test, max_eval_per_class) if max_eval_per_class else raw_test

        split_records["train"][cls] = train_final
        split_records["val"][cls] = val_final
        split_records["test"][cls] = test_final

        class_split_notes[cls] = {
            "total_valid_deduped": len(items),
            "unique_sources": len(unique_sources),
            "num_bursts": len(bursts),
            "strategy": strategy,
            "raw_counts": {"train": len(raw_train), "val": len(raw_val), "test": len(raw_test)},
            "final_counts": {"train": len(train_final), "val": len(val_final), "test": len(test_final)},
            "buffer_dropped": len(buffer_dropped),
            "sources_by_split": independent_sources,
        }

    # 3. Write processed copies (never touch originals!)
    copied_counts = {"train": {}, "val": {}, "test": {}}
    manifest_files = []

    for split in ("train", "val", "test"):
        for cls in class_names:
            items = split_records[split][cls]
            for it in items:
                dst = out_dir / split / cls / f"{Path(it['filename']).stem}.jpg"
                save_processed_image(it["src_path"], dst, img_size=img_size)
                manifest_files.append({
                    "split": split,
                    "class": cls,
                    "source_id": it["source_id"],
                    "frame_num": it["frame_num"],
                    "original_rel_path": it["rel_path"],
                    "processed_rel_path": str(dst.relative_to(ROOT_DIR)).replace("\\", "/"),
                })

            # Optional balanced oversampling inside TRAIN ONLY for ultra-minority classes
            extra_copies = 0
            if split == "train" and oversample_min_train > 0 and 0 < len(items) < oversample_min_train:
                need = oversample_min_train - len(items)
                for i in range(need):
                    base_it = items[i % len(items)]
                    dst = out_dir / split / cls / f"{Path(base_it['filename']).stem}_os{i+1:03d}.jpg"
                    save_processed_image(base_it["src_path"], dst, img_size=img_size)
                    extra_copies += 1

            copied_counts[split][cls] = len(items) + extra_copies
            if extra_copies > 0:
                class_split_notes[cls]["train_oversampled_to"] = len(items) + extra_copies
                class_split_notes[cls]["train_oversample_copies"] = extra_copies

    manifest = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "img_size": img_size,
        "gap_threshold": gap_threshold,
        "max_train_per_class": max_train_per_class,
        "max_eval_per_class": max_eval_per_class,
        "oversample_min_train": oversample_min_train,
        "corrupted_skipped_count": len(corrupted_skipped),
        "within_class_exact_dups_removed": within_dups_removed,
        "cross_class_exact_dups_excluded": cross_class_dups_excluded,
        "temporal_buffer_frames_dropped": buffer_dropped_total,
        "totals": {
            "train": sum(copied_counts["train"].values()),
            "val": sum(copied_counts["val"].values()),
            "test": sum(copied_counts["test"].values()),
        },
        "counts_by_split": copied_counts,
        "class_split_details": class_split_notes,
        "warning": (
            "Cracks and Grooves each originate from a single source recording; their val/test splits use "
            "time-ordered block separation with buffer frames rather than independent videos. "
            "Treat evaluation metrics as preliminary prototype benchmarks."
        ),
    }

    manifest_path = ROOT_DIR / "outputs" / "training" / "split_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("=== Leakage-Aware Split Summary ===")
    for cls in class_names:
        d = class_split_notes[cls]
        print(
            f"  {cls:10s} | strategy={d['strategy']:36s} | "
            f"raw={d['raw_counts']} | final={copied_counts['train'][cls]}/{copied_counts['val'][cls]}/{copied_counts['test'][cls]}"
        )
    print(f"Totals: {manifest['totals']}")
    print(f"Manifest saved to: {manifest_path}")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare processed_data with leakage-aware splits.")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--max-train-per-class", type=int, default=240)
    parser.add_argument("--max-eval-per-class", type=int, default=80)
    parser.add_argument("--gap-threshold", type=int, default=10)
    parser.add_argument("--oversample-min-train", type=int, default=45)
    parser.add_argument("--no-clean", action="store_true")
    args = parser.parse_args()
    prepare_dataset(
        img_size=args.img_size,
        max_train_per_class=args.max_train_per_class,
        max_eval_per_class=args.max_eval_per_class,
        gap_threshold=args.gap_threshold,
        oversample_min_train=args.oversample_min_train,
        clean=not args.no_clean,
    )
