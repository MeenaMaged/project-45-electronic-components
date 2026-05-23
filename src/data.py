"""Dataset acquisition, class remapping, deduplication, stratified split, and EDA.

Implements the public surface listed in 02-design.md section 6.2. The merged
output directory layout matches Ultralytics YOLOv5 expectations:

    <out_root>/
        images/{train,val,test}/<file>.jpg
        labels/{train,val,test}/<file>.txt

Source -> target class remapping is governed by SOURCE_TO_TARGET (case-insensitive
key lookup). Names not present in the dict and entries mapped to None are dropped
from the label file.
"""
from __future__ import annotations

import json
import shutil
from collections import Counter
from pathlib import Path

import imagehash
import matplotlib.pyplot as plt
import numpy as np
import yaml
from PIL import Image

TARGET_CLASSES: list[str] = [
    "IC",          # 0
    "Capacitor",   # 1
    "Resistor",    # 2
    "Connector",   # 3
    "Inductor",    # 4
    "Display_LED", # 5
]

# Case-insensitive lookup. None = drop boxes of this class.
# Mapping rationale lives in dataset/SOURCES.md.
SOURCE_TO_TARGET: dict[str, int | None] = {
    "ic":            0,
    "clock":         0,
    "relay":         0,
    "capacitor":     1,
    "resistor":      2,
    "potentiometer": 2,
    "connector":     3,
    "switch":        3,
    "buzzer":        3,
    "inductor":      4,
    "display":       5,
    "led":           5,
    "diode":         None,
    "transistor":    None,
    "battery":       None,
    "fuse":          None,
}

_IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


# ---------------------------------------------------------------------------
# 1. Download
# ---------------------------------------------------------------------------
def download_roboflow_dataset(
    workspace: str,
    project: str,
    version: int,
    api_key: str,
    dest_dir: Path,
    fmt: str = "yolov5",
) -> Path:
    """Download a Roboflow Universe project version. Returns the extracted root path."""
    from roboflow import Roboflow

    dest_dir.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=api_key)
    proj = rf.workspace(workspace).project(project)
    dataset = proj.version(version).download(fmt, location=str(dest_dir / project))
    return Path(dataset.location)


def load_source_class_names(source_yaml: Path) -> list[str]:
    """Read the ordered class-name list from a Roboflow-exported data.yaml."""
    with source_yaml.open() as f:
        data = yaml.safe_load(f)
    names = data["names"]
    if isinstance(names, dict):
        return [names[i] for i in sorted(names)]
    return list(names)


# ---------------------------------------------------------------------------
# 2. Remap source class IDs onto the 6-class target taxonomy
# ---------------------------------------------------------------------------
def remap_classes(
    label_dir: Path,
    source_class_names: list[str],
    source_to_target: dict[str, int | None] = SOURCE_TO_TARGET,
) -> tuple[int, int]:
    """Rewrite every YOLO label file in label_dir using the source->target mapping.

    Returns (boxes_kept, boxes_dropped). Lines whose source class maps to None
    are dropped. Files that lose all boxes are written empty (background-only
    examples, accepted by YOLOv5).
    """
    kept = dropped = 0
    for label_file in label_dir.rglob("*.txt"):
        if label_file.name == "classes.txt":
            continue
        new_lines: list[str] = []
        for raw in label_file.read_text().splitlines():
            parts = raw.strip().split()
            if len(parts) < 5:
                continue
            try:
                src_idx = int(parts[0])
            except ValueError:
                continue
            if src_idx < 0 or src_idx >= len(source_class_names):
                dropped += 1
                continue
            src_name = source_class_names[src_idx].strip().lower()
            tgt = source_to_target.get(src_name)
            if tgt is None:
                dropped += 1
                continue
            new_lines.append(f"{tgt} {' '.join(parts[1:5])}")
            kept += 1
        label_file.write_text("\n".join(new_lines) + ("\n" if new_lines else ""))
    return kept, dropped


# ---------------------------------------------------------------------------
# 3. Merge sources into a flat working pool
# ---------------------------------------------------------------------------
def collect_image_label_pairs(source_root: Path) -> list[tuple[Path, Path | None]]:
    """Walk a Roboflow-exported source tree and pair every image with its label file.

    Roboflow ships datasets as train/valid/test subfolders; we flatten them and
    rebuild splits ourselves after dedup + class remap.
    """
    pairs: list[tuple[Path, Path | None]] = []
    for img_path in source_root.rglob("*"):
        if img_path.suffix.lower() not in _IMG_EXTS:
            continue
        # Roboflow puts labels in a sibling 'labels' directory at the same depth.
        try:
            split_dir = img_path.parent.parent  # e.g. train/images/foo.jpg -> train/
            label_path = split_dir / "labels" / f"{img_path.stem}.txt"
        except IndexError:
            label_path = img_path.with_suffix(".txt")
        if not label_path.exists():
            label_path = None
        pairs.append((img_path, label_path))
    return pairs


# ---------------------------------------------------------------------------
# 4. Perceptual-hash dedup
# ---------------------------------------------------------------------------
def compute_phash(img_path: Path) -> imagehash.ImageHash:
    """Perceptual hash (8x8) of an image for near-duplicate detection."""
    with Image.open(img_path) as img:
        return imagehash.phash(img.convert("RGB"), hash_size=8)


def dedupe_by_phash(
    image_paths: list[Path], threshold: int = 5
) -> tuple[list[Path], dict[Path, list[Path]]]:
    """Greedy O(N^2) pHash dedup. Returns (survivors, dropped_map).

    For each near-duplicate cluster (Hamming distance <= threshold), the survivor
    is the highest-resolution image; the others are dropped. dropped_map records
    {survivor: [duplicates_it_absorbed]} for traceability.
    """
    hashes = [(p, compute_phash(p)) for p in image_paths]
    survivors: list[tuple[Path, imagehash.ImageHash]] = []
    absorbed: dict[Path, list[Path]] = {}
    for path, h in hashes:
        match_idx = None
        for i, (kept_path, kept_h) in enumerate(survivors):
            if (h - kept_h) <= threshold:
                match_idx = i
                break
        if match_idx is None:
            survivors.append((path, h))
            absorbed[path] = []
            continue
        kept_path, kept_h = survivors[match_idx]
        with Image.open(path) as a, Image.open(kept_path) as b:
            a_area = a.size[0] * a.size[1]
            b_area = b.size[0] * b.size[1]
        if a_area > b_area:
            survivors[match_idx] = (path, h)
            absorbed[path] = absorbed.pop(kept_path, []) + [kept_path]
        else:
            absorbed[kept_path].append(path)
    return [p for p, _ in survivors], absorbed


# ---------------------------------------------------------------------------
# 5. Stratified split
# ---------------------------------------------------------------------------
def image_majority_class(label_path: Path | None) -> int:
    """Return the class id appearing in the most boxes; -1 if the label is empty/missing."""
    if label_path is None or not label_path.exists():
        return -1
    counts: Counter[int] = Counter()
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) >= 5:
            try:
                counts[int(parts[0])] += 1
            except ValueError:
                continue
    if not counts:
        return -1
    return counts.most_common(1)[0][0]


def stratified_split(
    pairs: list[tuple[Path, Path | None]],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[tuple[Path, Path | None]]]:
    """Stratify by per-image majority class; -1 stratum collects background images."""
    from sklearn.model_selection import train_test_split

    strata = [image_majority_class(lbl) for _, lbl in pairs]

    # Singleton strata break sklearn's stratify. Fold them into the nearest non-singleton.
    counts = Counter(strata)
    fallback = max(counts, key=counts.get)
    strata = [s if counts[s] >= 2 else fallback for s in strata]

    holdout_frac = ratios[1] + ratios[2]
    train_pairs, holdout_pairs, _, holdout_strata = train_test_split(
        pairs, strata,
        test_size=holdout_frac,
        stratify=strata,
        random_state=seed,
    )
    val_frac = ratios[1] / holdout_frac
    # Same singleton guard for the second split.
    holdout_counts = Counter(holdout_strata)
    holdout_strata = [s if holdout_counts[s] >= 2 else fallback for s in holdout_strata]
    val_pairs, test_pairs = train_test_split(
        holdout_pairs,
        train_size=val_frac,
        stratify=holdout_strata,
        random_state=seed,
    )
    return {"train": train_pairs, "val": val_pairs, "test": test_pairs}


# ---------------------------------------------------------------------------
# 6. Materialise splits on disk in Ultralytics layout
# ---------------------------------------------------------------------------
def materialise_splits(
    splits: dict[str, list[tuple[Path, Path | None]]],
    out_root: Path,
) -> dict[str, list[Path]]:
    """Copy image + label pairs into <out_root>/images/{split}/ and labels/{split}/."""
    final: dict[str, list[Path]] = {}
    for split, items in splits.items():
        img_out = out_root / "images" / split
        lbl_out = out_root / "labels" / split
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        out_images: list[Path] = []
        for img_src, lbl_src in items:
            # Disambiguate cross-source name collisions by prefixing with the source-root dir name.
            # img_src layout: <source_root>/{train,valid,test}/images/<file>.jpg
            #   parents[0] = images, parents[1] = train/valid/test, parents[2] = source_root
            try:
                source_prefix = img_src.parents[2].name
            except IndexError:
                source_prefix = img_src.parent.name
            unique_stem = f"{source_prefix}_{img_src.stem}"
            img_dst = img_out / f"{unique_stem}{img_src.suffix.lower()}"
            lbl_dst = lbl_out / f"{unique_stem}.txt"
            shutil.copy2(img_src, img_dst)
            if lbl_src is not None and lbl_src.exists():
                shutil.copy2(lbl_src, lbl_dst)
            else:
                lbl_dst.touch()
            out_images.append(img_dst)
        final[split] = out_images
    return final


def write_data_yaml(
    splits_root: Path,
    classes: list[str],
    sources_meta: list[dict],
    out_path: Path,
) -> None:
    """Write the YOLOv5 data.yaml pointing at images/{train,val,test} inside splits_root."""
    payload = {
        "path": str(splits_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(classes),
        "names": {i: name for i, name in enumerate(classes)},
        "sources": sources_meta,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        yaml.safe_dump(payload, f, sort_keys=False)


# ---------------------------------------------------------------------------
# 7. EDA — five charts per design 2.5
# ---------------------------------------------------------------------------
def run_eda(
    splits: dict[str, list[Path]],
    splits_root: Path,
    classes: list[str],
    out_dir: Path,
) -> dict:
    """Generate the five EDA charts and an eda-summary.json. Returns the summary dict."""
    out_dir.mkdir(parents=True, exist_ok=True)
    per_split_counts: dict[str, Counter[int]] = {s: Counter() for s in splits}
    per_image_box_count: list[int] = []
    relative_areas: list[float] = []

    for split, imgs in splits.items():
        for img_path in imgs:
            lbl = splits_root / "labels" / split / f"{img_path.stem}.txt"
            if not lbl.exists():
                per_image_box_count.append(0)
                continue
            lines = [l for l in lbl.read_text().splitlines() if l.strip()]
            per_image_box_count.append(len(lines))
            for line in lines:
                parts = line.split()
                if len(parts) < 5:
                    continue
                try:
                    cls_id = int(parts[0])
                    w = float(parts[3])
                    h = float(parts[4])
                except ValueError:
                    continue
                per_split_counts[split][cls_id] += 1
                relative_areas.append(w * h)

    # Chart 1 - class-counts.png (train only)
    fig, ax = plt.subplots(figsize=(8, 5))
    counts = [per_split_counts["train"].get(i, 0) for i in range(len(classes))]
    ax.bar(classes, counts, color="steelblue")
    ax.set_ylabel("Bounding-box count (train)")
    ax.set_title("Class distribution - training set")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "class-counts.png", dpi=120)
    plt.close()

    # Chart 2 - bbox-size-distribution.png
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(np.asarray(relative_areas), bins=50, log=True,
            color="darkorange", edgecolor="black")
    ax.set_xlabel("Box area / image area")
    ax.set_ylabel("Count (log scale)")
    ax.set_title("Bounding-box size distribution (all splits)")
    plt.tight_layout()
    plt.savefig(out_dir / "bbox-size-distribution.png", dpi=120)
    plt.close()

    # Chart 3 - boxes-per-image.png
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(per_image_box_count, bins=30, color="seagreen", edgecolor="black")
    ax.set_xlabel("Boxes per image")
    ax.set_ylabel("Image count")
    ax.set_title("Boxes-per-image distribution")
    plt.tight_layout()
    plt.savefig(out_dir / "boxes-per-image.png", dpi=120)
    plt.close()

    # Chart 4 - sample-grid.png (4x4 of train)
    sample_imgs = splits["train"][:16]
    rows, cols = 4, 4
    fig, axes = plt.subplots(rows, cols, figsize=(14, 14))
    cmap = plt.get_cmap("tab10")
    for ax, img_path in zip(axes.flat, sample_imgs):
        with Image.open(img_path) as im:
            ax.imshow(im)
            iw, ih = im.size
        lbl = splits_root / "labels" / "train" / f"{img_path.stem}.txt"
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id, xc, yc, w, h = (
                    int(parts[0]),
                    float(parts[1]), float(parts[2]),
                    float(parts[3]), float(parts[4]),
                )
                x = (xc - w / 2) * iw
                y = (yc - h / 2) * ih
                ax.add_patch(plt.Rectangle(
                    (x, y), w * iw, h * ih,
                    fill=False, edgecolor=cmap(cls_id % 10), linewidth=1.5,
                ))
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Sixteen training images with ground-truth boxes")
    plt.tight_layout()
    plt.savefig(out_dir / "sample-grid.png", dpi=120)
    plt.close()

    # Chart 5 - split-class-balance.png
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(classes))
    width = 0.25
    for i, split in enumerate(["train", "val", "test"]):
        counts_i = [per_split_counts[split].get(j, 0) for j in range(len(classes))]
        ax.bar(x + (i - 1) * width, counts_i, width, label=split)
    ax.set_xticks(x)
    ax.set_xticklabels(classes, rotation=30, ha="right")
    ax.set_ylabel("Box count")
    ax.set_title("Class distribution per split")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "split-class-balance.png", dpi=120)
    plt.close()

    summary = {
        "total_images": sum(len(v) for v in splits.values()),
        "per_split_image_count": {s: len(v) for s, v in splits.items()},
        "per_split_box_count": {s: sum(c.values()) for s, c in per_split_counts.items()},
        "per_class_box_count_train": {
            classes[i]: per_split_counts["train"].get(i, 0) for i in range(len(classes))
        },
        "median_boxes_per_image": int(np.median(per_image_box_count)) if per_image_box_count else 0,
        "median_relative_box_area": (
            float(np.median(relative_areas)) if relative_areas else 0.0
        ),
    }
    with (out_dir / "eda-summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    return summary


# ---------------------------------------------------------------------------
# 8. Trigger gate from design 2.6
# ---------------------------------------------------------------------------
def check_plan_b_triggers(summary: dict, dedupe_ratio: float) -> list[str]:
    """Return non-empty list of trigger messages if any plan-B fallback is required."""
    triggered: list[str] = []
    train_imgs = summary["per_split_image_count"].get("train", 0)
    total_imgs = summary["total_images"]
    if total_imgs < 500:
        triggered.append(
            f"TRIGGER 2.6.1: total images post-dedupe = {total_imgs} (<500). "
            "Drop to 4 classes (IC, Capacitor, Resistor, Connector) and re-run."
        )
    for cls_name, count in summary["per_class_box_count_train"].items():
        if count < 30:
            triggered.append(
                f"TRIGGER 2.6.2: class '{cls_name}' has only {count} training boxes (<30). "
                "Merge into nearest neighbour or drop class."
            )
    if dedupe_ratio > 0.40:
        triggered.append(
            f"TRIGGER 2.6.3: pHash dedupe removed {dedupe_ratio:.1%} of images (>40%). "
            "Drop the noisier source and re-run."
        )
    return triggered
