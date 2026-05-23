"""Evaluation, plotting, failure-museum construction, and latency benchmark.

All artifacts are written under reports/figures/run-<run_name>/ per design 5.1.
The failure-museum image selection is fully programmatic (design 5.2) - no
human cherry-picking.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


# ---------------------------------------------------------------------------
# Training curves
# ---------------------------------------------------------------------------
def plot_training_curves(results_csv: Path, out_path: Path) -> None:
    """Render a 2x2 grid: train loss / val loss / mAP@0.5 / learning rate from results.csv."""
    df = pd.read_csv(results_csv)
    df.columns = [c.strip() for c in df.columns]

    def col(*candidates: str) -> str | None:
        for name in candidates:
            if name in df.columns:
                return name
        return None

    epoch_col = col("epoch")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # Train loss: box + obj + cls summed
    train_loss_cols = [c for c in df.columns
                       if c.startswith("train/") and c.endswith("_loss")]
    if train_loss_cols:
        train_loss = df[train_loss_cols].sum(axis=1)
        axes[0, 0].plot(df[epoch_col], train_loss, color="steelblue")
    axes[0, 0].set_title("Training loss (box + obj + cls)")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Loss")

    val_loss_cols = [c for c in df.columns
                     if c.startswith("val/") and c.endswith("_loss")]
    if val_loss_cols:
        val_loss = df[val_loss_cols].sum(axis=1)
        axes[0, 1].plot(df[epoch_col], val_loss, color="darkorange")
    axes[0, 1].set_title("Validation loss (box + obj + cls)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].set_ylabel("Loss")

    map50_col = col("metrics/mAP_0.5", "metrics/mAP50(B)", "metrics/mAP50")
    if map50_col:
        axes[1, 0].plot(df[epoch_col], df[map50_col], color="seagreen")
    axes[1, 0].set_title("Validation mAP@0.5")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].set_ylabel("mAP@0.5")

    lr_col = col("x/lr0", "lr/pg0")
    if lr_col:
        axes[1, 1].plot(df[epoch_col], df[lr_col], color="purple")
    axes[1, 1].set_title("Learning-rate schedule")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].set_ylabel("LR")

    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


# ---------------------------------------------------------------------------
# Per-class metrics
# ---------------------------------------------------------------------------
def extract_per_class(model_path: Path, data_yaml: Path, split: str = "test") -> dict:
    """Run Ultralytics val() and return {class_name: {P, R, mAP_0.5, mAP_0.5_0.95, support}}."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    metrics = model.val(data=str(data_yaml), split=split, verbose=False, save_json=True)
    names = metrics.names if hasattr(metrics, "names") else model.names
    if isinstance(names, dict):
        names_list = [names[i] for i in sorted(names)]
    else:
        names_list = list(names)

    # metrics.box.maps gives mAP@0.5:0.95 per class.
    # metrics.box.ap50 gives mAP@0.5 per class.
    out: dict[str, dict] = {}
    nc = len(names_list)
    p = getattr(metrics.box, "p", np.zeros(nc))
    r = getattr(metrics.box, "r", np.zeros(nc))
    ap50 = getattr(metrics.box, "ap50", np.zeros(nc))
    maps = getattr(metrics.box, "maps", np.zeros(nc))
    nt = getattr(metrics.box, "nt_per_class", np.zeros(nc))
    for i, name in enumerate(names_list):
        out[name] = {
            "P": float(p[i]) if i < len(p) else 0.0,
            "R": float(r[i]) if i < len(r) else 0.0,
            "mAP_0.5": float(ap50[i]) if i < len(ap50) else 0.0,
            "mAP_0.5_0.95": float(maps[i]) if i < len(maps) else 0.0,
            "support": int(nt[i]) if i < len(nt) else 0,
        }
    out["__overall__"] = {
        "P": float(metrics.box.mp),
        "R": float(metrics.box.mr),
        "mAP_0.5": float(metrics.box.map50),
        "mAP_0.5_0.95": float(metrics.box.map),
    }
    return out


def save_per_class_metrics(metrics_dict: dict, out_path: Path) -> None:
    """Persist per-class metrics dict to JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(metrics_dict, f, indent=2)


def plot_per_class_bar(metrics_dict: dict, out_path: Path) -> None:
    """Bar chart of per-class mAP@0.5 for the report."""
    classes = [k for k in metrics_dict if k != "__overall__"]
    values = [metrics_dict[c]["mAP_0.5"] for c in classes]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(classes, values, color="steelblue")
    ax.set_ylabel("mAP@0.5")
    ax.set_title("Per-class mAP@0.5 on test set")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120)
    plt.close()


# ---------------------------------------------------------------------------
# Failure museum - five programmatically chosen images
# ---------------------------------------------------------------------------
def _iou_xyxy(a: np.ndarray, b: np.ndarray) -> float:
    """IoU for two boxes in (x1, y1, x2, y2) format."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return float(inter / union) if union > 0 else 0.0


def _read_yolo_labels(label_path: Path, img_w: int, img_h: int) -> list[tuple[int, np.ndarray]]:
    """Read YOLO-format label file into (class, [x1,y1,x2,y2]) tuples in absolute pixels."""
    if not label_path.exists():
        return []
    boxes: list[tuple[int, np.ndarray]] = []
    for line in label_path.read_text().splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            continue
        try:
            cls = int(parts[0])
            xc, yc, w, h = (float(parts[1]), float(parts[2]),
                            float(parts[3]), float(parts[4]))
        except ValueError:
            continue
        x1 = (xc - w / 2) * img_w
        y1 = (yc - h / 2) * img_h
        x2 = (xc + w / 2) * img_w
        y2 = (yc + h / 2) * img_h
        boxes.append((cls, np.array([x1, y1, x2, y2], dtype=float)))
    return boxes


def _score_image(
    model, img_path: Path, gt_path: Path, conf: float, iou_thr: float
) -> dict:
    """Run inference on one image, match preds to GT, return per-image FP/FN/TP stats."""
    pred = model.predict(str(img_path), conf=conf, iou=0.45, verbose=False)[0]
    with Image.open(img_path) as im:
        iw, ih = im.size
    gt_boxes = _read_yolo_labels(gt_path, iw, ih)
    pred_boxes: list[tuple[int, np.ndarray, float]] = []
    if pred.boxes is not None and len(pred.boxes) > 0:
        xyxy = pred.boxes.xyxy.cpu().numpy()
        cls = pred.boxes.cls.cpu().numpy().astype(int)
        cnf = pred.boxes.conf.cpu().numpy()
        for i in range(len(cls)):
            pred_boxes.append((int(cls[i]), xyxy[i], float(cnf[i])))

    # Greedy match preds to GT by best IoU. Match requires same class and IoU >= iou_thr.
    matched_gt = set()
    tp_records: list[tuple[float, int]] = []  # (conf, gt_index)
    fp_count = 0
    for p_cls, p_box, p_conf in sorted(pred_boxes, key=lambda x: -x[2]):
        best_iou = 0.0
        best_idx = -1
        for gi, (g_cls, g_box) in enumerate(gt_boxes):
            if gi in matched_gt or g_cls != p_cls:
                continue
            i = _iou_xyxy(p_box, g_box)
            if i > best_iou:
                best_iou = i
                best_idx = gi
        if best_idx >= 0 and best_iou >= iou_thr:
            matched_gt.add(best_idx)
            tp_records.append((p_conf, best_idx))
        else:
            fp_count += 1
    fn_count = len(gt_boxes) - len(matched_gt)
    mean_conf = float(np.mean([c for c, _ in tp_records])) if tp_records else 0.0
    worst_tp_conf = float(min(c for c, _ in tp_records)) if tp_records else float("inf")
    return {
        "image": str(img_path),
        "gt_count": len(gt_boxes),
        "pred_count": len(pred_boxes),
        "tp": len(tp_records),
        "fp": fp_count,
        "fn": fn_count,
        "mean_tp_conf": mean_conf,
        "worst_tp_conf": worst_tp_conf,
        "pred_boxes": pred_boxes,
        "gt_boxes": gt_boxes,
    }


def _draw_and_save(score: dict, class_names: list[str], out_path: Path, title: str) -> None:
    """Render image with GT (green) + predicted (red) boxes and save as PNG."""
    img_path = Path(score["image"])
    with Image.open(img_path) as im:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(im)
    for g_cls, g_box in score["gt_boxes"]:
        x, y, x2, y2 = g_box
        ax.add_patch(plt.Rectangle((x, y), x2 - x, y2 - y,
                                    fill=False, edgecolor="lime", linewidth=2))
        ax.text(x, max(0, y - 4), f"GT:{class_names[g_cls]}",
                color="lime", fontsize=8, weight="bold")
    for p_cls, p_box, p_conf in score["pred_boxes"]:
        x, y, x2, y2 = p_box
        ax.add_patch(plt.Rectangle((x, y), x2 - x, y2 - y,
                                    fill=False, edgecolor="red", linewidth=1.5,
                                    linestyle="--"))
        ax.text(x, y2 + 2, f"P:{class_names[p_cls]} {p_conf:.2f}",
                color="red", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def build_failure_museum(
    test_images_dir: Path,
    test_labels_dir: Path,
    model_path: Path,
    class_names: list[str],
    out_dir: Path,
    ood_image: Path | None = None,
    conf: float = 0.25,
    iou_thr: float = 0.50,
) -> dict[str, str]:
    """Programmatic five-image failure museum per design 5.2. Returns slot->filename map."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    image_paths = sorted(p for p in test_images_dir.iterdir()
                          if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"})

    scores: list[dict] = []
    for img in image_paths:
        gt = test_labels_dir / f"{img.stem}.txt"
        scores.append(_score_image(model, img, gt, conf=conf, iou_thr=iou_thr))

    # Slot 1 - worst-confidence true positive (model was right but unsure)
    with_tp = [s for s in scores if s["tp"] > 0]
    slot1 = min(with_tp, key=lambda s: s["worst_tp_conf"]) if with_tp else None
    # Slot 2 - most false negatives
    slot2 = max(scores, key=lambda s: s["fn"]) if scores else None
    # Slot 3 - most false positives
    slot3 = max(scores, key=lambda s: s["fp"]) if scores else None
    # Slot 4 - best case (highest mean TP confidence with non-empty predictions)
    with_pred = [s for s in scores if s["pred_count"] > 0 and s["tp"] > 0]
    slot4 = max(with_pred, key=lambda s: s["mean_tp_conf"]) if with_pred else None

    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for slot_idx, (score, label) in enumerate([
        (slot1, "Slot 1 - worst-confidence TP"),
        (slot2, "Slot 2 - most false negatives"),
        (slot3, "Slot 3 - most false positives"),
        (slot4, "Slot 4 - best case"),
    ], start=1):
        if score is None:
            continue
        target = out_dir / f"{slot_idx}-{['worst-tp','most-fn','most-fp','best-case'][slot_idx-1]}.png"
        _draw_and_save(score, class_names, target, label)
        written[f"slot_{slot_idx}"] = target.name

    # Slot 5 - OOD image (separate, single phone photo)
    if ood_image is not None and ood_image.exists():
        ood_score = _score_image(model, ood_image, Path("/nonexistent"),
                                  conf=conf, iou_thr=iou_thr)
        target = out_dir / "5-ood.png"
        _draw_and_save(ood_score, class_names, target,
                       "Slot 5 - out-of-distribution (self-taken phone photo)")
        written["slot_5"] = target.name

    # Persist the selection log
    with (out_dir / "selection-log.json").open("w") as f:
        json.dump({
            "slot_1_image": slot1["image"] if slot1 else None,
            "slot_1_worst_tp_conf": slot1["worst_tp_conf"] if slot1 else None,
            "slot_2_image": slot2["image"] if slot2 else None,
            "slot_2_fn_count": slot2["fn"] if slot2 else None,
            "slot_3_image": slot3["image"] if slot3 else None,
            "slot_3_fp_count": slot3["fp"] if slot3 else None,
            "slot_4_image": slot4["image"] if slot4 else None,
            "slot_4_mean_tp_conf": slot4["mean_tp_conf"] if slot4 else None,
            "slot_5_image": str(ood_image) if ood_image else None,
        }, f, indent=2)
    return written


# ---------------------------------------------------------------------------
# Latency benchmark
# ---------------------------------------------------------------------------
def benchmark_latency(
    model_path: Path,
    img_size: int = 640,
    n: int = 100,
    warmup: int = 10,
) -> dict:
    """Measure forward-pass latency on a synthetic (1, 3, img_size, img_size) tensor.

    Returns {warmup_s, p50_ms, p95_ms, p99_ms, fps, hardware, vram_mb}.
    """
    import torch
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dummy_path_dir = Path(".latency-cache")
    dummy_path_dir.mkdir(exist_ok=True)
    dummy_img = dummy_path_dir / "dummy.jpg"
    if not dummy_img.exists():
        Image.fromarray(
            (np.random.rand(img_size, img_size, 3) * 255).astype(np.uint8)
        ).save(dummy_img)

    warm_start = time.perf_counter()
    for _ in range(warmup):
        model.predict(str(dummy_img), imgsz=img_size, device=device, verbose=False)
    warmup_s = time.perf_counter() - warm_start

    times_ms: list[float] = []
    for _ in range(n):
        t0 = time.perf_counter()
        model.predict(str(dummy_img), imgsz=img_size, device=device, verbose=False)
        times_ms.append((time.perf_counter() - t0) * 1000)

    arr = np.asarray(times_ms)
    summary = {
        "warmup_s": float(warmup_s),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "p99_ms": float(np.percentile(arr, 99)),
        "fps": float(1000.0 / np.percentile(arr, 50)),
        "hardware": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        "vram_mb": (torch.cuda.memory_allocated() / (1024 ** 2)) if device == "cuda" else 0.0,
        "n_samples": n,
        "img_size": img_size,
    }
    return summary


def save_latency(summary: dict, out_path: Path) -> None:
    """Persist latency summary JSON."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)


# ---------------------------------------------------------------------------
# Single-image inference helper (used for OOD figure)
# ---------------------------------------------------------------------------
def infer_and_overlay(
    image_path: Path,
    model_path: Path,
    out_path: Path,
    class_names: list[str],
    conf: float = 0.25,
) -> None:
    """Run inference on one image and save an annotated PNG with predicted boxes."""
    from ultralytics import YOLO

    model = YOLO(str(model_path))
    pred = model.predict(str(image_path), conf=conf, iou=0.45, verbose=False)[0]
    with Image.open(image_path) as im:
        fig, ax = plt.subplots(figsize=(8, 8))
        ax.imshow(im)
    if pred.boxes is not None and len(pred.boxes) > 0:
        xyxy = pred.boxes.xyxy.cpu().numpy()
        cls = pred.boxes.cls.cpu().numpy().astype(int)
        cnf = pred.boxes.conf.cpu().numpy()
        for i in range(len(cls)):
            x, y, x2, y2 = xyxy[i]
            ax.add_patch(plt.Rectangle((x, y), x2 - x, y2 - y,
                                        fill=False, edgecolor="red", linewidth=1.5))
            ax.text(x, max(0, y - 4),
                    f"{class_names[int(cls[i])]} {float(cnf[i]):.2f}",
                    color="red", fontsize=9, weight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
