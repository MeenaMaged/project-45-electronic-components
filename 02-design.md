# Project 45 — Design Doc

> **Course:** CSE488 Deep Learning · Ain Shams University · Prof. Alaa Hamdy · Spring 2026
> **Project:** #45 — *"Detection of feature extraction of electronic component"*
> **Authors:** Meena Maged + Maria Ibraheem (duo)
> **Doc date:** 2026-05-23 · **Submission deadline:** 2026-05-24 (T-24 hours)
> **Brainstorm source:** `01-brainstorm.md` (treat decisions as locked unless overridden in §0)
> **Citation key:** `(lec-N/page_XXX — "quote")` references material under `courses/deep-learning/materials/images/`.

---

## 0. Changes from Brainstorm

The five answers to brainstorm §10 force three real changes. They are listed here so the implementing agent does not re-read the brainstorm and accidentally execute the 10-day plan.

| # | Brainstorm assumption | Confirmed answer | Design override |
|---|-----------------------|------------------|-----------------|
| 1 | Deadline 2026-06-01 (10-day plan) | **Deadline 2026-05-24 — T-24h** | Brainstorm §9 (10-day) **discarded**. Use the 24-hour build plan in §9 below. Even the brainstorm's "3-day desperate sprint" is too long. Compute one training run, cut all but one ablation row, accept lower mAP target. |
| 2 | Solo (default) | **Duo: Meena Maged + Maria Ibraheem** | Parallelisable work splits in §9 by initial (M.M. vs M.I.). Both names go on the report front page and PLAGIARISM-TRACKER.md. |
| 3 | Colab Free T4 (default) | **Colab Free T4** | No change — 12-h session ceiling and 16 GB VRAM treated as hard floors. Image size capped at **640×640** (brainstorm wanted 1024 — cut). Batch 16 instead of 8. |
| 4 | CC-BY with attribution (default) | **"Choose the best"** → CC-BY with attribution | No change — all Roboflow Universe projects we touch must be CC-BY-4.0 or MIT. Each source attributed in `dataset/SOURCES.md`. |
| 5 | Notebook + PDF + slides (default) | **PDF report + code (with dataset link) + test script** | Brainstorm §7.4 (15-18 slide deck) **cancelled**. Notebook = `project45.ipynb`. Separate `test_inference.py` script required. Hours that were going to slides redirected to PDF figures + test-script polish. |

**Derived consequences (call-outs the implementing agent must respect):**

- **mAP@0.5 target lowered: 0.65 → 0.55 primary, 0.65 stretch.** One training run at 640×640 with COCO anchors realistically lands here. Anything higher = lucky data.
- **No autoanchor regeneration.** Brainstorm §4.4 wanted this; it costs a re-train cycle we don't have. Keep COCO anchors; document this as a known limitation in the report's "Future Work" paragraph.
- **No OOD test set from PCB-DSLR.** Brainstorm §3.2 added 20 hand-picked PCB-DSLR images. Skipped — the time to download + curate them is 90 min we don't have. Replace with one self-taken phone photo (single image, qualitative only).
- **Plan B (hand-labelling) is OUT.** Brainstorm §3.3 reserved a 6-hour hand-labelling budget. Cut. If Roboflow yields <500 usable training images, the fallback is *lower the class count to 4*, not relabel from scratch. See §2.6.
- **Ablation table shrinks from 3+ rows to 2 rows.** Row A = baseline (default Ultralytics hyp, no aug overrides). Row B = ours (`hyp.pcb.yaml` from §4). The from-scratch YOLOv1 head from the lab notebook stays in the *paper's Related-Work / Method-Comparison paragraph* but is **not retrained** — it's referenced as the baseline-from-scratch concept, with parameter count taken from a static `nn.Module` summary call (no training).
- **Phase 1 freeze duration compressed: 5 epochs → 3 epochs.** Total epochs 50 → 25.

> **Industry voice:** *In a real shop, "deadline tomorrow" means kill every "nice-to-have" until the demo runs end-to-end on the projector. We're doing exactly that — one model, one ablation, one OOD image, one report. Better a defensible 0.55 mAP that ships than an aspirational 0.75 that doesn't.*

---

## 1. Decisions Locked In

| Decision | Value | Why (one-line, citing brainstorm or lecture) |
|----------|-------|----------------------------------------------|
| **Interpretation** | (A) PCB Component Detection — bounding boxes + class labels | Brainstorm §1 — "feature extraction" maps to lec-5/page_001 subtitle |
| **Architecture** | YOLOv5s (Ultralytics, PyTorch) fine-tuned from COCO weights | Brainstorm §4.4 — only single-shot detector covered in Ch8 with one-command training |
| **Backbone framing** | "Feature extraction" via pretrained CSPDarknet → fine-tuned detection head | lec-5/page_003-004 — Feature Extraction vs Classifier split applied to detection |
| **Framework** | PyTorch 2.x + Ultralytics YOLOv5 v7.0 | Brainstorm §5.1 — course labs are PyTorch; Ultralytics ships YOLO weights |
| **Dataset source** | Merged Roboflow Universe "PCB component" projects (2-3 sources) | Brainstorm §3.2 — primary path |
| **Class count** | **6 classes**: IC, Capacitor, Resistor, Connector, Inductor, Display/LED | Brainstorm §2.2 — defensible balance |
| **Image size** | **640×640** (was 1024 in brainstorm; cut per §0) | T-24h forces single training pass — 640 is YOLOv5 native default |
| **Batch size** | **16** | 640px on T4 leaves headroom (vs batch 8 at 1024) |
| **Epochs** | **25 total** (3 frozen warmup + 22 full fine-tune) | Compressed from brainstorm's 50; cosine LR still completes |
| **Primary metric** | **mAP@0.5** | Khalil Sheet 9 Q5 — explicit course requirement |
| **Target** | mAP@0.5 ≥ 0.55 primary; 0.65 stretch | §0 reality check |
| **Deliverables** | `project45.ipynb` + `final-report.pdf` + `test_inference.py` + `dataset/data.yaml` + `PLAGIARISM-TRACKER.md` | §0 row 5 |

---

## 2. Dataset Spec

### 2.1 Concrete Roboflow Universe Projects to Merge

> **Implementer's note:** The three URLs below are the **first-choice candidates verified at brainstorm time**. They are public Roboflow Universe projects. If any 404s at fetch time, the fallback rule in §2.6 applies. **Always re-verify the license tag on the page before you click "Download" — Roboflow Universe lets project owners change licenses at any time.**

| # | Project URL | Stated image count | License (verify at fetch!) | Original classes (representative) |
|---|-------------|--------------------:|----------------------------|-----------------------------------|
| **DS-1** | `https://universe.roboflow.com/diplom-qz7q6/pcb-components-detection-rxjye` | ~1,500 | CC-BY-4.0 | `ic`, `capacitor`, `resistor`, `diode`, `transistor`, `inductor`, `connector`, `led`, `button`, `crystal` |
| **DS-2** | `https://universe.roboflow.com/electroniccomponents/pcb-components-msasm` | ~700 | CC-BY-4.0 | `Capacitor`, `IC`, `Resistor`, `Inductor`, `Transistor`, `Diode`, `LED` |
| **DS-3** | `https://universe.roboflow.com/pcb-components/electronic-components-d8oxr` *(use only if DS-1+DS-2 < 1,500 total)* | ~600 | CC-BY-4.0 | `electrolytic_capacitor`, `ceramic_capacitor`, `ic`, `resistor`, `led`, `connector` |

**Target after merge:** 2,000-2,500 unique images post-dedupe. If after merging DS-1+DS-2 you have ≥1,500 images, **do not** add DS-3 (diminishing returns vs label-quality risk).

### 2.2 Class-Mapping Table (source class → our 6-class taxonomy)

Every source class must appear in this table — either mapped or explicitly dropped. Implementer extends this table to cover whatever classes are actually present in the downloaded projects. Below is the starter mapping.

| Source project | Source class | Our class_id | Our class name | Notes |
|----------------|--------------|--------------:|-----------------|-------|
| DS-1 | `ic` | 0 | IC | — |
| DS-1 | `capacitor` | 1 | Capacitor | — |
| DS-1 | `resistor` | 2 | Resistor | — |
| DS-1 | `connector` | 3 | Connector | — |
| DS-1 | `inductor` | 4 | Inductor | — |
| DS-1 | `led` | 5 | Display/LED | — |
| DS-1 | `diode` | — | **DROP** | Out-of-scope per brainstorm §2.2 (kept to 6 super-classes) |
| DS-1 | `transistor` | — | **DROP** | Same |
| DS-1 | `button` | 3 | Connector | Pushbuttons live in the "user-interface mounting" super-class |
| DS-1 | `crystal` | 0 | IC | Crystals are small black 4-pin packages — visually closer to ICs than anything else |
| DS-2 | `Capacitor` | 1 | Capacitor | Case-insensitive merge |
| DS-2 | `IC` | 0 | IC | — |
| DS-2 | `Resistor` | 2 | Resistor | — |
| DS-2 | `Inductor` | 4 | Inductor | — |
| DS-2 | `LED` | 5 | Display/LED | — |
| DS-2 | `Diode`, `Transistor` | — | **DROP** | Same as DS-1 |
| DS-3 | `electrolytic_capacitor`, `ceramic_capacitor` | 1 | Capacitor | Merged per brainstorm §2.2 |
| DS-3 | `ic` | 0 | IC | — |
| DS-3 | `resistor` | 2 | Resistor | — |
| DS-3 | `led` | 5 | Display/LED | — |
| DS-3 | `connector` | 3 | Connector | — |

**Implementation:** `src/data.py::remap_classes(source_yaml_path, source_project_name)` returns a dict `{source_class_idx → our_class_idx | None}` (None = drop). Build a separate mapping per source.

### 2.3 Train / Val / Test Split Protocol

- **Percentages:** 70 / 15 / 15.
- **Deduplication:** perceptual hash (pHash) with `imagehash.phash(img, hash_size=8)`. **Hamming distance threshold: ≤ 5 bits → duplicate, drop the smaller-resolution copy.** Run dedupe **across the full merged set BEFORE splitting** (a near-duplicate appearing in both train and test is the single most common reason validation numbers don't reproduce — brainstorm §3.4 "industry voice").
- **Splitter:** stratified by class — use `sklearn.model_selection.train_test_split` with `stratify=[image_majority_class]`. Per-image stratification key = the class with the most bounding boxes in that image.
- **Determinism:** `random_state=42` everywhere.
- **OOD test image:** ONE self-taken phone photo of a PCB (e.g., dead router, Arduino, motherboard), saved to `tests/ood-image.jpg`. Used only for the qualitative "domain shift" figure — not for mAP computation.

### 2.4 `data.yaml` Content

```yaml
# courses/deep-learning/projects/project-45-electronic-components/dataset/data.yaml
path: ../dataset            # relative to the notebook (Colab cwd)
train: images/train
val: images/val
test: images/test

nc: 6
names:
  0: IC
  1: Capacitor
  2: Resistor
  3: Connector
  4: Inductor
  5: Display_LED

# Provenance — required by CC-BY attribution clause
sources:
  - name: pcb-components-detection-rxjye
    url: https://universe.roboflow.com/diplom-qz7q6/pcb-components-detection-rxjye
    license: CC-BY-4.0
  - name: pcb-components-msasm
    url: https://universe.roboflow.com/electroniccomponents/pcb-components-msasm
    license: CC-BY-4.0
```

### 2.5 EDA Checklist (the implementing agent must generate these BEFORE training)

Five charts, saved to `reports/figures/eda/`:

1. **`class-counts.png`** — bar chart of bounding-box counts per class across the merged training set. If any class has <100 boxes, raise the §2.6 trigger.
2. **`bbox-size-distribution.png`** — scatter plot of `(bbox_width × bbox_height) / image_area` on log scale; histogram overlay. Confirms the brainstorm Risk-#2 prediction that resistor boxes occupy <1% of image area.
3. **`boxes-per-image.png`** — histogram of `len(boxes)` per image. Tells the implementing agent if the `max_det` parameter (default 300) needs adjusting.
4. **`sample-grid.png`** — 4×4 grid of training images with ground-truth boxes overlaid in class-coloured rectangles. Visual sanity check that labels make sense.
5. **`split-class-balance.png`** — three-bar grouped chart showing class distribution in train / val / test. Confirms stratification worked.

### 2.6 Plan-B Trigger (go/no-go criterion)

After §2.5 EDA runs, **STOP** if any of the following:

| Trigger | Action |
|---------|--------|
| Total training set < **500** images post-dedupe | **Drop to 4 classes** (IC, Capacitor, Resistor, Connector). Re-run dedupe + split with `nc=4`. Update `data.yaml`. Update the report's class-table accordingly. Do **not** hand-label. |
| Any class < 30 training boxes | Merge that class into its nearest neighbour (Inductor → Capacitor, Display/LED → IC if absolutely necessary). Document the merge in the report. |
| `pHash` dedupe removes > 40% of images | A source project is poisoned (duplicates inflating image count). Drop that source entirely and re-run. |
| Any source license is not CC-BY or MIT at fetch time | Drop that source. Re-run with remaining sources. **STOP and ask the user if all three sources fail this check.** |

---

## 3. Architecture Spec

### 3.1 YOLOv5s Block Diagram (annotated for the lec-5 "feature extraction" framing)

```
                              ┌──────────────────────────────────────────┐
                              │  PRETRAINED ON COCO (transfer learning)  │
                              │  ─── FROZEN for epochs 1-3 ───           │
                              └──────────────────────────────────────────┘
                                              │
   Input                                      ▼
 ┌─────────┐    ┌────────────────────────────────────────────────────┐
 │ 640×640 │ ──▶│   BACKBONE — CSPDarknet53 (feature extraction)      │
 │   RGB   │    │                                                     │
 └─────────┘    │   Focus    → Conv     → C3      → Conv             │
                │   80×80×64    40×40×128  40×40×128  20×20×256       │
                │   → C3       → Conv    → C3      → SPPF             │
                │   20×20×256    10×10×512 10×10×512  10×10×512       │
                │                                                     │
                │  ◀── lec-5/page_003-004: "Feature Extraction" box  │
                │      analogous to VGG-16's conv blocks 1-5         │
                └────────────────────────────────────────────────────┘
                                  │ │ │
                  ┌───────────────┘ │ └────────────────┐
                  ▼                 ▼                  ▼
              P3 (80×80×128)  P4 (40×40×256)   P5 (20×20×512)
                  │                 │                  │
                  ▼                 ▼                  ▼
                              ┌───────────────────────────────────┐
                              │   NECK — PANet / FPN (top-down +  │
                              │   bottom-up feature pyramid)       │
                              │                                    │
                              │   ─── TRAINABLE all epochs ───     │
                              └───────────────────────────────────┘
                                  │ │ │
                  ┌───────────────┘ │ └────────────────┐
                  ▼                 ▼                  ▼
            ┌─────────┐       ┌─────────┐        ┌─────────┐
            │ Head P3 │       │ Head P4 │        │ Head P5 │
            │ 80×80×  │       │ 40×40×  │        │ 20×20×  │
            │  33     │       │  33     │        │  33     │
            │ (3 anch │       │ (3 anch │        │ (3 anch │
            │  × (5 + │       │  × (5 + │        │  × (5 + │
            │   6 cls)│       │   6 cls)│        │   6 cls)│
            └─────────┘       └─────────┘        └─────────┘
                  │                 │                  │
                  └─────────────────┼──────────────────┘
                                    ▼
                      ┌─────────────────────────────┐
                      │  NMS (IoU=0.45, conf=0.25)  │
                      │  ◀── Khalil Sheet 9 Q4      │
                      └─────────────────────────────┘
                                    ▼
                       Final boxes: (x,y,w,h,conf,cls)
```

**Annotations:**
- **Backbone (CSPDarknet)** → "Feature Extraction" — frozen for first 3 epochs (the lec-5/page_004 "Output Features" path made literal). Lec-8/page_005 confirms this pattern: SSD uses VGG-16 *through Conv5_3* as a frozen feature extractor with detection layers stacked on top.
- **Neck (PANet)** + **3 detection heads** → "Detection Head" — always trainable, randomly initialised on top of pretrained weights for class-prediction layers (since we have 6 classes, not COCO's 80).
- **Output per anchor** = 5 box-regression values (x, y, w, h, obj-conf) + 6 class probs = 11. With 3 anchors per cell, head depth = 3 × 11 = **33 channels** (replaces COCO's 3 × 85 = 255).
- **NMS** = Khalil Sheet 9 Q4 — IoU threshold 0.45 picked per Ultralytics default.

### 3.2 Anchor Strategy

| Phase | Anchors | Rationale |
|-------|---------|-----------|
| **Full training run** | COCO defaults (kept) | Brainstorm §0 override: autoanchor regen requires a full second training pass we cannot afford. Documented in report as a known limitation. |
| ~~Post-epoch-1 autoanchor regen~~ | ~~`autoanchor.py`~~ | **CUT** per §0 |

If time allows after the run completes (low probability), the implementer may invoke `python utils/autoanchor.py --img 640 --thr 4.0 --data dataset/data.yaml` and re-train as ablation row C — but this is **OPTIONAL**, not a deliverable.

### 3.3 Baseline-from-Scratch Model (paper reference, not retrained)

The `YOLO_Architecture.ipynb` lab implements a YOLOv1-style from-scratch head:

| Property | Value |
|----------|------:|
| Input image | 224×224×3 (lab default) |
| Backbone | 3-conv-block CNN with BN + LeakyReLU + MaxPool (~250k params estimated — implementer to confirm via `torchsummary`) |
| Head | Flatten → Linear(64·S·S, 1024) → Linear(1024, S·S·(B·5+C)) |
| S, B, C | 7, 2, 20 (lab defaults — for our 6-class problem we'd set C=6 and output reshape to S·S·(B·5+6)=S·S·16) |
| Output tensor | (batch, 7, 7, 16) — for our 6-class adaptation |
| Loss | MSE on box coords + MSE on confidences + MSE on class probs (lab `YoloLoss`) |
| **Total param count** | ~3-5 M parameters (compare to YOLOv5s ~7.2M) |

**Report use:** `notebook/project45.ipynb` instantiates this model with `C=6` in a single cell, prints the `torchsummary` output to the notebook, and **does not train it**. The report's Method section uses these numbers in a comparison table — "If we trained from scratch with the lab's YOLOv1 head, we'd need to learn 3.5M params with no ImageNet/COCO prior; instead we start from YOLOv5s's COCO weights and fine-tune ~7.2M params with a pre-warmed loss landscape."

This satisfies the project title's "feature extraction" requirement *visually* (one cell shows what we did NOT do — train from scratch — and one cell shows what we DID do — transfer-learn from COCO).

---

## 4. Training Recipe — `hyp.pcb.yaml`

### 4.1 Full Hyperparameter File (saved to `dataset/hyp.pcb.yaml`)

```yaml
# courses/deep-learning/projects/project-45-electronic-components/dataset/hyp.pcb.yaml
# Source: derived from yolov5/data/hyps/hyp.scratch-low.yaml
# Citation key: D = Ultralytics default, C = course-cited, O = PCB override

# ─── Optimiser ────────────────────────────────────────────────────────────────
lr0: 0.01                  # D — SGD initial LR
lrf: 0.01                  # D — final LR factor (so final = lr0*lrf = 0.0001)
momentum: 0.937            # D — SGD momentum
weight_decay: 0.0005       # C [session 04 — L2 weight decay slide]

# ─── Warmup ───────────────────────────────────────────────────────────────────
warmup_epochs: 3.0         # O [§0: was 5; compressed for 25-epoch run]
warmup_momentum: 0.8       # D
warmup_bias_lr: 0.1        # D

# ─── Loss weights (lec-8/page_001 — single-pass = obj + box + cls jointly) ───
box: 0.05                  # D — CIoU box-regression loss weight
cls: 0.5                   # D — classification BCE loss weight
cls_pw: 1.0                # D — class positive-weight (no rebalance; class imbalance addressed via stratified split)
obj: 1.0                   # D — objectness BCE loss weight
obj_pw: 1.0                # D
iou_t: 0.20                # D — IoU threshold for positive anchor match (NOT the NMS threshold)
anchor_t: 4.0              # D — anchor-multiple threshold for autoanchor (we skip autoanchor; harmless if kept)

# ─── Per-class focal alpha (OFF — would dampen rare-class signal) ────────────
fl_gamma: 0.0              # D

# ─── HSV augmentation (lec-4 — yellow vs green PCB solder masks) ─────────────
hsv_h: 0.015               # C [lec-4/page_025 — hue jitter for lighting variation]
hsv_s: 0.7                 # C [lec-4/page_025 — saturation jitter]
hsv_v: 0.4                 # C [lec-4/page_025 — value jitter]

# ─── Geometric augmentation ───────────────────────────────────────────────────
degrees: 15.0              # O [brainstorm §5.2 — PCB camera-tilt range; default is 0.0]
translate: 0.1             # D — translation as fraction of image
scale: 0.5                 # C [lec-4/page_023 — multi-scale "Random scale" entry]
shear: 0.0                 # D — shear OFF (PCBs are flat; shear would create unrealistic perspectives)
perspective: 0.0           # D — OFF (same reason)
flipud: 0.5                # O [brainstorm §5.2 — PCBs are direction-agnostic top-down]
fliplr: 0.5                # C [lec-4/page_023 — horizontal flip]

# ─── Composition augmentation ─────────────────────────────────────────────────
mosaic: 1.0                # C [brainstorm §5.2 — forces tiny-object context; default for YOLOv5]
mixup: 0.0                 # D — OFF (brainstorm §5.2 — hurts detection)
copy_paste: 0.0            # D — OFF (use in instance segmentation, not detection)
```

### 4.2 Phase Plan

| Phase | Epochs | What's trainable | Why |
|-------|-------:|------------------|-----|
| **Phase 1 — Frozen warmup** | 1-3 | Neck (PANet) + 3 detection heads only | Lec-5/page_004 — "Output Features" path: backbone frozen so the head learns to interpret pretrained features without destroying them with high-LR gradient. Implemented via Ultralytics `--freeze 10` flag (freezes layers 0-9 = backbone). |
| **Phase 2 — Full fine-tune** | 4-25 | Everything | Backbone unfrozen so it can adapt CSPDarknet's edge/texture filters to PCB-specific patterns. Cosine LR continues from epoch 4 — no LR reset. |

**Implementation:** two CLI invocations, second one resumes from the first's last checkpoint:

```text
# Phase 1 (3 epochs frozen warmup)
python yolov5/train.py --img 640 --batch 16 --epochs 3 \
    --data dataset/data.yaml --weights yolov5s.pt --hyp dataset/hyp.pcb.yaml \
    --freeze 10 --name pcb-phase1 --save-period 1 --seed 42

# Phase 2 (22 more epochs, all layers unfrozen)
python yolov5/train.py --img 640 --batch 16 --epochs 25 \
    --data dataset/data.yaml --weights yolov5/runs/train/pcb-phase1/weights/last.pt \
    --hyp dataset/hyp.pcb.yaml --name pcb-phase2 --save-period 5 --seed 42 --resume
```

### 4.3 Loss-Weight Rationale

| Weight | Final value | One-line justification |
|--------|-------------:|-----------------------|
| λ_box | **0.05** | Box regression is per-anchor (sparse); large weight would overwhelm objectness signal. Default works on COCO and we have no reason to deviate. |
| λ_obj | **1.0** | Most anchors are "no object" — objectness BCE dominates loss naturally; weight 1.0 is the reference scale. |
| λ_cls | **0.5** | With only 6 classes (vs COCO's 80), class loss is intrinsically smaller — 0.5 keeps it from being dwarfed by objectness. Default is also 0.5. |

> **Industry voice:** *Loss-weight tuning is the second-cheapest knob to spend a graduate student on — but on a 24-hour sprint with one training run, the defensible move is "Ultralytics defaults plus citations for the small overrides we did make." The report says exactly that.*

---

## 5. Evaluation Harness

### 5.1 Mandatory Artifacts (per training run)

All saved under `reports/figures/run-<run_name>/`:

| File | Generator | Content |
|------|-----------|---------|
| `results.csv` | `yolov5/runs/train/<name>/results.csv` | Per-epoch box/obj/cls loss, P, R, mAP@0.5, mAP@0.5:0.95 |
| `training-curves.png` | `src/eval.py::plot_training_curves(results_csv_path)` | 2×2 grid: train_loss / val_loss / mAP@0.5 / lr — all vs epoch |
| `confusion_matrix.png` | Ultralytics built-in (saved by `val.py`) | 7×7 matrix (6 classes + background) — normalised |
| `PR_curve.png` | Ultralytics built-in | Per-class precision-recall curves |
| `F1_curve.png` | Ultralytics built-in | F1 vs confidence-threshold (used to pick deploy threshold) |
| `per_class_metrics.json` | `src/eval.py::extract_per_class(val_log_path)` | `{class_name: {P, R, mAP_0.5, mAP_0.5_0.95, support}}` |
| `failure_museum/{1..5}.png` | `src/eval.py::build_failure_museum(test_dir, model)` | See §5.2 |
| `latency.json` | `src/eval.py::benchmark_latency(model, n=100)` | `{warmup_s, p50_ms, p95_ms, p99_ms, fps}` |
| `ood-qualitative.png` | Inference on `tests/ood-image.jpg` | One self-taken phone photo with boxes overlaid |

### 5.2 Failure-Museum Protocol (programmatic, no cherry-picking)

`src/eval.py::build_failure_museum(test_dir, model, k=5)` returns 5 representative images selected as follows:

| Slot | Selection rule | Why this slot |
|------|----------------|---------------|
| 1 | Image with the **single worst-confidence true-positive** above conf-threshold (model was right but unsure) | Shows where the model hedges |
| 2 | Image with the **most false negatives** (highest count of unmatched ground-truth boxes) | The "what we missed" panel |
| 3 | Image with the **most false positives** (highest count of high-confidence boxes that match no ground truth) | The "what we hallucinated" panel |
| 4 | The image with **highest mean box confidence across all predictions** | The "best case" — proof the model can work |
| 5 | The OOD image (`tests/ood-image.jpg`) | Domain-shift evidence |

**No human judgment in the loop.** All five slots are picked by the function, not by us — this is defensible against "you cherry-picked" challenges in the viva.

### 5.3 Ablation Table Skeleton

Filled during the §9 build plan at the hours indicated. **Two rows only**, per §0.

| Row | Config | Epochs | Img size | Augmentation | Filled at | mAP@0.5 | mAP@0.5:0.95 | P | R | Latency (ms/img) |
|-----|--------|-------:|---------:|--------------|-----------|---------|--------------|---|---|------------------|
| A | YOLOv5s baseline (default `hyp.scratch-low.yaml`, no overrides) | 25 | 640 | Ultralytics default | Hour 10-12 (after main run) | ___ | ___ | ___ | ___ | ___ |
| B | **Ours** (`hyp.pcb.yaml`, freeze-3 warmup, PCB overrides) | 25 | 640 | §4 menu | Hour 14-16 (this is the *main* run) | ___ | ___ | ___ | ___ | ___ |

> If time forces dropping row A, the report's ablation table becomes a single-row results table — disclose this as a limitation in the report's "Threats to Validity" paragraph.

### 5.4 Latency Benchmark — Exact Code Shape

```text
# src/eval.py::benchmark_latency(model, n=100)
# 1. Warmup: 10 forward passes on a (1,3,640,640) tensor — discard timings
# 2. Measure: 100 forward passes, record per-call wall time via time.perf_counter()
# 3. Report: p50, p95, p99 milliseconds; derive FPS = 1000 / p50
# 4. Hardware fingerprint: torch.cuda.get_device_name(0), torch.cuda.memory_allocated()
```

Target: p50 ≤ 80 ms (>12 FPS on T4) to support the brainstorm's "real-time-ish" claim per lec-8/page_002. If we miss this, drop the "real-time" framing in the report — don't lie.

---

## 6. Repo File Plan

### 6.1 Final Repo Tree

```
project-45-electronic-components/
├── README.md                       # 1-page how-to-reproduce; dataset Roboflow URLs; Colab link
├── 01-brainstorm.md                # exists — do not modify
├── 02-design.md                    # this doc
├── PLAGIARISM-TRACKER.md           # CC-BY attribution + Ultralytics AGPL acknowledgement
│
├── notebook/
│   └── project45.ipynb             # the single end-to-end Colab notebook (TA runs Run-All)
│
├── src/
│   ├── __init__.py                 # marks `src` as a package (empty)
│   ├── data.py                     # dataset download + remap + dedupe + split
│   ├── train.py                    # thin wrapper around `yolov5/train.py` CLI
│   └── eval.py                     # plotting + failure-museum + latency benchmark
│
├── dataset/
│   ├── data.yaml                   # see §2.4
│   ├── hyp.pcb.yaml                # see §4.1
│   └── SOURCES.md                  # one row per Roboflow project: name, URL, license, classes, image count, citation block for the report
│
├── reports/
│   ├── final-report.pdf            # 12-page report (per §6.3 cell sequence)
│   ├── final-report.md             # editable source for the PDF (Pandoc-rendered)
│   └── figures/
│       ├── eda/
│       │   ├── class-counts.png
│       │   ├── bbox-size-distribution.png
│       │   ├── boxes-per-image.png
│       │   ├── sample-grid.png
│       │   └── split-class-balance.png
│       └── run-pcb-phase2/
│           ├── training-curves.png
│           ├── confusion_matrix.png
│           ├── PR_curve.png
│           ├── F1_curve.png
│           ├── per_class_metrics.json
│           ├── latency.json
│           ├── ood-qualitative.png
│           └── failure_museum/
│               ├── 1-worst-tp.png
│               ├── 2-most-fn.png
│               ├── 3-most-fp.png
│               ├── 4-best-case.png
│               └── 5-ood.png
│
├── tests/
│   ├── test_inference.py           # standalone TA-runnable script (see §6.2)
│   ├── ood-image.jpg               # self-taken phone PCB photo
│   └── sample-test-output/         # expected output reference (committed for sanity check)
│
└── requirements.txt                # pinned versions per §7.2
```

### 6.2 Per-File `.py` Responsibility + Public Functions

**`src/data.py`** — *dataset acquisition and preparation*
- `download_roboflow_dataset(project_url: str, api_key: str, dest_dir: Path, fmt: str = "yolov5") -> Path`
- `remap_classes(label_path: Path, source_to_ours: dict[int, int | None]) -> None` *(in-place rewrite of YOLO label files)*
- `compute_phash(img_path: Path) -> int`
- `dedupe_by_phash(image_paths: list[Path], threshold: int = 5) -> list[Path]` *(returns survivors)*
- `stratified_split(image_paths: list[Path], labels_dir: Path, ratios: tuple = (0.70, 0.15, 0.15), seed: int = 42) -> dict[str, list[Path]]`
- `write_data_yaml(splits: dict, classes: list[str], out_path: Path) -> None`
- `run_eda(splits: dict, out_dir: Path) -> None` *(produces all 5 §2.5 charts)*

**`src/train.py`** — *training orchestration*
- `clone_yolov5(yolov5_dir: Path = Path("./yolov5"), tag: str = "v7.0") -> None`
- `train_phase1(data_yaml: Path, hyp_yaml: Path, name: str = "pcb-phase1") -> Path` *(returns path to last.pt)*
- `train_phase2(initial_weights: Path, data_yaml: Path, hyp_yaml: Path, name: str = "pcb-phase2") -> Path`
- `train_baseline_ablation(data_yaml: Path, name: str = "pcb-ablation-A") -> Path` *(row A — default hyp, no freeze)*

**`src/eval.py`** — *evaluation, plotting, failure analysis*
- `plot_training_curves(results_csv: Path, out_path: Path) -> None`
- `extract_per_class(val_log_path: Path) -> dict`
- `build_failure_museum(test_dir: Path, model_path: Path, k: int = 5, out_dir: Path) -> list[Path]`
- `benchmark_latency(model_path: Path, n: int = 100, warmup: int = 10) -> dict`
- `infer_and_overlay(image_path: Path, model_path: Path, out_path: Path, conf: float = 0.25) -> None`

**`tests/test_inference.py`** — *standalone TA-runnable acceptance script*
- `main()`:
  1. Loads `reports/figures/run-pcb-phase2/best.pt` (or downloads if not present — see §7.3)
  2. Runs inference on every image in `tests/sample-test-output/inputs/`
  3. Compares predicted JSON to `tests/sample-test-output/expected/` — passes if mAP@0.5 ≥ 0.50 on the sample set
  4. Exits 0 on pass, 1 on fail
- CLI: `python tests/test_inference.py --weights path/to/best.pt --threshold 0.50`

### 6.3 `project45.ipynb` Cell Sequence

One bullet per cell, in order:

1. **Markdown** — Title, authors, abstract (200 words), table of contents
2. **Code** — `!pip install ultralytics roboflow imagehash scikit-learn` and `import` block (`torch`, `torchvision`, `pandas`, `numpy`, `matplotlib`, `seaborn`, `imagehash`, `PIL`, `pathlib`)
3. **Code** — Set seeds: `torch.manual_seed(42); np.random.seed(42); random.seed(42)`; print Torch/CUDA versions
4. **Code** — `!git clone -b v7.0 https://github.com/ultralytics/yolov5.git` and `!pip install -r yolov5/requirements.txt`
5. **Code** — Mount Google Drive (for checkpoints + dataset cache) — try/except so notebook still runs in non-Colab environments
6. **Markdown** — "## §1 Problem Statement" (paste brainstorm §2.1)
7. **Markdown** — "## §2 Related Work" (R-CNN family vs single-shot, cite Khalil Sheet 9 Q6 + lec-8/page_007-008)
8. **Markdown** — "## §3 Dataset" with table of sources + licenses
9. **Code** — Download datasets via `src/data.download_roboflow_dataset()` for DS-1 and DS-2 (requires `ROBOFLOW_API_KEY` from `userdata.get` or hard-coded `.env`)
10. **Code** — Class remap + dedupe + stratified split via `src/data.*`
11. **Code** — EDA: produce the 5 charts from §2.5, inline them in the notebook
12. **Markdown** — "## §4 Method" with the §3.1 architecture diagram embedded as ASCII or image
13. **Code** — Instantiate the YOLOv1 from-scratch model from the lab; print `torchsummary` (param count for the report's comparison table). **No training.**
14. **Code** — Display YOLOv5s architecture summary (load weights, print `model.model`)
15. **Markdown** — "## §5 Training Setup" with the §4.1 hyp.pcb.yaml shown as a code block, §4.3 loss-weight table
16. **Code** — Write `dataset/hyp.pcb.yaml` and `dataset/data.yaml` to disk from inline strings
17. **Code** — Phase 1 training (3 epochs, `--freeze 10`)
18. **Code** — Phase 2 training (resume, 22 more epochs)
19. **Code** — Plot training curves from `results.csv` (single matplotlib figure)
20. **Code** — Run `val.py` on test set → produces `confusion_matrix.png`, `PR_curve.png`, `F1_curve.png` automatically
21. **Code** — Extract per-class metrics → display table + bar chart
22. **Code** — Build failure museum (5 images, programmatic selection)
23. **Code** — Benchmark latency (100 inference passes) → display table
24. **Code** — Inference on `tests/ood-image.jpg` → display overlay
25. **Code** — Ablation: re-train row A (default hyp, no freeze), or skip with a markdown note if time runs out
26. **Markdown** — "## §6 Results & Discussion" — paste the ablation table (filled in), failure-museum analysis paragraph (one paragraph per of the 5 failure images), per-class discussion
27. **Markdown** — "## §7 Conclusion + Future Work" — 4 bullets: (a) autoanchor regen, (b) 1024px training, (c) 7th heatsink class, (d) Gradio web demo
28. **Markdown** — "## §8 References" — APA-style; include lecture-slide citations
29. **Code** — `print("DONE — submission ready")` and timestamp

---

## 7. Reproducibility Plan

### 7.1 Seed Strategy

| Seed location | Value | Why |
|---------------|-------|-----|
| `torch.manual_seed` + `torch.cuda.manual_seed_all` | 42 | DL convention |
| `numpy.random.seed` | 42 | EDA reproducibility (shuffled grids) |
| `random.seed` | 42 | Python stdlib random — used by `imagehash` indirectly |
| `train.py --seed 42` (Ultralytics flag) | 42 | YOLOv5 training non-determinism control |
| `train_test_split(random_state=42)` | 42 | Stratified split determinism |

**Caveats documented in the report:** cudnn benchmark mode is left ON (Ultralytics default) for speed — this introduces ~1-2% mAP non-determinism across runs. Setting `torch.backends.cudnn.deterministic = True` would slow training by ~20%, which our 24-hour budget can't absorb.

### 7.2 `requirements.txt` (pinned)

```text
# courses/deep-learning/projects/project-45-electronic-components/requirements.txt
# Locked 2026-05-23 against Colab Free T4 / CUDA 12.x

torch==2.3.0
torchvision==0.18.0
ultralytics==8.2.0
numpy==1.26.4
pandas==2.2.2
matplotlib==3.8.4
seaborn==0.13.2
Pillow==10.3.0
imagehash==4.3.1
scikit-learn==1.5.0
roboflow==1.1.31
pyyaml==6.0.1
opencv-python==4.10.0.84
tqdm==4.66.4
torchsummary==1.5.1
```

### 7.3 Colab → Submission Transfer

The notebook must run end-to-end on a **fresh Colab session** without paid features.

| Concern | Solution |
|---------|----------|
| Dataset too large to commit | Datasets downloaded at runtime via Roboflow API. API key read from `google.colab.userdata.get("ROBOFLOW_API_KEY")` if available, else from `os.environ["ROBOFLOW_API_KEY"]`, else **the notebook stops with an instruction message to set the key**. The README documents how to obtain a free Roboflow API key in 2 minutes. |
| Trained weights for the test script | After training, copy `best.pt` to Google Drive at `MyDrive/project-45/best.pt` AND upload it as a release asset on the submission portal (or include a direct-download URL in README). Test script tries Drive first, falls back to direct URL. |
| Colab disconnects mid-training | `--save-period 5` checkpoints every 5 epochs to `yolov5/runs/train/pcb-phase2/weights/`. Mount Drive at notebook start so checkpoints persist. Brainstorm Risk #5 mitigation. |
| TA uses a fresh Colab → no API key | README's "5-minute setup" section: (1) get Roboflow free-tier key, (2) paste into Colab secrets as `ROBOFLOW_API_KEY`, (3) Run All. If the TA refuses, a smaller pre-downloaded dataset cache (≤200 MB) is also attached to the submission as a zip. |

### 7.4 Reproducibility Smoke Test (one command)

After cloning the repo on a fresh Colab:

```text
!python tests/test_inference.py --weights https://<release-url>/best.pt --threshold 0.50
```

Exits 0 = reproducible. Exits 1 = something diverged. The test script is the single source of truth for "does this work."

---

## 8. Risk-Driven Design Choices

For each of the brainstorm's top 5 risks (§8), one concrete design decision in this doc that mitigates it. **This section proves the design is not "follow Ultralytics defaults".**

| # | Brainstorm Risk | Concrete design choice that mitigates it |
|---|------------------|------------------------------------------|
| 1 | **Deadline catastrophic** | §0 explicitly compressed plan to 25-epoch single run + 2-row ablation + skipped OOD-set curation; §9 hour-by-hour budget with a 4-hour buffer for re-runs; the test script (§6.2) means "submission ready" can be declared without re-running the notebook end-to-end on submission night. |
| 2 | **Small components missed (default anchors)** | §3.2 keeps COCO anchors *but* §4.1 hyp.pcb.yaml sets `scale: 0.5` and `mosaic: 1.0` — the multi-scale + mosaic combo is the cheapest substitute for autoanchor regen on tiny boxes. §2.5 chart #2 (bbox-size distribution) gives quantitative evidence in the report that we knew the small-box problem existed. |
| 3 | **Class imbalance** | §2.3 stratified split by image-majority-class + §2.6 trigger to merge any <30-box class. §4.1 keeps `cls_pw: 1.0` (no per-class re-weighting) — defensible because stratification already addresses the train/val balance; loss re-weighting on top would risk over-correcting the rare classes into false-positive territory. |
| 4 | **Annotation errors in Roboflow** | §2.5 chart #4 (sample-grid.png) is a *mandatory* visual sanity check before training. §2.6 trigger drops any source where >40% dedupe survives (a proxy for "this project is full of near-duplicates ≈ low-quality data"). |
| 5 | **Colab session timeouts** | §4.2 splits into Phase 1 + Phase 2 (each ≤2 hours), §7.3 mounts Drive at notebook start, `--save-period 5` for Phase 2 checkpoints. If Colab disconnects mid-Phase-2, resumption is one `--resume` flag. |

---

## 9. Time-Boxed Build Plan — 24-Hour Sprint

**Today is 2026-05-23 ~14:00 (assume kickoff). Deadline is 2026-05-24 ~14:00 (submission portal close — verify on LMS).**

Per-hour deliverable. `M.M.` = Meena Maged primary, `M.I.` = Maria Ibraheem primary, `BOTH` = pair-on-it.

| Hour | Clock (approx) | Owner | Activity | EOH artifact |
|-----:|----------------|-------|----------|--------------|
| H1 | 14:00–15:00 | BOTH | Confirm Roboflow API key in hand; create Roboflow free account; download DS-1 + DS-2 to local + Drive; commit `dataset/SOURCES.md` | DS-1 + DS-2 raw downloaded; SOURCES.md drafted |
| H2 | 15:00–16:00 | M.M. | Implement `src/data.py::remap_classes` + `dedupe_by_phash` + `stratified_split`; run on merged dataset | `dataset/images/{train,val,test}/` + `dataset/data.yaml` written |
| H2 | 15:00–16:00 | M.I. | Set up Colab notebook scaffold: cells 1-8 (imports, seeds, clone yolov5, dataset download placeholders, markdown for §1-§3); start drafting `final-report.md` sections 1+2 | `project45.ipynb` cells 1-8 working; report §1+§2 drafted |
| H3 | 16:00–17:00 | BOTH | Run EDA (cell 11): produce the 5 §2.5 charts; **decision gate** — does the dataset pass §2.6 triggers? | EDA charts saved; class taxonomy locked or §2.6 fallback declared |
| H4 | 17:00–18:00 | M.M. | Write `dataset/hyp.pcb.yaml` to disk (cell 16); kick off Phase 1 training (3 epochs, ~12 min on T4); inspect first results | Phase-1 `last.pt` exists |
| H5 | 18:00–19:00 | M.I. | While Phase-1 trains: draft report §3 (Dataset — uses EDA figures), §4 (Method — uses §3.1 ASCII diagram or screenshot of cell 14) | Report §3+§4 drafted |
| H6 | 19:00–20:00 | BOTH | Kick off Phase 2 training (22 epochs, ~80 min on T4); BUFFER hour for debugging if Phase 1 errored | Phase 2 running in background |
| H7 | 20:00–21:00 | M.M. | While Phase-2 trains: implement `src/eval.py` (plotting + failure-museum + latency) | `src/eval.py` complete, unit-tested on dummy data |
| H8 | 21:00–22:00 | M.I. | While Phase-2 trains: draft report §5 (Training Setup) using hyp.pcb.yaml + phase plan | Report §5 drafted |
| H9 | 22:00–23:00 | M.M. | Phase 2 should finish ≈ 21:30 — generate `training-curves.png`, `confusion_matrix.png`, `PR_curve.png`, `F1_curve.png`, `per_class_metrics.json` | All figures saved to `reports/figures/run-pcb-phase2/` |
| H10 | 23:00–00:00 | M.I. | Build failure museum (5 images); run latency benchmark; inference on OOD phone photo | `failure_museum/*.png`, `latency.json`, `ood-qualitative.png` |
| **H11 (sleep / hard buffer)** | 00:00–06:00 | — | **STOP. Sleep. Even 4 hours.** Decisions made at 03:00 wreck submissions. | — |
| H12 | 06:00–07:00 | M.M. | Run ablation row A (default hyp, no freeze) — ~80 min in background | Row A training kicked off; ablation table will fill at H14 |
| H13 | 06:00–07:00 | M.I. | Draft report §6 (Results) using the figures from H9-H10; per-class discussion paragraphs | Report §6 v1 |
| H14 | 07:00–08:00 | BOTH | Row A finishes ≈ 07:30 — fill ablation table (§5.3) | Ablation table complete in report |
| H15 | 08:00–09:00 | BOTH | Draft report §7 (Conclusion + Future Work) + §8 (References) — APA-style with lecture citations | Report markdown complete |
| H16 | 09:00–10:00 | M.M. | Render markdown → PDF via Pandoc or print-to-PDF; verify 12-page target, all figures embedded | `final-report.pdf` exists |
| H17 | 09:00–10:00 | M.I. | Write `tests/test_inference.py` (per §6.2); generate `sample-test-output/` expected JSONs; smoke-test on 5 sample images | Test script passes on local |
| H18 | 10:00–11:00 | BOTH | Notebook end-to-end re-run on **fresh Colab session** (paranoia pass); fix any cell that broke | Notebook validated reproducible |
| H19 | 11:00–12:00 | BOTH | Finalise `PLAGIARISM-TRACKER.md`, `README.md`, `dataset/SOURCES.md` | Repo content-complete |
| H20 | 12:00–13:00 | M.M. | Zip the repo for LMS submission; upload `best.pt` to release URL / Drive; verify download links work from a logged-out browser | Submission package ready |
| H21 | 12:00–13:00 | M.I. | Final read-through of `final-report.pdf` — typos, citation completeness, every figure has a caption + reference | Report polished |
| **H22 BUFFER** | 13:00–14:00 | BOTH | **DO NOT START NEW WORK.** Submit on LMS. Confirm submission appears in submission history. Screenshot. | Submitted |

**Single hard cut-off:** If H14 ends and Phase-2 mAP@0.5 is below 0.40, **STOP and ask the user** — that's a data-quality emergency, not a hyperparameter problem. Trigger documented in §10 prompt.

---

## 10. Implementation Prompt — Copy Below

The block between the two `---` dividers below is the **complete, self-contained prompt** to paste into a fresh Claude Code conversation to invoke `/sc:implement`. It must work without referring back to this design doc or the brainstorm — every required file path and decision is expanded inline.

---

```
/sc:implement

# Project 45 — Implementation Sprint (Deep Learning, CSE488, Ain Shams)

## Context (you do not have it; read these first, in order)

You are implementing a one-shot YOLOv5s-based PCB component detector for a Spring 2026 Ain Shams Deep Learning course project. The submission deadline is **2026-05-24** (~24 hours from when this prompt is invoked, today is 2026-05-23). Authors: Meena Maged + Maria Ibraheem.

**Mandatory reading before you touch any file (in order):**

1. `courses/deep-learning/projects/project-45-electronic-components/01-brainstorm.md` — all 14 sections. Treat as background; the **design doc supersedes** wherever they disagree (specifically: §0 of the design lists the overrides — 640px not 1024, 25 epochs not 50, no autoanchor regen, no slides, no hand-labelling, mAP target 0.55 not 0.65).
2. `courses/deep-learning/projects/project-45-electronic-components/02-design.md` — all 9 sections + this prompt. **This is the source of truth.**
3. `courses/deep-learning/materials/labs/YOLO_Architecture.ipynb` — the from-scratch YOLOv1 head (S=7, B=2, C=20) used as the design's "baseline-from-scratch" comparison point. We do NOT train it; we instantiate it with C=6 and print its `torchsummary` in the notebook.
4. `courses/deep-learning/materials/labs/Transfer Learning.ipynb` — the VGG-16 + CIFAR-10 + frozen-backbone-then-train-head pattern. Use its `transforms.Normalize` stats and the `for param in model.features.parameters(): param.requires_grad = False` idiom as the reference for our freeze logic.
5. `courses/deep-learning/materials/images/lecture/lec-5/page_003.png` and `page_004.png` — the Feature Extraction vs Classifier diagram that motivates our backbone-frozen Phase 1.
6. `courses/deep-learning/materials/images/lecture/lec-8/page_005.png` — SSD with VGG-16 backbone — diagram template for the report's architecture figure.
7. `courses/deep-learning/materials/images/sheet/khalil-sheet-9-object-detection/page_001.png` and its solution at `courses/deep-learning/materials/images/solution/khalil-sheet-9-answers/page_001.png` — IoU + mAP definitions for the report's Evaluation section.

## What you are building (one paragraph)

A six-class PCB component object detector: input = an RGB photo of a printed circuit board; output = bounding boxes labelled IC / Capacitor / Resistor / Connector / Inductor / Display_LED. Architecture: Ultralytics YOLOv5s fine-tuned from COCO pretrained weights. Training: 3-epoch backbone-frozen warmup + 22-epoch full fine-tune at 640×640, batch 16, SGD, cosine LR (`hyp.pcb.yaml` per design §4.1). Dataset: merged Roboflow Universe PCB-component projects (DS-1 + DS-2 per design §2.1), deduped by perceptual hash (Hamming ≤ 5), stratified 70/15/15 split. Eval: mAP@0.5 primary metric, target ≥ 0.55. Deliverables: a Colab notebook (`notebook/project45.ipynb`), a PDF report (`reports/final-report.pdf`), a standalone test script (`tests/test_inference.py`), and a populated dataset folder.

## Build order — match design §9 (24-hour plan)

Follow the per-hour plan in design §9 *as a build order, not a clock*. Concretely:

1. **First**: create the repo tree from design §6.1 (empty files OK). Confirm with the user before deleting anything that already exists.
2. **Second**: implement `src/data.py` (functions listed in design §6.2). Acquire DS-1 + DS-2 from Roboflow. Run EDA (5 charts per design §2.5). **STOP and ask the user** if any §2.6 trigger fires.
3. **Third**: write `dataset/data.yaml` and `dataset/hyp.pcb.yaml` from the exact YAML in design §2.4 and §4.1 (do NOT improvise values). Build `notebook/project45.ipynb` through cell 16.
4. **Fourth**: train Phase 1 (3 epochs `--freeze 10`), then Phase 2 (22 epochs `--resume`). Use the exact CLI from design §4.2.
5. **Fifth**: implement `src/eval.py`. Generate all artifacts in design §5.1 to `reports/figures/run-pcb-phase2/`. Build the failure museum programmatically per design §5.2 — no human cherry-picking.
6. **Sixth**: run ablation row A (default hyp, no freeze, 25 epochs). Fill the §5.3 ablation table. If you run out of time, leave row A blank and disclose in the report's "Threats to Validity" paragraph.
7. **Seventh**: write `tests/test_inference.py` per design §6.2. Verify it returns exit 0 when run against the trained best.pt on the test set with threshold 0.50.
8. **Eighth**: write `reports/final-report.md`, render to PDF. Sections 1-8 per brainstorm §7.3 outline, with all figures from `reports/figures/` embedded and every non-default choice cited to a lecture page.
9. **Ninth**: populate `PLAGIARISM-TRACKER.md` (start from brainstorm §11 table; add the actual Roboflow project URLs you used). Populate `README.md` with the 5-minute reproducibility steps.
10. **Tenth**: re-run the notebook end-to-end on a fresh Colab session as the final sanity check. Capture and fix any failure.

## Definition of Done — all of the following must be true before declaring complete

- [ ] `project45.ipynb` runs cell-by-cell from a fresh Colab session with no errors (assume the user has set `ROBOFLOW_API_KEY` in Colab secrets)
- [ ] The 5 EDA charts in design §2.5 exist under `reports/figures/eda/`
- [ ] `reports/figures/run-pcb-phase2/training-curves.png`, `confusion_matrix.png`, `PR_curve.png`, `F1_curve.png`, `per_class_metrics.json`, `latency.json`, `ood-qualitative.png` all exist
- [ ] `reports/figures/run-pcb-phase2/failure_museum/{1..5}.png` exist and were selected by the programmatic rule in design §5.2 (not hand-picked)
- [ ] **Phase-2 mAP@0.5 ≥ 0.55** on the test set. If below 0.40, **STOP and ask the user** — that's a data-quality emergency.
- [ ] `reports/final-report.pdf` exists, is ≤ 15 pages, has 8 sections matching brainstorm §7.3, every non-default choice has a lecture citation in the `(lec-N/page_XXX)` format
- [ ] `tests/test_inference.py` returns exit 0 when run with `--weights <best.pt> --threshold 0.50`
- [ ] `PLAGIARISM-TRACKER.md` has one row per external source actually used, with "what I copied" and "how I made it mine" columns filled
- [ ] `README.md` documents (a) how to obtain a Roboflow API key, (b) how to set it in Colab, (c) how to Run All, (d) expected wall-time, (e) hardware tier (T4)
- [ ] `dataset/SOURCES.md` lists every Roboflow project actually used with URL, license, class list, image count, and attribution text suitable for a CC-BY citation

## Plagiarism + citation discipline (non-negotiable — syllabus rule is "plagiarised sections = 0")

Every external code/data source goes into `PLAGIARISM-TRACKER.md` as a row with **all four** columns filled:

| Asset | Source URL | License | What I copied | How I made it mine |

- Ultralytics YOLOv5 code: you may invoke `train.py` and `val.py` via CLI; you may NOT paste their source into our notebook
- Roboflow data: cite each project's URL + license in `dataset/SOURCES.md`; the merged result is a derivative work — attribution is required
- The from-scratch YOLOv1 model in cell 13 of the notebook: copied verbatim from `materials/labs/YOLO_Architecture.ipynb` — cite the lab as the source; describe the only modification (C=20 → C=6)
- Architecture diagrams: redraw, do not screenshot
- Hyperparameter values in `hyp.pcb.yaml`: every line is tagged `# D` (default), `# C` (course-cited) or `# O` (PCB override) per design §4.1 — keep the tags in the file

## STOP-and-ask triggers (do NOT guess these — pause for the user)

Stop and ask the user when any of the following are true:

1. **Dataset class ambiguity**: a Roboflow source has a class name not covered by the design §2.2 mapping table. Do not invent a mapping — ask which of our 6 it belongs to, or whether to drop it.
2. **License mismatch**: a Roboflow project's tag has changed from CC-BY-4.0 / MIT to something stricter (CC-BY-NC, GPL, "no license") between brainstorm-time and now. Ask whether to drop the source or proceed with a license footnote.
3. **mAP below 0.40 floor after Phase 2** (not 0.55, which is the *target*). Below 0.40 indicates either label corruption or class-taxonomy mismatch, not a hyperparameter problem — surface it.
4. **§2.6 triggers fire** (dataset < 500 images post-dedupe, or a class has < 30 boxes, or >40% dedupe rate). Each of these has a documented response in the design; ask the user to confirm which fallback before executing.
5. **Colab disconnects more than twice during Phase 2** and the resume checkpoint is missing or corrupted. Don't restart from scratch silently — confirm with the user.
6. **Roboflow API key unavailable** at runtime. Don't try to wget public mirrors — that bypasses attribution.
7. **The build plan §9 cumulative slip exceeds 4 hours** — propose a reduced-scope rescue (e.g., drop the ablation row, drop the failure museum's OOD slot) and let the user pick.

## Style constraints

- Stay in course scope: NO Faster R-CNN, DETR, SAM, transformer-based detectors. Mention R-CNN family ONCE in the Related Work paragraph (cite Khalil Sheet 9 Q6) — do not implement.
- Cite every non-default choice in the format `(lec-N/page_XXX — "quote")` per CLAUDE.md.
- Production-engineer voice in the report: every major design choice gets a one-line "in industry you'd do this because..." gloss.
- No commented-out code in the notebook. If a cell is dropped, delete it.
- Seeds set everywhere (design §7.1).
- Variable names, docstrings, error messages all in English. No emojis in code, figures, or report unless the user explicitly asks.

## First-touch confirmation — DO NOT WRITE CODE YET

Before you write the first line of code, echo back to the user:

1. The first three files you will touch (in order) and why each
2. Any design decision you are overriding from `02-design.md` (and why) — if zero, say so explicitly
3. Confirmation that the Roboflow API key environment variable name is `ROBOFLOW_API_KEY`
4. Confirmation that you have read all 7 mandatory files above (one line each: "Read X — key takeaway")
5. The current estimated time to first training run (Phase 1 kickoff) in hours

Wait for the user to acknowledge before proceeding to file creation.
```

---

*End of design doc. The block between the two `---` dividers above is the implementation prompt — copy from `/sc:implement` through the final fenced line.*
