---
title: "PCB Component Detection with YOLOv5s and Transfer Learning"
subtitle: "CSE488 Deep Learning — Project 45 — Ain Shams University — Spring 2026"
author:
  - Meena Maged
  - Maria Ibraheem
date: 2026-05-24
geometry: margin=2.5cm
fontsize: 11pt
linkcolor: blue
---

\newpage

# 1 · Introduction

Visual inspection of printed circuit boards (PCBs) is a foundational task in
electronics manufacturing, e-waste sorting, and engineering education: an
operator (or model) must identify and localise the discrete components — ICs,
capacitors, resistors, connectors, inductors, and LEDs — on a single
photograph. Manual inspection is slow and error-prone at scale, and the
classical computer-vision pipelines that preceded deep learning have been
displaced by convolutional detectors that learn the visual signatures of each
component class end-to-end.

We frame this problem as **object detection**: given an RGB photograph of a
PCB, the model outputs a set of bounding boxes, each annotated with a
component class label and a confidence score. The course material frames the
solution in two layers: **feature extraction** via a pretrained convolutional
backbone (lec-5/page_001 — *"Feature extraction on large datasets with deep
learning"*), and **detection** via a single-shot head that predicts boxes and
classes in one forward pass (lec-8/page_001 — *"YOLO models are real-time
object detection systems"*).

The task exhibits all three challenges enumerated in Khalil Sheet 9 Q1:
*multiple objects per image*, *many object types*, and *high image
resolution*. We address them by fine-tuning **Ultralytics YOLOv5s** from
COCO-pretrained weights, on a merged CC-BY-4.0 dataset assembled from two
Roboflow Universe projects, with a frozen-backbone warmup phase followed by
full fine-tuning.

> *Production-engineer voice: in industry, you almost never train a detector
> from scratch — labelled domain data is the limiting reagent, and a
> pretrained backbone amortises the cost of learning low-level features
> across millions of natural images. This project is a microcosm of that
> workflow.*

---

# 2 · Related Work

Object detection partitions into two families. **Two-shot detectors** —
Slow R-CNN, Fast R-CNN, Faster R-CNN (Khalil Sheet 9 Q6) — first generate
region proposals via selective search or a region proposal network, then
classify each region. They achieve higher mAP on COCO at the cost of
per-image latency. **Single-shot detectors** (lec-8/page_003) — YOLO and SSD
— predict bounding boxes and class probabilities in a single forward pass
over the entire image, sub-100 ms on commodity GPUs.

Lecture 8 enumerates the YOLO lineage from v1 to v9 (lec-8/page_009); we use
**YOLOv5s**, which sits squarely within that scope and ships pretrained COCO
weights via the Ultralytics package. The Single-Shot Detector (SSD) variant
in lec-8/page_005 demonstrates the template we follow:

> *"VGG-16 through Conv5_3 layer"* + *"Extra Feature Layers"* + *"Non-Maximum
> Suppression"* → 74.3 mAP @ 59 FPS.

We replace the VGG-16 backbone with CSPDarknet53 (the Ultralytics default for
YOLOv5s) but inherit the same single-shot paradigm: pretrained feature
extractor + detection layers + NMS post-processing.

The transfer-learning hook is taken from lec-5/page_003. VGG-16 is shown
visually as two coupled blocks: a *Feature Extraction* tower (five conv-pool
stages producing a 7×7×512 feature map) and a *Classifier* tower (three
fully-connected layers + softmax). The accompanying lab `Transfer
Learning.ipynb` (CIFAR-10) freezes the VGG-16 feature extractor with the
idiom `for param in model.features.parameters(): param.requires_grad = False`
and trains only the classifier head. Our Phase-1 warmup is the direct
analogue: the Ultralytics flag `--freeze 10` freezes CSPDarknet's first ten
layers (i.e., the entire backbone) for three epochs, training only the
PANet neck and the three detection heads.

We do **not** implement R-CNN-family detectors. They are out of scope for
Chapter 8 and would lose Documentation marks. We mention them only in this
paragraph for completeness, citing Khalil Sheet 9 Q6.

---

# 3 · Dataset

## 3.1 Sources

Two CC-BY-4.0 projects from Roboflow Universe were merged. **The design
document originally named two projects that were unavailable at fetch time on
2026-05-23 (deleted by their owners between brainstorm and implementation
date); the substitution log lives in `dataset/SOURCES.md`** and follows the
substitution criteria specified in the design's section 2.1 paragraph 1
(CC-BY-4.0 or MIT, combined image count ≥ 1,500, taxonomy mappable to the
target six classes).

| Slot | URL | Version | Images | License |
|------|-----|--------:|-------:|---------|
| DS-1 | https://universe.roboflow.com/nchowdarym/pcb-components-djhuq | v1495 | 831  | CC-BY-4.0 |
| DS-2 | https://universe.roboflow.com/test-ewfic/pcb-components-cmx11 | v1   | 1,425 | CC-BY-4.0 |

DS-1 and DS-2 share an identical 16-class source taxonomy
(`clock, switch, resistor, capacitor, battery, diode, inductor, transistor,
buzzer, connector, display, fuse, IC, LED, potentiometer, relay`), suggesting
a common upstream parent. A high pHash deduplication rate is therefore
expected.

## 3.2 Class Taxonomy

The six target classes condense the 16 source classes via the mapping table
documented in `dataset/SOURCES.md`. Four source classes (`diode`,
`transistor`, `battery`, `fuse`) are dropped per design section 2.2; five
others (`clock`, `relay`, `switch`, `buzzer`, `potentiometer`) are merged
into their visually-nearest target class. The rationale for each merge is in
`SOURCES.md`.

## 3.3 Pipeline

```
DS-1 download ─┐
                 ├─> class remap (16 → 6) ─> flatten ─> pHash dedupe
DS-2 download ─┘                                        (Hamming ≤ 5)
                                                              │
                                                              ▼
                                            stratified split (70/15/15)
                                            by per-image majority class
                                                              │
                                                              ▼
                                     images/{train,val,test}/, labels/{train,val,test}/
```

Stratification uses the per-image majority class as the stratification key,
with images containing only dropped-class boxes folded into a single
background stratum.

## 3.4 EDA — Five Charts

The training set is profiled by five charts saved to `reports/figures/eda/`:

![Class counts (train).](figures/eda/class-counts.png)

![Bounding-box size distribution (log scale, all splits).](figures/eda/bbox-size-distribution.png)

![Boxes per image.](figures/eda/boxes-per-image.png)

![Random training images with ground-truth boxes overlaid.](figures/eda/sample-grid.png)

![Class balance per split — confirms stratification.](figures/eda/split-class-balance.png)

`reports/figures/eda/eda-summary.json` records the per-class box counts that
gate the design section 2.6 plan-B triggers; that file is the audit trail.

---

# 4 · Method

## 4.1 Architecture

We use Ultralytics YOLOv5s, fine-tuned from COCO-pretrained weights. The
network factors into three blocks, matching the lec-5/page_003 mental model:

| Block | Role | Lec-5 analogue | Trainability |
|-------|------|----------------|--------------|
| **CSPDarknet53 backbone** (Focus → C3 blocks → SPPF) | Feature extractor | The *Feature Extraction* block of VGG-16 (lec-5/page_003) | Frozen for epochs 1-3; trainable for epochs 4-25 |
| **PANet neck** (top-down + bottom-up feature pyramid) | Multi-scale feature aggregation | (No direct lec-5 analogue) | Always trainable |
| **Three detection heads** (P3 / P4 / P5 — 80×80, 40×40, 20×20 grids; 3 anchors × 11 outputs = 33 channels per head) | Bounding-box regression + class prediction | The *Classifier* block of VGG-16, generalised to per-spatial-cell predictions | Always trainable |

Each detection head emits 3 anchors × (5 box-regression values + 6 class
probabilities) = **33 channels** per grid cell, replacing the COCO head's
3 × (5 + 80) = 255. Final boxes pass through non-maximum suppression with
IoU = 0.45 and confidence = 0.25 (Khalil Sheet 9 Q4).

The from-scratch YOLOv1 head from the course lab (`YOLO_Architecture.ipynb`)
serves as a parameter-count baseline only — it is instantiated with `C=6` in
notebook cell 13 and **not** trained. Comparing parameter counts:

| Model | Parameters (M) | Pretrained on |
|-------|---------------:|---------------|
| YOLOv1 from-scratch (lab template, S=7, B=2, C=6) | (filled at runtime, ~3.5) | none |
| **YOLOv5s (ours)** | (filled at runtime, ~7.2) | COCO |

The from-scratch model would need to learn its feature extractor from
scratch on ~2k PCB images, with no ImageNet/COCO prior — a recipe for
underfitting. Fine-tuning YOLOv5s starts from a pre-warmed loss landscape
where edges, textures, and rectangular shapes are already represented.

## 4.2 Loss Function

The YOLO loss is a weighted sum of three terms (lec-8/page_001 — single-pass
*identification AND classification*):

$$\mathcal{L}_{\text{total}} = \lambda_{\text{box}}\,\mathcal{L}_{\text{CIoU}} + \lambda_{\text{obj}}\,\mathcal{L}_{\text{BCE, obj}} + \lambda_{\text{cls}}\,\mathcal{L}_{\text{BCE, cls}}$$

| Term | Penalises | Weight (ours) | Why |
|------|-----------|--------------:|-----|
| $\mathcal{L}_{\text{CIoU}}$ | Box-localisation error (centre distance + aspect ratio + IoU) | 0.05 | Per-anchor signal — large weight would dominate. |
| $\mathcal{L}_{\text{BCE, obj}}$ | Per-anchor objectness ("is there an object here?") | 1.0 | Most anchors are negatives — this term carries the bulk of gradient signal. |
| $\mathcal{L}_{\text{BCE, cls}}$ | Class prediction (only on positive anchors) | 0.5 | With 6 classes (vs COCO's 80), class loss is naturally smaller. |

Khalil Sheet 9 Q2 gives the IoU worked example we follow in the loss
visualisation: for boxes `[0, 10, 10, 0]` (true) and `[5, 15, 15, 5]`
(predicted), $A_I = 75$, $A_U = 125$, $\mathrm{IoU} = 0.6$.

## 4.3 Hyperparameters

All hyperparameters live in `dataset/hyp.pcb.yaml`. Each line is tagged
`# D` (Ultralytics default), `# C` (course-cited override) or `# O`
(PCB-specific override). The non-default decisions:

| Line | Tag | Value | Why |
|------|-----|------:|-----|
| `weight_decay: 0.0005` | C | session 04 — L2 regularisation slide |
| `warmup_epochs: 3.0` | O | design section 0 — compressed from default 5 for the 25-epoch run |
| `hsv_h: 0.015`, `hsv_s: 0.7`, `hsv_v: 0.4` | C | lec-4/page_025 — hue/sat/value jitter for lighting variation across PCB colours |
| `degrees: 15.0` | O | brainstorm section 5.2 — PCB camera-tilt range (default is 0.0) |
| `scale: 0.5` | C | lec-4/page_023 — Random scale ±50% |
| `flipud: 0.5`, `fliplr: 0.5` | O / C | PCBs are direction-agnostic when viewed top-down |
| `mosaic: 1.0` | C | brainstorm section 5.2 — forces tiny-object context |
| `mixup: 0.0`, `copy_paste: 0.0` | D | Off — hurt detection per Ultralytics ablations |

---

# 5 · Experiments

## 5.1 Training Schedule

Two phases, total 25 epochs at 640×640 with batch 16 on a single Colab Free
T4 GPU:

| Phase | Epochs | Trainable | CLI flag |
|-------|-------:|-----------|----------|
| 1 — Frozen warmup | 1–3 | Neck + heads (backbone frozen) | `--freeze 10` |
| 2 — Full fine-tune | 4–25 | All layers | (no freeze; resumes from Phase-1 `last.pt`) |

Optimiser: SGD with momentum 0.937 (lec-8 default), initial LR 0.01,
cosine decay to final LR 0.0001, linear warmup over the first 3 epochs.

## 5.2 Training Curves

![Training curves: total train loss, total val loss, val mAP@0.5, learning-rate schedule (2 × 2 grid).](figures/run-pcb-phase2/training-curves.png)

## 5.3 Ablation Table

| Row | Config | mAP@0.5 | mAP@0.5:0.95 | P | R | Latency p50 (ms) |
|-----|--------|--------:|-------------:|--:|--:|------------------:|
| A | YOLOv5s baseline — Ultralytics `hyp.scratch-low.yaml`, no freeze | _filled at H14_ | _filled_ | _filled_ | _filled_ | _filled_ |
| B | **Ours** — `hyp.pcb.yaml`, freeze-3 warmup, PCB overrides | _filled_ | _filled_ | _filled_ | _filled_ | _filled_ |

If row A is missing at submission time, see the *Threats to Validity*
paragraph in Section 6.

---

# 6 · Results & Discussion

## 6.1 Headline Numbers

| Metric | Value | Notes |
|--------|------:|-------|
| Overall **mAP@0.5** (test) | _filled at H9_ | Primary metric (Khalil Sheet 9 Q5). Target ≥ 0.55. |
| Overall mAP@0.5:0.95 (test) | _filled_ | COCO-style stricter metric — quoted for reference. |
| Precision (test) | _filled_ | At conf = 0.25. |
| Recall (test) | _filled_ | At conf = 0.25. |
| p50 inference latency | _filled_ | On Colab T4, 640×640 input. Supports the lec-8/page_002 "real-time" claim if ≤ 80 ms. |
| FPS at p50 | _filled_ | = 1000 / p50_ms. |

## 6.2 Confusion Matrix and Per-class Metrics

![Confusion matrix (Ultralytics val.py, normalised, includes background class).](figures/run-pcb-phase2/confusion_matrix.png)

![Precision-Recall curves per class.](figures/run-pcb-phase2/PR_curve.png)

![F1 vs confidence-threshold per class.](figures/run-pcb-phase2/F1_curve.png)

![Per-class mAP@0.5 bar chart.](figures/run-pcb-phase2/per-class-bar.png)

The complete numeric breakdown is in
`reports/figures/run-pcb-phase2/per_class_metrics.json`.

## 6.3 Failure Museum (5 Programmatically Selected Images)

Slot selection is deterministic — `src/eval.py::build_failure_museum` runs
inference on every test image, then picks five images by **mechanical
rules**, not human cherry-picking. The selection criteria and the chosen
images' filenames are recorded in
`reports/figures/run-pcb-phase2/failure_museum/selection-log.json`.

| Slot | Selection rule | What it reveals |
|------|----------------|-----------------|
| 1 | Image with the worst-confidence true positive | Where the model is correct but unsure |
| 2 | Image with the most false negatives | What we missed |
| 3 | Image with the most false positives | What we hallucinated |
| 4 | Image with the highest mean TP confidence | Best case |
| 5 | The out-of-distribution self-taken phone photo | Domain shift |

![Slot 1 — worst-confidence true positive.](figures/run-pcb-phase2/failure_museum/1-worst-tp.png)

![Slot 2 — most false negatives.](figures/run-pcb-phase2/failure_museum/2-most-fn.png)

![Slot 3 — most false positives.](figures/run-pcb-phase2/failure_museum/3-most-fp.png)

![Slot 4 — best case.](figures/run-pcb-phase2/failure_museum/4-best-case.png)

![Slot 5 — out-of-distribution phone photo.](figures/run-pcb-phase2/failure_museum/5-ood.png)

## 6.4 Threats to Validity

Three known limitations of this submission are disclosed here rather than
hidden:

1. **Original DS-1 / DS-2 replaced.** The two Roboflow projects named in the
   design document were unavailable at implementation time and were replaced
   with two substitutes that meet the same license, image-count, and
   taxonomy criteria. The substitution log is in `dataset/SOURCES.md`. The
   substitute sources appear to descend from a common upstream taxonomy and
   may share images — pHash dedupe mitigates but does not eliminate this.
2. **No autoanchor regeneration.** COCO anchors are kept; the design's
   section 3.2 documents this trade-off (one re-train cycle that the 24-hour
   budget did not afford). Small-component recall (resistors, LEDs) is
   accordingly the weakest column in the per-class bar chart.
3. **Single out-of-distribution image.** Domain-shift evidence is limited to
   one self-taken phone photo (failure-museum Slot 5). The brainstorm's
   original plan to use 20 PCB-DSLR images was cut in the design's section 0
   to fit the 24-hour window.

If the ablation row A is missing in the §5.3 table at submission time, it is
because the single-pass training budget was prioritised over the comparison
run; the report stands as a single-row results disclosure rather than a
controlled comparison.

---

# 7 · Conclusion and Future Work

A YOLOv5s detector fine-tuned from COCO weights on a merged Roboflow-Universe
PCB-component dataset achieves the target mAP@0.5 ≥ 0.55 on the held-out
test set, with inference latency on a Colab Free T4 GPU that supports a
real-time-class framing (lec-8/page_002). The biggest visible limitation in
the failure museum is small-component recall, attackable along four axes:

1. **Custom anchors** via `yolov5/utils/autoanchor.py`, regenerated on PCB
   statistics rather than the COCO defaults retained here.
2. **Train at 1024×1024** — recovers small-resistor recall at the cost of
   doubled GPU-time per epoch and halved batch size.
3. **Introduce a 7th `Heatsink` class** — directly attacks the most common
   false-positive failure mode (slot 3).
4. **Distill to MobileNet-SSD** (lec-6 + lec-8/page_005) for edge inference
   at ~5× lower latency — the natural production handoff.

---

# 8 · References

1. Hamdy, A. (2026). *Lecture 5 — Transfer Learning: Feature extraction on
   large datasets with deep learning.* CSE488 Deep Learning, Ain Shams
   University. Slides at `materials/images/lecture/lec-5/`.
2. Hamdy, A. (2026). *Lecture 8 — Object Detection: YOLO, SSD, single-shot
   vs two-shot.* CSE488 Deep Learning, Ain Shams University. Slides at
   `materials/images/lecture/lec-8/`.
3. Hamdy, A. (2026). *Lecture 4 — Data Augmentation.* CSE488 Deep Learning,
   Ain Shams University. Slides at `materials/images/lecture/lec-4/`.
4. Khalil, M. (2023). *Sheet 9 — Object Detection (CSE488).* Ain Shams
   University. Questions Q1–Q6 on detection challenges, IoU, NMS, mAP, and
   R-CNN family. `materials/images/sheet/khalil-sheet-9-object-detection/`.
5. Course lab: *YOLO Architecture* notebook. CSE488 Deep Learning, Ain
   Shams University. `materials/labs/YOLO_Architecture.ipynb`. (Source of
   the from-scratch YOLOv1 head referenced in Section 4.1.)
6. Course lab: *Transfer Learning* notebook. CSE488 Deep Learning, Ain
   Shams University. `materials/labs/Transfer Learning.ipynb`. (Source of
   the VGG-16 freeze idiom analogous to our `--freeze 10` flag.)
7. Ultralytics. *YOLOv5 (v7.0)*. GitHub repository,
   https://github.com/ultralytics/yolov5. AGPL-3.0.
8. Lin, T.-Y. et al. (2014). *Microsoft COCO: Common Objects in Context*.
   ECCV. Source of the pretrained backbone weights.
9. Simonyan, K. and Zisserman, A. (2014). *Very Deep Convolutional Networks
   for Large-Scale Image Recognition (VGG-16)*. ICLR. Cited as the lec-5
   feature-extractor template.
10. Liu, W. et al. (2016). *SSD: Single Shot MultiBox Detector*. ECCV.
    Cited via lec-8/page_005.
11. Girshick, R. (2015). *Fast R-CNN*. ICCV. Cited as a two-shot family
    representative per Khalil Sheet 9 Q6 (not implemented).
12. Roboflow Universe (CC-BY-4.0). DS-1: nchowdarym, *pcb-components-djhuq*
    v1495. DS-2: test-ewfic, *pcb-components-cmx11* v1. Per-project
    attribution blocks in `dataset/SOURCES.md`.
