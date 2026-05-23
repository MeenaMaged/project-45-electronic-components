# Project 45 — Brainstorm

> **Course:** CSE488 Deep Learning · Ain Shams University · Prof. Alaa Hamdy · Spring 2026
> **Project:** #45 — "Detection of feature extraction of electronic component"
> **Doc date:** 2026-05-23 · **Stated deadline:** 2026-05-15 (8 days past — see Open Q #1)
> **Author:** Brainstorm v0.1 — to be iterated before any code is written.
> **Citation key:** `(lec-N/page_XXX — "quote")` references material under `courses/deep-learning/materials/images/`.

---

## 0. TL;DR (5 bullets, elevator pitch)

1. **Frame the project as "Use pretrained CNN feature extraction (Transfer Learning, lec-5) as the backbone of a YOLO single-shot detector (lec-8) to draw bounding boxes around electronic components on PCB photographs."** The phrase "feature extraction" in the project title is not a separate task — it is the professor's hint pointing at lec-5's subtitle *"Feature extraction on large datasets with deep learning"* (lec-5/page_001). Using transfer learning is therefore *required*, not optional.
2. **Architecture:** YOLOv5s (PyTorch, Ultralytics) fine-tuned from COCO weights — defensible because it (a) is the exact technique we covered in Ch8, (b) cleanly inherits a pretrained ImageNet-ish backbone (Transfer Learning, Ch5), (c) trains in <2 h on Colab free T4, (d) gives publishable mAP on 6-class PCB data.
3. **Dataset:** Primary = **Roboflow Universe "PCB Components" / "PCB Defect & Components"** consolidated set (≈2-5k labelled images, YOLO format, CC-BY) → reduces to ~6 classes after merging. Plan B = hand-label 200-400 of our own PCB photos in Roboflow.
4. **Stack:** PyTorch + Ultralytics YOLOv5 + Roboflow + Google Colab T4 + TensorBoard. Mirror the Leaf Classification reference deliverable shape: `.ipynb` notebook + PDF report + 15-slide presentation + brief test-script.
5. **Risk:** The biggest threat is **small components vs default anchors** (resistors look like 5-pixel blobs); mitigation = train at 1024×1024 (not 640×640) with multi-scale augmentation. The second biggest is **the deadline already passing** — must confirm extension before further investment.

---

## 1. Problem Interpretation Chosen + Why

### Decision: Interpretation (A) — PCB Component Detection (bounding boxes + class labels)

| Interpretation | Verdict | Reasoning |
|----------------|---------|-----------|
| **(A) Component Detection on PCB photos** | ✅ **CHOSEN** | Reference image is a real PCB (HONDATA S300) with visually distinct components; project title's "feature extraction" maps directly to lec-5 subtitle; YOLO (Ch8) is the only detection technique taught and is now part of the course scope. |
| (B) Feature-map Visualisation | ❌ | "Detection" verb in title is incompatible; interpretability projects are hard to score on a 20-mark Implementation + Testing rubric; no datasets are needed → looks lazy. |
| (C) Single-component Classification | ❌ | Project #46 ("Automatic recognition of electronic component") already covers component **recognition**, using schematic symbols — picking (C) collides with #46's territory and loses the "max 2 groups same project" rule (page_001/project doc). |
| (D) PCB Defect Detection | ❌ | Title says "electronic component", not "defect"; defect datasets (DeepPCB) require pre-/post- pair images; #45's photo shows healthy components. |

### Why "feature extraction" in the title is not a red herring

`lec-5/page_001` literal title: **"Transfer Learning — Feature extraction on large datasets with deep learning"**.
`lec-5/page_003` shows VGG-16 split into a red "Feature Extraction" box (5 conv blocks → 7×7×512) and a "Classifier" box (FC×3 → Softmax). This is **the** mental model the course wants us to apply.

**The defensible report framing is therefore:**
> *"We treat PCB component identification as a two-stage problem: (i) feature extraction using a CNN backbone pretrained on a large natural-image corpus (lec-5/page_003), and (ii) detection — bounding-box regression + class prediction — using a single-shot YOLO head (lec-8/page_001) trained on a domain-specific PCB dataset."*

**Industry voice:** *When you're an ML engineer, you'll almost never train a detector from scratch — you fine-tune a pretrained backbone because labelled domain data is the limiting reagent. This project is a microcosm of that reality.*

---

## 2. Scope

### 2.1 Problem Statement (paper style, 4 sentences)

Visual inspection of printed circuit boards (PCBs) requires the identification and localisation of electronic components — integrated circuits, capacitors, resistors, connectors, LEDs, and other elements — across heterogeneous board layouts and lighting conditions. We formulate this as an **object detection** task: given a single RGB photograph of a PCB, the model must output a set of bounding boxes, each annotated with a component class label and a confidence score. We employ **transfer learning** by fine-tuning a YOLO single-shot detector whose convolutional backbone was pretrained on a large natural-image corpus, on a domain-specific dataset of annotated PCB photographs. Performance is measured by mean Average Precision (mAP@0.5) across all component classes, with secondary analysis on per-class precision/recall and qualitative failure modes.

### 2.2 Component classes (6 classes — a defensible balance between expressivity and data sufficiency)

| # | Class | Visual cues | Why included |
|---|-------|-------------|--------------|
| 1 | **IC chip** (DIP / SOIC / QFP / BGA collapsed into one class) | Rectangular black package, often with label text | Easiest to detect, dominant on most boards |
| 2 | **Capacitor** (electrolytic + ceramic merged) | Cylindrical (electrolytic) or rectangular SMD (ceramic) | Very common; merging avoids inter-class confusion |
| 3 | **Resistor** | Small rectangular SMD, sometimes through-hole with bands | Often the smallest objects — stress-test for anchor sizing |
| 4 | **Connector / Header** (incl. USB, pin headers) | Long rows of pins, plastic shrouds | Large, distinctive, helps anchor-size diversity |
| 5 | **Inductor / Transformer** | Cylindrical bobbin, copper wire, sometimes with shield | Distinct shape, low frequency → good for class-imbalance discussion |
| 6 | **Display / LED** (LCD, 7-segment, indicator LEDs) | Rectangular screens, small round emitters | The HONDATA reference image has an LCD — must include |

**Decision rule for class merging:** if two visually-similar variants together have <50 instances in the dataset, merge them.

> **Industry voice:** *Production teams almost always start with ~5 super-classes and split later. Premature class explosion (electrolytic vs ceramic vs tantalum capacitor) starves each class of training examples and tanks mAP for every class, not just the rare ones.*

### 2.3 Input / Output Specification

| | Spec |
|---|---|
| **Input** | RGB image, native resolution variable, **resized + letterboxed to 1024×1024** (not 640) — see Risk #2 |
| **Output** | List of `(class_id, x_center, y_center, width, height, confidence)` tuples; bounding boxes in normalised YOLO format |
| **Pipeline** | `image → resize+normalise → YOLOv5s backbone → neck (PANet) → 3 detection heads at 3 scales → NMS → final boxes` |
| **Inference target** | ≥10 FPS on Colab T4 (defensible "real-time-ish" claim per lec-8/page_002 — *"It is extremely fast … self-driving cars and video surveillance"*) |

### 2.4 Primary Success Metric

**mAP@0.5** (mean Average Precision at IoU≥0.5) across the 6 classes — **the metric Khalil Sheet 9 Q5 explicitly asks us to explain.**

**Defensible target:** mAP@0.5 ≥ 0.65 on validation (rule-of-thumb for fine-tuned YOLOv5s on a balanced ~2k-image custom dataset). Stretch goal: 0.75.

**Secondary metrics:**
- Per-class precision / recall / F1 (one bar chart per class)
- Confusion matrix (rows = true class, cols = predicted class; off-diagonals reveal which classes the model conflates)
- mAP@0.5:0.95 (the COCO-style stricter metric — quote it once, don't optimise for it)
- Inference latency (ms/image on T4) — proves the "real-time" claim

**Cite:** Khalil Sheet 9 Q5 *"To evaluate object detector, we use Mean Average Precision. Explain in details how does it work."*

---

## 3. Dataset

PCB detection datasets are the project's hardest constraint. Three candidates, then a recommendation, then Plan B.

### 3.1 Candidate Datasets

| # | Name | Source | Images | Labels | License | Verdict |
|---|------|--------|--------|--------|---------|---------|
| **C1** | **Roboflow Universe — "PCB Component" projects (merged)** | `roboflow.com/universe` — search "PCB component" | ~2k–5k (depends on which projects you union) | **YOLO format out-of-the-box** | Mostly CC-BY-4.0 (per-project — verify) | ✅ **PRIMARY** |
| C2 | **FICS-PCB** (U. Florida) | University of Florida, request via lab page | ~9,000 high-res PCB images, 6 component classes | COCO / VOC | **Academic / research-only — slow access via email** | ⚠️ Use as **secondary citation** in report only — don't gate the build on access |
| C3 | **PCB-DSLR** (kth.se / academic) | KTH academic mirror | ~700 high-res DSLR PCB photos | XML / VOC | Academic | ⚠️ Too small to be primary; useful for **test-set domain shift** |
| ✗ | DeepPCB | Kaggle | ~1.5k defect *pairs* | — | — | ❌ Wrong task (defect detection, not component) |
| ✗ | WACV PCB Defect | WACV workshop | — | — | — | ❌ Same — defects, not components |

> **License vigilance:** Confirm each Roboflow Universe project's license individually before merging — some are CC-BY (need attribution in references), some are MIT (looser), a few are CC-BY-NC (forbidden if your submission is graded commercially — usually it's not, but document anyway). Capture license per source in `dataset/SOURCES.md`.

### 3.2 Recommendation

- **Primary:** Build a custom dataset by merging ~3 Roboflow Universe "PCB component" projects + remapping their class names to our 6-class taxonomy (Section 2.2). Roboflow's export-as-YOLOv5 button gives you `data.yaml` + `train/val/test/` directly.
- **Augmenter:** Apply Roboflow's built-in augmentation pipeline (rotation, mosaic, HSV shift, brightness/contrast) → target ≈8k augmented samples from a ~2k base. *Citation:* lec-4/page_021-027 (data augmentation lecture).
- **Test set sanity-check:** Hold out **20 hand-picked images from PCB-DSLR (C3)** as an out-of-distribution test set — proves your model generalises beyond Roboflow's distribution and earns presentation points.

### 3.3 Plan B — Hand-labelling

If Roboflow data is unusable (licenses fall through, class taxonomy too inconsistent):
- **Tool:** **Roboflow Annotate** (free tier, web-based, exports YOLO format directly, supports team sharing). Don't bother with LabelImg (legacy, no team sharing) or CVAT (overkill, slow to set up).
- **Source:** 300 phone photos of personal devices (motherboards, Arduino boards, dev boards, dead routers from e-waste).
- **Labelling budget:** ~3 hours for 300 images (≈35 seconds per box × ~6 boxes per image × 300 images / 2 people).
- **Quality control:** Each labeller spot-checks 10% of the other's labels.
- **Stop rule:** If hand-labelling takes >6h total, drop to 4 classes (IC, capacitor, resistor, connector) — class count is negotiable; on-time submission is not.

### 3.4 Train / Val / Test Split

| Split | % | Source | Purpose |
|-------|---|--------|---------|
| Train | 70 | Merged Roboflow + augmentations | Gradient updates |
| Val | 15 | Merged Roboflow (no aug) | Early-stopping signal, HP tuning |
| Test | 15 | Merged Roboflow (no aug) + 20 PCB-DSLR images | Final number for the report |

> **Industry voice:** *When you're an ML engineer, you'll fight harder for a clean test set than for any model trick. A polluted test set (train images leaking into test through near-duplicates) is the most common reason "great validation numbers" don't reproduce in production. We'll dedupe by perceptual hash before splitting.*

---

## 4. Architecture

Three candidates, all in scope.

### 4.1 Candidate A — YOLOv5s (Ultralytics, PyTorch) — **RECOMMENDED**

| Aspect | Details |
|--------|---------|
| **What it is** | Single-shot detector: backbone (CSPDarknet) → neck (PANet/FPN) → 3 detection heads (predicts boxes + class probs at 3 grid scales) |
| **In-scope cite** | lec-8/page_001 *"YOLO models are real-time object detection systems that identify and classify objects in a single pass"*; lec-8/page_003 *"Single-shot detectors"*; lec-8/page_011 (YOLOv9 perf on COCO — sets benchmark context); Khalil Sheet 9 Q2-Q4 (IoU, NMS, sliding-window failure mode) |
| **Pros on PCB images** | (1) Pretrained on COCO so backbone already knows edges, textures, rectangular shapes; (2) Anchor-based with multiple scales — handles tiny resistors AND large ICs in same image; (3) Ultralytics CLI = three commands to train; (4) Lots of community examples for PCB use cases for reference (but we'll cite + re-implement, see §11 plagiarism tracker) |
| **Cons on PCB images** | Default anchors are tuned for COCO (cats, cars) — must regenerate anchors on PCB data via `yolov5/utils/autoanchor.py`; small components may still be missed below ~20×20 pixels |
| **Expected mAP@0.5** | 0.65 – 0.78 (typical for fine-tuned YOLOv5s on a custom 6-class detection dataset of 2-5k images) |
| **Compute** | Colab free T4: 16GB VRAM, 1 epoch ≈ 3-5 min at 1024×1024 / batch 8, 50 epochs ≈ 3-4 h total. Fits in one Colab session. |
| **Course-citable pages** | lec-8/page_001, page_002, page_003, page_007, page_011; Khalil Sheet 9 all questions; lec-5/page_003 (backbone-as-feature-extractor) |

### 4.2 Candidate B — Transfer Learning from VGG-16 / ResNet-50 + Custom Detection Head

| Aspect | Details |
|--------|---------|
| **What it is** | Take VGG-16 (lec-3 + lec-5/page_003) pretrained on ImageNet, lop off FC layers, attach a detection head (anchor-based, hand-implemented or borrowed from SSD reference). |
| **In-scope cite** | lec-3 (VGG, ResNet), lec-5 (transfer learning), lec-8/page_005 (SSD uses VGG-16 backbone!) |
| **Pros** | Strong "we built it ourselves" narrative; deeply educational; great for Documentation marks |
| **Cons** | You'd be reinventing 80% of YOLO — anchor matching, NMS, multi-scale loss. ~2-3× more code. Risk of bugs that kill mAP. Time sink. |
| **Expected mAP@0.5** | 0.50 – 0.65 (if implemented correctly — high variance on custom heads) |
| **Compute** | Higher — VGG-16 is heavier than YOLOv5s backbone; ~5-8 h training |
| **Course-citable pages** | lec-3/all, lec-5/page_002-004, lec-8/page_005 (SSD with VGG-16 backbone is exactly this!) |

### 4.3 Candidate C — MobileNet-SSD (MobileNet backbone + SSD detection head)

| Aspect | Details |
|--------|---------|
| **What it is** | Depthwise-separable conv backbone (MobileNet, lec-6) + SSD head (lec-8/page_005) |
| **In-scope cite** | lec-6 (MobileNet — depthwise separable conv, page_001-022), lec-8/page_005 (SSD diagram with VGG backbone — we'd swap to MobileNet) |
| **Pros** | Smallest, fastest model (good for "real-time inference at the edge" narrative — page_002 mentions self-driving / surveillance); MobileNet was lectured (Ch6) so it earns lecture coverage |
| **Cons** | Lower accuracy ceiling than YOLOv5; MobileNet-SSD is less well-supported in PyTorch ecosystem (you'd reach for TF-Lite, drifting from the course's PyTorch labs); harder to find anchor-tuning utilities |
| **Expected mAP@0.5** | 0.55 – 0.70 (lighter model loses some accuracy vs YOLOv5s) |
| **Compute** | Lowest — ~1-2 h on T4 |
| **Course-citable pages** | lec-6/all, lec-8/page_005 |

### 4.4 Recommendation — YOLOv5s

> 1. **It maps 1-to-1 to the course content** — Ch8 *is* YOLO; an examiner opening lec-8 will see the same vocabulary on our slides (grid cells, IoU, NMS, single-shot, anchors).
> 2. **Transfer learning is built-in via `weights=yolov5s.pt`** — that's the lec-5 hook the project title demands, with zero extra engineering effort.
> 3. **It trains end-to-end in one Colab session**, leaving Days 6-10 for documentation polish and the presentation rather than chasing convergence bugs.
> 4. **The PyTorch ecosystem already has the Ultralytics CLI, autoanchor utility, and one-command export to TensorBoard** — same monitoring framework the reference Leaf project specifies on its second page.
> 5. **Failure mode for a 4-week sprint is predictable**: if mAP underperforms, the rescue is data, not architecture — we just upload more Roboflow images. Candidates B/C add a "did I implement the head correctly?" failure mode we can't debug in 10 days.

> **Industry voice:** *Production CV teams overwhelmingly start with Ultralytics YOLO for one reason: it ships, fast. Boutique architectures are for paper-writing; YOLO-family is for shipping. This is the right choice for a portfolio piece, not a cop-out.*

### 4.5 Out of Scope (Will NOT recommend)

Per the user's constraint and the syllabus boundary: **No Faster R-CNN, DETR, SAM, or any transformer-based detector** — these are not in lec-1 through lec-8 and would lose Documentation marks for "unfamiliar techniques without justification". We will *mention Faster R-CNN once* in the Related Work paragraph (citing Khalil Sheet 9 Q6 which explicitly asks us to differentiate Slow/Fast/Faster R-CNN), but **not implement** it.

---

## 5. Training Pipeline

### 5.1 Framework

**PyTorch** — chosen because:
- Course labs are split (LeNet, AlexNet, VGG, ResNet labs are PyTorch-style notebooks; reference project says "Keras/TensorFlow/PyTorch"). YOLO ecosystem (Ultralytics) is PyTorch-first.
- Roboflow's export pipeline targets PyTorch/YOLOv5 by default.
- Future ML jobs: PyTorch dominance ≥ 70% of industry CV teams in 2024-2026.

### 5.2 Preprocessing Pipeline

| Step | What | Cite |
|------|------|------|
| **Resize + letterbox** | 1024×1024 with padding to preserve aspect ratio (NOT 640 — see Risk #2) | — |
| **Normalise** | Divide by 255; Ultralytics handles this in dataloader | — |
| **Augmentation (training only)** | Apply Ultralytics' default + custom — see table below | lec-4/page_021-027 |

**Augmentation menu (each linked to lec-4 page):**

| Augmentation | Probability | Why for PCB | Lec-4 cite |
|--------------|-------------|-------------|------------|
| **Mosaic** (4-image grid) | 1.0 | Forces tiny-object training, increases context variety | session 06 (data-aug) |
| **HSV jitter** (h±0.015, s±0.7, v±0.4) | 1.0 | PCBs photographed under different lighting (yellow PCB vs green vs blue solder mask) | lec-4/page_025 |
| **Horizontal flip** | 0.5 | PCBs are not direction-sensitive; doubles effective data | lec-4/page_023 |
| **Vertical flip** | 0.5 | Same as above; PCBs viewed top-down | lec-4/page_023 |
| **Rotation** ±15° | 0.5 | Camera tilt | lec-4/page_023 |
| **Cutout / Erasing** | 0.1 | Simulates occluded components (heatsink covering chips) | session 05 (dropout-spatial) |
| **Random scale** ±50% | 0.5 | Multi-scale training — critical for small components | lec-4 |
| **Mixup** | 0.0 (OFF) | Hurts detection per Ultralytics defaults | — |

### 5.3 Loss Function (YOLO Multi-part Loss)

YOLO loss = weighted sum of three terms. Documentation must explain each:

$$
\mathcal{L}_{\text{total}} = \lambda_{\text{box}} \, \mathcal{L}_{\text{box}} \;+\; \lambda_{\text{obj}} \, \mathcal{L}_{\text{obj}} \;+\; \lambda_{\text{cls}} \, \mathcal{L}_{\text{cls}}
$$

| Term | What it penalises | Math (YOLOv5 default) | Default weight |
|------|-------------------|----------------------|----------------|
| $\mathcal{L}_{\text{box}}$ | Bounding-box localisation error | **CIoU loss** (Complete IoU — handles centre distance + aspect ratio) | $\lambda_{\text{box}} = 0.05$ |
| $\mathcal{L}_{\text{obj}}$ | Is there an object in this anchor? | **BCE-with-logits** (per-anchor) | $\lambda_{\text{obj}} = 1.0$ |
| $\mathcal{L}_{\text{cls}}$ | Which class? (only if obj=true) | **BCE-with-logits** per class (multi-label friendly, but with 1 class per anchor it acts like softmax) | $\lambda_{\text{cls}} = 0.5$ |

**Cite:** Khalil Sheet 9 Q2 (IoU definition) and lec-8/page_001 (single-pass identification AND classification — i.e., why obj + cls are separate terms).

### 5.4 Optimiser + Schedule

| | Choice | Defensible because |
|---|---|--------------------|
| **Optimiser** | **SGD with momentum=0.937, weight_decay=5e-4** (YOLOv5 default) | The final formula sheet lists both SGD + Adam; YOLOv5 paper found SGD generalises better for detection |
| **LR scheduler** | **Linear warmup (3 epochs) → cosine decay** to LR×0.01 over 50 epochs | Matches what the Leaf reference project asks for ("learning rate scheduler … gradually decreasing the training set only"); see Final Formula Sheet entry on cosine annealing |
| **Initial LR** | 0.01 (SGD) | YOLOv5 hyp.scratch-low.yaml default |
| **Final LR** | 0.0001 | 1% of initial |

### 5.5 Regularisation Stack (linked to studied sessions 04-06)

| Technique | Setting | Where you learned it |
|-----------|---------|----------------------|
| **L2 weight decay** | $\lambda = 5 \times 10^{-4}$ | session 04 (regularization-l1-l2-and-weight-decay) |
| **Batch Normalisation** | On every conv block (YOLOv5 default) | session 05 (dropout-and-batch-norm); Khalil Important Final Q (d) "Give 2 benefits of BN" |
| **Dropout** | **OFF** at conv layers (YOLO doesn't use it) — note this explicitly in the report; explain *why*: convolutions already share weights and have BN, so dropout is redundant and harmful for detection localisation | session 05 |
| **Data augmentation** | Full menu (§5.2) | session 06 |
| **Early stopping** | Patience = 10 epochs on val mAP@0.5 | session 06 |

> **Why no dropout on YOLO?** lec-8 doesn't mention it because spatial dropout disrupts localisation precision. Document this as a *deliberate ablation choice*, not an oversight — that's worth a presentation slide.

### 5.6 Hyperparameter Starting Points

| HP | Start value | Tunable later? |
|----|-------------|----------------|
| Batch size | 8 (at 1024×1024 — VRAM-limited on T4) | Yes (try 16 at 640×640 if mAP plateaus) |
| Epochs | 50 (early-stop usually triggers by ~35) | No (long enough) |
| Image size | 1024 | Yes — try 640 for ablation; 1280 if you have Colab Pro |
| Anchors | Auto-regenerated via `autoanchor.py` after first epoch | Yes |
| IoU threshold (NMS) | 0.45 | Yes (ablate 0.3, 0.5, 0.6 in §6) |
| Confidence threshold | 0.25 | Yes — sweep for the PR curve |

---

## 6. Evaluation

### 6.1 Metrics

**Primary:** mAP@0.5 (single number for the abstract/conclusion).
**Secondary:** mAP@0.5:0.95, per-class P/R/F1, confusion matrix (6×6 + a "background" row/col), inference latency.

### 6.2 Confusion Matrix per Component Class

Generate a 6×6 normalised confusion matrix (rows = true, cols = predicted) + a 7th "background" class for false positives/negatives. Expected hot off-diagonals:
- **resistor ↔ small capacitor** (both are tiny SMD rectangles) → likely the dominant confusion
- **IC ↔ connector header** (both are large rectangles with regular row structure) — likely confused on low-resolution shots
- **LED ↔ resistor** (small bright vs small dim) → solvable with HSV augmentation

### 6.3 Per-class Precision/Recall Analysis

Reproduce the YOLOv5 `confusion_matrix.png` + `PR_curve.png` + `F1_curve.png` outputs and discuss each. **Mandatory:** explain in the report why low-recall classes are low-recall (usually = too few training examples OR anchor mismatch).

### 6.4 Failure-Mode Catalog

Build a "failure museum" — pick 5 representative bad-prediction images and annotate each with the cause. Suspects:

| # | Failure mode | Likely cause | What we'd do in industry |
|---|--------------|--------------|--------------------------|
| 1 | Small SMD resistors missed | Below anchor size at 640px | Train at 1024px, custom anchors |
| 2 | Touching components merged into 1 box | NMS IoU threshold too low | Sweep NMS; consider Soft-NMS |
| 3 | Heatsink false-positives as "IC" | Both are large dark rectangles | Add heatsink as a 7th class OR add more heatsink negative examples |
| 4 | Solder glare → false LED detections | HSV augmentation under-cooked | Increase HSV-v augmentation range |
| 5 | Class mislabel (electrolytic cap → IC) | Class merging in §2.2 might have starved a sub-class | Future work: hierarchical labels |

### 6.5 5 Qualitative Examples for the Presentation

| Slide | Image | Caption hook |
|-------|-------|--------------|
| 1 | **HONDATA S300 (the project's own reference image)** with our boxes overlaid | "The original prompt — solved" |
| 2 | Best-case clean detection (high-contrast green PCB, ~10 components all detected, conf>0.9) | "Easy mode" |
| 3 | Worst miss (small resistors lost in cluttered region) | "Where we still struggle" |
| 4 | Out-of-distribution test image (PCB-DSLR — different camera) | "Domain transfer" |
| 5 | Side-by-side: 640×640 trained model misses → 1024×1024 trained model catches | "Resolution ablation pays off" |

---

## 7. Deliverables (mapped to 20-mark rubric)

Grading per page 1: **Implementation + Testing + Documentation + Presentation** = 20 marks (likely 5 marks each, but verify).

### 7.1 Implementation — "full marks" checklist

- [ ] Notebook (`project45.ipynb`) **runs end-to-end on a clean Colab from cell 1** (TA will likely click Run-All)
- [ ] Cells in the order: install → data download → data EDA (3 charts) → architecture summary → training → eval on val → eval on test → qualitative inference cell with image upload widget
- [ ] All custom code wrapped in functions with one-line docstrings — no top-level spaghetti
- [ ] Seeds set (`torch.manual_seed(42)`, `np.random.seed(42)`) for reproducibility
- [ ] **No commented-out code** — examiners hate it
- [ ] One **README.md** with: how to run, dataset link, expected runtime, hardware tier

### 7.2 Testing — "full marks" checklist

- [ ] Held-out test set (15% — never seen in training/val)
- [ ] Out-of-distribution images from PCB-DSLR
- [ ] Inference latency benchmark (avg ms/image over 100 runs on T4)
- [ ] **Ablation table** (3 rows minimum): (a) baseline 640px, (b) ours 1024px, (c) ours + custom anchors
- [ ] **One adversarial test image** taken yourself with deliberately bad lighting — proves you understand domain shift
- [ ] Confusion matrix + per-class metrics in the notebook output

### 7.3 Documentation — "full marks" checklist (PDF report, ~12-15 pages)

Outline (8 sections matching academic-paper convention):
1. **Introduction** (½ page) — what is the problem, why does it matter (manufacturing inspection, e-waste sorting, education)
2. **Related Work** (1 page) — paragraph each on R-CNN family (cite Khalil Sheet 9 Q6), single-shot detectors SSD/YOLO (lec-8), Transfer learning (lec-5). 6-8 citations.
3. **Dataset** (1½ pages) — sources (with licenses!), class taxonomy table, train/val/test split numbers, augmentation menu (Table from §5.2), 3 sample images.
4. **Method** (3 pages) — YOLOv5 architecture diagram (cite lec-8 for the single-shot concept, lec-5/page_003 for the feature-extraction-as-backbone framing), loss function (the 3-term equation from §5.3), training hyperparameters (from §5.6).
5. **Experiments** (3 pages) — training curves (loss + mAP vs epoch from TensorBoard screenshots), ablation table (§7.2), per-class metrics bar chart, confusion matrix figure.
6. **Results** (2 pages) — final mAP numbers, 5 qualitative examples (§6.5), failure mode catalog (§6.4), discussion paragraph: where does it work, where doesn't it.
7. **Conclusion + Future Work** (½ page) — what we'd do next: add defect detection, ship as a Gradio web demo, distill to MobileNet for edge inference.
8. **References** — APA-style or numbered; include lecture slides as citations (`Hamdy, A. (2026). Lecture 8: YOLO. CSE488, Ain Shams University.`)

### 7.4 Presentation — "full marks" checklist (15-18 slides)

| # | Slide | One-line content |
|---|-------|------------------|
| 1 | Title | Project 45, your name(s), course code, date |
| 2 | Motivation | Why PCB inspection matters; the HONDATA reference image |
| 3 | Problem statement | One sentence + I/O diagram |
| 4 | Related work | 2×2 table: classification vs detection × single-shot vs two-shot |
| 5 | Dataset | Sources, class counts bar chart, 3 sample images |
| 6 | Augmentation gallery | One source image → 4 augmented versions (link to lec-4) |
| 7 | Architecture | YOLOv5 block diagram with "Backbone = Transfer Learning (lec-5)" highlighted in red |
| 8 | Loss function | The 3-term equation, one sentence per term |
| 9 | Training setup | HP table, hardware, total wall-time |
| 10 | Training curves | TensorBoard screenshots: total loss, mAP@0.5, learning rate |
| 11 | Ablation table | Resolution + anchor regen + augmentation rows |
| 12 | Quantitative results | Final mAP table + per-class bar chart |
| 13 | Confusion matrix | 6×6 + background — discuss top 3 confusions |
| 14 | Qualitative — best | The HONDATA image with our boxes |
| 15 | Qualitative — worst | A miss + failure-mode explanation |
| 16 | OOD test | PCB-DSLR image result |
| 17 | Conclusion + future work | 4 bullets |
| 18 | Q&A / Thank you | + your contact |

### 7.5 Submission Repo Structure

```
project-45-electronic-components/
├── README.md                    # how to reproduce
├── 01-brainstorm.md             # this doc
├── 02-design.md                 # next deliverable after brainstorm approval
├── notebook/
│   └── project45.ipynb          # end-to-end Colab notebook
├── src/                          # only if you factor out helpers
│   ├── data.py
│   ├── train.py
│   └── eval.py
├── dataset/
│   ├── SOURCES.md               # license + URL per source
│   ├── data.yaml
│   └── (NOT checked into git — too large; link Roboflow URL in README)
├── reports/
│   ├── final-report.pdf
│   ├── slides.pdf
│   └── figures/
│       ├── confusion-matrix.png
│       ├── pr-curve.png
│       └── qualitative/*.png
├── tests/
│   └── adversarial-images/      # your phone photos
└── PLAGIARISM-TRACKER.md        # see §11
```

---

## 8. Risks (top 5, ranked by killing-power)

| # | Risk | P × Impact | Mitigation |
|---|------|------------|------------|
| 1 | **Deadline already past** (15 May 2026 vs today 23 May 2026) | High × Catastrophic | **Email the professor TODAY** asking for extension to 1 June (compute: today + 10 days for the schedule below). If no extension, scope down: single class IC-only detection, 3-day sprint, accept partial marks. See Open Q #1. |
| 2 | **Small components missed** (resistors invisible at default 640×640) | Med × High | Train at 1024×1024 from the start; regenerate anchors via `autoanchor.py`; include "Tiny-object handling" as an explicit slide in the deck so the examiner sees you considered it |
| 3 | **Class imbalance** (10× more resistors than connectors) | Med × Med | (a) Merge classes to ≤6 (already done in §2.2); (b) Weight the classification loss by inverse class frequency; (c) Oversample rare-class images in the dataloader; (d) Report per-class mAP, not just macro mAP |
| 4 | **Annotation errors in Roboflow data** | Med × Med | Spot-check 50 random images from training set; build a 30-min "label sanity" notebook that visualises a grid of (image, boxes); discard any source project where >10% of spot-checked images have errors |
| 5 | **Colab session timeouts** (free tier disconnects ~12h) | Low × High | (a) Save checkpoint every 5 epochs to Google Drive (Ultralytics does this by default with `--save-period 5`); (b) Use `nohup`-style background cell; (c) Have a `train_resume.ipynb` ready that picks up from last checkpoint |
| 6 (bonus) | **Plagiarism flag** | Low × Catastrophic | See §11 below — explicit tracker required by syllabus ("plagiarized sections = 0") |

---

## 9. Schedule (10-day plan, contingent on deadline extension)

Assuming the professor grants extension to **2026-06-01** (8 days from today). If only 3-4 days, see "Compressed plan" at the bottom.

| Day | Date | Goals | Deliverable EOD |
|-----|------|-------|-----------------|
| 1 | 2026-05-23 (today) | Confirm interpretation, write design doc, **email professor for extension**, set up Colab + Roboflow accounts, scout 3 Roboflow Universe PCB projects | `02-design.md` + extension confirmed + dataset shortlist |
| 2 | 2026-05-24 | Merge Roboflow datasets into 6-class taxonomy; first 50-img spot-check; train/val/test split | `dataset/data.yaml` + EDA notebook with class counts + 5 sample images |
| 3 | 2026-05-25 | Baseline YOLOv5s at 640×640, default anchors, no custom augmentation — train 1 epoch as smoke test, then 50 epochs | Baseline mAP@0.5 number; training-curve screenshot |
| 4 | 2026-05-26 | Upgrade to 1024×1024 + autoanchor regen + full augmentation menu; train; evaluate | New mAP@0.5 number; ablation table starts taking shape |
| 5 | 2026-05-27 | If mAP <0.6 → debug (label quality? class imbalance?). If mAP ≥0.65 → run 2 more ablations (no-mosaic, no-rotation) | Ablation table complete |
| 6 | 2026-05-28 | Test-set evaluation; build OOD test set from PCB-DSLR; generate confusion matrix + PR curves; failure-mode catalogue | All result figures saved to `reports/figures/` |
| 7 | 2026-05-29 | Documentation drafting — Sections 1, 2, 3 (Intro, Related Work, Dataset); export TensorBoard screenshots | Draft v1 of report PDF (incomplete but skeleton + sections 1-3 done) |
| 8 | 2026-05-30 | Documentation drafting — Sections 4, 5, 6 (Method, Experiments, Results); proofread; insert all citations | Draft v2 (complete) |
| 9 | 2026-05-31 | Slide deck (15-18 slides); plagiarism tracker review; check submission portal format | Slides PDF + final report PDF + final notebook |
| 10 | 2026-06-01 | **Buffer day — submit by noon.** Re-run notebook from cell 1 on fresh Colab to confirm reproducibility. Practice the presentation aloud. | Submission complete on LMS |

**Compressed plan (if no extension — 3-day desperate sprint):**
- Day 1: dataset (use whatever Roboflow gives in 2 hours, no spot-checks) + train default YOLOv5s on 640px for 20 epochs
- Day 2: evaluate, generate figures, write 8-page condensed report, 10-slide deck
- Day 3: submit; accept mAP@0.5 ≈ 0.55-0.65 and explicit "future work" framing

---

## 10. Open Questions for Me (the user) — *mandatory section*

I need answers to these **before** Day 2 starts, ideally today:

1. **Has the deadline been extended? If not, can it be?** The project doc says 15 May 2026, today is 23 May. The entire schedule above assumes you can get to 1 June. If the answer is "no extension, late submission with penalty," I need to compress to the 3-day sprint and we should talk about reduced scope (fewer classes, no ablations).

2. **Solo or duo?** Page 1 says "max 2 students per project." If you have a partner, the labelling-budget arithmetic in §3.3 and parts of the slide deck split nicely; if solo, scope drops by ~30% (no separate test-set hand-curation, fewer ablations).

3. **Hardware floor: Colab Free (T4, 12-h limit), Colab Pro+ (A100, 24h), or local GPU?** This sets the image size cap (640 vs 1024 vs 1280) and whether we can afford to run mAP@0.5:0.95 at higher confidence-threshold sweeps.

4. **Dataset license tolerance:** Is your university OK with CC-BY data (most Roboflow projects)? Or do you need MIT-only / public-domain? This filters our dataset shortlist.

5. **Submission format:** Do they want notebook (.ipynb) + PDF report + slides + a separate `.py` script for testing? Or is the single notebook enough? Confirm from LMS course page. The Leaf reference task says "notebook + PDF + LMS submission" — confirm the same for #45.

---

## 11. Plagiarism Tracker (per project doc rule: "plagiarised sections = 0")

Maintain `PLAGIARISM-TRACKER.md` in the repo. One row per external artifact.

| Asset | Source URL | License | What I copied | How I made it mine |
|-------|------------|---------|---------------|---------------------|
| YOLOv5 training script | github.com/ultralytics/yolov5 | AGPL-3.0 | `train.py` CLI invocation only | I call it via CLI; I don't paste their source into my notebook. My notebook has a 3-line wrapper that runs `!python train.py ...` |
| Roboflow data | (per-project Roboflow Universe URL) | CC-BY-4.0 | Images + YOLO labels | I cite each project in `dataset/SOURCES.md`; I remap class names and merge sources — derivative work, attribution given |
| YOLOv5 architecture diagram | Ultralytics docs | CC-BY-4.0 | Block diagram | I redraw it in PowerPoint with our project's class names and citation |
| Augmentation table | Ultralytics `hyp.scratch-low.yaml` | AGPL-3.0 | Default hyperparameter values | I reproduce values; the *table layout* is mine; I cite the source in a footnote |
| **Anything else copied verbatim?** | — | — | — | **Default rule: rewrite in your own words; attribute the original idea in references** |

> **Industry voice:** *Even when re-implementation is technically optional (open-source license allows copying), recruiters and graders read code style as a signal. Code that reads like it's been touched by one person — consistent variable naming, the same docstring shape, ONE way of doing data loading — gets respected; copy-pasted Frankenstein code gets discounted, license or no license.*

---

## 12. Citation Index (for fast lookup during writing)

| Claim in report | Cite |
|-----------------|------|
| "Transfer learning uses pretrained features" | lec-5/page_001-002 |
| "VGG-16 split into feature extractor + classifier" | lec-5/page_003 |
| "YOLO = real-time single-pass detection" | lec-8/page_001 |
| "YOLO advantages: speed, accuracy, fewer FPs" | lec-8/page_002 |
| "Object detection = single-shot OR two-shot" | lec-8/page_003 |
| "SSD uses VGG-16 backbone" | lec-8/page_005 |
| "Two-shot detectors: propose then classify" | lec-8/page_007 |
| "Single-shot faster, two-shot more accurate" | lec-8/page_008 |
| "YOLOv9 perf on COCO" | lec-8/page_011 |
| "IoU computation" | Khalil Sheet 9 Q2 |
| "Sliding-window detection problem" | Khalil Sheet 9 Q3 |
| "Non-max suppression to remove overlapping boxes" | Khalil Sheet 9 Q4 |
| "mAP definition" | Khalil Sheet 9 Q5 |
| "R-CNN vs Fast R-CNN vs Faster R-CNN" | Khalil Sheet 9 Q6 |
| "Data augmentation for small datasets" | lec-4/page_021-027; session 06 |
| "L1/L2 regularisation as overfitting prevention" | lec-4; session 04 |
| "BatchNorm benefits" | lec-4; session 05; Important Final Q (d) |
| "Depthwise separable convolutions (MobileNet)" | lec-6 (for the architecture comparison paragraph only) |

---

## 13. Methodology Compliance Checklist (per CLAUDE.md style rules)

- [x] Stayed in course scope — no Faster R-CNN, DETR, SAM
- [x] Cited course materials with `(lec-N/page_XXX)` format
- [x] Addressed plagiarism rules (§11)
- [x] Production-engineer voice paragraphs included (§1, §3.4, §4.4, §11)
- [x] No code written — brainstorm only
- [x] Output saved to `courses/deep-learning/projects/project-45-electronic-components/01-brainstorm.md`
- [x] Top-level structure followed (sections 0-10)
- [x] Section 10 mandatory open questions present

---

*Next action after your answers to §10: I'll write `02-design.md` — a tighter spec with concrete dataset URLs, the final class taxonomy, the exact hyperparameter file (`hyp.pcb.yaml`), and a one-page architecture diagram ready for the slide deck.*

---

## 14. Verification Log — 2026-05-23 (independent material re-check)

A second pre-flight pass through the source images was performed today to confirm that every recommendation above is still anchored to the actual lectures/labs (not a hallucinated memory from earlier in the session). Findings:

| Item | What I re-read | Confirms or contradicts | Note |
|------|----------------|--------------------------|------|
| Project rubric & deadline | `project/deep-learning-projects/page_001.png` | ✅ Confirms | 20 marks (Impl + Test + Doc + Pres), 2 students max, plagiarism = 0, deadline literal text "15 May 2026" — Open Q #1 still live |
| Project #45 spec | `project/deep-learning-projects/page_021.png` | ✅ Confirms (A) | HONDATA S300 PCB image with multiple discrete components — bounding-box detection is the only defensible read; #46 right below ("Automatic recognition of electronic component" with logic-gate schematic + truth table `f=xy+z'`) confirms the two projects are **deliberately disjoint** (#45 = photographic detection, #46 = symbolic gate recognition) |
| Transfer Learning subtitle | `lecture/lec-5/page_001.png` | ✅ Confirms hook | Literal slide subtitle = *"Feature extraction on large datasets with deep learning"* — the project title's "feature extraction" phrase is *the* hook to transfer learning, not a red herring |
| Feature-extractor vs classifier split | `lecture/lec-5/page_003-004.png` | ✅ Confirms | VGG-16 diagram with red labels: *"Feature Extraction"* box (5 conv blocks → 7×7×512) vs *"Classifier"* box (FC×3 → Softmax). This is the architectural template used in §1 framing. |
| SSD backbone choice | `lecture/lec-8/page_005.png` | ✅ Confirms architecture path | Slide title "Structure of SSD" shows **VGG-16 through Conv5_3** as the backbone, then extra feature layers, then NMS → 74.3 mAP @ 59 FPS. In-course evidence that detection = pretrained-CNN backbone + detection head. |
| Single-shot vs two-shot | `lecture/lec-8/page_003, 004, 007, 008.png` | ✅ Confirms scope | Course explicitly teaches both families. Single-shot examples: YOLO, SSD. Two-shot: region-proposal + classify (R-CNN family). Single-shot recommended for our use (real-time emphasis + scope of Ch8). |
| YOLO evolution | `lecture/lec-8/page_009.png` | ✅ Confirms YOLOv5 is in scope | Lecture explicitly lists YOLOv1 through YOLOv9 — using **YOLOv5** sits squarely inside what the slide enumerates; not an "unfamiliar technique". |
| Sheet 9 metrics + formulas | `sheet/khalil-sheet-9-object-detection/page_001.png` + `solution/khalil-sheet-9-answers/page_001.png` | ✅ Confirms evaluation plan | Q1 lists *"challenges: (1) multiple objects in one image, (2) many object types, (3) high image resolution"* — **all three apply to our PCB task** and should be cited in §1 of the report as motivation. Q2 worked IoU example (Areas 75/125 = 0.6) gives us a numerical template for the IoU explanation slide. Q5 explicitly asks for an mAP explanation — required reading for the metrics paragraph in the report. |
| Framework (PyTorch vs Keras) | `labs/Transfer Learning.ipynb` + `labs/YOLO_Architecture.ipynb` | ✅ Confirms PyTorch | Both labs import `torch`, `torch.nn`, `torchvision`. YOLO lab is a from-scratch **YOLOv1 head** (`S=7, B=2, C=20`, predicts `S*S*(B*5+C)` per cell) — usable as our baseline-from-scratch model in the ablation table. Transfer-learning lab uses VGG-16 + CIFAR-10 (224×224 resize, ImageNet normalisation stats). Direct template for our backbone-loading pattern. |
| Reference project deliverable format | `task/major-project-description/page_002.png` | ✅ Confirms shape | Reference asks for: PDF report with code screenshots + training curves + accuracy analysis, a `.ipynb` notebook, LMS submission, **group of 1-3** (the new project's page 1 caps at **2**, so Open Q #2 stands). No slide deck mentioned on this reference page — but #45's rubric explicitly lists "Presentation" as a separate component, so the 15-slide outline in §7.4 is still required. |

**Net effect of the re-check:** zero recommendations changed; the brainstorm above is internally consistent with every cited page in the source images.

**Pre-flight gates still open:**

1. (Open Q #1) Deadline — has it been extended? Schedule §9 collapses to the "3-day desperate sprint" if not.
2. (Open Q #2) Partner — solo or duo? Labelling budget in §3.3 assumes 2 people.
3. (Open Q #3) Compute — Colab Free, Colab Pro, or local GPU? Sets the image-size cap.
4. (Open Q #4) Dataset license — CC-BY OK, or stricter requirement?
5. (Open Q #5) Submission format — single notebook, or notebook + PDF + slides + script?

**Stop here. No code, no design doc — wait for answers to Open Questions §10 before writing `02-design.md`.**
