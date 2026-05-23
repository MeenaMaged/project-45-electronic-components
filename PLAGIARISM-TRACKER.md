# Plagiarism Tracker

> **Course rule (project doc page 1):** "Plagiarised sections = 0 marks."
> Every external code or data source we touched is recorded below with all
> four columns filled. The default rule is rewrite-in-our-own-words and
> attribute the original idea in references.

---

## External Code Sources

| Asset | Source URL | License | What we copied | How we made it ours |
|-------|------------|---------|----------------|---------------------|
| YOLOv5 training script | https://github.com/ultralytics/yolov5 (tag v7.0) | AGPL-3.0 | CLI invocation of `train.py` and `val.py` only. We do **not** paste their source into our notebook. | Our `notebook/project45.ipynb` invokes the CLI via `!python yolov5/train.py …`. Our `src/train.py` is a thin orchestration wrapper that calls the same CLI through `subprocess.run`. No Ultralytics source code is embedded. |
| YOLOv5s pretrained weights (`yolov5s.pt`, COCO) | Ultralytics releases | AGPL-3.0 | The weights file itself, fetched at runtime by `train.py --weights yolov5s.pt`. | Used as initialisation only; the final `best.pt` we submit is a fine-tune that updates these weights on PCB data — a derivative work. The course report explicitly cites COCO pre-training as the transfer-learning source per lec-5/page_001. |
| Augmentation hyperparameter values in `hyp.pcb.yaml` | `yolov5/data/hyps/hyp.scratch-low.yaml` (Ultralytics defaults) | AGPL-3.0 | Default numerical values for `lr0`, `momentum`, `box/cls/obj` weights, `mosaic`, `hsv_*`, `translate` etc. | Every line is tagged `# D` (default kept), `# C` (course-cited override) or `# O` (PCB-specific override). The five `# O` and six `# C` overrides are our edits. The table layout is ours; the file header credits Ultralytics as the derivation source. |
| From-scratch YOLOv1 model (notebook cell 13) | `courses/deep-learning/materials/labs/YOLO_Architecture.ipynb` (course lab) | Course material | `Backbone` + `YOLOHead` + `YOLO` `nn.Module` classes — copied verbatim from the lab. | Sole modification: instantiated with `C=6` instead of the lab's `C=20`. We do **not** train this model — it is shown in one cell for parameter-count comparison only, and the cell's docstring credits the lab as the source. |
| Transfer-learning freeze idiom | `courses/deep-learning/materials/labs/Transfer Learning.ipynb` (course lab) | Course material | The conceptual pattern `for param in model.features.parameters(): param.requires_grad = False`. | We do not use this idiom directly — Ultralytics's `train.py --freeze 10` flag implements the same backbone-freeze semantics for the YOLOv5s CSPDarknet. Cited in the report's Method section as the analogue. |

## External Data Sources

| Asset | Source URL | License | What we copied | How we made it ours |
|-------|------------|---------|----------------|---------------------|
| Roboflow Universe DS-1 | https://universe.roboflow.com/nchowdarym/pcb-components-djhuq (v1495) | CC-BY-4.0 | Images + YOLO bounding-box labels for 831 PCB photos with 16 source classes. | Class-remapped from 16 → our 6-class taxonomy in `src/data.py::remap_classes`. Deduplicated against DS-2 by perceptual hash (Hamming ≤ 5). Stratified-split into train/val/test (70/15/15) by image-majority class. Attribution given in `dataset/SOURCES.md`. |
| Roboflow Universe DS-2 | https://universe.roboflow.com/test-ewfic/pcb-components-cmx11 (v1) | CC-BY-4.0 | Images + YOLO bounding-box labels for 1,425 PCB photos with the same 16-class taxonomy as DS-1. | Same treatment as DS-1. Attribution given in `dataset/SOURCES.md`. |
| OOD test image (`tests/ood-image.jpg`) | Self-taken phone photo by the authors | Authors' own work | One photograph of a real PCB taken with a mobile camera. | Not derived from any external source. Used qualitatively only — not in mAP computation. |

## Course-Material Citations (referenced but not copied)

These are not "plagiarism" candidates — we cite them in the report without
copying any text or code. Listed here for completeness.

| Source | Used for |
|--------|----------|
| `lecture/lec-5/page_001` "Feature extraction on large datasets with deep learning" | The project-title framing in the report's Introduction. |
| `lecture/lec-5/page_003-004` (Feature Extraction vs Classifier diagram) | The architecture-diagram framing for the Method section. We redraw, we do not screenshot. |
| `lecture/lec-8/page_001-011` (YOLO, SSD, single/two-shot taxonomy, YOLOv9 metrics) | Method, Related Work paragraphs. |
| `sheet/khalil-sheet-9-object-detection` + its solution | Evaluation section: IoU worked example (75/125 = 0.6) and mAP definition. |

## Architecture Diagrams

| Diagram | Source | Treatment |
|---------|--------|-----------|
| YOLOv5 block diagram (report Figure 2) | Public Ultralytics documentation | **Redrawn from scratch** in matplotlib / drawio with our 6-class output shapes (3 × 11 = 33 channels per head instead of COCO's 3 × 85 = 255). Caption credits Ultralytics docs as the conceptual source. No screenshot used. |
| Feature-extraction vs classifier illustration | `lec-5/page_003` | Reproduced as text + ASCII or redrawn; the original PNG is **not** embedded directly in the report. Citation given in caption. |
