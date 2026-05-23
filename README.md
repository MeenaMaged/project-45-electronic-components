# Project 45 — PCB Component Detection

> **Course:** CSE488 Deep Learning · Ain Shams University · Prof. Alaa Hamdy · Spring 2026
> **Authors:** Meena Maged · Maria Ibraheem
> **Architecture:** Ultralytics YOLOv5s, fine-tuned from COCO pretrained weights
> **Six target classes:** IC, Capacitor, Resistor, Connector, Inductor, Display_LED

A single Colab notebook (`notebook/project45.ipynb`) trains a six-class PCB-component
detector end-to-end: download Roboflow Universe data → class-remap → pHash dedupe →
stratified split → 3-epoch frozen-backbone warmup → 22-epoch full fine-tune → evaluate.

---

## 5-Minute Reproducibility Steps

### Step 1 — Get a free Roboflow API key (~2 min, browser only)

1. Sign up at https://app.roboflow.com/login (free; "Public Plan" is sufficient).
2. Settings → API → reveal the **Private API Key** and copy it.
3. Treat it like a password — anyone with it uses your bandwidth quota.

### Step 2 — Open the notebook in Google Colab (~1 min)

The notebook expects the project root at `/content/project-45-electronic-components/`.
Two ways to get the repo there:

**(a) Upload the project zip** (simplest):
1. Open https://colab.research.google.com.
2. File → Upload notebook → pick `notebook/project45.ipynb`.
3. In the file browser (left sidebar), upload a zip of the project root and unzip:
   ```bash
   !unzip -q project-45-electronic-components.zip -d /content/
   ```

**(b) Clone from git** if the project is on github:
   ```bash
   !git clone <your-repo-url> /content/project-45-electronic-components
   ```

### Step 3 — Set the Roboflow API key in Colab Secrets (~30 seconds)

1. In Colab, click the **🔑 key icon** in the left sidebar.
2. Click **+ Add new secret**.
3. **Name:** `ROBOFLOW_API_KEY` (exact spelling, case-sensitive, underscores).
4. **Value:** paste the key from Step 1.
5. Toggle **Notebook access** ON.

### Step 4 — Confirm hardware tier

Runtime → Change runtime type → **T4 GPU** (free tier is sufficient).

### Step 5 — Run All

Runtime → **Run all**. Expected wall-time on a free Colab T4:

| Stage | Wall-time |
|-------|----------:|
| Install + dataset download (DS-1 + DS-2) | 10–20 min |
| EDA (5 charts + decision gate)           |  2–5 min  |
| Phase 1 — 3 epochs, frozen backbone      | 10–15 min |
| Phase 2 — 22 epochs, full fine-tune      | 60–90 min |
| Val on test split + figures              |  3–5 min  |
| Failure museum + latency benchmark       |  5–10 min |
| Ablation row A (optional, default ON)    | 60–90 min |
| **Total**                                | **2.5–4 h** |

The notebook copies `best.pt` to `Google Drive / MyDrive / project-45 / best.pt`
when Drive is mounted (cell 5), so a session disconnect during Phase 2 can
resume from `last.pt` without losing earlier epochs.

---

## Stop-and-Ask Gates (do not bypass)

The notebook is designed to halt automatically at four points; if it does,
read the printed message before clicking "Run All" again.

| Cell | Trigger | Default response |
|------|---------|------------------|
| 9 | `ROBOFLOW_API_KEY` not found | Set the Colab secret (Step 3 above). |
| 11 | Section 2.6 plan-B triggers fire (low images / low per-class boxes / high dedupe rate) | Read `dataset/SOURCES.md` and the design `02-design.md` section 2.6 fallback table; pick a fallback (drop a class, drop a source, drop to 4 classes) before resuming. |
| 21 | Phase-2 mAP@0.5 < 0.40 | Halt — this is a data-quality emergency, not a hyperparameter problem. Inspect `reports/figures/eda/sample-grid.png` for label corruption. |
| 25 | Ablation row A wall-clock pressure | Set `RUN_ABLATION = False` and disclose the single-row results table as a limitation in the report's "Threats to Validity" paragraph. |

---

## Repo Layout (matches design 6.1)

```
project-45-electronic-components/
├── README.md                   ← this file
├── 01-brainstorm.md            ← decision history (do not modify)
├── 02-design.md                ← source of truth (do not modify)
├── PLAGIARISM-TRACKER.md       ← external-source attribution
├── requirements.txt            ← pinned Python deps
│
├── notebook/
│   └── project45.ipynb         ← end-to-end Colab notebook
│
├── src/
│   ├── __init__.py
│   ├── data.py                 ← download + remap + dedupe + split + EDA
│   ├── train.py                ← Ultralytics CLI orchestration
│   └── eval.py                 ← plotting + failure museum + latency
│
├── dataset/
│   ├── data.yaml               ← YOLOv5 dataset spec (6 classes)
│   ├── hyp.pcb.yaml            ← hyperparameters with # D / # C / # O tags
│   └── SOURCES.md              ← Roboflow project attribution (CC-BY-4.0)
│
├── reports/
│   ├── final-report.md         ← editable report source
│   ├── final-report.pdf        ← rendered submission
│   └── figures/
│       ├── eda/                ← 5 EDA charts
│       └── run-pcb-phase2/     ← training curves, confusion matrix, etc.
│           └── failure_museum/ ← 5 programmatically chosen images
│
├── tests/
│   ├── test_inference.py       ← standalone acceptance script
│   └── ood-image.jpg           ← self-taken phone photo for OOD figure
│
└── yolov5/                     ← Ultralytics YOLOv5 v7.0, cloned at runtime
```

`yolov5/` is cloned at notebook runtime by cell 4 and is **not** committed.

---

## Acceptance Test

After training completes, run:

```bash
python tests/test_inference.py --weights yolov5/runs/train/pcb-phase2/weights/best.pt --threshold 0.50
```

Exit code 0 means the trained model meets the 0.50 mAP@0.5 floor on the
held-out test split. Exit code 1 means it does not — investigate before
submitting.

A more aggressive smoke test (the design target):

```bash
python tests/test_inference.py --weights .../best.pt --threshold 0.55
```

---

## Licensing

| Component | License |
|-----------|---------|
| This repo's source code (`src/`, `notebook/`, `tests/`) | MIT (authors' own work) |
| Ultralytics YOLOv5 (cloned at runtime) | AGPL-3.0 |
| Dataset images and labels (DS-1, DS-2) | CC-BY-4.0 (see `dataset/SOURCES.md`) |
| COCO pretrained weights `yolov5s.pt` | AGPL-3.0 (Ultralytics) |

See `PLAGIARISM-TRACKER.md` for the per-asset "what we copied / how we made
it ours" log required by the course's plagiarism policy.
