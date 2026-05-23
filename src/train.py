"""Training orchestration - thin wrappers around the Ultralytics YOLOv5 CLI.

We never embed Ultralytics source code (AGPL-3.0); these helpers shell out to
the cloned `yolov5/train.py`. See PLAGIARISM-TRACKER.md for the licensing note.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def clone_yolov5(yolov5_dir: Path = Path("./yolov5"), tag: str = "v7.0") -> Path:
    """Clone Ultralytics YOLOv5 at the requested tag and install its requirements."""
    if not yolov5_dir.exists():
        subprocess.run(
            ["git", "clone", "-b", tag, "https://github.com/ultralytics/yolov5.git",
             str(yolov5_dir)],
            check=True,
        )
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q",
         "-r", str(yolov5_dir / "requirements.txt")],
        check=True,
    )
    return yolov5_dir


def _train_invoke(
    yolov5_dir: Path,
    data_yaml: Path,
    weights: str | Path,
    epochs: int,
    name: str,
    *,
    img: int = 640,
    batch: int = 16,
    hyp: Path | None = None,
    freeze: int | None = None,
    save_period: int = 5,
    seed: int = 42,
    resume: bool = False,
    extra: list[str] | None = None,
) -> Path:
    """Run `python yolov5/train.py ...` with the project conventions and return the run dir."""
    cmd: list[str] = [
        sys.executable, str(yolov5_dir / "train.py"),
        "--img", str(img),
        "--batch", str(batch),
        "--epochs", str(epochs),
        "--data", str(data_yaml),
        "--weights", str(weights),
        "--name", name,
        "--save-period", str(save_period),
        "--seed", str(seed),
    ]
    if hyp is not None:
        cmd += ["--hyp", str(hyp)]
    if freeze is not None:
        cmd += ["--freeze", str(freeze)]
    if resume:
        cmd += ["--resume"]
    if extra:
        cmd += extra
    subprocess.run(cmd, check=True)
    return yolov5_dir / "runs" / "train" / name


def train_phase1(
    yolov5_dir: Path,
    data_yaml: Path,
    hyp_yaml: Path,
    name: str = "pcb-phase1",
    epochs: int = 3,
) -> Path:
    """Phase 1 - 3-epoch frozen-backbone warmup. Returns path to last.pt."""
    run_dir = _train_invoke(
        yolov5_dir=yolov5_dir,
        data_yaml=data_yaml,
        weights="yolov5s.pt",
        epochs=epochs,
        name=name,
        hyp=hyp_yaml,
        freeze=10,
        save_period=1,
    )
    return run_dir / "weights" / "last.pt"


def train_phase2(
    yolov5_dir: Path,
    initial_weights: Path,
    data_yaml: Path,
    hyp_yaml: Path,
    name: str = "pcb-phase2",
    epochs: int = 25,
) -> Path:
    """Phase 2 - full fine-tune from Phase-1 last.pt to total of `epochs` epochs.

    Returns path to best.pt.
    """
    run_dir = _train_invoke(
        yolov5_dir=yolov5_dir,
        data_yaml=data_yaml,
        weights=initial_weights,
        epochs=epochs,
        name=name,
        hyp=hyp_yaml,
        save_period=5,
    )
    return run_dir / "weights" / "best.pt"


def train_baseline_ablation(
    yolov5_dir: Path,
    data_yaml: Path,
    name: str = "pcb-ablation-A",
    epochs: int = 25,
) -> Path:
    """Ablation row A - default hyp, no freeze, same 25 epochs. Returns best.pt path."""
    run_dir = _train_invoke(
        yolov5_dir=yolov5_dir,
        data_yaml=data_yaml,
        weights="yolov5s.pt",
        epochs=epochs,
        name=name,
        hyp=yolov5_dir / "data" / "hyps" / "hyp.scratch-low.yaml",
        save_period=5,
    )
    return run_dir / "weights" / "best.pt"


def validate_run(
    yolov5_dir: Path,
    weights: Path,
    data_yaml: Path,
    name: str = "pcb-val",
    img: int = 640,
    task: str = "test",
) -> Path:
    """Run `python yolov5/val.py ...` on the test split. Returns the val run directory."""
    cmd = [
        sys.executable, str(yolov5_dir / "val.py"),
        "--weights", str(weights),
        "--data", str(data_yaml),
        "--img", str(img),
        "--task", task,
        "--name", name,
        "--save-json",
        "--save-conf",
    ]
    subprocess.run(cmd, check=True)
    return yolov5_dir / "runs" / "val" / name
