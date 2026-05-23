"""Standalone TA-runnable acceptance test for Project 45.

Usage (from the project root):
    python tests/test_inference.py --weights <path/to/best.pt> --threshold 0.50

Exit code 0 if mAP@0.5 on the configured test split is at least the threshold,
1 otherwise. The threshold defaults to 0.50 per design 7.4.

The script intentionally has no fancy dependencies beyond what `ultralytics`
already ships, so it works on a fresh Colab session with only the project
`requirements.txt` installed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _resolve_data_yaml(explicit: Path | None, project_root: Path) -> Path:
    """Find dataset/data.yaml relative to either the explicit flag or the project root."""
    if explicit is not None:
        if not explicit.exists():
            raise SystemExit(f"--data path does not exist: {explicit}")
        return explicit
    candidate = project_root / "dataset" / "data.yaml"
    if candidate.exists():
        return candidate
    raise SystemExit(
        f"dataset/data.yaml not found at {candidate}. "
        "Pass it explicitly with --data PATH."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Project 45 inference acceptance test.")
    parser.add_argument("--weights", type=Path, required=True,
                         help="Path to the trained model weights (best.pt).")
    parser.add_argument("--threshold", type=float, default=0.50,
                         help="Minimum mAP@0.5 required to pass (default: 0.50).")
    parser.add_argument("--data", type=Path, default=None,
                         help="Path to dataset/data.yaml (default: <project>/dataset/data.yaml).")
    parser.add_argument("--split", choices=["test", "val"], default="test",
                         help="Which data.yaml split to evaluate on (default: test).")
    parser.add_argument("--img", type=int, default=640,
                         help="Inference image size (default: 640).")
    parser.add_argument("--report", type=Path, default=None,
                         help="Optional path to write a JSON report of the run.")
    args = parser.parse_args()

    if not args.weights.exists():
        print(f"ERROR: weights file does not exist: {args.weights}", file=sys.stderr)
        return 2

    project_root = Path(__file__).resolve().parent.parent
    data_yaml = _resolve_data_yaml(args.data, project_root)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics package not installed. Run `pip install ultralytics==8.2.0`.",
              file=sys.stderr)
        return 2

    print(f"Loading weights from {args.weights}")
    print(f"Evaluating split '{args.split}' from {data_yaml}")
    print(f"Pass threshold: mAP@0.5 >= {args.threshold:.2f}")

    model = YOLO(str(args.weights))
    metrics = model.val(
        data=str(data_yaml),
        split=args.split,
        imgsz=args.img,
        verbose=False,
        save_json=False,
        save=False,
    )
    map50 = float(metrics.box.map50)
    map5095 = float(metrics.box.map)
    precision = float(metrics.box.mp)
    recall = float(metrics.box.mr)

    print()
    print(f"  mAP@0.5      : {map50:.4f}")
    print(f"  mAP@0.5:0.95 : {map5095:.4f}")
    print(f"  Precision    : {precision:.4f}")
    print(f"  Recall       : {recall:.4f}")
    print()

    passed = map50 >= args.threshold
    report = {
        "weights": str(args.weights),
        "data_yaml": str(data_yaml),
        "split": args.split,
        "img_size": args.img,
        "threshold": args.threshold,
        "metrics": {
            "mAP_0.5": map50,
            "mAP_0.5_0.95": map5095,
            "precision": precision,
            "recall": recall,
        },
        "passed": passed,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w") as f:
            json.dump(report, f, indent=2)
        print(f"Wrote report to {args.report}")

    if passed:
        print("PASS")
        return 0
    print(f"FAIL — mAP@0.5 = {map50:.4f} < threshold {args.threshold:.2f}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
