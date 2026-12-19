"""Train the parking-space model on 640 px tiles with a bounded memory budget.

    python training/prepare_dataset.py --max-per-camera 200
    python training/make_tiles.py
    python training/train.py --preflight   # few minutes; densest tiles, no real training
    python training/train.py               # full run (refuses to start without a passed preflight)
    python training/train.py --resume      # continue from the last finished epoch
"""
from __future__ import annotations

import os

# Hard ceiling: fail with an error instead of pushing the Mac into swap.
# Ratios are relative to the GPU working-set size recommended by macOS.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.9")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.7")

import argparse
import json
import random
import time
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2] / "parking_data"
LIMIT_GB = 8.0
CLEAR_EVERY = 10  # steps between cache clears (Ultralytics only clears once per epoch)
MIN_SCORE_EPOCH, MIN_SCORE = 4, 0.05  # sanity check: stop early if nothing is learned
MPS = torch.backends.mps.is_available()


def used_gb() -> float:
    return torch.mps.driver_allocated_memory() / 1e9 if MPS else 0.0


class Guard:
    """Clears the MPS cache regularly, records peak memory and step times, aborts over the limit."""

    def __init__(self):
        self.peak, self.val_peak, self.steps, self.last = 0.0, 0.0, [], None

    def check(self, gb: float):
        if gb > LIMIT_GB:
            raise SystemExit(f"STOPPED: GPU memory {gb:.1f} GB is over the {LIMIT_GB:.0f} GB limit.")

    def epoch_start(self, _trainer):
        self.last = time.time()

    def train_step(self, _trainer):
        gb = used_gb()
        self.peak = max(self.peak, gb)
        now = time.time()
        self.steps.append(now - self.last)
        self.last = now
        if MPS and len(self.steps) % CLEAR_EVERY == 0:
            torch.mps.empty_cache()
        self.check(gb)

    def val_step(self, _validator):
        gb = used_gb()
        self.val_peak = max(self.val_peak, gb)
        if MPS:
            torch.mps.empty_cache()
        self.check(gb)

    def epoch_end(self, trainer):
        """Do not spend an hour on a run that is not learning."""
        score = trainer.metrics.get("metrics/mAP50(M)", 0.0)
        if trainer.epochs > MIN_SCORE_EPOCH and trainer.epoch + 1 == MIN_SCORE_EPOCH and score < MIN_SCORE:
            print(f"STOPPING: mask mAP50 is only {score:.3f} after {MIN_SCORE_EPOCH} epochs.")
            trainer.stop = True

    def attach(self, model: YOLO) -> YOLO:
        model.add_callback("on_train_epoch_start", self.epoch_start)
        model.add_callback("on_train_batch_end", self.train_step)
        model.add_callback("on_val_batch_end", self.val_step)
        model.add_callback("on_fit_epoch_end", self.epoch_end)
        return model


def preflight_yaml(data_root: Path) -> Path:
    """The 100 densest tiles plus 200 random ones: worst case and varied load together."""
    labels = sorted((data_root / "labels/train").glob("*.txt"), key=lambda p: -len(p.read_text().splitlines()))
    chosen = labels[:100] + random.Random(0).sample(labels[100:], 200)
    listing = data_root / "preflight.txt"
    listing.write_text("\n".join(str(data_root / "images/train" / f"{p.stem}.jpg") for p in chosen) + "\n")
    out = data_root / "preflight.yaml"
    out.write_text(f"path: {data_root}\ntrain: preflight.txt\nval: images/val\nnames:\n  0: free\n  1: occupied\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=ROOT / "yolo_tiles")
    ap.add_argument("--weights", default=str(ROOT / "yolo11n-seg.pt"),
                    help="generic COCO weights; to continue from STDbest.pt also pass --lr")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=None,
                    help="use about 2e-4 to continue from a trained model; the automatic rate wipes it out")
    ap.add_argument("--runs", type=Path, default=ROOT / "runs")
    ap.add_argument("--name", default="tiles_yolo11n")
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    args.data_root = args.data_root.resolve()

    guard, report = Guard(), args.runs / f"preflight_b{args.batch}.json"
    if args.resume:
        guard.attach(YOLO(str(args.runs / args.name / "weights/last.pt"))).train(resume=True)
        return
    if not args.preflight and not (report.is_file() and json.loads(report.read_text())["passed"]):
        raise SystemExit(f"Run the preflight for batch {args.batch} first: python training/train.py --preflight")

    data = preflight_yaml(args.data_root) if args.preflight else args.data_root / "data.yaml"
    if args.preflight:
        report.unlink(missing_ok=True)
    guard.attach(YOLO(args.weights)).train(
        data=str(data),
        epochs=1 if args.preflight else args.epochs,
        imgsz=640,
        batch=args.batch,
        device="mps" if MPS else (0 if torch.cuda.is_available() else "cpu"),
        workers=2,
        seed=42,
        patience=6,
        **({"optimizer": "AdamW", "lr0": args.lr, "momentum": 0.9, "warmup_bias_lr": 0.0} if args.lr else {}),
        cos_lr=True,
        max_det=300,
        mosaic=0.0,  # mosaic would multiply the spaces per sample by up to 4
        degrees=10,
        perspective=0.0005,
        scale=0.3,
        translate=0.1,
        hsv_s=0.6,
        hsv_v=0.4,
        plots=not args.preflight,
        project=str(args.runs),
        name="preflight" if args.preflight else args.name,
        exist_ok=True,
    )
    if args.preflight:
        steps = guard.steps[5:]  # skip start-up
        third = len(steps) // 3
        first, last = sum(steps[:third]) / third, sum(steps[-third:]) / third
        tiles = len(list((args.data_root / "images/train").glob("*.jpg")))
        result = {
            "batch": args.batch,
            "steps": len(guard.steps),
            "train_peak_gb": round(guard.peak, 2),
            "val_peak_gb": round(guard.val_peak, 2),
            "sec_per_step_first_third": round(first, 3),
            "sec_per_step_last_third": round(last, 3),
            "train_min_per_epoch_estimate": round(tiles / args.batch * last / 60, 1),
            "passed": max(guard.peak, guard.val_peak) <= LIMIT_GB and last <= first * 1.3,
        }
        report.write_text(json.dumps(result, indent=2))
        print("PREFLIGHT", json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
