"""Compare models on whole ACPDS photos (lots never used for training).

A space counts as found when a predicted polygon overlaps the label with
IoU >= 0.5; it is correct only if free/occupied also matches. Settings are
chosen on the val photos and reported once on the test photos.

    python training/evaluate.py OLD.pt NEW.pt
"""
from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image
from shapely.geometry import Polygon
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import parking_infer as pi  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "parking_data/yolo_mix"


def polygon(points):
    poly = Polygon(points)
    return poly if poly.is_valid else poly.buffer(0)


def load(split):
    for photo in sorted((DATA / "images" / split).glob("ACPDS*.jpg")):
        image = Image.open(photo).convert("RGB")
        w, h = image.size
        truth = []
        for line in (DATA / "labels" / split / f"{photo.stem}.txt").read_text().splitlines():
            v = line.split()
            truth.append((int(v[0]), polygon([(float(x) * w, float(y) * h) for x, y in zip(v[1::2], v[2::2])])))
        yield image, truth


def predict(model, photos, size, tiled, floor=0.1):
    pi.IMAGE_SIZE, pi.CONFIDENCE = size, floor
    out = []
    for image, truth in photos:
        dets = pi.detect(model, image, tiled=tiled, device=pi.best_device())
        out.append(([(d.class_id, d.confidence, polygon(d.polygon)) for d in dets], truth))
    return out


def score(results, conf):
    correct = predicted = total = error = 0
    for dets, truth in results:
        dets = sorted((d for d in dets if d[1] >= conf), key=lambda d: -d[1])
        used = set()
        for cls, _, poly in dets:
            best, best_iou = None, 0.5
            for i, (_, label) in enumerate(truth):
                if i in used or not poly.intersects(label):
                    continue
                inter = poly.intersection(label).area
                iou = inter / (poly.area + label.area - inter)
                if iou >= best_iou:
                    best, best_iou = i, iou
            if best is not None:
                used.add(best)
                correct += truth[best][0] == cls
        predicted += len(dets)
        total += len(truth)
        error += sum(abs(sum(d[0] == c for d in dets) - sum(t[0] == c for t in truth)) for c in (0, 1)) / 2
    p, r = correct / max(predicted, 1), correct / total
    return dict(f1=2 * p * r / max(p + r, 1e-9), precision=p, recall=r, count_error=error / len(results))


def main():
    old, new = YOLO(sys.argv[1]), YOLO(sys.argv[2])
    val, test = list(load("val")), list(load("test"))
    options = []
    for size in (640, 960):
        for tiled in (False, True):
            results = predict(new, val, size, tiled)
            for conf in (0.15, 0.25, 0.35, 0.45, 0.55):
                options.append((score(results, conf)["f1"], size, tiled, conf))
            print("val", size, "tiled" if tiled else "whole", "best F1", round(max(o[0] for o in options[-5:]), 3), flush=True)
    _, size, tiled, conf = max(options)
    print("chosen on val:", dict(imgsz=size, tiled=tiled, conf=conf))
    show = lambda s: {k: round(v, 3) for k, v in s.items()}
    print("TEST old, original app (768, whole, 0.25)", show(score(predict(old, test, 768, False), 0.25)))
    print("TEST old, new pipeline                   ", show(score(predict(old, test, size, tiled), conf)))
    print("TEST new, new pipeline                   ", show(score(predict(new, test, size, tiled), conf)))


if __name__ == "__main__":
    main()
