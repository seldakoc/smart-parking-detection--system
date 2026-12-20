"""Build the second-round tiles: fewer pavements mistaken for free spaces.

The current model is run on the training photos and its "free" detections that
match no label are handled in two ways:

* reviewed places in hard_negatives.json (pavement, islands, crossings, road)
  get extra tiles centred on them, without a label there;
* every other unmatched detection is painted grey. Most of those are real
  spaces that the datasets left unlabelled, and training on them as
  "not a space" would teach the model the wrong thing.

Validation tiles are copied unchanged so scores stay comparable.

    python training/make_round2.py
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image, ImageDraw
from shapely.geometry import Polygon, box
from shapely.ops import unary_union
from ultralytics import YOLO

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import parking_infer as pi  # noqa: E402
from make_tiles import MAX_SPOTS, TILE, cut, random_tile, read_label  # noqa: E402

GREY = (114, 114, 114)


def polygons(shape):
    return [g for g in getattr(shape, "geoms", [shape]) if g.geom_type == "Polygon" and g.area > 1]


def same_place(shape, place) -> bool:
    target = box(*place)
    return shape.intersection(target).area > 0.4 * min(shape.area, target.area)


def tile_around(spots, width, height, place, rng):
    """A square crop that contains the whole reviewed place."""
    cx, cy = (place[0] + place[2]) / 2, (place[1] + place[3]) / 2
    size = max(place[2] - place[0], place[3] - place[1])
    side = min(max(rng.uniform(0.35, 0.9) * min(width, height), size * 1.3), min(width, height))
    for _ in range(12):
        left = min(max(cx - side * rng.uniform(0.35, 0.65), 0), width - side)
        top = min(max(cy - side * rng.uniform(0.35, 0.65), 0), height - side)
        rows = cut(spots, left, top, side)
        if len(rows) <= MAX_SPOTS:
            return (left, top, side), rows
        side *= 0.85
    return None


def main():
    ap = argparse.ArgumentParser()
    root = HERE.parents[1] / "parking_data"
    ap.add_argument("--src", type=Path, default=root / "yolo_mix")
    ap.add_argument("--first-round", type=Path, default=root / "yolo_tiles")
    ap.add_argument("--out", type=Path, default=root / "yolo_tiles2")
    ap.add_argument("--weights", default=str(HERE.parent / "STDbest.pt"))
    ap.add_argument("--frames-per-camera", type=int, default=60)
    ap.add_argument("--acpds-crops", type=int, default=6)
    ap.add_argument("--hard-crops", type=int, default=5)
    args = ap.parse_args()
    rng, model = random.Random(42), YOLO(args.weights)

    reviewed = json.loads((HERE / "hard_negatives.json").read_text())
    by_photo, by_camera = defaultdict(list), defaultdict(list)
    for item in reviewed["photos"]:
        by_photo[item["file"]].append(item["box"])
    for item in reviewed["cameras"]:
        by_camera[item["camera"]].append(item["box"])

    if args.out.exists():
        shutil.rmtree(args.out)
    for kind in ("images", "labels"):
        shutil.copytree(args.first_round / kind / "val", args.out / kind / "val")
        (args.out / kind / "train").mkdir()

    groups = defaultdict(list)
    for photo in sorted((args.src / "images/train").glob("*.jpg")):
        if not photo.is_symlink():
            groups["ACPDS" if photo.stem.startswith("ACPDS") else photo.stem.rsplit("__", 1)[0]].append(photo)

    stats = Counter()

    def save(image, name, found):
        (left, top, side), rows = found
        image.resize((TILE, TILE), Image.LANCZOS, box=(left, top, left + side, top + side)).save(
            args.out / "images/train" / f"{name}.jpg", quality=92
        )
        (args.out / "labels/train" / f"{name}.txt").write_text("".join(
            f"{c} " + " ".join(f"{min(max(v / TILE, 0), 1):.6f}" for p in pts for v in p) + "\n" for c, pts in rows
        ))
        stats["most spots in a tile"] = max(stats["most spots in a tile"], len(rows))
        stats["tiles without any space"] += not rows
        for c, _ in rows:
            stats[("free", "occupied")[c]] += 1

    for group, photos in groups.items():
        acpds = group == "ACPDS"
        if not acpds:
            photos = rng.sample(photos, min(args.frames_per_camera, len(photos)))
        for photo in photos:
            with Image.open(photo) as source:
                image = source.convert("RGB")
            spots = read_label(args.src / "labels/train" / f"{photo.stem}.txt", *image.size)
            if not spots:
                continue
            labelled = unary_union([p.buffer(0) for _, p in spots])
            places = by_photo[photo.name] if acpds else by_camera[group]
            hard, unsure = list(places) if acpds else [], []
            for det in pi.detect(model, image, device=pi.best_device()):
                shape = Polygon(det.polygon).buffer(0)
                if det.class_id != 0 or not shape.area or shape.intersection(labelled).area >= 0.2 * shape.area:
                    continue
                match = next((p for p in places if same_place(shape, p)), None)
                if match is None:
                    unsure.append(shape.buffer(3))
                elif match not in hard:
                    hard.append(match)
            if unsure:
                keep = unary_union([labelled.buffer(2)] + [box(*p) for p in hard])
                draw = ImageDraw.Draw(image)
                for part in polygons(unary_union(unsure).difference(keep)):
                    # exterior only; labelled spaces are outside because of difference()
                    if not part.interiors:
                        draw.polygon([tuple(p) for p in part.exterior.coords], fill=GREY)
                        stats["grey areas"] += 1
            for k in range(args.acpds_crops if acpds else 1):
                found = random_tile(spots, *image.size, rng)
                if found:
                    save(image, f"{photo.stem}__t{k}", found)
                    stats["normal tiles"] += 1
            if not acpds and hard:
                hard = [rng.choice(hard)]  # one per frame, so two cameras do not dominate
            for n, place in enumerate(hard):
                for k in range(args.hard_crops if acpds else 1):
                    found = tile_around(spots, *image.size, place, rng)
                    if found:
                        save(image, f"{photo.stem}__h{n}_{k}", found)
                        stats["hard tiles " + ("ACPDS" if acpds else "fixed cameras")] += 1
    (args.out / "data.yaml").write_text(
        f"path: {args.out}\ntrain: images/train\nval: images/val\nnames:\n  0: free\n  1: occupied\n"
    )
    for key, value in stats.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
