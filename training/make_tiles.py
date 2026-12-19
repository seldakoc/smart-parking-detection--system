"""Cut the combined dataset (prepare_dataset.py) into fixed 640 px training tiles.

Every tile holds at most MAX_SPOTS parking spaces, so the memory needed per
training step has a known upper bound. Tiles also match the tiled inference in
parking_infer.py.

    python training/prepare_dataset.py --max-per-camera 200
    python training/make_tiles.py
"""
from __future__ import annotations

import argparse
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image
from shapely.geometry import Polygon, box

TILE = 640
MAX_SPOTS = 100
MIN_VISIBLE = 0.4  # drop a space when less than this share of it is inside the tile
MIN_SIDE = 6  # px in the final tile; smaller spaces cannot be learned


def read_label(path: Path, width: int, height: int):
    spots = []
    for line in path.read_text().splitlines():
        values = line.split()
        if len(values) < 7:
            continue
        xs, ys = values[1::2], values[2::2]
        poly = Polygon([(float(x) * width, float(y) * height) for x, y in zip(xs, ys)])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.geom_type == "Polygon" and poly.area > 1:
            spots.append((int(values[0]), poly))
    return spots


def cut(spots, left, top, side):
    """Return [(class, points in tile pixels)] for a square crop."""
    window, scale, rows = box(left, top, left + side, top + side), TILE / side, []
    for cls, poly in spots:
        part = poly.intersection(window)
        if part.geom_type != "Polygon" or part.area < MIN_VISIBLE * poly.area:
            continue
        x1, y1, x2, y2 = part.bounds
        if min(x2 - x1, y2 - y1) * scale < MIN_SIDE:
            continue
        rows.append((cls, [((x - left) * scale, (y - top) * scale) for x, y in list(part.exterior.coords)[:-1]]))
    return rows


def random_tile(spots, width, height, rng):
    """A square crop centred near a random space, shrunk until it holds <= MAX_SPOTS."""
    short = min(width, height)
    side = rng.uniform(0.45, 1.0) * short
    anchor = rng.choice(spots)[1].centroid
    for _ in range(12):
        left = min(max(anchor.x - side * rng.uniform(0.25, 0.75), 0), width - side)
        top = min(max(anchor.y - side * rng.uniform(0.25, 0.75), 0), height - side)
        rows = cut(spots, left, top, side)
        if len(rows) > MAX_SPOTS:
            side *= 0.85
        elif rows:
            return (left, top, side), rows
    return None


def main():
    ap = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2] / "parking_data"
    ap.add_argument("--src", type=Path, default=root / "yolo_mix")
    ap.add_argument("--out", type=Path, default=root / "yolo_tiles")
    ap.add_argument("--frames-per-camera", type=int, default=60)
    ap.add_argument("--acpds-crops", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    if args.out.exists():
        shutil.rmtree(args.out)
    for split in ("train", "val"):
        groups = defaultdict(list)
        for photo in sorted((args.src / "images" / split).glob("*.jpg")):
            if photo.is_symlink():
                continue  # repeated ACPDS copies are replaced by different crops
            groups["ACPDS" if photo.stem.startswith("ACPDS") else photo.stem.rsplit("__", 1)[0]].append(photo)
        images, labels = args.out / "images" / split, args.out / "labels" / split
        images.mkdir(parents=True)
        labels.mkdir(parents=True)
        tiles, classes, most = Counter(), Counter(), 0
        for group, photos in groups.items():
            acpds = group == "ACPDS"
            if not acpds:
                limit = args.frames_per_camera if split == "train" else 10
                photos = rng.sample(photos, min(limit, len(photos)))
            repeats = args.acpds_crops if acpds and split == "train" else (3 if acpds else 1)
            for photo in photos:
                with Image.open(photo) as source:
                    image = source.convert("RGB")
                spots = read_label(args.src / "labels" / split / f"{photo.stem}.txt", *image.size)
                if not spots:
                    continue
                for k in range(repeats):
                    found = random_tile(spots, *image.size, rng)
                    if found is None:
                        continue
                    (left, top, side), rows = found
                    name = f"{photo.stem}__t{k}"
                    image.resize((TILE, TILE), Image.LANCZOS, box=(left, top, left + side, top + side)).save(
                        images / f"{name}.jpg", quality=92
                    )
                    (labels / f"{name}.txt").write_text("".join(
                        f"{c} " + " ".join(f"{min(max(v / TILE, 0), 1):.6f}" for p in pts for v in p) + "\n"
                        for c, pts in rows
                    ))
                    tiles[group.split("__")[0]] += 1
                    classes.update(c for c, _ in rows)
                    most = max(most, len(rows))
        print(split, sum(tiles.values()), dict(tiles), "classes", dict(classes), "max spots/tile", most)
    (args.out / "data.yaml").write_text(
        f"path: {args.out}\ntrain: images/train\nval: images/val\nnames:\n  0: free\n  1: occupied\n"
    )


if __name__ == "__main__":
    main()
