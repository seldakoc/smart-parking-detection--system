"""Build a combined YOLO-seg parking-space dataset from three public sources.

Sources (downloaded beforehand into DATA_ROOT, see training/README.md):
  * MetaPKLot annotations for PKLot (3 cameras) and CNRPark-EXT (9 cameras)
  * ACPDS - Action-Camera Parking Dataset (293 photos of many different lots,
    taken from ~10 m height; closest to rooftop / window photos)

Classes: 0 = free, 1 = occupied (same as the original STDbest.pt model).

Split policy:
  * PKLot / CNRPark: split by capture date so near-identical frames from the
    same day never land in both train and val.
  * ACPDS: uses the dataset's own train / valid / test split (different lots),
    and the train part is repeated so the small, diverse set is not drowned
    out by the thousands of fixed-camera frames.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import tarfile
import zipfile
from collections import Counter, defaultdict
from math import ceil, floor
from pathlib import Path, PurePosixPath

from PIL import Image, ImageOps
from shapely.geometry import Polygon, box

MAX_SIDE = 1600  # downscale big photos; training runs at <=1024 anyway


def save_image(image: Image.Image, target: Path) -> tuple[int, int]:
    image = image.convert("RGB")
    scale = MAX_SIDE / max(image.size)
    if scale < 1:
        image = image.resize((round(image.width * scale), round(image.height * scale)), Image.LANCZOS)
    image.save(target, quality=92)
    return image.size


def clip_polygons(spots, bounds):
    """Yield (class, [(x, y), ...]) in crop coordinates (pixels)."""
    left, top, right, bottom = bounds
    clip = box(left, top, right, bottom)
    for category, coords in spots:
        poly = Polygon(list(zip(coords[::2], coords[1::2])))
        if not poly.is_valid:
            poly = poly.buffer(0)
        poly = poly.intersection(clip)
        if poly.is_empty or poly.area <= 1:
            continue
        if poly.geom_type == "MultiPolygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if poly.geom_type != "Polygon":
            continue
        yield category, [(x - left, y - top) for x, y in list(poly.exterior.coords)[:-1]]


def write_label(path: Path, polygons, width: float, height: float, sx=1.0, sy=1.0):
    lines = []
    for category, points in polygons:
        pts = " ".join(
            f"{min(max(x * sx / width, 0), 1):.6f} {min(max(y * sy / height, 0), 1):.6f}"
            for x, y in points
        )
        lines.append(f"{category} {pts}")
    path.write_text("\n".join(lines) + "\n")
    return Counter(c for c, _ in polygons)


# --------------------------------------------------------------------------- MetaPKLot
def load_metapklot(meta_root: Path):
    """Return {(dataset, camera): [(photo_path, record, spots)]} for photos present on disk."""
    groups = defaultdict(list)
    ann_root = meta_root / "annotations" / "original" / "spots"
    image_roots = {"PKLot": meta_root / "PKLot", "CNRPark-EXT": meta_root / "CNRPark-EXT"}
    for dataset, image_root in image_roots.items():
        for archive in sorted((ann_root / dataset).glob("*_spots.tar.xz")):
            with tarfile.open(archive, "r:xz") as tar:
                member = next(m for m in tar.getmembers() if m.name.endswith(".json"))
                data = json.load(tar.extractfile(member))
            by_image = defaultdict(list)
            for spot in data["annotations"]:
                seg = spot.get("segmentation")
                if spot["category_id"] in (0, 1) and seg and len(seg[0]) >= 6:
                    by_image[spot["image_id"]].append((spot["category_id"], [float(v) for v in seg[0]]))
            camera = archive.name.replace("_spots.tar.xz", "")
            for record in data["images"]:
                photo = find_photo(image_root, record["file_name"])
                if photo and by_image.get(record["id"]):
                    groups[(dataset, camera)].append((photo, record, by_image[record["id"]]))
    return groups


_photo_index: dict[Path, dict[str, Path]] = {}


def find_photo(image_root: Path, file_name: str) -> Path | None:
    """Annotation paths and on-disk paths differ in case/prefix; match on the tail."""
    if image_root not in _photo_index:
        _photo_index[image_root] = {
            "/".join(p.relative_to(image_root).parts[-3:]).lower(): p for p in image_root.rglob("*.jpg")
        }
    tail = "/".join(PurePosixPath(file_name).parts[-3:]).lower()
    return _photo_index[image_root].get(tail)


def capture_date(photo: Path) -> str:
    return photo.stem.split("_", 1)[0]


# --------------------------------------------------------------------------- ACPDS
def load_acpds(zip_path: Path, extract_to: Path):
    if not (extract_to / "annotations.json").exists():
        with zipfile.ZipFile(zip_path) as z:
            z.extractall(extract_to)  # zip has annotations.json + images/ at its root
    return json.loads((extract_to / "annotations.json").read_text()), extract_to


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[2] / "parking_data")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-per-camera", type=int, default=700)
    ap.add_argument("--acpds-repeat", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    out = args.out or args.data_root / "yolo_mix"
    rng = random.Random(args.seed)

    if out.exists():
        shutil.rmtree(out)
    for split in ("train", "val", "test"):
        (out / "images" / split).mkdir(parents=True)
        (out / "labels" / split).mkdir(parents=True)
    stats = defaultdict(Counter)

    # ---- PKLot + CNRPark-EXT -------------------------------------------------
    groups = load_metapklot(args.data_root / "meta")
    for (dataset, camera), rows in sorted(groups.items()):
        dates = sorted({capture_date(p) for p, _, _ in rows})
        rng.shuffle(dates)
        n_val = max(1, round(len(dates) * args.val_frac)) if len(dates) > 1 else 0
        val_dates = set(dates[:n_val])
        rng.shuffle(rows)
        per_split = Counter()
        quota = {"train": args.max_per_camera, "val": max(30, int(args.max_per_camera * args.val_frac))}
        for photo, record, spots in rows:
            split = "val" if capture_date(photo) in val_dates else "train"
            if per_split[split] >= quota[split]:
                continue
            with Image.open(photo) as im:
                im = ImageOps.exif_transpose(im)
                region = record.get("annotationsRectangle")
                if region and all(isinstance(v, (int, float)) for v in region):
                    x, y, w, h = map(float, region)
                    bounds = (max(0, floor(x)), max(0, floor(y)), min(im.width, ceil(x + w)), min(im.height, ceil(y + h)))
                else:
                    bounds = (0, 0, im.width, im.height)
                polys = list(clip_polygons(spots, bounds))
                if not polys:
                    continue
                crop = im.crop(bounds)
                stem = f"{dataset}__{camera}__{photo.stem}"
                save_image(crop, out / "images" / split / f"{stem}.jpg")
            cw, ch = bounds[2] - bounds[0], bounds[3] - bounds[1]
            stats[split] += write_label(out / "labels" / split / f"{stem}.txt", polys, cw, ch)
            stats[f"{split}_photos"][dataset] += 1
            per_split[split] += 1
        print(f"{dataset}/{camera}: {dict(per_split)}")

    # ---- ACPDS -------------------------------------------------------------
    ann, acpds_dir = load_acpds(args.data_root / "acpds/rois_gopro.zip", args.data_root / "acpds/rois_gopro")
    split_map = {"train": "train", "valid": "val", "test": "test"}
    for src_split, split in split_map.items():
        block = ann[src_split]
        for fname, rois, occ in zip(block["file_names"], block["rois_list"], block["occupancy_list"]):
            with Image.open(acpds_dir / "images" / fname) as im:
                im = ImageOps.exif_transpose(im)
                w, h = im.size
                stem = f"ACPDS__{Path(fname).stem}"
                save_image(im, out / "images" / split / f"{stem}.jpg")
            # rois are normalised quads [[x, y] * 4]
            polys = [(int(bool(o)), [(x * w, y * h) for x, y in roi]) for roi, o in zip(rois, occ)]
            counts = write_label(out / "labels" / split / f"{stem}.txt", polys, w, h)
            stats[split] += counts
            stats[f"{split}_photos"]["ACPDS"] += 1
            if split == "train":
                for k in range(1, args.acpds_repeat):
                    for kind, ext in (("images", ".jpg"), ("labels", ".txt")):
                        src = out / kind / split / f"{stem}{ext}"
                        (out / kind / split / f"{stem}__r{k}{ext}").symlink_to(src.name)

    (out / "data.yaml").write_text(
        f"path: {out}\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: free\n  1: occupied\n"
    )
    for split in ("train", "val", "test"):
        print(split, "photos", dict(stats[f"{split}_photos"]), "spots", dict(stats[split]))
    print("ACPDS train repeated x", args.acpds_repeat)
    print("data.yaml ->", out / "data.yaml")


if __name__ == "__main__":
    main()
