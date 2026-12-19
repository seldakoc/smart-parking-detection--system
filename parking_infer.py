"""Parking-space inference shared by the Flask app and the evaluation script.

Two improvements over a single `model.predict` call:

* EXIF orientation is applied, so phone photos are analysed upright.
* Optional tiled inference: large photos (e.g. 2000 px phone shots taken from a
  building) are also analysed in overlapping tiles at full resolution, then the
  tile detections are merged with the whole-image detections. Distant spaces
  that shrink to a few pixels when the whole photo is resized are found this way.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.ops import nms

IMAGE_SIZE = 960
CONFIDENCE = 0.40  # chosen on the ACPDS validation photos
MAX_DETECTIONS = 300
NMS_IOU = 0.5
TILE_OVERLAP = 0.25
COLORS = {0: (31, 180, 90), 1: (220, 55, 55)}


@dataclass
class Detection:
    class_id: int
    confidence: float
    box: tuple[float, float, float, float]
    polygon: np.ndarray  # (N, 2) in full-image pixels


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def upright(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image)


def _predict(model, image: Image.Image, offset=(0, 0), device=None) -> list[Detection]:
    result = model.predict(
        source=image, imgsz=IMAGE_SIZE, conf=CONFIDENCE, max_det=MAX_DETECTIONS,
        device=device, verbose=False, retina_masks=True,
    )[0]
    if result.masks is None or not len(result.boxes):
        return []
    ox, oy = offset
    detections = []
    for cls, conf, xyxy, poly in zip(
        result.boxes.cls.tolist(), result.boxes.conf.tolist(), result.boxes.xyxy.tolist(), result.masks.xy
    ):
        if len(poly) < 3:
            continue
        x1, y1, x2, y2 = xyxy
        detections.append(
            Detection(int(cls), float(conf), (x1 + ox, y1 + oy, x2 + ox, y2 + oy), poly + np.array([ox, oy]))
        )
    return detections


def _tiles(width: int, height: int, tile: int):
    step = int(tile * (1 - TILE_OVERLAP))
    xs = list(range(0, max(width - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(height - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < width:
        xs.append(width - tile)
    if ys[-1] + tile < height:
        ys.append(height - tile)
    for y in ys:
        for x in xs:
            yield x, y, min(x + tile, width), min(y + tile, height)


def _touches_inner_edge(det: Detection, bounds, full_size, margin=4) -> bool:
    """True if a tile detection is cut by a tile border that is not the photo border."""
    x1, y1, x2, y2 = det.box
    left, top, right, bottom = bounds
    width, height = full_size
    return (
        (left > 0 and x1 <= left + margin)
        or (top > 0 and y1 <= top + margin)
        or (right < width and x2 >= right - margin)
        or (bottom < height and y2 >= bottom - margin)
    )


def detect(model, image: Image.Image, tiled: bool = True, device=None) -> list[Detection]:
    image = image.convert("RGB")
    detections = _predict(model, image, device=device)
    width, height = image.size
    if tiled and max(width, height) > IMAGE_SIZE * 1.25:
        # Tiles about half the long side: each spot is seen at ~2x the resolution.
        tile = max(IMAGE_SIZE, int(max(width, height) / 2))
        for bounds in _tiles(width, height, tile):
            part = image.crop(bounds)
            for det in _predict(model, part, offset=bounds[:2], device=device):
                if not _touches_inner_edge(det, bounds, (width, height)):
                    detections.append(det)
    if not detections:
        return []
    boxes = torch.tensor([d.box for d in detections], dtype=torch.float32)
    scores = torch.tensor([d.confidence for d in detections], dtype=torch.float32)
    keep = nms(boxes, scores, NMS_IOU).tolist()  # class-agnostic: one label per spot
    return [detections[i] for i in keep][:MAX_DETECTIONS]


def count(detections: list[Detection]) -> Counter:
    return Counter(d.class_id for d in detections)


def render(photo: Image.Image, detections: list[Detection]) -> Image.Image:
    photo = photo.convert("RGBA")
    overlay = Image.new("RGBA", photo.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    line = max(2, round(max(photo.size) / 700))
    for det in detections:
        color = COLORS.get(det.class_id)
        if color is None:
            continue
        points = [tuple(map(float, p)) for p in det.polygon]
        draw.polygon(points, fill=(*color, 72), outline=(*color, 255), width=line)
    return Image.alpha_composite(photo, overlay).convert("RGB")
