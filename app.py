from __future__ import annotations

import base64
import io
import os
import threading
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

import parking_infer


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "STDbest.pt"
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
ALLOWED_IMAGE_FORMATS = {"JPEG", "PNG", "WEBP"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_BYTES

if not MODEL_PATH.is_file():
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")

# Load the trained model once when the Flask process starts.
model = YOLO(str(MODEL_PATH))
device = parking_infer.best_device()
# The model is shared between request threads; run one analysis at a time.
model_lock = threading.Lock()


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/analyze")
def analyze_photo():
    uploaded = request.files.get("photo")
    if uploaded is None or not uploaded.filename:
        return error_response("Please choose a photo to analyze.", 400)

    extension = Path(uploaded.filename).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        return error_response("Please upload a JPG, PNG, or WebP image.", 400)

    image_bytes = uploaded.read()
    if not image_bytes:
        return error_response("The uploaded photo is empty.", 400)

    try:
        with Image.open(io.BytesIO(image_bytes)) as source:
            if source.format not in ALLOWED_IMAGE_FORMATS:
                return error_response("Please upload a JPG, PNG, or WebP image.", 400)
            source.verify()
        with Image.open(io.BytesIO(image_bytes)) as source:
            # Phone photos store their rotation in EXIF; analyse them upright.
            photo = parking_infer.upright(source).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError):
        return error_response("The selected file is not a readable image.", 400)

    # "Detailed analysis" also scans the photo in overlapping full-resolution tiles.
    tiled = request.form.get("detailed", "1") != "0"
    try:
        with model_lock:
            detections = parking_infer.detect(model, photo, tiled=tiled, device=device)
        counts = parking_infer.count(detections)
        rendered = parking_infer.render(photo, detections)
    except Exception:
        app.logger.exception("Photo analysis failed")
        return error_response("The photo could not be analyzed. Please try another image.", 500)

    output = io.BytesIO()
    rendered.save(output, format="PNG")
    encoded = base64.b64encode(output.getvalue()).decode("ascii")

    return jsonify(
        {
            "free": counts[0],
            "occupied": counts[1],
            "total": counts[0] + counts[1],
            "image": f"data:image/png;base64,{encoded}",
        }
    )


def error_response(message: str, status: int):
    return jsonify({"error": message}), status


@app.errorhandler(413)
def upload_too_large(_error):
    return error_response("The photo is too large. The maximum upload size is 20 MB.", 413)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
