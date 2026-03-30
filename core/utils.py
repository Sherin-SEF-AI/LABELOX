"""
LABELOX — Shared utilities for image processing and geometry.

Pure functions, no DB or UI dependencies.
"""

from __future__ import annotations

import hashlib
import os
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ExifTags
from loguru import logger

from core.models import BBoxAnnotation


# ─── Supported formats ────────────────────────────────────

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"}


def is_supported_image(path: str) -> bool:
    """Check if file extension is a supported image format."""
    return Path(path).suffix.lower() in SUPPORTED_EXTENSIONS


# ─── Image loading ────────────────────────────────────────


def load_image(path: str) -> Image.Image:
    """
    Load and validate an image file.
    Raises ValueError if file is unreadable or corrupted.
    """
    path = str(path)
    if not os.path.isfile(path):
        raise ValueError(f"File not found: {path}")
    if not is_supported_image(path):
        raise ValueError(f"Unsupported format: {Path(path).suffix}")
    try:
        img = Image.open(path)
        img.verify()  # check for corruption
        img = Image.open(path)  # re-open after verify (verify closes the file)
        img.load()  # force full decode
        return img
    except Exception as e:
        raise ValueError(f"Cannot load image {path}: {e}")


def get_image_dimensions(path: str) -> tuple[int, int]:
    """Return (width, height) without fully loading the image."""
    with Image.open(path) as img:
        return img.size


def get_file_size(path: str) -> int:
    """Return file size in bytes."""
    return os.path.getsize(path)


# ─── Thumbnails ───────────────────────────────────────────


def generate_thumbnail(
    image_path: str,
    output_path: str,
    size: tuple[int, int] = (160, 90),
) -> str:
    """
    Generate a thumbnail and save to output_path.
    Returns the output path.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with Image.open(image_path) as img:
        img.thumbnail(size, Image.LANCZOS)
        img.save(output_path, "JPEG", quality=85)
    return output_path


# ─── Blur detection ───────────────────────────────────────


def compute_blur_score(image_path: str) -> float:
    """
    Compute blur score using Laplacian variance.
    Higher value = sharper image. Typical ranges:
    - < 50: very blurry
    - 50-200: acceptable
    - > 200: sharp
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"Cannot read image for blur detection: {image_path}")
    laplacian = cv2.Laplacian(img, cv2.CV_64F)
    return float(laplacian.var())


# ─── File hashing ─────────────────────────────────────────


def compute_md5(file_path: str, chunk_size: int = 8192) -> str:
    """Compute MD5 hash of a file for deduplication."""
    h = hashlib.md5()
    with open(file_path, "rb") as f:
        while chunk := f.read(chunk_size):
            h.update(chunk)
    return h.hexdigest()


# ─── EXIF extraction ─────────────────────────────────────


def extract_exif(image_path: str) -> dict:
    """
    Extract EXIF metadata from an image.
    Returns a flat dict of string keys/values. Empty dict if no EXIF.
    """
    try:
        with Image.open(image_path) as img:
            exif_data = img.getexif()
            if not exif_data:
                return {}
            result = {}
            for tag_id, value in exif_data.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                # Convert non-serializable types to string
                if isinstance(value, bytes):
                    continue  # skip raw bytes
                result[tag_name] = str(value)
            return result
    except Exception:
        return {}


# ─── Bbox normalization ──────────────────────────────────


def normalize_bbox(
    x: float, y: float, w: float, h: float,
    img_w: int, img_h: int,
) -> tuple[float, float, float, float]:
    """Convert pixel bbox (x, y, w, h) to normalized 0-1 coordinates."""
    return (x / img_w, y / img_h, w / img_w, h / img_h)


def denormalize_bbox(
    x: float, y: float, w: float, h: float,
    img_w: int, img_h: int,
) -> tuple[float, float, float, float]:
    """Convert normalized 0-1 bbox to pixel coordinates."""
    return (x * img_w, y * img_h, w * img_w, h * img_h)


def bbox_to_center(
    x: float, y: float, w: float, h: float,
) -> tuple[float, float, float, float]:
    """Convert top-left (x, y, w, h) to center (cx, cy, w, h) — YOLO format."""
    return (x + w / 2, y + h / 2, w, h)


def center_to_bbox(
    cx: float, cy: float, w: float, h: float,
) -> tuple[float, float, float, float]:
    """Convert center (cx, cy, w, h) to top-left (x, y, w, h)."""
    return (cx - w / 2, cy - h / 2, w, h)


# ─── IoU computation ─────────────────────────────────────


def compute_iou(a: BBoxAnnotation, b: BBoxAnnotation) -> float:
    """
    Intersection over Union for two normalized bounding boxes.
    Both use top-left (x, y, width, height) format.
    """
    # Compute intersection
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x + a.width, b.x + b.width)
    y2 = min(a.y + a.height, b.y + b.height)

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection == 0.0:
        return 0.0

    area_a = a.width * a.height
    area_b = b.width * b.height
    union = area_a + area_b - intersection

    if union == 0.0:
        return 0.0
    return intersection / union


def compute_iou_raw(
    ax: float, ay: float, aw: float, ah: float,
    bx: float, by: float, bw: float, bh: float,
) -> float:
    """IoU from raw floats (top-left x, y, w, h)."""
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if intersection == 0.0:
        return 0.0

    union = aw * ah + bw * bh - intersection
    if union == 0.0:
        return 0.0
    return intersection / union


# ─── Polygon / mask helpers ───────────────────────────────


def polygon_area(points: list[tuple[float, float]]) -> float:
    """Shoelace formula for polygon area (normalized coordinates)."""
    n = len(points)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += points[i][0] * points[j][1]
        area -= points[j][0] * points[i][1]
    return abs(area) / 2.0


def clip_bbox_to_image(
    x: float, y: float, w: float, h: float,
) -> tuple[float, float, float, float]:
    """Clip a normalized bbox to [0, 1] bounds."""
    x1 = max(0.0, min(1.0, x))
    y1 = max(0.0, min(1.0, y))
    x2 = max(0.0, min(1.0, x + w))
    y2 = max(0.0, min(1.0, y + h))
    return (x1, y1, x2 - x1, y2 - y1)


# ─── Timezone-aware UTC helper ────────────────────────────


def utcnow() -> datetime:
    """Return timezone-aware UTC datetime (replaces deprecated datetime.utcnow())."""
    return datetime.now(timezone.utc)
