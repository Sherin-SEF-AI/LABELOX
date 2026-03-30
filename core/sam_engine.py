"""
LABELOX — Segment Anything Model (SAM) click-to-mask engine.

Uses HuggingFace transformers SAM implementation.
Models lazy-loaded, embeddings cached per image.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from core.models import MaskAnnotation

# ─── Global cache ─────────────────────────────────────────

_sam_model = None
_sam_processor = None
_sam_model_type: str | None = None
_cached_embedding: dict = {}  # {image_path: embedding}


def _get_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ─── Model loading ────────────────────────────────────────

_MODEL_MAP = {
    "vit_b": "facebook/sam-vit-base",
    "vit_l": "facebook/sam-vit-large",
    "vit_h": "facebook/sam-vit-huge",
}


def load_sam_model(
    model_type: str = "vit_b",
    device: str = "auto",
) -> tuple:
    """
    Load SAM model and processor from HuggingFace.
    Returns (model, processor) tuple. Cached globally.
    """
    global _sam_model, _sam_processor, _sam_model_type

    if _sam_model is not None and _sam_model_type == model_type:
        return _sam_model, _sam_processor

    from transformers import SamModel, SamProcessor

    model_name = _MODEL_MAP.get(model_type, model_type)
    resolved_device = _get_device(device)

    logger.info(f"Loading SAM model: {model_name} on {resolved_device}")

    _sam_processor = SamProcessor.from_pretrained(model_name)
    _sam_model = SamModel.from_pretrained(model_name)
    _sam_model.to(resolved_device)
    _sam_model_type = model_type

    logger.info(f"SAM model loaded: {model_name}")
    return _sam_model, _sam_processor


def unload_sam_model() -> None:
    """Release cached model."""
    global _sam_model, _sam_processor, _sam_model_type, _cached_embedding
    _sam_model = None
    _sam_processor = None
    _sam_model_type = None
    _cached_embedding.clear()


# ─── Image embedding ─────────────────────────────────────


def set_image_for_sam(
    image_path: str,
    model=None,
    processor=None,
) -> None:
    """
    Precompute image embedding for SAM.
    Cached per image_path — avoids recomputing (~1-2s per image).
    """
    global _cached_embedding

    if image_path in _cached_embedding:
        return

    if model is None or processor is None:
        model, processor = load_sam_model()

    import torch
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    inputs = processor(image, return_tensors="pt").to(model.device)

    with torch.no_grad():
        image_embeddings = model.get_image_embeddings(inputs["pixel_values"])

    _cached_embedding[image_path] = {
        "embeddings": image_embeddings,
        "original_sizes": inputs.get("original_sizes"),
        "reshaped_input_sizes": inputs.get("reshaped_input_sizes"),
        "image_size": image.size,  # (w, h)
    }

    logger.debug(f"SAM embedding cached for {Path(image_path).name}")


def _get_cached(image_path: str) -> dict:
    """Get cached embedding, raise if not set."""
    if image_path not in _cached_embedding:
        raise RuntimeError(f"Call set_image_for_sam('{image_path}') first")
    return _cached_embedding[image_path]


# ─── Mask prediction ─────────────────────────────────────


def predict_mask_from_point(
    image_path: str,
    point_x: float,
    point_y: float,
    image_width: int,
    image_height: int,
    point_label: int = 1,
    model=None,
    processor=None,
) -> MaskAnnotation:
    """
    Single click → mask prediction.
    point_x, point_y: normalized 0-1 coordinates.
    point_label: 1=foreground, 0=background.
    Returns best mask (highest IoU score from 3 candidates).
    """
    return predict_mask_from_points(
        image_path=image_path,
        positive_points=[(point_x, point_y)] if point_label == 1 else [],
        negative_points=[(point_x, point_y)] if point_label == 0 else [],
        image_width=image_width,
        image_height=image_height,
        model=model,
        processor=processor,
    )


def predict_mask_from_box(
    image_path: str,
    bbox_x: float,
    bbox_y: float,
    bbox_w: float,
    bbox_h: float,
    image_width: int,
    image_height: int,
    model=None,
    processor=None,
) -> MaskAnnotation:
    """
    Bounding box prompt → precise mask.
    All coordinates normalized 0-1.
    """
    if model is None or processor is None:
        model, processor = load_sam_model()

    import torch
    from PIL import Image

    set_image_for_sam(image_path, model, processor)
    cache = _get_cached(image_path)

    # Convert normalized to pixel bbox [x1, y1, x2, y2]
    x1 = bbox_x * image_width
    y1 = bbox_y * image_height
    x2 = (bbox_x + bbox_w) * image_width
    y2 = (bbox_y + bbox_h) * image_height
    input_boxes = [[[x1, y1, x2, y2]]]

    image = Image.open(image_path).convert("RGB")
    inputs = processor(
        image,
        input_boxes=input_boxes,
        return_tensors="pt",
    ).to(model.device)

    # Replace pixel_values with cached embedding
    inputs.pop("pixel_values", None)

    with torch.no_grad():
        outputs = model(
            image_embeddings=cache["embeddings"],
            input_boxes=inputs.get("input_boxes"),
            original_sizes=cache["original_sizes"],
            reshaped_input_sizes=cache["reshaped_input_sizes"],
        )

    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        cache["original_sizes"].cpu(),
        cache["reshaped_input_sizes"].cpu(),
    )

    scores = outputs.iou_scores[0, 0].cpu().numpy()
    best_idx = int(np.argmax(scores))
    best_mask = masks[0][0, best_idx].numpy().astype(np.uint8)

    return _mask_to_annotation(best_mask, image_height, image_width)


def predict_mask_from_points(
    image_path: str,
    positive_points: list[tuple[float, float]],
    negative_points: list[tuple[float, float]],
    image_width: int,
    image_height: int,
    model=None,
    processor=None,
) -> MaskAnnotation:
    """
    Multi-point prompting.
    positive_points: clicks inside object (normalized 0-1).
    negative_points: clicks outside to exclude.
    """
    if model is None or processor is None:
        model, processor = load_sam_model()

    import torch
    from PIL import Image

    set_image_for_sam(image_path, model, processor)
    cache = _get_cached(image_path)

    # Build point coords and labels
    all_points = []
    all_labels = []
    for px, py in positive_points:
        all_points.append([px * image_width, py * image_height])
        all_labels.append(1)
    for px, py in negative_points:
        all_points.append([px * image_width, py * image_height])
        all_labels.append(0)

    if not all_points:
        raise ValueError("At least one point required")

    input_points = [[all_points]]
    input_labels = [[all_labels]]

    image = Image.open(image_path).convert("RGB")
    inputs = processor(
        image,
        input_points=input_points,
        input_labels=input_labels,
        return_tensors="pt",
    ).to(model.device)

    inputs.pop("pixel_values", None)

    with torch.no_grad():
        outputs = model(
            image_embeddings=cache["embeddings"],
            input_points=inputs.get("input_points"),
            input_labels=inputs.get("input_labels"),
            original_sizes=cache["original_sizes"],
            reshaped_input_sizes=cache["reshaped_input_sizes"],
        )

    masks = processor.image_processor.post_process_masks(
        outputs.pred_masks.cpu(),
        cache["original_sizes"].cpu(),
        cache["reshaped_input_sizes"].cpu(),
    )

    scores = outputs.iou_scores[0, 0].cpu().numpy()
    best_idx = int(np.argmax(scores))
    best_mask = masks[0][0, best_idx].numpy().astype(np.uint8)

    return _mask_to_annotation(best_mask, image_height, image_width)


def refine_mask_with_click(
    image_path: str,
    existing_positive: list[tuple[float, float]],
    existing_negative: list[tuple[float, float]],
    new_point: tuple[float, float],
    is_positive: bool,
    image_width: int,
    image_height: int,
    model=None,
    processor=None,
) -> MaskAnnotation:
    """
    Add one more point to refine existing SAM prediction.
    Re-runs prediction with all accumulated points.
    """
    if is_positive:
        positive = existing_positive + [new_point]
        negative = existing_negative
    else:
        positive = existing_positive
        negative = existing_negative + [new_point]

    return predict_mask_from_points(
        image_path=image_path,
        positive_points=positive,
        negative_points=negative,
        image_width=image_width,
        image_height=image_height,
        model=model,
        processor=processor,
    )


# ─── Smart Polygon Refinement ────────────────────────────


def refine_polygon_with_sam(
    rough_points: list[tuple[float, float]],
    image_path: str,
    image_width: int,
    image_height: int,
    model=None,
    processor=None,
    simplify_epsilon: float = 1.5,
) -> list[tuple[float, float]]:
    """
    Refine a rough user-drawn polygon using SAM.

    1. Compute bounding box from rough polygon points
    2. Run SAM with bbox prompt to get precise mask
    3. Extract contour from mask
    4. Simplify with approxPolyDP
    5. Return refined polygon points (normalized 0-1)

    rough_points: list of (x, y) normalized 0-1
    Returns: list of (x, y) normalized 0-1
    """
    import cv2

    if not rough_points or len(rough_points) < 3:
        return rough_points

    # Compute bbox from rough polygon
    xs = [p[0] for p in rough_points]
    ys = [p[1] for p in rough_points]
    bbox_x = min(xs)
    bbox_y = min(ys)
    bbox_w = max(xs) - bbox_x
    bbox_h = max(ys) - bbox_y

    # Add small padding (2% of bbox size)
    pad_x = bbox_w * 0.02
    pad_y = bbox_h * 0.02
    bbox_x = max(0.0, bbox_x - pad_x)
    bbox_y = max(0.0, bbox_y - pad_y)
    bbox_w = min(1.0 - bbox_x, bbox_w + 2 * pad_x)
    bbox_h = min(1.0 - bbox_y, bbox_h + 2 * pad_y)

    # Get SAM mask from bbox
    mask_ann = predict_mask_from_box(
        image_path=image_path,
        bbox_x=bbox_x,
        bbox_y=bbox_y,
        bbox_w=bbox_w,
        bbox_h=bbox_h,
        image_width=image_width,
        image_height=image_height,
        model=model,
        processor=processor,
    )

    # Decode mask to binary array
    binary_mask = _decode_mask(mask_ann, image_height, image_width)
    if binary_mask is None or binary_mask.sum() == 0:
        logger.warning("SAM returned empty mask, keeping rough polygon")
        return rough_points

    # Find contours
    contours, _ = cv2.findContours(
        binary_mask.astype(np.uint8),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )

    if not contours:
        return rough_points

    # Take the largest contour
    largest = max(contours, key=cv2.contourArea)

    # Simplify with approxPolyDP
    epsilon = simplify_epsilon
    simplified = cv2.approxPolyDP(largest, epsilon, closed=True)

    if len(simplified) < 3:
        return rough_points

    # Convert pixel coords back to normalized 0-1
    refined = []
    for pt in simplified:
        px, py = pt[0]
        refined.append((float(px) / image_width, float(py) / image_height))

    logger.debug(f"Polygon refined: {len(rough_points)} pts → {len(refined)} pts")
    return refined


def _decode_mask(mask_ann: MaskAnnotation, height: int, width: int) -> np.ndarray | None:
    """Decode a MaskAnnotation back to a binary numpy array."""
    try:
        from pycocotools import mask as mask_utils
        rle = mask_ann.rle
        if isinstance(rle.get("counts"), str):
            rle["counts"] = rle["counts"].encode("utf-8")
        return mask_utils.decode(rle).astype(np.uint8)
    except (ImportError, Exception):
        return None


# ─── Helpers ──────────────────────────────────────────────


def _mask_to_annotation(
    binary_mask: np.ndarray,
    height: int,
    width: int,
) -> MaskAnnotation:
    """Convert a binary mask array to MaskAnnotation with RLE encoding."""
    try:
        from pycocotools import mask as mask_utils

        # Ensure correct dtype and layout
        mask_fortran = np.asfortranarray(binary_mask.astype(np.uint8))
        rle = mask_utils.encode(mask_fortran)
        if isinstance(rle["counts"], bytes):
            rle["counts"] = rle["counts"].decode("utf-8")
        rle["size"] = [int(s) for s in rle["size"]]

        return MaskAnnotation(rle=rle)
    except ImportError:
        # Fallback: store raw mask bounds
        ys, xs = np.where(binary_mask > 0)
        if len(xs) == 0:
            return MaskAnnotation(rle={"counts": [], "size": [height, width]})
        return MaskAnnotation(
            rle={
                "counts": [],
                "size": [height, width],
                "bounds": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            }
        )
