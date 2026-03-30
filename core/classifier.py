"""
LABELOX — CLIP-based zero-shot scene classification.

No training required — uses text-image similarity from CLIP.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from loguru import logger

# ─── Scene classes ────────────────────────────────────────

SCENE_CLASSES = [
    "urban_road",
    "highway",
    "residential_street",
    "rural_road",
    "unpaved_track",
    "intersection",
    "parking_area",
    "indoor",
    "construction_zone",
    "waterlogged_road",
    "speed_bump_zone",
]

# Natural language descriptions for zero-shot classification
_SCENE_PROMPTS = {
    "urban_road": "a photo of a busy urban road with buildings and traffic",
    "highway": "a photo of a highway or expressway with fast-moving vehicles",
    "residential_street": "a photo of a quiet residential neighborhood street",
    "rural_road": "a photo of a rural country road with farmland or fields",
    "unpaved_track": "a photo of a dirt road or unpaved muddy track",
    "intersection": "a photo of a road intersection or junction with traffic signals",
    "parking_area": "a photo of a parking lot or parking area with parked cars",
    "indoor": "a photo of an indoor space or garage",
    "construction_zone": "a photo of a road construction zone with barriers and equipment",
    "waterlogged_road": "a photo of a flooded or waterlogged road with standing water",
    "speed_bump_zone": "a photo of a road with speed bumps or speed breakers",
}

# ─── Global cache ─────────────────────────────────────────

_clip_model = None
_clip_processor = None
_text_features = None  # precomputed text embeddings


def _get_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ─── Model loading ────────────────────────────────────────


def load_classifier_model(device: str = "auto") -> tuple:
    """
    Load CLIP model for zero-shot classification.
    Precomputes text embeddings for all scene classes.
    Returns (model, processor).
    """
    global _clip_model, _clip_processor, _text_features

    if _clip_model is not None:
        return _clip_model, _clip_processor

    import torch
    from transformers import CLIPModel, CLIPProcessor

    model_name = "openai/clip-vit-base-patch32"
    resolved_device = _get_device(device)

    logger.info(f"Loading CLIP model: {model_name} on {resolved_device}")

    _clip_processor = CLIPProcessor.from_pretrained(model_name)
    _clip_model = CLIPModel.from_pretrained(model_name)
    _clip_model.to(resolved_device)
    _clip_model.eval()

    # Precompute text embeddings for scene prompts
    texts = [_SCENE_PROMPTS[cls] for cls in SCENE_CLASSES]
    text_inputs = _clip_processor(text=texts, return_tensors="pt", padding=True).to(resolved_device)
    with torch.no_grad():
        _tf_out = _clip_model.get_text_features(**text_inputs)
        _text_features = _tf_out.pooler_output if hasattr(_tf_out, "pooler_output") else _tf_out
        _text_features = _text_features / _text_features.norm(dim=-1, keepdim=True)

    logger.info("CLIP model loaded with scene class embeddings")
    return _clip_model, _clip_processor


def unload_classifier_model() -> None:
    """Release cached model."""
    global _clip_model, _clip_processor, _text_features
    _clip_model = None
    _clip_processor = None
    _text_features = None


# ─── Classification ───────────────────────────────────────


def classify_scene(
    image_path: str,
    model=None,
    processor=None,
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """
    Classify a single image into scene categories.
    Returns top_k (scene_class, confidence) pairs, sorted by confidence.
    """
    import torch
    from PIL import Image

    if model is None or processor is None:
        model, processor = load_classifier_model()

    global _text_features
    if _text_features is None:
        load_classifier_model()

    image = Image.open(image_path).convert("RGB")
    image_inputs = processor(images=image, return_tensors="pt").to(model.device)

    with torch.no_grad():
        _if_out = model.get_image_features(**image_inputs)
        image_features = _if_out.pooler_output if hasattr(_if_out, "pooler_output") else _if_out
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)

    # Cosine similarity
    similarities = (image_features @ _text_features.T).squeeze(0)
    probs = similarities.softmax(dim=0).cpu().numpy()

    # Sort by score
    indexed = [(SCENE_CLASSES[i], float(probs[i])) for i in range(len(SCENE_CLASSES))]
    indexed.sort(key=lambda x: x[1], reverse=True)

    return indexed[:top_k]


def classify_batch(
    image_paths: list[str],
    model=None,
    processor=None,
    batch_size: int = 32,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, str]:
    """
    Batch classification.
    Returns {image_path: top-1 scene_class}.
    """
    import torch
    from PIL import Image

    if model is None or processor is None:
        model, processor = load_classifier_model()

    global _text_features
    results: dict[str, str] = {}
    total = len(image_paths)

    for start in range(0, total, batch_size):
        batch_paths = image_paths[start : start + batch_size]
        images = []
        valid_paths = []

        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB")
                images.append(img)
                valid_paths.append(p)
            except Exception as e:
                logger.warning(f"Cannot open {p}: {e}")
                results[p] = "unknown"

        if not images:
            continue

        image_inputs = processor(images=images, return_tensors="pt", padding=True).to(model.device)

        with torch.no_grad():
            _if_out = model.get_image_features(**image_inputs)
            image_features = _if_out.pooler_output if hasattr(_if_out, "pooler_output") else _if_out
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)

        similarities = image_features @ _text_features.T
        probs = similarities.softmax(dim=-1).cpu().numpy()

        for i, path in enumerate(valid_paths):
            best_idx = int(np.argmax(probs[i]))
            results[path] = SCENE_CLASSES[best_idx]

        if progress_callback:
            done = min(start + len(batch_paths), total)
            progress_callback(done, total)

    return results
