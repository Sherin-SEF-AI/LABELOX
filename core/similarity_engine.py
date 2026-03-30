"""
LABELOX — Image similarity engine using CLIP embeddings + FAISS index.

Suggests labels based on visually similar annotated frames.
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
from loguru import logger

from core.models import Annotation, ImageRecord


# ─── Embedding computation ────────────────────────────────


def compute_image_embedding(
    image_path: str,
    model=None,
    processor=None,
) -> np.ndarray:
    """
    Extract feature vector for an image using CLIP.
    Returns a normalized 512-d float32 array.
    """
    import torch
    from PIL import Image

    if model is None or processor is None:
        from core.classifier import load_classifier_model
        model, processor = load_classifier_model()

    image = Image.open(image_path).convert("RGB")
    inputs = processor(images=image, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output = model.get_image_features(**inputs)
        features = output.pooler_output if hasattr(output, "pooler_output") else output
        features = features / features.norm(dim=-1, keepdim=True)

    return features.cpu().numpy().flatten().astype(np.float32)


def compute_embeddings_batch(
    image_paths: list[str],
    model=None,
    processor=None,
    batch_size: int = 32,
    progress_callback=None,
) -> dict[str, np.ndarray]:
    """Batch compute embeddings. Returns {image_path: embedding}."""
    import torch
    from PIL import Image

    if model is None or processor is None:
        from core.classifier import load_classifier_model
        model, processor = load_classifier_model()

    results: dict[str, np.ndarray] = {}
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
            except Exception:
                continue

        if not images:
            continue

        inputs = processor(images=images, return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            output = model.get_image_features(**inputs)
            features = output.pooler_output if hasattr(output, "pooler_output") else output
            features = features / features.norm(dim=-1, keepdim=True)

        embeddings = features.cpu().numpy().astype(np.float32)
        for i, path in enumerate(valid_paths):
            results[path] = embeddings[i]

        if progress_callback:
            progress_callback(min(start + len(batch_paths), total), total)

    return results


# ─── Index building ───────────────────────────────────────


class EmbeddingIndex:
    """Nearest-neighbor index wrapping FAISS or sklearn fallback."""

    def __init__(self):
        self._index = None
        self._image_ids: list[str] = []
        self._use_faiss = False

    @property
    def size(self) -> int:
        return len(self._image_ids)

    def build(
        self,
        image_ids: list[str],
        embeddings: np.ndarray,
    ) -> None:
        """
        Build index from embeddings matrix (N x D).
        Uses FAISS if available, otherwise sklearn NearestNeighbors.
        """
        self._image_ids = list(image_ids)
        n, d = embeddings.shape

        try:
            import faiss
            self._index = faiss.IndexFlatIP(d)  # inner product (cosine for normalized vecs)
            self._index.add(embeddings)
            self._use_faiss = True
            logger.debug(f"Built FAISS index with {n} vectors of dim {d}")
        except ImportError:
            from sklearn.neighbors import NearestNeighbors
            self._index = NearestNeighbors(n_neighbors=min(20, n), metric="cosine")
            self._index.fit(embeddings)
            self._use_faiss = False
            logger.debug(f"Built sklearn index with {n} vectors of dim {d}")

    def search(
        self,
        query: np.ndarray,
        top_k: int = 5,
    ) -> list[tuple[str, float]]:
        """
        Find top_k most similar images.
        Returns [(image_id, similarity_score), ...] sorted descending.
        """
        if self._index is None:
            return []

        query = query.reshape(1, -1).astype(np.float32)

        if self._use_faiss:
            scores, indices = self._index.search(query, min(top_k, self.size))
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx >= 0 and idx < len(self._image_ids):
                    results.append((self._image_ids[idx], float(score)))
            return results
        else:
            k = min(top_k, self.size)
            distances, indices = self._index.kneighbors(query, n_neighbors=k)
            results = []
            for dist, idx in zip(distances[0], indices[0]):
                sim = 1.0 - dist  # cosine distance → similarity
                results.append((self._image_ids[idx], float(sim)))
            results.sort(key=lambda x: x[1], reverse=True)
            return results

    def save(self, path: str) -> None:
        """Save index to disk."""
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        data = {
            "image_ids": self._image_ids,
            "use_faiss": self._use_faiss,
        }
        if self._use_faiss:
            import faiss
            faiss_path = path + ".faiss"
            faiss.write_index(self._index, faiss_path)
            data["faiss_path"] = faiss_path
        else:
            data["sklearn_index"] = self._index

        with open(path, "wb") as f:
            pickle.dump(data, f)

    def load(self, path: str) -> None:
        """Load index from disk."""
        with open(path, "rb") as f:
            data = pickle.load(f)

        self._image_ids = data["image_ids"]
        self._use_faiss = data.get("use_faiss", False)

        if self._use_faiss:
            import faiss
            self._index = faiss.read_index(data["faiss_path"])
        else:
            self._index = data.get("sklearn_index")


def build_embedding_index(
    image_records: list[ImageRecord],
    embeddings: dict[str, np.ndarray],
) -> EmbeddingIndex:
    """
    Build a searchable index from image embeddings.
    embeddings: {image_id: embedding_vector}.
    """
    ids = []
    vecs = []
    for img in image_records:
        if img.id in embeddings:
            ids.append(img.id)
            vecs.append(embeddings[img.id])

    if not vecs:
        index = EmbeddingIndex()
        return index

    matrix = np.stack(vecs).astype(np.float32)
    index = EmbeddingIndex()
    index.build(ids, matrix)
    return index


# ─── Similarity search ───────────────────────────────────


def find_similar_images(
    query_image_id: str,
    query_embedding: np.ndarray,
    index: EmbeddingIndex,
    image_records: list[ImageRecord],
    top_k: int = 5,
    only_annotated: bool = True,
) -> list[tuple[ImageRecord, float]]:
    """
    Find top_k most similar images to query.
    Returns [(image_record, similarity_score), ...].
    """
    # Get more results than needed to filter
    search_k = top_k * 3 if only_annotated else top_k + 1
    raw_results = index.search(query_embedding, search_k)

    # Build lookup
    img_map = {img.id: img for img in image_records}

    results = []
    for img_id, score in raw_results:
        if img_id == query_image_id:
            continue  # skip self
        img = img_map.get(img_id)
        if img is None:
            continue
        if only_annotated and not img.annotations:
            continue
        results.append((img, score))
        if len(results) >= top_k:
            break

    return results


def suggest_labels_from_similar(
    similar_images: list[tuple[ImageRecord, float]],
    min_similarity: float = 0.8,
) -> list[Annotation]:
    """
    Aggregate annotations from similar images.
    Weight by similarity score.
    High similarity (>0.95): directly copy annotations.
    Medium similarity (0.8-0.95): return as suggestions.
    """
    suggestions: list[Annotation] = []
    seen_labels = set()

    for img, score in similar_images:
        if score < min_similarity:
            continue

        for ann in img.annotations:
            # Avoid duplicate class suggestions
            key = (ann.label_name, ann.annotation_type)
            if key in seen_labels and score < 0.95:
                continue
            seen_labels.add(key)

            import uuid
            from datetime import datetime, timezone

            new_ann = ann.model_copy(deep=True)
            new_ann.id = str(uuid.uuid4())
            new_ann.image_id = ""  # to be set by caller
            new_ann.is_auto = True
            new_ann.confidence = score
            new_ann.created_by = "similarity"
            new_ann.created_at = datetime.now(timezone.utc)
            new_ann.updated_at = datetime.now(timezone.utc)
            suggestions.append(new_ann)

    return suggestions
