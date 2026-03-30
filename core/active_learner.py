"""
LABELOX -- Active Learning priority scoring.

Ranks unannotated images by informativeness:
  - Detection uncertainty (YOLO confidence)
  - Threshold-straddling detections
  - Novelty from CLIP embedding distance to annotated images
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np
from loguru import logger


def compute_priority_scores(
    project_id: str,
    db_session,
    yolo_model_path: str = "yolov8n.pt",
    embedding_index=None,
    embeddings: dict | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[tuple[str, float, dict]]:
    """
    Compute annotation priority for all unannotated/in-progress images.

    Returns [(image_id, priority_score, breakdown), ...] sorted descending.

    Scoring signals (weighted):
      1. Detection uncertainty (50%): 1.0 - max_confidence across YOLO detections
      2. Threshold-straddling (30%): fraction of detections with conf in [0.3, 0.7]
      3. Novelty (20%): avg cosine distance from 5 nearest annotated images

    Higher score = more informative = should annotate first.
    """
    from core.database import ImageDB
    from core.models import ImageStatus

    images = db_session.query(ImageDB).filter_by(project_id=project_id).filter(
        ImageDB.status.in_([ImageStatus.UNLABELED.value, ImageStatus.IN_PROGRESS.value])
    ).all()

    if not images:
        return []

    # Load YOLO model
    try:
        from ultralytics import YOLO
        model = YOLO(yolo_model_path)
    except Exception as e:
        logger.warning(f"Could not load YOLO for active learning: {e}")
        model = None

    # Get annotated image IDs for novelty scoring
    annotated_ids = set()
    if embedding_index and embeddings:
        annotated_images = db_session.query(ImageDB.id).filter_by(project_id=project_id).filter(
            ImageDB.status.in_([ImageStatus.ANNOTATED.value, ImageStatus.REVIEWED.value])
        ).all()
        annotated_ids = {row[0] for row in annotated_images}

    total = len(images)
    results: list[tuple[str, float, dict]] = []

    for idx, img in enumerate(images):
        if progress_callback:
            progress_callback(idx + 1, total)

        uncertainty = 1.0
        straddling = 0.0
        novelty = 0.5  # default if no embeddings

        # Signal 1 & 2: YOLO detection uncertainty
        if model is not None:
            try:
                detections = model(img.file_path, verbose=False, conf=0.1)
                if detections and detections[0].boxes and len(detections[0].boxes) > 0:
                    confs = detections[0].boxes.conf.cpu().numpy()
                    max_conf = float(confs.max())
                    uncertainty = 1.0 - max_conf

                    # Straddling: detections with confidence in [0.3, 0.7]
                    straddling_count = sum(1 for c in confs if 0.3 <= c <= 0.7)
                    straddling = straddling_count / len(confs)
                else:
                    # No detections = very uncertain
                    uncertainty = 1.0
                    straddling = 0.0
            except Exception:
                pass

        # Signal 3: Novelty from CLIP embeddings
        if embedding_index and embeddings and annotated_ids:
            emb = embeddings.get(img.id)
            if emb is not None:
                try:
                    neighbors = embedding_index.search(emb, top_k=5)
                    annotated_sims = [s for nid, s in neighbors if nid in annotated_ids]
                    if annotated_sims:
                        avg_sim = sum(annotated_sims) / len(annotated_sims)
                        novelty = 1.0 - avg_sim  # high distance = high novelty
                    else:
                        novelty = 1.0  # no annotated neighbors = very novel
                except Exception:
                    pass

        # Weighted combination
        score = 0.50 * uncertainty + 0.30 * straddling + 0.20 * novelty
        score = max(0.0, min(1.0, score))

        breakdown = {
            "uncertainty": round(uncertainty, 3),
            "straddling": round(straddling, 3),
            "novelty": round(novelty, 3),
        }
        results.append((img.id, score, breakdown))

    # Sort by priority descending
    results.sort(key=lambda x: x[1], reverse=True)

    logger.info(f"Active learning: scored {len(results)} images, top score={results[0][1]:.3f}" if results else "No images to score")
    return results
