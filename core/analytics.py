"""
LABELOX — Object counting, spatial density heatmap, and class co-occurrence.
"""

from __future__ import annotations

from typing import Optional, Callable

import numpy as np
from loguru import logger


def compute_spatial_density(
    project_id: str,
    db_session,
    grid_size: int = 20,
    class_filter: list[str] | None = None,
) -> dict:
    """
    Compute a 2D density heatmap of annotation center-points.

    Returns {
        "heatmap": np.ndarray (grid_size x grid_size),
        "per_class_heatmaps": {class_name: np.ndarray},
        "total_objects": int,
        "per_image_counts": {image_id: {class_name: int}},
        "class_totals": {class_name: int},
    }
    """
    from core.database import AnnotationDB, ImageDB
    import json

    query = db_session.query(AnnotationDB).join(
        ImageDB, AnnotationDB.image_id == ImageDB.id
    ).filter(ImageDB.project_id == project_id)

    if class_filter:
        query = query.filter(AnnotationDB.label_name.in_(class_filter))

    annotations = query.all()

    heatmap = np.zeros((grid_size, grid_size), dtype=np.float64)
    per_class: dict[str, np.ndarray] = {}
    per_image_counts: dict[str, dict[str, int]] = {}
    class_totals: dict[str, int] = {}
    total = 0

    for ann in annotations:
        if not ann.bbox_json:
            continue

        bbox = json.loads(ann.bbox_json) if isinstance(ann.bbox_json, str) else ann.bbox_json
        x = bbox.get("x", 0)
        y = bbox.get("y", 0)
        w = bbox.get("width", 0)
        h = bbox.get("height", 0)

        # Center point (normalized 0-1)
        cx = x + w / 2.0
        cy = y + h / 2.0

        # Bin into grid
        gx = min(int(cx * grid_size), grid_size - 1)
        gy = min(int(cy * grid_size), grid_size - 1)
        gx = max(0, gx)
        gy = max(0, gy)

        heatmap[gy, gx] += 1
        total += 1

        # Per-class heatmap
        cls = ann.label_name or "unknown"
        if cls not in per_class:
            per_class[cls] = np.zeros((grid_size, grid_size), dtype=np.float64)
        per_class[cls][gy, gx] += 1

        # Per-image counts
        img_id = ann.image_id
        if img_id not in per_image_counts:
            per_image_counts[img_id] = {}
        per_image_counts[img_id][cls] = per_image_counts[img_id].get(cls, 0) + 1

        # Class totals
        class_totals[cls] = class_totals.get(cls, 0) + 1

    # Normalize heatmaps to [0, 1]
    max_val = heatmap.max()
    if max_val > 0:
        heatmap = heatmap / max_val
    for cls in per_class:
        cmax = per_class[cls].max()
        if cmax > 0:
            per_class[cls] = per_class[cls] / cmax

    return {
        "heatmap": heatmap,
        "per_class_heatmaps": per_class,
        "total_objects": total,
        "per_image_counts": per_image_counts,
        "class_totals": class_totals,
    }


def compute_class_cooccurrence(
    project_id: str,
    db_session,
) -> dict:
    """
    Compute class co-occurrence matrix.

    Returns {
        "matrix": np.ndarray (C x C),
        "class_names": list[str],
    }
    """
    from core.database import AnnotationDB, ImageDB

    annotations = db_session.query(
        AnnotationDB.image_id, AnnotationDB.label_name
    ).join(
        ImageDB, AnnotationDB.image_id == ImageDB.id
    ).filter(
        ImageDB.project_id == project_id
    ).all()

    # Group classes by image
    image_classes: dict[str, set[str]] = {}
    all_classes: set[str] = set()
    for image_id, label_name in annotations:
        cls = label_name or "unknown"
        all_classes.add(cls)
        if image_id not in image_classes:
            image_classes[image_id] = set()
        image_classes[image_id].add(cls)

    class_names = sorted(all_classes)
    n = len(class_names)
    cls_idx = {name: i for i, name in enumerate(class_names)}
    matrix = np.zeros((n, n), dtype=np.int32)

    for classes in image_classes.values():
        cls_list = [cls_idx[c] for c in classes if c in cls_idx]
        for i in cls_list:
            matrix[i, i] += 1  # diagonal = image count for this class
            for j in cls_list:
                if i != j:
                    matrix[i, j] += 1

    return {
        "matrix": matrix,
        "class_names": class_names,
    }
