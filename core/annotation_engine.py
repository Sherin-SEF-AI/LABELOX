"""
LABELOX — Core annotation logic: save, load, merge, copy, IoU.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

import numpy as np
from loguru import logger
from sqlalchemy.orm import Session

from core.database import AnnotationDB, ImageDB
from core.models import (
    Annotation,
    AnnotationType,
    BBoxAnnotation,
    ImageStatus,
    MaskAnnotation,
    Point,
    PolylineAnnotation,
)
from core.utils import compute_iou


# ─── Save / Load ─────────────────────────────────────────


def save_annotations(
    image_id: str,
    annotations: list[Annotation],
    annotator_name: str,
    db_session: Session,
) -> None:
    """
    Atomic save: delete existing annotations for image,
    bulk insert new ones. Single transaction.
    Update image status to ANNOTATED.
    """
    # Delete existing
    db_session.query(AnnotationDB).filter_by(image_id=image_id).delete()

    # Stamp each annotation
    now = datetime.now(timezone.utc)
    for ann in annotations:
        ann.image_id = image_id
        ann.created_by = annotator_name
        ann.updated_at = now
        db_row = AnnotationDB.from_pydantic(ann)
        db_session.add(db_row)

    # Update image status
    img = db_session.query(ImageDB).filter_by(id=image_id).first()
    if img:
        if annotations:
            img.status = ImageStatus.ANNOTATED.value
        img.updated_at = now

    db_session.commit()
    logger.debug(f"Saved {len(annotations)} annotations for image {image_id}")


def get_annotations(image_id: str, db_session: Session) -> list[Annotation]:
    """Fetch all annotations for image, ordered by created_at."""
    rows = (
        db_session.query(AnnotationDB)
        .filter_by(image_id=image_id)
        .order_by(AnnotationDB.created_at)
        .all()
    )
    return [row.to_pydantic() for row in rows]


def delete_annotation(annotation_id: str, db_session: Session) -> bool:
    """Delete a single annotation by ID. Returns True if found and deleted."""
    row = db_session.query(AnnotationDB).filter_by(id=annotation_id).first()
    if row:
        db_session.delete(row)
        db_session.commit()
        return True
    return False


def bulk_insert_annotations(
    annotations: list[Annotation],
    db_session: Session,
) -> int:
    """Insert multiple annotations without deleting existing. Returns count inserted."""
    count = 0
    for ann in annotations:
        db_row = AnnotationDB.from_pydantic(ann)
        db_session.add(db_row)
        count += 1
    db_session.commit()
    return count


# ─── Copy forward (for sequences) ────────────────────────


def copy_annotations_to_next_frame(
    source_image_id: str,
    target_image_id: str,
    db_session: Session,
) -> list[Annotation]:
    """
    Copy all annotations from one frame to next.
    New annotations get fresh IDs, track_id preserved, is_auto=False.
    """
    source_anns = get_annotations(source_image_id, db_session)
    if not source_anns:
        return []

    now = datetime.now(timezone.utc)
    copied = []
    for ann in source_anns:
        new_ann = ann.model_copy(deep=True)
        new_ann.id = str(uuid.uuid4())
        new_ann.image_id = target_image_id
        new_ann.is_auto = False
        new_ann.is_reviewed = False
        new_ann.created_at = now
        new_ann.updated_at = now
        copied.append(new_ann)

    # Save to target
    for new_ann in copied:
        db_row = AnnotationDB.from_pydantic(new_ann)
        db_session.add(db_row)

    # Update target image status
    target_img = db_session.query(ImageDB).filter_by(id=target_image_id).first()
    if target_img:
        target_img.status = ImageStatus.IN_PROGRESS.value
        target_img.updated_at = now

    db_session.commit()
    logger.debug(f"Copied {len(copied)} annotations from {source_image_id} to {target_image_id}")
    return copied


# ─── Copy with transform ─────────────────────────────────


def copy_annotations_with_transform(
    source_annotations: list[Annotation],
    target_image_id: str,
    transform: str = "none",
    scale_factor: float = 1.0,
) -> list[Annotation]:
    """
    Copy annotations to a target image with optional geometric transform.

    transform: "none", "flip_h", "flip_v", "scale"
    scale_factor: only used when transform="scale"
    Returns new Annotation objects (not saved to DB).
    """
    now = datetime.now(timezone.utc)
    result = []

    for ann in source_annotations:
        new_ann = ann.model_copy(deep=True)
        new_ann.id = str(uuid.uuid4())
        new_ann.image_id = target_image_id
        new_ann.is_auto = True
        new_ann.created_by = "propagation"
        new_ann.created_at = now
        new_ann.updated_at = now

        if transform == "flip_h" and new_ann.bbox:
            b = new_ann.bbox
            new_ann.bbox = BBoxAnnotation(
                x=1.0 - b.x - b.width,
                y=b.y,
                width=b.width,
                height=b.height,
            )
        elif transform == "flip_v" and new_ann.bbox:
            b = new_ann.bbox
            new_ann.bbox = BBoxAnnotation(
                x=b.x,
                y=1.0 - b.y - b.height,
                width=b.width,
                height=b.height,
            )
        elif transform == "scale" and new_ann.bbox:
            b = new_ann.bbox
            cx = b.x + b.width / 2
            cy = b.y + b.height / 2
            nw = b.width * scale_factor
            nh = b.height * scale_factor
            new_ann.bbox = BBoxAnnotation(
                x=max(0.0, cx - nw / 2),
                y=max(0.0, cy - nh / 2),
                width=min(nw, 1.0),
                height=min(nh, 1.0),
            )

        # Transform polygon/polyline points
        if transform in ("flip_h", "flip_v") and new_ann.polyline:
            new_points = []
            for pt in new_ann.polyline.points:
                if transform == "flip_h":
                    new_points.append(Point(x=1.0 - pt.x, y=pt.y))
                else:
                    new_points.append(Point(x=pt.x, y=1.0 - pt.y))
            new_ann.polyline.points = new_points

        result.append(new_ann)

    return result


# ─── Merge auto + manual ─────────────────────────────────


def merge_auto_with_manual(
    image_id: str,
    auto_annotations: list[Annotation],
    db_session: Session,
    conflict_strategy: str = "keep_manual",
) -> list[Annotation]:
    """
    Merge AI-generated annotations with existing manual ones.

    conflict_strategy:
    - "keep_manual": manual annotations take precedence, add non-overlapping auto
    - "keep_auto": replace all with auto annotations
    - "merge_iou": keep manual if IoU > 0.5 with auto, else add auto
    """
    existing = get_annotations(image_id, db_session)
    manual = [a for a in existing if not a.is_auto]

    if conflict_strategy == "keep_auto":
        return auto_annotations

    if conflict_strategy == "keep_manual":
        # Add auto annotations that don't overlap (IoU < 0.5) with any manual
        result = list(manual)
        for auto_ann in auto_annotations:
            if auto_ann.bbox is None:
                result.append(auto_ann)
                continue
            overlaps = False
            for man_ann in manual:
                if man_ann.bbox is not None:
                    iou = compute_iou(auto_ann.bbox, man_ann.bbox)
                    if iou > 0.5:
                        overlaps = True
                        break
            if not overlaps:
                result.append(auto_ann)
        return result

    if conflict_strategy == "merge_iou":
        # Keep manual always, add auto only if no manual overlaps
        result = list(manual)
        for auto_ann in auto_annotations:
            if auto_ann.bbox is None:
                result.append(auto_ann)
                continue
            has_match = False
            for man_ann in manual:
                if man_ann.bbox is not None:
                    iou = compute_iou(auto_ann.bbox, man_ann.bbox)
                    if iou > 0.5:
                        has_match = True
                        break
            if not has_match:
                result.append(auto_ann)
        return result

    logger.warning(f"Unknown conflict strategy: {conflict_strategy}, defaulting to keep_manual")
    return merge_auto_with_manual(image_id, auto_annotations, db_session, "keep_manual")


# ─── Format conversions ──────────────────────────────────


def bbox_to_yolo(bbox: BBoxAnnotation, label_id: int) -> str:
    """Convert normalized bbox to YOLO label line: class_id cx cy w h"""
    cx = bbox.x + bbox.width / 2
    cy = bbox.y + bbox.height / 2
    return f"{label_id} {cx:.6f} {cy:.6f} {bbox.width:.6f} {bbox.height:.6f}"


def yolo_to_bbox(line: str) -> tuple[int, BBoxAnnotation]:
    """Parse a YOLO label line → (class_id, BBoxAnnotation)."""
    parts = line.strip().split()
    class_id = int(parts[0])
    cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
    return class_id, BBoxAnnotation(x=cx - w / 2, y=cy - h / 2, width=w, height=h)


def polygon_to_rle(
    points: list[Point],
    height: int,
    width: int,
) -> dict:
    """
    Convert polygon points to COCO RLE mask format.
    Uses pycocotools if available, otherwise returns polygon fallback.
    """
    try:
        from pycocotools import mask as mask_utils

        # Convert normalized points to pixel coordinates
        polygon = []
        for p in points:
            polygon.extend([p.x * width, p.y * height])

        rles = mask_utils.frPyObjects([polygon], height, width)
        rle = mask_utils.merge(rles)
        # Convert counts to list for JSON serialization
        if isinstance(rle["counts"], bytes):
            rle["counts"] = rle["counts"].decode("utf-8")
        return rle
    except ImportError:
        # Fallback: return polygon representation
        return {
            "counts": [],
            "size": [height, width],
            "polygon_fallback": [[p.x * width, p.y * height] for p in points],
        }


def compute_annotation_area(ann: Annotation, img_w: int, img_h: int) -> float:
    """Compute annotation area in pixels."""
    if ann.bbox:
        return ann.bbox.width * img_w * ann.bbox.height * img_h
    if ann.polyline and ann.polyline.is_closed:
        from core.utils import polygon_area
        pts = [(p.x * img_w, p.y * img_h) for p in ann.polyline.points]
        return polygon_area(pts)
    return 0.0
