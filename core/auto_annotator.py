"""
LABELOX — YOLOv8 auto-annotation engine.

All models lazy-loaded on first use. GPU/CPU auto-detection.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from loguru import logger

from core.models import (
    Annotation,
    AnnotationType,
    AutoAnnotateStatus,
    BBoxAnnotation,
    ImageStatus,
    LabelClass,
)

# ─── COCO → project class mapping ────────────────────────

COCO_TO_ROVER: dict[str, str] = {
    "person": "person",
    "bicycle": "bicycle",
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck",
    "traffic light": "traffic_light",
    "stop sign": "stop_sign",
    "dog": "dog",
    "cat": "cat",
    "cow": "cow",
    "horse": "horse",
}

# ─── Global model cache ──────────────────────────────────

_yolo_model = None
_yolo_model_path: str | None = None


def _get_device(device: str = "auto") -> str:
    """Resolve device string."""
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# ─── Model loading ────────────────────────────────────────


def load_yolo_model(
    model_path: str = "yolov8n.pt",
    device: str = "auto",
):
    """
    Load YOLOv8 model. Cached globally — not reloaded on subsequent calls.
    Downloads weights on first use if not present locally.
    """
    global _yolo_model, _yolo_model_path

    if _yolo_model is not None and _yolo_model_path == model_path:
        return _yolo_model

    from ultralytics import YOLO

    resolved_device = _get_device(device)
    logger.info(f"Loading YOLO model: {model_path} on {resolved_device}")

    model = YOLO(model_path)
    model.to(resolved_device)

    _yolo_model = model
    _yolo_model_path = model_path
    logger.info(f"YOLO model loaded: {model_path}")
    return model


def unload_yolo_model() -> None:
    """Release cached model (frees VRAM)."""
    global _yolo_model, _yolo_model_path
    _yolo_model = None
    _yolo_model_path = None


# ─── Single image inference ───────────────────────────────


def run_yolo_on_image(
    image_path: str,
    model,
    label_classes: list[LabelClass],
    conf_threshold: float = 0.25,
    iou_threshold: float = 0.45,
    class_mapping: dict[str, str] | None = None,
) -> list[Annotation]:
    """
    Run YOLOv8 inference on a single image.
    Maps COCO class names to project label classes.
    Skips detections whose class is not in project labels.
    """
    if class_mapping is None:
        class_mapping = COCO_TO_ROVER

    # Build lookup: project label name → LabelClass
    project_labels = {lc.name: lc for lc in label_classes}

    results = model.predict(
        image_path,
        conf=conf_threshold,
        iou=iou_threshold,
        verbose=False,
    )

    annotations: list[Annotation] = []
    now = datetime.now(timezone.utc)

    for result in results:
        img_h, img_w = result.orig_shape
        if result.boxes is None:
            continue

        for box in result.boxes:
            # Get COCO class name
            cls_id = int(box.cls[0])
            coco_name = result.names.get(cls_id, "")

            # Map to project class
            mapped_name = class_mapping.get(coco_name, coco_name)
            if mapped_name not in project_labels:
                continue

            label_class = project_labels[mapped_name]
            if AnnotationType.BBOX not in label_class.annotation_types:
                continue

            # Extract normalized bbox (xyxy → xywh normalized)
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            conf = float(box.conf[0])

            ann = Annotation(
                image_id="",  # set by caller
                label_id=label_class.id,
                label_name=mapped_name,
                annotation_type=AnnotationType.BBOX,
                bbox=BBoxAnnotation(
                    x=x1 / img_w,
                    y=y1 / img_h,
                    width=(x2 - x1) / img_w,
                    height=(y2 - y1) / img_h,
                ),
                confidence=conf,
                is_auto=True,
                created_by="yolov8",
                created_at=now,
                updated_at=now,
            )
            annotations.append(ann)

    return annotations


# ─── Batch inference ──────────────────────────────────────


def run_yolo_batch(
    image_paths: list[str],
    model,
    label_classes: list[LabelClass],
    conf_threshold: float = 0.25,
    batch_size: int = 16,
    class_mapping: dict[str, str] | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, list[Annotation]]:
    """
    Batch inference on multiple images.
    Returns {image_path: [annotations]}.
    """
    all_results: dict[str, list[Annotation]] = {}
    total = len(image_paths)

    for start in range(0, total, batch_size):
        batch = image_paths[start : start + batch_size]
        for img_path in batch:
            try:
                anns = run_yolo_on_image(
                    img_path, model, label_classes,
                    conf_threshold=conf_threshold,
                    class_mapping=class_mapping,
                )
                all_results[img_path] = anns
            except Exception as e:
                logger.error(f"YOLO inference failed on {img_path}: {e}")
                all_results[img_path] = []

        if progress_callback:
            done = min(start + len(batch), total)
            progress_callback(done, total)

    return all_results


# ─── Full project auto-annotation pipeline ────────────────


def run_auto_annotate_project(
    project_id: str,
    image_ids: list[str],
    model_path: str,
    conf_threshold: float,
    db_session,
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, int]:
    """
    Full auto-annotation pipeline:
    1. Load model
    2. Filter: only UNLABELED images
    3. Run batch inference
    4. Save annotations to DB with is_auto=True
    5. Update image status
    6. Return stats
    """
    from core.database import ImageDB
    from core.annotation_engine import save_annotations

    model = load_yolo_model(model_path)

    # Get project label classes
    from core.project_manager import get_project
    project = get_project(project_id, db_session)
    if not project:
        return {"processed": 0, "skipped": 0, "total_detections": 0}

    # Filter to unlabeled images only
    images = (
        db_session.query(ImageDB)
        .filter(
            ImageDB.id.in_(image_ids),
            ImageDB.status == ImageStatus.UNLABELED.value,
        )
        .all()
    )

    if not images:
        return {"processed": 0, "skipped": len(image_ids), "total_detections": 0}

    skipped = len(image_ids) - len(images)
    total_detections = 0
    processed = 0

    for i, img_db in enumerate(images):
        try:
            # Update status to running
            img_db.auto_annotation_status = AutoAnnotateStatus.RUNNING.value
            db_session.commit()

            # Run inference
            anns = run_yolo_on_image(
                img_db.file_path, model, project.label_classes,
                conf_threshold=conf_threshold,
            )

            # Set image_id on each annotation
            for ann in anns:
                ann.image_id = img_db.id

            # Save
            if anns:
                save_annotations(img_db.id, anns, "yolov8", db_session)
                total_detections += len(anns)

            img_db.auto_annotation_status = AutoAnnotateStatus.DONE.value
            db_session.commit()
            processed += 1

        except Exception as e:
            logger.error(f"Auto-annotate failed for {img_db.file_name}: {e}")
            img_db.auto_annotation_status = AutoAnnotateStatus.FAILED.value
            db_session.commit()

        if progress_callback:
            progress_callback(i + 1, len(images))

    logger.info(
        f"Auto-annotate complete: {processed} processed, "
        f"{skipped} skipped, {total_detections} detections"
    )
    return {
        "processed": processed,
        "skipped": skipped,
        "total_detections": total_detections,
    }
