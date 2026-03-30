"""
LABELOX -- AI Annotation Validator.

One-click quality scan: tiny boxes, oversized boxes, extreme aspect ratios,
same-class overlaps, low confidence auto-annotations, and missing detections.
"""

from __future__ import annotations

import json
from typing import Callable, Optional

from loguru import logger
from pydantic import BaseModel


class ValidationIssue(BaseModel):
    image_id: str
    image_name: str
    annotation_id: str | None = None
    issue_type: str  # tiny_box, oversized_box, extreme_aspect, overlap, low_confidence, missing_detection
    severity: str  # warning, error
    description: str


class ValidationReport(BaseModel):
    total_images_scanned: int
    total_issues: int
    issues: list[ValidationIssue]
    issues_by_type: dict[str, int]


def _compute_iou(box_a: dict, box_b: dict) -> float:
    """IoU between two normalized {x, y, width, height} boxes."""
    ax1, ay1 = box_a["x"], box_a["y"]
    ax2, ay2 = ax1 + box_a["width"], ay1 + box_a["height"]
    bx1, by1 = box_b["x"], box_b["y"]
    bx2, by2 = bx1 + box_b["width"], by1 + box_b["height"]

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area_a = box_a["width"] * box_a["height"]
    area_b = box_b["width"] * box_b["height"]
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def validate_annotations(
    project_id: str,
    db_session,
    min_area: float = 0.005,
    max_area: float = 0.80,
    max_aspect_ratio: float = 10.0,
    overlap_iou_threshold: float = 0.7,
    low_conf_threshold: float = 0.3,
    check_missing: bool = False,
    yolo_model_path: str = "yolov8n.pt",
    missing_conf_threshold: float = 0.5,
    missing_iou_threshold: float = 0.3,
    progress_callback: Callable[[int, int], None] | None = None,
) -> ValidationReport:
    """
    Run all validation checks on a project's annotations.

    Checks:
    1. Tiny boxes: area < min_area
    2. Oversized boxes: area > max_area
    3. Extreme aspect ratios: max(w,h)/min(w,h) > max_aspect_ratio
    4. Same-class overlaps: pairwise IoU > overlap_iou_threshold within same image+class
    5. Low confidence auto-annotations: confidence < low_conf_threshold
    6. Missing detections (optional): run YOLO, find high-conf objects not matching existing annotations
    """
    from core.database import AnnotationDB, ImageDB

    images = db_session.query(ImageDB).filter_by(project_id=project_id).all()
    total_images = len(images)
    issues: list[ValidationIssue] = []

    for idx, img in enumerate(images):
        if progress_callback:
            progress_callback(idx + 1, total_images)

        annotations = db_session.query(AnnotationDB).filter_by(image_id=img.id).all()

        # Parse bboxes
        parsed: list[tuple] = []  # (ann, bbox_dict)
        for ann in annotations:
            if not ann.bbox_json:
                continue
            bbox = json.loads(ann.bbox_json) if isinstance(ann.bbox_json, str) else ann.bbox_json
            parsed.append((ann, bbox))

        for ann, bbox in parsed:
            w = bbox.get("width", 0)
            h = bbox.get("height", 0)
            area = w * h

            # Check 1: Tiny box
            if area < min_area and area > 0:
                issues.append(ValidationIssue(
                    image_id=img.id,
                    image_name=img.file_name,
                    annotation_id=ann.id,
                    issue_type="tiny_box",
                    severity="warning",
                    description=f"Tiny {ann.label_name} box ({area:.4f} area, {w:.3f}x{h:.3f})",
                ))

            # Check 2: Oversized box
            if area > max_area:
                issues.append(ValidationIssue(
                    image_id=img.id,
                    image_name=img.file_name,
                    annotation_id=ann.id,
                    issue_type="oversized_box",
                    severity="warning",
                    description=f"Oversized {ann.label_name} box ({area:.2f} area covers {area*100:.0f}% of image)",
                ))

            # Check 3: Extreme aspect ratio
            if w > 0 and h > 0:
                aspect = max(w, h) / min(w, h)
                if aspect > max_aspect_ratio:
                    issues.append(ValidationIssue(
                        image_id=img.id,
                        image_name=img.file_name,
                        annotation_id=ann.id,
                        issue_type="extreme_aspect",
                        severity="warning",
                        description=f"{ann.label_name} extreme aspect ratio {aspect:.1f}:1",
                    ))

            # Check 5: Low confidence auto-annotations
            if ann.is_auto and ann.confidence is not None and ann.confidence < low_conf_threshold:
                issues.append(ValidationIssue(
                    image_id=img.id,
                    image_name=img.file_name,
                    annotation_id=ann.id,
                    issue_type="low_confidence",
                    severity="error",
                    description=f"Low confidence {ann.label_name} auto-annotation ({ann.confidence:.2f})",
                ))

        # Check 4: Same-class overlaps
        by_class: dict[str, list[tuple]] = {}
        for ann, bbox in parsed:
            cls = ann.label_name or "unknown"
            by_class.setdefault(cls, []).append((ann, bbox))

        for cls, class_anns in by_class.items():
            for i in range(len(class_anns)):
                for j in range(i + 1, len(class_anns)):
                    ann_i, bbox_i = class_anns[i]
                    ann_j, bbox_j = class_anns[j]
                    iou = _compute_iou(bbox_i, bbox_j)
                    if iou > overlap_iou_threshold:
                        issues.append(ValidationIssue(
                            image_id=img.id,
                            image_name=img.file_name,
                            annotation_id=ann_i.id,
                            issue_type="overlap",
                            severity="error",
                            description=f"Duplicate {cls} annotations overlap (IoU={iou:.2f})",
                        ))

    # Check 6: Missing detections (optional YOLO pass)
    if check_missing:
        try:
            _check_missing_detections(
                images, db_session, yolo_model_path,
                missing_conf_threshold, missing_iou_threshold,
                issues, progress_callback,
            )
        except Exception as e:
            logger.warning(f"Missing detection check failed: {e}")

    # Build summary
    issues_by_type: dict[str, int] = {}
    for issue in issues:
        issues_by_type[issue.issue_type] = issues_by_type.get(issue.issue_type, 0) + 1

    return ValidationReport(
        total_images_scanned=total_images,
        total_issues=len(issues),
        issues=issues,
        issues_by_type=issues_by_type,
    )


def _check_missing_detections(
    images: list,
    db_session,
    yolo_model_path: str,
    conf_threshold: float,
    iou_threshold: float,
    issues: list[ValidationIssue],
    progress_callback: Callable[[int, int], None] | None,
) -> None:
    """Run YOLO on images and find high-confidence detections not covered by existing annotations."""
    from ultralytics import YOLO
    from core.database import AnnotationDB
    import json

    model = YOLO(yolo_model_path)
    total = len(images)

    for idx, img in enumerate(images):
        if progress_callback:
            progress_callback(idx + 1, total)

        try:
            results = model(img.file_path, verbose=False, conf=conf_threshold)
        except Exception:
            continue

        if not results or not results[0].boxes:
            continue

        # Get existing annotations for this image
        existing_anns = db_session.query(AnnotationDB).filter_by(image_id=img.id).all()
        existing_bboxes = []
        for ann in existing_anns:
            if ann.bbox_json:
                bbox = json.loads(ann.bbox_json) if isinstance(ann.bbox_json, str) else ann.bbox_json
                existing_bboxes.append(bbox)

        # Check each YOLO detection
        boxes = results[0].boxes
        for box in boxes:
            conf = float(box.conf[0])
            if conf < conf_threshold:
                continue

            # Convert YOLO xyxy to normalized {x, y, width, height}
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            det_bbox = {
                "x": x1 / img.width,
                "y": y1 / img.height,
                "width": (x2 - x1) / img.width,
                "height": (y2 - y1) / img.height,
            }

            # Check if any existing annotation covers this detection
            max_iou = 0.0
            for eb in existing_bboxes:
                iou = _compute_iou(det_bbox, eb)
                max_iou = max(max_iou, iou)

            if max_iou < iou_threshold:
                cls_id = int(box.cls[0])
                cls_name = model.names.get(cls_id, f"class_{cls_id}")
                issues.append(ValidationIssue(
                    image_id=img.id,
                    image_name=img.file_name,
                    annotation_id=None,
                    issue_type="missing_detection",
                    severity="warning",
                    description=f"Possible missing {cls_name} (YOLO conf={conf:.2f}, no matching annotation)",
                ))
