"""
LABELOX — Project statistics and annotator productivity metrics.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Optional

from loguru import logger
from sqlalchemy import func
from sqlalchemy.orm import Session

from core.database import AnnotationDB, AnnotationSessionDB, ImageDB, ReviewHistoryDB
from core.models import (
    AnnotatorStats,
    ImageStatus,
    ProjectStats,
    ReviewDecision,
)


def get_project_stats(project_id: str, db_session: Session) -> ProjectStats:
    """
    Compute comprehensive project statistics in efficient queries.
    """
    # Image counts by status
    status_counts = dict(
        db_session.query(ImageDB.status, func.count(ImageDB.id))
        .filter_by(project_id=project_id)
        .group_by(ImageDB.status)
        .all()
    )

    total_images = sum(status_counts.values())
    annotated = status_counts.get(ImageStatus.ANNOTATED.value, 0)
    reviewed = status_counts.get(ImageStatus.REVIEWED.value, 0)
    rejected = status_counts.get(ImageStatus.REJECTED.value, 0)
    in_progress = status_counts.get(ImageStatus.IN_PROGRESS.value, 0)

    # Review decisions
    approved = (
        db_session.query(func.count(ImageDB.id))
        .filter_by(project_id=project_id, review_decision=ReviewDecision.APPROVED.value)
        .scalar()
        or 0
    )

    # Annotation counts
    total_annotations = (
        db_session.query(func.count(AnnotationDB.id))
        .join(ImageDB, AnnotationDB.image_id == ImageDB.id)
        .filter(ImageDB.project_id == project_id)
        .scalar()
        or 0
    )

    # Annotations per class
    class_counts = dict(
        db_session.query(AnnotationDB.label_name, func.count(AnnotationDB.id))
        .join(ImageDB, AnnotationDB.image_id == ImageDB.id)
        .filter(ImageDB.project_id == project_id)
        .group_by(AnnotationDB.label_name)
        .all()
    )

    # Auto annotation percentage
    auto_count = (
        db_session.query(func.count(AnnotationDB.id))
        .join(ImageDB, AnnotationDB.image_id == ImageDB.id)
        .filter(ImageDB.project_id == project_id, AnnotationDB.is_auto == True)
        .scalar()
        or 0
    )
    auto_percent = (auto_count / total_annotations * 100.0) if total_annotations > 0 else 0.0

    # Completion
    completion = 0.0
    if total_images > 0:
        done = annotated + reviewed + rejected
        completion = (done / total_images) * 100.0

    # Per-annotator stats
    annotator_stats = _compute_annotator_stats(project_id, db_session)

    return ProjectStats(
        project_id=project_id,
        total_images=total_images,
        annotated_images=annotated + in_progress,
        reviewed_images=reviewed,
        approved_images=approved,
        rejected_images=rejected,
        total_annotations=total_annotations,
        annotations_per_class=class_counts,
        auto_annotation_percent=round(auto_percent, 1),
        completion_percent=round(completion, 1),
        annotators=annotator_stats,
    )


def _compute_annotator_stats(
    project_id: str,
    db_session: Session,
) -> list[AnnotatorStats]:
    """Compute per-annotator productivity metrics."""
    # Get annotations grouped by annotator
    annotator_ann_counts = dict(
        db_session.query(AnnotationDB.created_by, func.count(AnnotationDB.id))
        .join(ImageDB, AnnotationDB.image_id == ImageDB.id)
        .filter(ImageDB.project_id == project_id)
        .group_by(AnnotationDB.created_by)
        .all()
    )

    # Get distinct images per annotator
    annotator_img_counts: dict[str, int] = {}
    for name in annotator_ann_counts:
        count = (
            db_session.query(func.count(func.distinct(AnnotationDB.image_id)))
            .join(ImageDB, AnnotationDB.image_id == ImageDB.id)
            .filter(ImageDB.project_id == project_id, AnnotationDB.created_by == name)
            .scalar()
            or 0
        )
        annotator_img_counts[name] = count

    # Average time per image from annotation sessions
    avg_times: dict[str, float] = {}
    time_rows = (
        db_session.query(
            AnnotationSessionDB.annotator_name,
            func.avg(AnnotationSessionDB.duration_seconds),
        )
        .join(ImageDB, AnnotationSessionDB.image_id == ImageDB.id)
        .filter(
            ImageDB.project_id == project_id,
            AnnotationSessionDB.duration_seconds.isnot(None),
        )
        .group_by(AnnotationSessionDB.annotator_name)
        .all()
    )
    for name, avg_t in time_rows:
        avg_times[name] = float(avg_t) if avg_t else 0.0

    # Accuracy from review engine
    from core.review_engine import compute_annotator_accuracy

    results = []
    for name in sorted(annotator_ann_counts.keys()):
        if name == "imported":
            continue  # skip imported annotations

        accuracy = compute_annotator_accuracy(name, project_id, db_session)

        results.append(AnnotatorStats(
            annotator_name=name,
            images_annotated=annotator_img_counts.get(name, 0),
            annotations_created=annotator_ann_counts.get(name, 0),
            avg_time_per_image_seconds=avg_times.get(name, 0.0),
            accuracy_percent=accuracy,
        ))

    return results


def get_annotation_timeline(
    project_id: str,
    db_session: Session,
) -> dict[str, int]:
    """
    Get annotations created per day.
    Returns {date_str: count} for calendar heatmap.
    """
    rows = (
        db_session.query(
            func.date(AnnotationDB.created_at),
            func.count(AnnotationDB.id),
        )
        .join(ImageDB, AnnotationDB.image_id == ImageDB.id)
        .filter(ImageDB.project_id == project_id)
        .group_by(func.date(AnnotationDB.created_at))
        .all()
    )
    return {str(date): count for date, count in rows if date}


def get_confidence_distribution(
    project_id: str,
    db_session: Session,
    bins: int = 20,
) -> list[dict]:
    """
    Histogram of auto-annotation confidence scores.
    Returns [{bin_start, bin_end, count}, ...].
    """
    confs = (
        db_session.query(AnnotationDB.confidence)
        .join(ImageDB, AnnotationDB.image_id == ImageDB.id)
        .filter(
            ImageDB.project_id == project_id,
            AnnotationDB.confidence.isnot(None),
        )
        .all()
    )

    values = [c[0] for c in confs if c[0] is not None]
    if not values:
        return []

    bin_width = 1.0 / bins
    histogram = []
    for i in range(bins):
        bin_start = i * bin_width
        bin_end = (i + 1) * bin_width
        count = sum(1 for v in values if bin_start <= v < bin_end)
        histogram.append({
            "bin_start": round(bin_start, 3),
            "bin_end": round(bin_end, 3),
            "count": count,
        })

    return histogram
