"""
LABELOX — QA review workflow: queue, submit, accuracy tracking.
"""

from __future__ import annotations

import random
from collections import Counter
from datetime import datetime, timezone
from typing import Optional

from loguru import logger
from sqlalchemy import func
from sqlalchemy.orm import Session

from core.database import AnnotationDB, ImageDB, ReviewHistoryDB
from core.models import (
    Annotation,
    ImageRecord,
    ImageStatus,
    ReviewDecision,
)


# ─── Review Queue ─────────────────────────────────────────


def get_review_queue(
    project_id: str,
    reviewer_name: str,
    db_session: Session,
    sample_percent: float = 100.0,
    limit: int = 100,
    offset: int = 0,
) -> list[ImageRecord]:
    """
    Get images awaiting review.
    If sample_percent < 100: random sample of ANNOTATED images.
    Prioritize: images with low annotation confidence first.
    Exclude: already reviewed by this reviewer.
    """
    # Get IDs already reviewed by this reviewer
    reviewed_ids = {
        row.image_id
        for row in db_session.query(ReviewHistoryDB.image_id)
        .filter_by(reviewer_name=reviewer_name)
        .all()
    }

    # Query annotated images
    query = (
        db_session.query(ImageDB)
        .filter_by(project_id=project_id, status=ImageStatus.ANNOTATED.value)
    )

    all_images = query.all()

    # Exclude already reviewed
    candidates = [img for img in all_images if img.id not in reviewed_ids]

    # Sample if needed
    if sample_percent < 100.0 and candidates:
        sample_size = max(1, int(len(candidates) * sample_percent / 100.0))
        random.seed(42)  # deterministic for reproducibility
        candidates = random.sample(candidates, min(sample_size, len(candidates)))

    # Sort by lowest average confidence (prioritize uncertain auto-annotations)
    def _avg_confidence(img_db: ImageDB) -> float:
        anns = img_db.annotations
        if not anns:
            return 1.0
        confs = [a.confidence for a in anns if a.confidence is not None]
        if not confs:
            return 1.0
        return sum(confs) / len(confs)

    candidates.sort(key=_avg_confidence)

    # Paginate
    page = candidates[offset : offset + limit]
    return [img.to_pydantic() for img in page]


# ─── Submit Review ────────────────────────────────────────


def submit_review(
    image_id: str,
    decision: ReviewDecision,
    comment: str | None,
    reviewer_name: str,
    corrected_annotations: list[Annotation] | None,
    db_session: Session,
) -> None:
    """
    Record review decision.
    APPROVED: mark image as REVIEWED
    REJECTED: mark as REJECTED, send back to annotator
    NEEDS_WORK: mark as IN_PROGRESS with comment
    If corrected_annotations provided: replace existing.
    """
    now = datetime.now(timezone.utc)

    # Update image
    img = db_session.query(ImageDB).filter_by(id=image_id).first()
    if not img:
        logger.error(f"Image not found: {image_id}")
        return

    if decision == ReviewDecision.APPROVED:
        img.status = ImageStatus.REVIEWED.value
    elif decision == ReviewDecision.REJECTED:
        img.status = ImageStatus.REJECTED.value
    elif decision == ReviewDecision.NEEDS_WORK:
        img.status = ImageStatus.IN_PROGRESS.value

    img.review_decision = decision.value
    img.review_comment = comment
    img.reviewed_by = reviewer_name
    img.updated_at = now

    # Replace annotations if corrected
    if corrected_annotations is not None:
        db_session.query(AnnotationDB).filter_by(image_id=image_id).delete()
        for ann in corrected_annotations:
            ann.image_id = image_id
            ann.is_reviewed = True
            ann.updated_at = now
            db_session.add(AnnotationDB.from_pydantic(ann))

    # Record in review history
    history = ReviewHistoryDB(
        image_id=image_id,
        reviewer_name=reviewer_name,
        decision=decision.value,
        comment=comment,
        reviewed_at=now,
    )
    db_session.add(history)
    db_session.commit()

    logger.debug(f"Review submitted for {image_id}: {decision.value} by {reviewer_name}")


# ─── Accuracy ─────────────────────────────────────────────


def compute_annotator_accuracy(
    annotator_name: str,
    project_id: str,
    db_session: Session,
) -> float | None:
    """
    Accuracy = approved / (approved + rejected) for this annotator.
    Only counts reviewed images. Returns None if no data.
    """
    # Get images assigned to or annotated by this person
    images = (
        db_session.query(ImageDB)
        .filter_by(project_id=project_id)
        .filter(ImageDB.assigned_to == annotator_name)
        .filter(ImageDB.review_decision.isnot(None))
        .all()
    )

    if not images:
        # Fallback: check annotations created_by
        ann_image_ids = (
            db_session.query(AnnotationDB.image_id)
            .filter_by(created_by=annotator_name)
            .distinct()
            .all()
        )
        img_ids = {row[0] for row in ann_image_ids}
        images = (
            db_session.query(ImageDB)
            .filter(ImageDB.id.in_(img_ids))
            .filter_by(project_id=project_id)
            .filter(ImageDB.review_decision.isnot(None))
            .all()
        )

    if not images:
        return None

    approved = sum(1 for i in images if i.review_decision == ReviewDecision.APPROVED.value)
    rejected = sum(1 for i in images if i.review_decision == ReviewDecision.REJECTED.value)
    total = approved + rejected

    if total == 0:
        return None
    return (approved / total) * 100.0


# ─── Rejection reasons ───────────────────────────────────


def get_rejection_reasons(
    project_id: str,
    db_session: Session,
) -> dict[str, int]:
    """
    Parse review comments for common rejection patterns.
    Returns {reason: count}.
    """
    reviews = (
        db_session.query(ReviewHistoryDB)
        .join(ImageDB, ReviewHistoryDB.image_id == ImageDB.id)
        .filter(
            ImageDB.project_id == project_id,
            ReviewHistoryDB.decision == ReviewDecision.REJECTED.value,
        )
        .all()
    )

    reasons: Counter[str] = Counter()
    # Common keywords to look for
    keywords = {
        "missing": "missing_annotations",
        "wrong class": "wrong_class",
        "wrong label": "wrong_class",
        "misaligned": "misaligned_bbox",
        "too large": "oversized_bbox",
        "too small": "undersized_bbox",
        "overlap": "overlapping_annotations",
        "incomplete": "incomplete_annotations",
        "occluded": "occluded_not_marked",
    }

    for review in reviews:
        if not review.comment:
            reasons["no_comment"] += 1
            continue

        comment_lower = review.comment.lower()
        matched = False
        for keyword, reason in keywords.items():
            if keyword in comment_lower:
                reasons[reason] += 1
                matched = True
        if not matched:
            reasons["other"] += 1

    return dict(reasons)
