"""
LABELOX — Project CRUD operations.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Optional

from loguru import logger
from sqlalchemy import func
from sqlalchemy.orm import Session

from core.database import (
    ImageDB,
    LabelAttributeDB,
    LabelClassDB,
    ProjectDB,
)
from core.models import (
    AnnotationType,
    ImageStatus,
    LabelClass,
    Project,
    ProjectSettings,
)


def create_project(
    name: str,
    description: str,
    label_classes: list[LabelClass],
    annotation_types: list[AnnotationType],
    settings: ProjectSettings | None = None,
    db_session: Session | None = None,
) -> Project:
    """Create a new project with label classes."""
    project = Project(
        name=name,
        description=description,
        label_classes=label_classes,
        annotation_types=annotation_types,
        settings=settings or ProjectSettings(),
    )

    if db_session:
        db_row = ProjectDB.from_pydantic(project)
        db_session.add(db_row)

        # Add label classes
        for lc in label_classes:
            lc_db = LabelClassDB.from_pydantic(lc, project.id)
            db_session.add(lc_db)
            # Add attributes
            for attr in lc.attributes:
                attr_db = LabelAttributeDB.from_pydantic(attr, lc.id)
                db_session.add(attr_db)

        db_session.commit()
        logger.info(f"Created project '{name}' ({project.id[:8]}...) with {len(label_classes)} classes")

    return project


def get_project(project_id: str, db_session: Session) -> Project | None:
    """Get a project by ID."""
    row = db_session.query(ProjectDB).filter_by(id=project_id).first()
    if not row:
        return None
    return row.to_pydantic()


def list_projects(db_session: Session) -> list[Project]:
    """List all projects, most recent first."""
    rows = db_session.query(ProjectDB).order_by(ProjectDB.updated_at.desc()).all()
    return [row.to_pydantic() for row in rows]


def update_project(
    project_id: str,
    db_session: Session,
    name: str | None = None,
    description: str | None = None,
    settings: ProjectSettings | None = None,
) -> Project | None:
    """Update project metadata."""
    row = db_session.query(ProjectDB).filter_by(id=project_id).first()
    if not row:
        return None

    if name is not None:
        row.name = name
    if description is not None:
        row.description = description
    if settings is not None:
        row.settings_json = settings.model_dump_json()
    row.updated_at = datetime.now(timezone.utc)

    db_session.commit()
    return row.to_pydantic()


def delete_project(project_id: str, db_session: Session) -> bool:
    """Delete a project and all its data (cascading)."""
    row = db_session.query(ProjectDB).filter_by(id=project_id).first()
    if not row:
        return False
    db_session.delete(row)
    db_session.commit()
    logger.info(f"Deleted project {project_id}")
    return True


def update_project_counts(project_id: str, db_session: Session) -> None:
    """Recompute image/annotated/reviewed counts from actual data."""
    row = db_session.query(ProjectDB).filter_by(id=project_id).first()
    if not row:
        return

    total = db_session.query(func.count(ImageDB.id)).filter_by(project_id=project_id).scalar() or 0
    annotated = (
        db_session.query(func.count(ImageDB.id))
        .filter(
            ImageDB.project_id == project_id,
            ImageDB.status.in_([
                ImageStatus.ANNOTATED.value,
                ImageStatus.REVIEWED.value,
            ]),
        )
        .scalar()
        or 0
    )
    reviewed = (
        db_session.query(func.count(ImageDB.id))
        .filter_by(project_id=project_id, status=ImageStatus.REVIEWED.value)
        .scalar()
        or 0
    )

    row.image_count = total
    row.annotated_count = annotated
    row.reviewed_count = reviewed
    row.updated_at = datetime.now(timezone.utc)
    db_session.commit()


def add_label_class(
    project_id: str,
    label_class: LabelClass,
    db_session: Session,
) -> None:
    """Add a label class to an existing project."""
    lc_db = LabelClassDB.from_pydantic(label_class, project_id)
    db_session.add(lc_db)
    for attr in label_class.attributes:
        attr_db = LabelAttributeDB.from_pydantic(attr, label_class.id)
        db_session.add(attr_db)
    db_session.commit()


def remove_label_class(
    label_class_id: str,
    db_session: Session,
) -> bool:
    """Remove a label class (cascades to attributes)."""
    row = db_session.query(LabelClassDB).filter_by(id=label_class_id).first()
    if not row:
        return False
    db_session.delete(row)
    db_session.commit()
    return True


def get_next_unlabeled_image(
    project_id: str,
    annotator_name: str | None = None,
    db_session: Session | None = None,
) -> str | None:
    """
    Get the next unlabeled image ID for annotation.
    Prefers images assigned to this annotator, then any unlabeled.
    """
    if not db_session:
        return None

    # First try assigned to this annotator
    if annotator_name:
        row = (
            db_session.query(ImageDB.id)
            .filter_by(
                project_id=project_id,
                status=ImageStatus.UNLABELED.value,
                assigned_to=annotator_name,
            )
            .first()
        )
        if row:
            return row[0]

    # Any unlabeled
    row = (
        db_session.query(ImageDB.id)
        .filter_by(project_id=project_id, status=ImageStatus.UNLABELED.value)
        .first()
    )
    return row[0] if row else None


def get_images_by_status(
    project_id: str,
    status: ImageStatus,
    db_session: Session,
    limit: int = 50,
    offset: int = 0,
) -> list:
    """Get images by status with pagination."""
    rows = (
        db_session.query(ImageDB)
        .filter_by(project_id=project_id, status=status.value)
        .offset(offset)
        .limit(limit)
        .all()
    )
    return [row.to_pydantic() for row in rows]
