"""
LABELOX — SQLAlchemy 2.0 ORM models + database initialization.

SQLite for desktop, PostgreSQL supported for web.
All tables mirror the Pydantic models in core/models.py.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Session,
    relationship,
    sessionmaker,
)

from core.models import (
    Annotation as AnnotationModel,
    AnnotationType,
    AutoAnnotateStatus,
    BBoxAnnotation,
    Cuboid3DAnnotation,
    ExportFormat,
    ImageRecord as ImageRecordModel,
    ImageStatus,
    KeypointAnnotation,
    LabelAttribute as LabelAttributeModel,
    LabelClass as LabelClassModel,
    MaskAnnotation,
    Point,
    PolylineAnnotation,
    Project as ProjectModel,
    ProjectSettings,
    ReviewDecision,
)


# ─── Base ─────────────────────────────────────────────────


def _gen_uuid() -> str:
    return str(uuid.uuid4())


class Base(DeclarativeBase):
    pass


# ─── Projects ─────────────────────────────────────────────


class ProjectDB(Base):
    __tablename__ = "projects"

    id = Column(String(36), primary_key=True, default=_gen_uuid)
    name = Column(String(255), nullable=False)
    description = Column(Text, default="")
    annotation_types_json = Column(Text, default="[]")  # JSON list of AnnotationType values
    image_count = Column(Integer, default=0)
    annotated_count = Column(Integer, default=0)
    reviewed_count = Column(Integer, default=0)
    settings_json = Column(Text, default="{}")  # JSON of ProjectSettings
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    # Relationships
    label_classes = relationship("LabelClassDB", back_populates="project", cascade="all, delete-orphan")
    images = relationship("ImageDB", back_populates="project", cascade="all, delete-orphan")

    def to_pydantic(self) -> ProjectModel:
        return ProjectModel(
            id=self.id,
            name=self.name,
            description=self.description or "",
            label_classes=[lc.to_pydantic() for lc in self.label_classes],
            annotation_types=[AnnotationType(t) for t in json.loads(self.annotation_types_json or "[]")],
            image_count=self.image_count,
            annotated_count=self.annotated_count,
            reviewed_count=self.reviewed_count,
            created_at=self.created_at,
            updated_at=self.updated_at,
            settings=ProjectSettings(**json.loads(self.settings_json or "{}")),
        )

    @classmethod
    def from_pydantic(cls, p: ProjectModel) -> "ProjectDB":
        return cls(
            id=p.id,
            name=p.name,
            description=p.description,
            annotation_types_json=json.dumps([t.value for t in p.annotation_types]),
            image_count=p.image_count,
            annotated_count=p.annotated_count,
            reviewed_count=p.reviewed_count,
            settings_json=p.settings.model_dump_json(),
            created_at=p.created_at,
            updated_at=p.updated_at,
        )


# ─── Label Classes ────────────────────────────────────────


class LabelClassDB(Base):
    __tablename__ = "label_classes"

    id = Column(String(36), primary_key=True, default=_gen_uuid)
    project_id = Column(String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(255), nullable=False)
    color = Column(String(7), nullable=False)  # hex color
    annotation_types_json = Column(Text, default="[]")
    hotkey = Column(String(1), nullable=True)
    supercategory = Column(String(255), nullable=True)
    is_active = Column(Boolean, default=True)

    # Relationships
    project = relationship("ProjectDB", back_populates="label_classes")
    attributes = relationship("LabelAttributeDB", back_populates="label_class", cascade="all, delete-orphan")

    def to_pydantic(self) -> LabelClassModel:
        return LabelClassModel(
            id=self.id,
            name=self.name,
            color=self.color,
            annotation_types=[AnnotationType(t) for t in json.loads(self.annotation_types_json or "[]")],
            hotkey=self.hotkey,
            supercategory=self.supercategory,
            attributes=[a.to_pydantic() for a in self.attributes],
            is_active=self.is_active,
        )

    @classmethod
    def from_pydantic(cls, lc: LabelClassModel, project_id: str) -> "LabelClassDB":
        return cls(
            id=lc.id,
            project_id=project_id,
            name=lc.name,
            color=lc.color,
            annotation_types_json=json.dumps([t.value for t in lc.annotation_types]),
            hotkey=lc.hotkey,
            supercategory=lc.supercategory,
            is_active=lc.is_active,
        )


# ─── Label Attributes ────────────────────────────────────


class LabelAttributeDB(Base):
    __tablename__ = "label_attributes"

    id = Column(Integer, primary_key=True, autoincrement=True)
    label_class_id = Column(String(36), ForeignKey("label_classes.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(255), nullable=False)
    type = Column(String(50), nullable=False)  # select, text, number, checkbox
    options_json = Column(Text, default="[]")
    default = Column(String(255), nullable=True)
    required = Column(Boolean, default=False)

    # Relationships
    label_class = relationship("LabelClassDB", back_populates="attributes")

    def to_pydantic(self) -> LabelAttributeModel:
        return LabelAttributeModel(
            name=self.name,
            type=self.type,
            options=json.loads(self.options_json or "[]"),
            default=self.default,
            required=self.required,
        )

    @classmethod
    def from_pydantic(cls, attr: LabelAttributeModel, label_class_id: str) -> "LabelAttributeDB":
        return cls(
            label_class_id=label_class_id,
            name=attr.name,
            type=attr.type,
            options_json=json.dumps(attr.options),
            default=attr.default,
            required=attr.required,
        )


# ─── Images ───────────────────────────────────────────────


class ImageDB(Base):
    __tablename__ = "images"

    id = Column(String(36), primary_key=True, default=_gen_uuid)
    project_id = Column(String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    file_path = Column(Text, nullable=False)
    file_name = Column(String(255), nullable=False)
    width = Column(Integer, nullable=False)
    height = Column(Integer, nullable=False)
    file_size_bytes = Column(Integer, nullable=False)
    status = Column(String(20), default=ImageStatus.UNLABELED.value)
    assigned_to = Column(String(255), nullable=True)
    auto_annotation_status = Column(String(20), default=AutoAnnotateStatus.PENDING.value)
    review_decision = Column(String(20), nullable=True)
    review_comment = Column(Text, nullable=True)
    reviewed_by = Column(String(255), nullable=True)
    sequence_id = Column(String(36), nullable=True)
    frame_index = Column(Integer, nullable=True)
    timestamp_ns = Column(Integer, nullable=True)
    thumbnail_path = Column(Text, nullable=True)
    blur_score = Column(Float, nullable=True)
    scene_class = Column(String(50), nullable=True)
    metadata_json = Column(Text, default="{}")
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))

    # Relationships
    project = relationship("ProjectDB", back_populates="images")
    annotations = relationship("AnnotationDB", back_populates="image", cascade="all, delete-orphan")

    __table_args__ = (
        Index("ix_images_project_status", "project_id", "status"),
        Index("ix_images_sequence", "sequence_id", "frame_index"),
    )

    def to_pydantic(self) -> ImageRecordModel:
        return ImageRecordModel(
            id=self.id,
            project_id=self.project_id,
            file_path=self.file_path,
            file_name=self.file_name,
            width=self.width,
            height=self.height,
            file_size_bytes=self.file_size_bytes,
            status=ImageStatus(self.status),
            assigned_to=self.assigned_to,
            annotations=[a.to_pydantic() for a in self.annotations],
            auto_annotation_status=AutoAnnotateStatus(self.auto_annotation_status),
            review_decision=ReviewDecision(self.review_decision) if self.review_decision else None,
            review_comment=self.review_comment,
            reviewed_by=self.reviewed_by,
            sequence_id=self.sequence_id,
            frame_index=self.frame_index,
            timestamp_ns=self.timestamp_ns,
            thumbnail_path=self.thumbnail_path,
            blur_score=self.blur_score,
            scene_class=self.scene_class,
            metadata=json.loads(self.metadata_json or "{}"),
            created_at=self.created_at,
            updated_at=self.updated_at,
        )

    @classmethod
    def from_pydantic(cls, img: ImageRecordModel) -> "ImageDB":
        return cls(
            id=img.id,
            project_id=img.project_id,
            file_path=img.file_path,
            file_name=img.file_name,
            width=img.width,
            height=img.height,
            file_size_bytes=img.file_size_bytes,
            status=img.status.value,
            assigned_to=img.assigned_to,
            auto_annotation_status=img.auto_annotation_status.value,
            review_decision=img.review_decision.value if img.review_decision else None,
            review_comment=img.review_comment,
            reviewed_by=img.reviewed_by,
            sequence_id=img.sequence_id,
            frame_index=img.frame_index,
            timestamp_ns=img.timestamp_ns,
            thumbnail_path=img.thumbnail_path,
            blur_score=img.blur_score,
            scene_class=img.scene_class,
            metadata_json=json.dumps(img.metadata),
            created_at=img.created_at,
            updated_at=img.updated_at,
        )


# ─── Annotations ─────────────────────────────────────────


class AnnotationDB(Base):
    __tablename__ = "annotations"

    id = Column(String(36), primary_key=True, default=_gen_uuid)
    image_id = Column(String(36), ForeignKey("images.id", ondelete="CASCADE"), nullable=False)
    label_id = Column(String(36), nullable=False)
    label_name = Column(String(255), nullable=False)
    annotation_type = Column(String(20), nullable=False)
    # Geometry stored as JSON — only one populated per annotation
    bbox_json = Column(Text, nullable=True)
    mask_json = Column(Text, nullable=True)
    polyline_json = Column(Text, nullable=True)
    keypoints_json = Column(Text, nullable=True)
    cuboid_3d_json = Column(Text, nullable=True)
    classification = Column(String(255), nullable=True)
    # Common fields
    confidence = Column(Float, nullable=True)
    is_auto = Column(Boolean, default=False)
    is_reviewed = Column(Boolean, default=False)
    track_id = Column(Integer, nullable=True)
    attributes_json = Column(Text, default="{}")
    created_by = Column(String(255), nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
    updated_at = Column(DateTime, default=lambda: datetime.now(timezone.utc), onupdate=lambda: datetime.now(timezone.utc))
    comment = Column(Text, nullable=True)

    # Relationships
    image = relationship("ImageDB", back_populates="annotations")

    __table_args__ = (
        Index("ix_annotations_image", "image_id"),
        Index("ix_annotations_track", "track_id"),
        Index("ix_annotations_label", "label_id"),
    )

    def to_pydantic(self) -> AnnotationModel:
        return AnnotationModel(
            id=self.id,
            image_id=self.image_id,
            label_id=self.label_id,
            label_name=self.label_name,
            annotation_type=AnnotationType(self.annotation_type),
            bbox=BBoxAnnotation(**json.loads(self.bbox_json)) if self.bbox_json else None,
            mask=MaskAnnotation(**json.loads(self.mask_json)) if self.mask_json else None,
            polyline=PolylineAnnotation(**json.loads(self.polyline_json)) if self.polyline_json else None,
            keypoints=KeypointAnnotation(**json.loads(self.keypoints_json)) if self.keypoints_json else None,
            cuboid_3d=Cuboid3DAnnotation(**json.loads(self.cuboid_3d_json)) if self.cuboid_3d_json else None,
            classification=self.classification,
            confidence=self.confidence,
            is_auto=self.is_auto,
            is_reviewed=self.is_reviewed,
            track_id=self.track_id,
            attributes=json.loads(self.attributes_json or "{}"),
            created_by=self.created_by,
            created_at=self.created_at,
            updated_at=self.updated_at,
            comment=self.comment,
        )

    @classmethod
    def from_pydantic(cls, ann: AnnotationModel) -> "AnnotationDB":
        return cls(
            id=ann.id,
            image_id=ann.image_id,
            label_id=ann.label_id,
            label_name=ann.label_name,
            annotation_type=ann.annotation_type.value,
            bbox_json=ann.bbox.model_dump_json() if ann.bbox else None,
            mask_json=ann.mask.model_dump_json() if ann.mask else None,
            polyline_json=ann.polyline.model_dump_json() if ann.polyline else None,
            keypoints_json=ann.keypoints.model_dump_json() if ann.keypoints else None,
            cuboid_3d_json=ann.cuboid_3d.model_dump_json() if ann.cuboid_3d else None,
            classification=ann.classification,
            confidence=ann.confidence,
            is_auto=ann.is_auto,
            is_reviewed=ann.is_reviewed,
            track_id=ann.track_id,
            attributes_json=json.dumps(ann.attributes),
            created_by=ann.created_by,
            created_at=ann.created_at,
            updated_at=ann.updated_at,
            comment=ann.comment,
        )


# ─── Annotators ──────────────────────────────────────────


class AnnotatorDB(Base):
    __tablename__ = "annotators"

    id = Column(String(36), primary_key=True, default=_gen_uuid)
    name = Column(String(255), nullable=False, unique=True)
    role = Column(String(20), default="annotator")
    color = Column(String(7), default="#e94560")
    is_active = Column(Boolean, default=True)


# ─── Sequences ────────────────────────────────────────────


class SequenceDB(Base):
    __tablename__ = "sequences"

    id = Column(String(36), primary_key=True, default=_gen_uuid)
    project_id = Column(String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    name = Column(String(255), nullable=False)
    frame_count = Column(Integer, default=0)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


# ─── Review History ───────────────────────────────────────


class ReviewHistoryDB(Base):
    __tablename__ = "review_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    image_id = Column(String(36), ForeignKey("images.id", ondelete="CASCADE"), nullable=False)
    reviewer_name = Column(String(255), nullable=False)
    decision = Column(String(20), nullable=False)
    comment = Column(Text, nullable=True)
    reviewed_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    __table_args__ = (
        Index("ix_review_history_image", "image_id"),
    )


# ─── Annotation Sessions (time tracking) ─────────────────


class AnnotationSessionDB(Base):
    __tablename__ = "annotation_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    image_id = Column(String(36), ForeignKey("images.id", ondelete="CASCADE"), nullable=False)
    annotator_name = Column(String(255), nullable=False)
    started_at = Column(DateTime, nullable=False)
    ended_at = Column(DateTime, nullable=True)
    duration_seconds = Column(Float, nullable=True)


# ─── Export History ───────────────────────────────────────


class ExportHistoryDB(Base):
    __tablename__ = "export_history"

    id = Column(Integer, primary_key=True, autoincrement=True)
    project_id = Column(String(36), ForeignKey("projects.id", ondelete="CASCADE"), nullable=False)
    format = Column(String(20), nullable=False)
    output_dir = Column(Text, nullable=False)
    total_images = Column(Integer, default=0)
    total_annotations = Column(Integer, default=0)
    export_time_seconds = Column(Float, default=0.0)
    exported_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))


# ─── Engine / Session Factory ─────────────────────────────

_engine = None
_SessionLocal = None


def _get_db_path() -> str:
    """Resolve database file path."""
    project_root = Path(__file__).parent.parent
    db_dir = project_root / "data"
    db_dir.mkdir(parents=True, exist_ok=True)
    return str(db_dir / "labelox.db")


def get_engine(db_url: str | None = None):
    """Get or create the SQLAlchemy engine."""
    global _engine
    if _engine is None:
        if db_url is None:
            db_url = f"sqlite:///{_get_db_path()}"
        connect_args = {}
        if db_url.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        _engine = create_engine(
            db_url,
            connect_args=connect_args,
            echo=False,
        )
    return _engine


def get_session_factory(db_url: str | None = None) -> sessionmaker:
    """Get the session factory."""
    global _SessionLocal
    if _SessionLocal is None:
        engine = get_engine(db_url)
        _SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    return _SessionLocal


def get_session(db_url: str | None = None) -> Session:
    """Create a new database session."""
    factory = get_session_factory(db_url)
    return factory()


def init_db(db_url: str | None = None) -> None:
    """Create all tables. Safe to call multiple times."""
    engine = get_engine(db_url)
    Base.metadata.create_all(engine)


def reset_engine() -> None:
    """Reset the global engine and session factory (for testing)."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
