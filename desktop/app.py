"""
LABELOX Desktop — Application state container.

Central state shared across all widgets. No Qt dependencies in core/.
"""

from __future__ import annotations

import copy
import uuid
from typing import Optional

from loguru import logger
from sqlalchemy.orm import Session

from core.database import get_session
from core.models import (
    Annotation,
    AnnotationType,
    ImageRecord,
    LabelClass,
    Project,
)


class AppState:
    """
    Shared application state. Passed to all widgets.
    Single source of truth for current project, image, tool, etc.
    """

    def __init__(self):
        # Database
        self.db_session: Session = get_session()

        # Current project
        self.project: Project | None = None

        # Current image
        self.current_image: ImageRecord | None = None
        self.current_image_index: int = -1
        self.image_list: list[ImageRecord] = []

        # Annotations for current image
        self.annotations: list[Annotation] = []
        self.selected_annotations: list[Annotation] = []  # For multi-select

        # Copy/paste clipboard
        self.clipboard: list = []

        # Per-class visibility toggle
        self.hidden_label_classes: set[str] = set()

        # Unsaved changes indicator
        self._dirty: bool = False

        # Current tool / label
        self.current_tool: str = "bbox"  # bbox, mask, polyline, keypoint, cuboid_3d, classification
        self.current_label_class: LabelClass | None = None

        # Annotator
        self.annotator_name: str = "default"

        # Undo/redo stacks (per image)
        self.undo_stack: list[list[Annotation]] = []
        self.redo_stack: list[list[Annotation]] = []

        # Active learning priority scores
        self.priority_scores: dict[str, float] = {}  # {image_id: score}

        # Annotation display filters
        self.confidence_threshold: float = 0.0  # hide auto-anns below this

        self.show_labels: bool = True
        self.show_confidence: bool = True
        self.annotation_opacity: int = 48  # 0-255 alpha for annotation fill
        self._selected_image_ids: list[str] = []

        # AI model caches (lazy loaded)
        self._yolo_model = None
        self._sam_model = None
        self._sam_processor = None

    @property
    def selected_image_ids(self) -> list[str]:
        return self._selected_image_ids

    @selected_image_ids.setter
    def selected_image_ids(self, value: list[str]):
        self._selected_image_ids = value

    # ─── Backward-compatible selected_annotation property ──

    @property
    def selected_annotation(self):
        return self.selected_annotations[0] if self.selected_annotations else None

    @selected_annotation.setter
    def selected_annotation(self, value):
        self.selected_annotations = [value] if value else []

    # ─── Dirty flag ──────────────────────────────────────

    @property
    def is_dirty(self) -> bool:
        return self._dirty

    # ─── Project management ───────────────────────────────

    def load_project(self, project: Project) -> None:
        """Set the active project and load its images."""
        self.project = project
        self.reload_image_list()
        logger.info(f"Loaded project: {project.name} ({len(self.image_list)} images)")

    def close_project(self) -> None:
        """Reset state to no-project."""
        self.save_current_annotations()
        self.project = None
        self.current_image = None
        self.current_image_index = -1
        self.image_list = []
        self.annotations = []
        self.selected_annotations = []
        self.clipboard = []
        self.hidden_label_classes = set()
        self.undo_stack.clear()
        self.redo_stack.clear()
        self._dirty = False
        self.priority_scores = {}
        self._selected_image_ids = []

    def reload_image_list(self) -> None:
        """Refresh image list from database."""
        if not self.project:
            self.image_list = []
            return
        # Expire cached ORM data so we see changes from other sessions/threads
        self.db_session.expire_all()
        from core.database import ImageDB
        rows = (
            self.db_session.query(ImageDB)
            .filter_by(project_id=self.project.id)
            .order_by(ImageDB.file_name)
            .all()
        )
        self.image_list = [row.to_pydantic() for row in rows]

    # ─── Image navigation ─────────────────────────────────

    def load_image(self, index: int) -> bool:
        """Load image at given index. Returns True if successful."""
        if index < 0 or index >= len(self.image_list):
            return False

        # Save current annotations first
        self.save_current_annotations()

        self.current_image_index = index
        self.current_image = self.image_list[index]

        # Expire cache to see changes from workers
        self.db_session.expire_all()

        # Load annotations
        from core.annotation_engine import get_annotations
        self.annotations = get_annotations(self.current_image.id, self.db_session)
        self.selected_annotation = None

        # Reset undo/redo
        self.undo_stack.clear()
        self.redo_stack.clear()

        return True

    def next_image(self) -> bool:
        """Navigate to next image."""
        return self.load_image(self.current_image_index + 1)

    def prev_image(self) -> bool:
        """Navigate to previous image."""
        return self.load_image(self.current_image_index - 1)

    # ─── Annotations ──────────────────────────────────────

    def add_annotation(self, ann: Annotation) -> None:
        """Add annotation and push undo state."""
        self._push_undo()
        self.annotations.append(ann)
        self.selected_annotation = ann
        self._dirty = True

    def delete_selected_annotation(self) -> None:
        """Delete the selected annotation."""
        if self.selected_annotation and self.selected_annotation in self.annotations:
            self._push_undo()
            self.annotations.remove(self.selected_annotation)
            self.selected_annotation = None
            self._dirty = True

    def save_current_annotations(self) -> None:
        """Save current annotations to database."""
        if not self.current_image:
            return
        from core.annotation_engine import save_annotations
        save_annotations(
            self.current_image.id,
            self.annotations,
            self.annotator_name,
            self.db_session,
        )
        self._dirty = False

    # ─── Undo / Redo ──────────────────────────────────────

    def _push_undo(self) -> None:
        """Save current state to undo stack."""
        self.undo_stack.append(copy.deepcopy(self.annotations))
        if len(self.undo_stack) > 50:
            self.undo_stack = self.undo_stack[-50:]
        self.redo_stack.clear()
        self._dirty = True

    def undo(self) -> bool:
        """Undo last annotation action."""
        if not self.undo_stack:
            return False
        self.redo_stack.append(copy.deepcopy(self.annotations))
        self.annotations = self.undo_stack.pop()
        self.selected_annotation = None
        self._dirty = True
        return True

    def redo(self) -> bool:
        """Redo last undone action."""
        if not self.redo_stack:
            return False
        self.undo_stack.append(copy.deepcopy(self.annotations))
        self.annotations = self.redo_stack.pop()
        self.selected_annotation = None
        self._dirty = True
        return True

    # ─── Tool selection ───────────────────────────────────

    def set_tool(self, tool: str) -> None:
        """Set current annotation tool."""
        valid = {"bbox", "mask", "polygon", "polyline", "keypoint", "cuboid_3d", "classification", "select", "smart_polygon"}
        if tool in valid:
            self.current_tool = tool

    # ─── Copy / Paste ────────────────────────────────────

    def copy_selected(self) -> None:
        """Deep copy all selected annotations into clipboard."""
        self.clipboard = copy.deepcopy(self.selected_annotations)

    def paste_clipboard(self) -> list:
        """Create new annotations from clipboard with fresh UUIDs and a small offset."""
        new_annotations = []
        for ann in self.clipboard:
            new_ann = copy.deepcopy(ann)
            new_ann.id = str(uuid.uuid4())
            # Apply small offset to bbox coordinates, clamped to 1.0
            if new_ann.bbox is not None:
                new_ann.bbox.x = min(new_ann.bbox.x + 0.02, 1.0)
                new_ann.bbox.y = min(new_ann.bbox.y + 0.02, 1.0)
            elif new_ann.polyline is not None and new_ann.polyline.points:
                new_ann.polyline.points = [
                    [min(p[0] + 0.02, 1.0), min(p[1] + 0.02, 1.0)]
                    for p in new_ann.polyline.points
                ]
            elif new_ann.keypoints is not None and new_ann.keypoints.points:
                new_ann.keypoints.points = [
                    [min(p[0] + 0.02, 1.0), min(p[1] + 0.02, 1.0)] + p[2:]
                    for p in new_ann.keypoints.points
                ]
            self.annotations.append(new_ann)
            new_annotations.append(new_ann)
        self._dirty = True
        return new_annotations

    # ─── Multi-select delete ─────────────────────────────

    def delete_selected_annotations(self) -> None:
        """Delete all annotations in selected_annotations from annotations list."""
        if not self.selected_annotations:
            return
        self._push_undo()
        for ann in self.selected_annotations:
            if ann in self.annotations:
                self.annotations.remove(ann)
        self.selected_annotations = []
        self._dirty = True

    # ─── Class visibility toggle ─────────────────────────

    def toggle_class_visibility(self, class_name: str) -> None:
        """Toggle class_name in/out of hidden_label_classes set."""
        if class_name in self.hidden_label_classes:
            self.hidden_label_classes.discard(class_name)
        else:
            self.hidden_label_classes.add(class_name)

    # ─── Reassign annotation label ───────────────────────

    def reassign_annotation_label(self, annotation: Annotation, label_class: LabelClass) -> None:
        """Change annotation's label to match the given label_class."""
        self._push_undo()
        annotation.label_id = label_class.id
        annotation.label_name = label_class.name
        self._dirty = True
