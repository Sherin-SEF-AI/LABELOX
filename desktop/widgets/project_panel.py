"""
LABELOX — Project creation and opening dialogs.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QTextEdit,
    QVBoxLayout,
)

from desktop.app import AppState
from core.models import AnnotationType, LabelClass


# ─── Annotation templates ─────────────────────────────────

TEMPLATES = {
    "Standard Indian Road Scene": [
        LabelClass(name="car", color="#e94560", annotation_types=[AnnotationType.BBOX]),
        LabelClass(name="motorcycle", color="#f5a623", annotation_types=[AnnotationType.BBOX]),
        LabelClass(name="person", color="#4ecca3", annotation_types=[AnnotationType.BBOX]),
        LabelClass(name="bus", color="#3498db", annotation_types=[AnnotationType.BBOX]),
        LabelClass(name="truck", color="#9b59b6", annotation_types=[AnnotationType.BBOX]),
        LabelClass(name="bicycle", color="#1abc9c", annotation_types=[AnnotationType.BBOX]),
        LabelClass(name="traffic_light", color="#e67e22", annotation_types=[AnnotationType.BBOX]),
        LabelClass(name="cow", color="#2ecc71", annotation_types=[AnnotationType.BBOX]),
        LabelClass(name="dog", color="#f39c12", annotation_types=[AnnotationType.BBOX]),
    ],
    "Rover Navigation": [
        LabelClass(name="obstacle", color="#e94560", annotation_types=[AnnotationType.BBOX]),
        LabelClass(name="free_space", color="#4ecca3", annotation_types=[AnnotationType.POLYGON]),
        LabelClass(name="lane_left", color="#f5a623", annotation_types=[AnnotationType.POLYLINE]),
        LabelClass(name="lane_right", color="#3498db", annotation_types=[AnnotationType.POLYLINE]),
        LabelClass(name="road_boundary", color="#9b59b6", annotation_types=[AnnotationType.POLYLINE]),
    ],
    "Empty (custom)": [],
}


class NewProjectDialog(QDialog):
    """Create a new project."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.setWindowTitle("New Project")
        self.setMinimumWidth(400)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        form = QFormLayout()
        self.name_input = QLineEdit()
        self.name_input.setPlaceholderText("Project name")
        form.addRow("Name:", self.name_input)

        self.desc_input = QTextEdit()
        self.desc_input.setMaximumHeight(80)
        self.desc_input.setPlaceholderText("Description (optional)")
        form.addRow("Description:", self.desc_input)

        layout.addLayout(form)

        # Template selector
        layout.addWidget(QLabel("Label class template:"))
        self.template_list = QListWidget()
        for name in TEMPLATES:
            self.template_list.addItem(name)
        self.template_list.setCurrentRow(0)
        layout.addWidget(self.template_list)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_create)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _on_create(self):
        name = self.name_input.text().strip()
        if not name:
            QMessageBox.warning(self, "Error", "Project name is required.")
            return

        desc = self.desc_input.toPlainText().strip()
        template_name = self.template_list.currentItem().text()
        label_classes = list(TEMPLATES.get(template_name, []))

        from core.project_manager import create_project
        project = create_project(
            name=name,
            description=desc,
            label_classes=label_classes,
            annotation_types=[AnnotationType.BBOX, AnnotationType.POLYGON, AnnotationType.POLYLINE],
            db_session=self.state.db_session,
        )
        self.state.load_project(project)
        self.accept()


class OpenProjectDialog(QDialog):
    """Open an existing project."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self.setWindowTitle("Open Project")
        self.setMinimumWidth(400)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("Select a project:"))

        self.project_list = QListWidget()
        self._populate_projects()
        layout.addWidget(self.project_list)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_open)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _populate_projects(self):
        from core.project_manager import list_projects
        projects = list_projects(self.state.db_session)
        for p in projects:
            text = f"{p.name}  ({p.image_count} images, {p.annotated_count} annotated)"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, p)
            self.project_list.addItem(item)

    def _on_open(self):
        item = self.project_list.currentItem()
        if not item:
            return
        project = item.data(Qt.ItemDataRole.UserRole)
        self.state.load_project(project)
        self.accept()
