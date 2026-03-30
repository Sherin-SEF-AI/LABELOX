"""LABELOX — Preferences dialog."""

from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout,
    QLabel, QLineEdit, QSpinBox, QVBoxLayout,
)
import desktop.theme as T


class PreferencesDialog(QDialog):
    def __init__(self, state, settings: QSettings, parent=None):
        super().__init__(parent)
        self.state = state
        self.settings = settings
        self.setWindowTitle("Preferences")
        self.setMinimumWidth(400)
        self._setup_ui()
        self._load_current()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        form = QFormLayout()

        self.annotator_input = QLineEdit()
        form.addRow("Annotator Name:", self.annotator_input)

        self.chk_autosave = QCheckBox("Auto-save on image navigation")
        form.addRow("", self.chk_autosave)

        self.default_model = QComboBox()
        self.default_model.addItems(["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
        form.addRow("Default YOLO Model:", self.default_model)

        self.grid_divisions = QSpinBox()
        self.grid_divisions.setRange(2, 50)
        self.grid_divisions.setValue(10)
        form.addRow("Grid Divisions:", self.grid_divisions)

        self.undo_limit = QSpinBox()
        self.undo_limit.setRange(10, 200)
        self.undo_limit.setValue(50)
        form.addRow("Undo Stack Limit:", self.undo_limit)

        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _load_current(self):
        self.annotator_input.setText(self.settings.value("annotator_name", "default"))
        self.chk_autosave.setChecked(self.settings.value("autosave", True, type=bool))
        model = self.settings.value("default_model", "yolov8n.pt")
        idx = self.default_model.findText(model)
        if idx >= 0:
            self.default_model.setCurrentIndex(idx)
        self.grid_divisions.setValue(self.settings.value("grid_divisions", 10, type=int))
        self.undo_limit.setValue(self.settings.value("undo_limit", 50, type=int))

    def _on_accept(self):
        self.settings.setValue("annotator_name", self.annotator_input.text().strip() or "default")
        self.settings.setValue("autosave", self.chk_autosave.isChecked())
        self.settings.setValue("default_model", self.default_model.currentText())
        self.settings.setValue("grid_divisions", self.grid_divisions.value())
        self.settings.setValue("undo_limit", self.undo_limit.value())
        self.accept()
