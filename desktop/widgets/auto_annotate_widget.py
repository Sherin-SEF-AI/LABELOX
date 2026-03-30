"""
LABELOX — Auto-annotate configuration dialog.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

import desktop.theme as T
from desktop.app import AppState
from desktop.workers import AutoAnnotateWorker
from core.models import ImageStatus


class AutoAnnotateDialog(QDialog):
    """Auto-annotation configuration and execution."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._worker = None
        self.setWindowTitle("Auto-Annotate")
        self.setMinimumWidth(420)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        form = QFormLayout()

        # Model
        self.model_combo = QComboBox()
        self.model_combo.addItems([
            "yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt",
        ])
        form.addRow("Model:", self.model_combo)

        # Device
        self.device_combo = QComboBox()
        self.device_combo.addItems(["auto", "cpu", "cuda"])
        form.addRow("Device:", self.device_combo)

        # Confidence
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.setValue(25)
        self.conf_label = QLabel("0.25")
        self.conf_slider.valueChanged.connect(
            lambda v: self.conf_label.setText(f"{v / 100:.2f}")
        )
        form.addRow("Confidence:", self.conf_slider)
        form.addRow("", self.conf_label)

        # Target
        self.target_combo = QComboBox()
        self.target_combo.addItems(["All unlabeled", "Selected images", "All in project"])
        form.addRow("Target:", self.target_combo)

        layout.addLayout(form)

        # Stats
        unlabeled = sum(1 for img in self.state.image_list if img.status == ImageStatus.UNLABELED)
        total = len(self.state.image_list)
        self.stats_label = QLabel(f"{unlabeled} unlabeled / {total} total images")
        self.stats_label.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT};")
        layout.addWidget(self.stats_label)

        # Progress
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        self.status_label = QLabel("")
        layout.addWidget(self.status_label)

        # Buttons
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.button(QDialogButtonBox.StandardButton.Ok).setText("Run")
        self.buttons.accepted.connect(self._on_run)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)

    def _on_run(self):
        target = self.target_combo.currentText()
        if target == "All unlabeled":
            image_ids = [
                img.id for img in self.state.image_list
                if img.status == ImageStatus.UNLABELED
            ]
        elif target == "All in project":
            image_ids = [img.id for img in self.state.image_list]
        elif target == "Selected images":
            image_ids = self.state.selected_image_ids
            if not image_ids:
                QMessageBox.information(self, "No Selection",
                    "No images selected in the Image Browser.\n"
                    "Use Ctrl+click or Shift+click to select images first.")
                return

        if not image_ids:
            QMessageBox.information(self, "Nothing to do", "No images to auto-annotate.")
            return

        self.progress.setVisible(True)
        self.progress.setRange(0, len(image_ids))
        self.buttons.setEnabled(False)
        self.status_label.setText("Running...")

        self._worker = AutoAnnotateWorker(
            self.state,
            image_ids,
            model_path=self.model_combo.currentText(),
            conf_threshold=self.conf_slider.value() / 100,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, current: int, total: int):
        self.progress.setValue(current)
        self.status_label.setText(f"{current} / {total} images processed")

    def _on_finished(self, results: dict):
        self.buttons.setEnabled(True)
        self.status_label.setText(
            f"Done: {results.get('processed', 0)} processed, "
            f"{results.get('total_detections', 0)} detections"
        )
        QMessageBox.information(
            self, "Auto-Annotate Complete",
            f"Processed: {results.get('processed', 0)}\n"
            f"Skipped: {results.get('skipped', 0)}\n"
            f"Total detections: {results.get('total_detections', 0)}",
        )

    def _on_error(self, msg: str):
        self.buttons.setEnabled(True)
        self.status_label.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Error", msg)
