"""
LABELOX — Export configuration dialog.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSlider,
    QVBoxLayout,
)

from desktop.app import AppState
from core.models import ExportFormat


class ExportDialog(QDialog):
    """Export configuration dialog."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._worker = None
        self.setWindowTitle("Export Annotations")
        self.setMinimumWidth(450)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)

        form = QFormLayout()

        # Format
        self.format_combo = QComboBox()
        for fmt in ExportFormat:
            self.format_combo.addItem(fmt.value.upper(), fmt)
        form.addRow("Format:", self.format_combo)

        # Output dir
        dir_row = QHBoxLayout()
        self.dir_input = QLineEdit()
        self.dir_input.setPlaceholderText("Select output directory...")
        btn_browse = QPushButton("Browse")
        btn_browse.clicked.connect(self._browse_dir)
        dir_row.addWidget(self.dir_input, 1)
        dir_row.addWidget(btn_browse)
        form.addRow("Output:", dir_row)

        # Options
        self.chk_images = QCheckBox("Include images")
        self.chk_images.setChecked(True)
        form.addRow("", self.chk_images)

        self.chk_auto = QCheckBox("Include auto-annotations")
        self.chk_auto.setChecked(True)
        form.addRow("", self.chk_auto)

        self.chk_only_reviewed = QCheckBox("Only reviewed images")
        form.addRow("", self.chk_only_reviewed)

        self.chk_split = QCheckBox("Train/Val split")
        self.chk_split.setChecked(True)
        form.addRow("", self.chk_split)

        self.train_slider = QSlider(Qt.Orientation.Horizontal)
        self.train_slider.setRange(50, 95)
        self.train_slider.setValue(80)
        self.train_label = QLabel("80%")
        self.train_slider.valueChanged.connect(
            lambda v: self.train_label.setText(f"{v}%")
        )
        form.addRow("Train ratio:", self.train_slider)
        form.addRow("", self.train_label)

        layout.addLayout(form)

        # Buttons
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._on_export)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _browse_dir(self):
        path = QFileDialog.getExistingDirectory(self, "Select Output Directory")
        if path:
            self.dir_input.setText(path)

    def _on_export(self):
        output_dir = self.dir_input.text().strip()
        if not output_dir:
            QMessageBox.warning(self, "Error", "Select an output directory.")
            return

        fmt = self.format_combo.currentData()
        project = self.state.project

        # Gather images, optionally filtering by review status
        from core.annotation_engine import get_annotations
        from core.models import ImageStatus

        images = self.state.image_list
        if self.chk_only_reviewed.isChecked():
            images = [img for img in images if img.status == ImageStatus.REVIEWED.value]

        annotations = {}
        for img in images:
            anns = get_annotations(img.id, self.state.db_session)
            if anns:
                annotations[img.id] = anns

        split = (self.train_slider.value() / 100, 1 - self.train_slider.value() / 100)

        from core.exporter import (
            export_coco, export_csv, export_cvat_xml, export_pascal_voc, export_yolo,
        )
        import os

        # Build export function + kwargs based on format
        if fmt == ExportFormat.YOLO:
            export_func = export_yolo
            kwargs = dict(project=project, images=images, annotations=annotations,
                          output_dir=output_dir,
                          include_images=self.chk_images.isChecked(), split=split)
        elif fmt == ExportFormat.COCO:
            export_func = export_coco
            kwargs = dict(project=project, images=images, annotations=annotations,
                          output_dir=output_dir, split=split)
        elif fmt == ExportFormat.CVAT_XML:
            export_func = export_cvat_xml
            kwargs = dict(project=project, images=images, annotations=annotations,
                          output_path=os.path.join(output_dir, "annotations.xml"))
        elif fmt == ExportFormat.PASCAL_VOC:
            export_func = export_pascal_voc
            kwargs = dict(project=project, images=images, annotations=annotations,
                          output_dir=output_dir)
        elif fmt == ExportFormat.CSV:
            export_func = export_csv
            kwargs = dict(project=project, images=images, annotations=annotations,
                          output_path=os.path.join(output_dir, "annotations.csv"))
        else:
            QMessageBox.warning(self, "Error", f"Unknown format: {fmt}")
            return

        # Disable buttons during export
        for btn in self.findChildren(QDialogButtonBox):
            btn.setEnabled(False)

        # Launch background worker
        from desktop.workers import ExportWorker

        self._worker = ExportWorker(self.state, export_func, kwargs)
        self._worker.finished.connect(self._on_export_finished)
        self._worker.error.connect(self._on_export_error)
        self._worker.start()

    def _on_export_finished(self, result):
        QMessageBox.information(
            self, "Export Complete",
            f"Exported {result.total_annotations} annotations "
            f"from {result.total_images} images\n"
            f"Time: {result.export_time_seconds:.1f}s",
        )
        self.accept()

    def _on_export_error(self, msg):
        QMessageBox.critical(self, "Export Failed", msg)
        for btn in self.findChildren(QDialogButtonBox):
            btn.setEnabled(True)
