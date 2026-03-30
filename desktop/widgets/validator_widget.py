"""
LABELOX -- AI Annotation Validator dialog.

Run validation checks, display issue table, click to navigate.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from loguru import logger

import desktop.theme as T
from desktop.app import AppState


_SEVERITY_COLORS = {
    "error": T.ERROR,
    "warning": T.WARNING,
}

_TYPE_LABELS = {
    "tiny_box": "Tiny Box",
    "oversized_box": "Oversized",
    "extreme_aspect": "Aspect Ratio",
    "overlap": "Overlap",
    "low_confidence": "Low Conf",
    "missing_detection": "Missing",
}


class ValidatorDialog(QDialog):
    """Modal dialog for annotation validation."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._report = None
        self._worker = None
        self._main_window = parent

        self.setWindowTitle("Annotation Validator")
        self.setMinimumSize(700, 500)
        self.resize(800, 550)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Header
        header = QLabel("AI ANNOTATION VALIDATOR")
        header.setStyleSheet(f"font-weight: bold; font-size: 14px; color: {T.SUCCESS};")
        layout.addWidget(header)

        desc = QLabel("Scan annotations for quality issues: tiny/oversized boxes, duplicates, low confidence, and missing objects.")
        desc.setWordWrap(True)
        desc.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 11px;")
        layout.addWidget(desc)

        # Options row
        opts_row = QHBoxLayout()
        opts_row.setSpacing(12)
        self.chk_tiny = QCheckBox("Tiny boxes")
        self.chk_tiny.setChecked(True)
        self.chk_oversized = QCheckBox("Oversized")
        self.chk_oversized.setChecked(True)
        self.chk_aspect = QCheckBox("Aspect ratio")
        self.chk_aspect.setChecked(True)
        self.chk_overlap = QCheckBox("Overlaps")
        self.chk_overlap.setChecked(True)
        self.chk_low_conf = QCheckBox("Low confidence")
        self.chk_low_conf.setChecked(True)
        self.chk_missing = QCheckBox("Missing (YOLO)")
        self.chk_missing.setChecked(False)
        self.chk_missing.setToolTip("Run YOLO to detect potentially missed objects (slower)")
        for cb in (self.chk_tiny, self.chk_oversized, self.chk_aspect,
                   self.chk_overlap, self.chk_low_conf, self.chk_missing):
            opts_row.addWidget(cb)
        opts_row.addStretch()
        layout.addLayout(opts_row)

        # Run button + progress
        run_row = QHBoxLayout()
        self.btn_run = QPushButton("Run Validation")
        self.btn_run.setStyleSheet(T.primary_button_style())
        self.btn_run.clicked.connect(self._on_run)
        run_row.addWidget(self.btn_run)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setVisible(False)
        self.progress.setFixedHeight(8)
        self.progress.setTextVisible(False)
        run_row.addWidget(self.progress, 1)
        layout.addLayout(run_row)

        # Summary bar
        self.summary_label = QLabel("")
        self.summary_label.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 11px;")
        layout.addWidget(self.summary_label)

        # Type breakdown (chips)
        self.breakdown_widget = QWidget()
        self.breakdown_layout = QHBoxLayout(self.breakdown_widget)
        self.breakdown_layout.setContentsMargins(0, 0, 0, 0)
        self.breakdown_layout.setSpacing(6)
        self.breakdown_widget.setVisible(False)
        layout.addWidget(self.breakdown_widget)

        # Issues table
        self.table = QTableWidget()
        self.table.setColumnCount(5)
        self.table.setHorizontalHeaderLabels(["Sev", "Type", "Image", "Description", "Ann ID"])
        self.table.setAlternatingRowColors(True)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.setColumnWidth(0, 40)
        self.table.setColumnWidth(1, 90)
        self.table.setColumnWidth(2, 140)
        self.table.setColumnWidth(4, 80)
        self.table.doubleClicked.connect(self._on_row_double_clicked)
        layout.addWidget(self.table, 1)

        # Close button
        btn_close = QPushButton("Close")
        btn_close.clicked.connect(self.close)
        close_row = QHBoxLayout()
        close_row.addStretch()
        close_row.addWidget(btn_close)
        layout.addLayout(close_row)

    def _on_run(self):
        if not self.state.project:
            return

        self.btn_run.setEnabled(False)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.summary_label.setText("Scanning...")
        self.table.setRowCount(0)

        from desktop.workers import ValidatorWorker
        self._worker = ValidatorWorker(
            project_id=self.state.project.id,
            check_missing=self.chk_missing.isChecked(),
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, current: int, total: int):
        if total > 0:
            self.progress.setValue(int(current / total * 100))

    def _on_finished(self, report):
        self._report = report
        self.btn_run.setEnabled(True)
        self.progress.setValue(100)

        # Filter issues based on checkboxes
        enabled_types = set()
        if self.chk_tiny.isChecked():
            enabled_types.add("tiny_box")
        if self.chk_oversized.isChecked():
            enabled_types.add("oversized_box")
        if self.chk_aspect.isChecked():
            enabled_types.add("extreme_aspect")
        if self.chk_overlap.isChecked():
            enabled_types.add("overlap")
        if self.chk_low_conf.isChecked():
            enabled_types.add("low_confidence")
        if self.chk_missing.isChecked():
            enabled_types.add("missing_detection")

        filtered = [i for i in report.issues if i.issue_type in enabled_types]

        # Summary
        errors = sum(1 for i in filtered if i.severity == "error")
        warnings = sum(1 for i in filtered if i.severity == "warning")
        self.summary_label.setText(
            f"Scanned {report.total_images_scanned} images — "
            f"{len(filtered)} issues ({errors} errors, {warnings} warnings)"
        )
        if errors > 0:
            self.summary_label.setStyleSheet(f"color: {T.ERROR}; font-size: 11px; font-weight: bold;")
        elif warnings > 0:
            self.summary_label.setStyleSheet(f"color: {T.WARNING}; font-size: 11px; font-weight: bold;")
        else:
            self.summary_label.setStyleSheet(f"color: {T.SUCCESS}; font-size: 11px; font-weight: bold;")

        # Breakdown chips
        while self.breakdown_layout.count():
            item = self.breakdown_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        for issue_type, count in sorted(report.issues_by_type.items()):
            if issue_type not in enabled_types:
                continue
            label = _TYPE_LABELS.get(issue_type, issue_type)
            chip = QLabel(f"  {label}: {count}  ")
            chip.setStyleSheet(T.chip_style())
            self.breakdown_layout.addWidget(chip)
        self.breakdown_layout.addStretch()
        self.breakdown_widget.setVisible(bool(report.issues_by_type))

        # Populate table
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(filtered))
        for row, issue in enumerate(filtered):
            # Severity icon
            sev_item = QTableWidgetItem("!" if issue.severity == "error" else "~")
            sev_item.setForeground(QColor(_SEVERITY_COLORS.get(issue.severity, T.ON_SURFACE_VARIANT)))
            sev_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            sev_item.setData(Qt.ItemDataRole.UserRole, issue.image_id)
            sev_item.setData(Qt.ItemDataRole.UserRole + 1, issue.annotation_id)
            self.table.setItem(row, 0, sev_item)

            # Type
            type_item = QTableWidgetItem(_TYPE_LABELS.get(issue.issue_type, issue.issue_type))
            self.table.setItem(row, 1, type_item)

            # Image name
            self.table.setItem(row, 2, QTableWidgetItem(issue.image_name))

            # Description
            self.table.setItem(row, 3, QTableWidgetItem(issue.description))

            # Annotation ID (short)
            ann_id = issue.annotation_id[:8] if issue.annotation_id else "-"
            self.table.setItem(row, 4, QTableWidgetItem(ann_id))

        self.table.setSortingEnabled(True)
        logger.info(f"Validation complete: {len(filtered)} issues found")

    def _on_error(self, msg: str):
        self.btn_run.setEnabled(True)
        self.progress.setVisible(False)
        self.summary_label.setText(f"Error: {msg}")
        self.summary_label.setStyleSheet(f"color: {T.ERROR}; font-size: 11px;")
        logger.error(f"Validation failed: {msg}")

    def _on_row_double_clicked(self, index):
        """Navigate to the image (and optionally select the annotation) on double-click."""
        row = index.row()
        sev_item = self.table.item(row, 0)
        if not sev_item:
            return

        image_id = sev_item.data(Qt.ItemDataRole.UserRole)
        annotation_id = sev_item.data(Qt.ItemDataRole.UserRole + 1)

        if not image_id or not self._main_window:
            return

        # Find image index in state
        for i, img in enumerate(self.state.image_list):
            if img.id == image_id:
                if self.state.load_image(i):
                    # Select the specific annotation if possible
                    if annotation_id and self.state.annotations:
                        for ann in self.state.annotations:
                            if ann.id == annotation_id:
                                self.state.selected_annotations = [ann]
                                break

                    if hasattr(self._main_window, "_update_image_display"):
                        self._main_window._update_image_display()
                break
