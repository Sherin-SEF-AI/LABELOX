"""
LABELOX — Import Annotations dialog.

Supports YOLO, COCO JSON, CVAT XML, Pascal VOC formats.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)
from loguru import logger

import desktop.theme as T
from desktop.app import AppState


class ImportAnnotationsDialog(QDialog):
    """Dialog to import annotations from YOLO / COCO / CVAT / Pascal VOC."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._worker = None
        self.setWindowTitle("Import Annotations")
        self.setMinimumWidth(480)
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        # ── Format selector ──
        fmt_group = QGroupBox("Format")
        fmt_layout = QFormLayout()
        self.fmt_combo = QComboBox()
        self.fmt_combo.addItems(["YOLO (.txt labels)", "COCO JSON", "CVAT XML 1.1", "Pascal VOC"])
        self.fmt_combo.currentIndexChanged.connect(self._on_format_changed)
        fmt_layout.addRow("Format:", self.fmt_combo)
        fmt_group.setLayout(fmt_layout)
        layout.addWidget(fmt_group)

        # ── File paths (dynamic per format) ──
        paths_group = QGroupBox("Annotation Files")
        self.paths_layout = QFormLayout()
        paths_group.setLayout(self.paths_layout)
        layout.addWidget(paths_group)

        # YOLO rows
        self._yolo_label_dir = self._path_row("Labels dir:", "Select YOLO labels directory", directory=True)
        self._yolo_image_dir = self._path_row("Images dir:", "Select images directory (for matching)", directory=True)
        self._yolo_classes   = self._path_row("Classes file:", "Select classes.txt or dataset.yaml")

        # COCO row
        self._coco_json = self._path_row("JSON file:", "Select COCO JSON file (*.json)")

        # CVAT row
        self._cvat_xml = self._path_row("XML file:", "Select CVAT annotations.xml file")

        # VOC row
        self._voc_dir = self._path_row("XML directory:", "Select Pascal VOC XML directory", directory=True)

        self._rebuild_path_rows()

        # ── Merge strategy ──
        merge_group = QGroupBox("Merge Strategy")
        merge_layout = QFormLayout()
        self.merge_combo = QComboBox()
        self.merge_combo.addItems([
            "Replace all annotations",
            "Keep manual + add imported",
            "Skip already annotated images",
        ])
        merge_layout.addRow("Strategy:", self.merge_combo)
        self.preview_label = QLabel("Select files to preview annotation count.")
        self.preview_label.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 11px;")
        merge_layout.addRow(self.preview_label)
        merge_group.setLayout(merge_layout)
        layout.addWidget(merge_group)

        # ── Progress ──
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        layout.addWidget(self.progress_bar)

        self.status_label = QLabel("")
        self.status_label.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 11px;")
        layout.addWidget(self.status_label)

        # ── Buttons ──
        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_import = QPushButton("Import Annotations")
        self.btn_import.setStyleSheet(T.primary_button_style())
        self.btn_import.clicked.connect(self._on_import)
        btn_row.addWidget(self.btn_import)
        btn_cancel = QPushButton("Close")
        btn_cancel.clicked.connect(self.accept)
        btn_row.addWidget(btn_cancel)
        layout.addLayout(btn_row)

    # ── Path row builder ──

    def _path_row(self, label: str, tooltip: str, directory: bool = False) -> dict:
        edit = QLineEdit()
        edit.setPlaceholderText(tooltip)
        btn = QPushButton("Browse")
        btn.setFixedWidth(70)
        row = QHBoxLayout()
        row.addWidget(edit, 1)
        row.addWidget(btn)
        btn.clicked.connect(lambda _, e=edit, d=directory: self._browse(e, d))
        return {"label": label, "edit": edit, "row": row, "dir": directory}

    def _browse(self, edit: QLineEdit, directory: bool):
        if directory:
            path = QFileDialog.getExistingDirectory(self, "Select Directory")
        else:
            path, _ = QFileDialog.getOpenFileName(
                self, "Select File", "",
                "All Files (*)"
            )
        if path:
            edit.setText(path)

    def _rebuild_path_rows(self):
        # Clear all rows
        while self.paths_layout.rowCount():
            self.paths_layout.removeRow(0)

        fmt = self.fmt_combo.currentIndex()
        if fmt == 0:  # YOLO
            for r in [self._yolo_label_dir, self._yolo_image_dir, self._yolo_classes]:
                self.paths_layout.addRow(r["label"], r["row"])
        elif fmt == 1:  # COCO
            self.paths_layout.addRow(self._coco_json["label"], self._coco_json["row"])
        elif fmt == 2:  # CVAT
            self.paths_layout.addRow(self._cvat_xml["label"], self._cvat_xml["row"])
        elif fmt == 3:  # VOC
            self.paths_layout.addRow(self._voc_dir["label"], self._voc_dir["row"])

    def _on_format_changed(self):
        self._rebuild_path_rows()

    # ── Import ──

    def _on_import(self):
        if not self.state.project:
            QMessageBox.warning(self, "No Project", "Open a project first.")
            return

        fmt_idx = self.fmt_combo.currentIndex()
        fmt_keys = ["yolo", "coco", "cvat", "voc"]
        fmt = fmt_keys[fmt_idx]

        # Validate and collect paths
        paths = {}
        if fmt == "yolo":
            ld = self._yolo_label_dir["edit"].text().strip()
            imd = self._yolo_image_dir["edit"].text().strip()
            cf = self._yolo_classes["edit"].text().strip()
            if not ld or not imd or not cf:
                QMessageBox.warning(self, "Missing Fields", "Fill in all three YOLO fields.")
                return
            paths = {"label_dir": ld, "image_dir": imd, "classes_file": cf}
        elif fmt == "coco":
            jp = self._coco_json["edit"].text().strip()
            if not jp:
                QMessageBox.warning(self, "Missing Field", "Select the COCO JSON file.")
                return
            paths = {"json_path": jp}
        elif fmt == "cvat":
            xp = self._cvat_xml["edit"].text().strip()
            if not xp:
                QMessageBox.warning(self, "Missing Field", "Select the CVAT XML file.")
                return
            paths = {"xml_path": xp}
        elif fmt == "voc":
            vd = self._voc_dir["edit"].text().strip()
            if not vd:
                QMessageBox.warning(self, "Missing Field", "Select the Pascal VOC directory.")
                return
            paths = {"xml_dir": vd}

        merge_map = ["replace", "keep_manual", "skip_annotated"]
        merge = merge_map[self.merge_combo.currentIndex()]

        self.btn_import.setEnabled(False)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self.status_label.setText("Starting import...")

        from desktop.workers import ImportAnnotationsWorker
        self._worker = ImportAnnotationsWorker(
            fmt=fmt,
            paths=paths,
            project_id=self.state.project.id,
            merge_strategy=merge,
            parent=self,
        )
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_progress(self, current: int, total: int, filename: str):
        if total > 0:
            self.progress_bar.setValue(int(current / total * 100))
        self.status_label.setText(f"Processing {current}/{total}: {filename}")

    def _on_finished(self, ann_count: int, matched: int):
        self.progress_bar.setValue(100)
        self.status_label.setText(
            f"Done — imported {ann_count} annotations across {matched} images."
        )
        self.btn_import.setEnabled(True)
        self.state.reload_image_list()
        # Refresh canvas if image is loaded
        parent = self.parent()
        while parent:
            if hasattr(parent, "_update_image_display"):
                parent._update_image_display()
                break
            parent = parent.parent()

    def _on_error(self, msg: str):
        self.progress_bar.setVisible(False)
        self.btn_import.setEnabled(True)
        self.status_label.setText(f"Error: {msg}")
        QMessageBox.critical(self, "Import Error", msg)
