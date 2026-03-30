"""
LABELOX — Properties panel: selected annotation details.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QProgressBar,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import desktop.theme as T
from desktop.app import AppState
from core.models import AnnotationType


def _mono_label(text: str = "-") -> QLabel:
    """Return a label with monospace styling for numeric values."""
    lbl = QLabel(text)
    lbl.setStyleSheet(T.mono_label_style())
    lbl.setToolTip("Click to copy")
    lbl.setCursor(Qt.CursorShape.IBeamCursor)
    return lbl


def _make_copyable(label: QLabel):
    """Make a label copy its text to clipboard on click."""
    def _copy(_event, lbl=label):
        QApplication.clipboard().setText(lbl.text())
    label.mousePressEvent = _copy


def _make_coord_spinbox() -> QDoubleSpinBox:
    """Create a coordinate spinbox for normalized 0-1 values."""
    sb = QDoubleSpinBox()
    sb.setRange(0.0000, 1.0000)
    sb.setSingleStep(0.001)
    sb.setDecimals(4)
    sb.setStyleSheet(
        f"font-family: {T.FONT_MONO}; font-size: 12px;"
    )
    return sb


class PropertiesPanel(QWidget):
    """Right sidebar — details of selected annotation and current image."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._updating = False  # guard against feedback loops
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 2, 4, 2)
        layout.setSpacing(4)

        # ── Image info ──
        img_group = QGroupBox("Image")
        img_layout = QFormLayout()
        img_layout.setSpacing(3)
        img_layout.setContentsMargins(4, 4, 4, 4)
        self.lbl_filename = QLabel("-")
        self.lbl_filename.setWordWrap(True)
        self.lbl_dimensions = _mono_label()
        _make_copyable(self.lbl_dimensions)
        self.lbl_status = QLabel("-")

        # Blur: score + inline bar
        blur_row = QWidget()
        blur_lay = QHBoxLayout(blur_row)
        blur_lay.setContentsMargins(0, 0, 0, 0)
        blur_lay.setSpacing(4)
        self.lbl_blur = QLabel("-")
        self.blur_bar = QProgressBar()
        self.blur_bar.setRange(0, 500)
        self.blur_bar.setValue(0)
        self.blur_bar.setMaximumHeight(5)
        self.blur_bar.setMaximumWidth(80)
        self.blur_bar.setTextVisible(False)
        blur_lay.addWidget(self.lbl_blur)
        blur_lay.addWidget(self.blur_bar)
        blur_lay.addStretch()

        self.lbl_scene = QLabel("-")
        img_layout.addRow("File:", self.lbl_filename)
        img_layout.addRow("Size:", self.lbl_dimensions)
        img_layout.addRow("Status:", self.lbl_status)
        img_layout.addRow("Blur:", blur_row)
        img_layout.addRow("Scene:", self.lbl_scene)
        img_group.setLayout(img_layout)
        layout.addWidget(img_group)

        # ── Annotation info ──
        ann_group = QGroupBox("Selected Annotation")
        ann_group_layout = QVBoxLayout()
        ann_group_layout.setContentsMargins(4, 4, 4, 4)
        ann_group_layout.setSpacing(0)

        self.ann_empty_label = QLabel("Select an annotation to view properties")
        self.ann_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ann_empty_label.setStyleSheet(
            f"color: {T.ON_SURFACE_MUTED}; font-size: 10px; padding: 4px;"
        )
        ann_group_layout.addWidget(self.ann_empty_label)

        # Form (single widget for toggle)
        self._ann_form_widget = QWidget()
        ann_layout = QFormLayout(self._ann_form_widget)
        ann_layout.setSpacing(3)
        ann_layout.setContentsMargins(0, 0, 0, 0)

        self.lbl_ann_type = QLabel("-")
        self.lbl_ann_type.setStyleSheet(T.chip_style())

        # Label class reassignment combo box
        self.cmb_ann_label = QComboBox()
        self.cmb_ann_label.currentIndexChanged.connect(self._on_label_changed)

        self.lbl_ann_conf = _mono_label()
        self.lbl_ann_auto = QLabel("-")
        self.lbl_ann_track = _mono_label()
        _make_copyable(self.lbl_ann_track)

        # BBox coordinate spinboxes
        self._bbox_widget = QWidget()
        bbox_form = QFormLayout(self._bbox_widget)
        bbox_form.setSpacing(2)
        bbox_form.setContentsMargins(0, 0, 0, 0)

        self.spin_x = _make_coord_spinbox()
        self.spin_y = _make_coord_spinbox()
        self.spin_w = _make_coord_spinbox()
        self.spin_h = _make_coord_spinbox()

        self.spin_x.valueChanged.connect(self._on_bbox_changed)
        self.spin_y.valueChanged.connect(self._on_bbox_changed)
        self.spin_w.valueChanged.connect(self._on_bbox_changed)
        self.spin_h.valueChanged.connect(self._on_bbox_changed)

        bbox_form.addRow("X:", self.spin_x)
        bbox_form.addRow("Y:", self.spin_y)
        bbox_form.addRow("W:", self.spin_w)
        bbox_form.addRow("H:", self.spin_h)

        self.txt_comment = QLineEdit()
        self.txt_comment.setPlaceholderText("Add comment...")
        self.txt_comment.editingFinished.connect(self._on_comment_changed)

        ann_layout.addRow("Type:", self.lbl_ann_type)
        ann_layout.addRow("Label:", self.cmb_ann_label)
        ann_layout.addRow("Conf:", self.lbl_ann_conf)
        ann_layout.addRow("Auto:", self.lbl_ann_auto)
        ann_layout.addRow("Track:", self.lbl_ann_track)
        ann_layout.addRow("BBox:", self._bbox_widget)
        ann_layout.addRow("Note:", self.txt_comment)
        ann_group_layout.addWidget(self._ann_form_widget)

        ann_group.setLayout(ann_group_layout)
        layout.addWidget(ann_group)

        # ── Polygon / Keypoint coordinate table ──
        self._points_group = QGroupBox("Points")
        points_layout = QVBoxLayout()
        points_layout.setContentsMargins(4, 4, 4, 4)
        points_layout.setSpacing(0)

        self.points_table = QTableWidget()
        self.points_table.setAlternatingRowColors(True)
        self.points_table.setStyleSheet(
            f"QTableWidget {{ background: {T.SURFACE_CONTAINER_LOW}; "
            f"color: {T.ON_SURFACE}; gridline-color: {T.OUTLINE_VARIANT}; "
            f"alternate-background-color: {T.SURFACE_CONTAINER}; }}"
            f"QTableWidget::item {{ font-family: {T.FONT_MONO}; font-size: 11px; }}"
        )
        self.points_table.verticalHeader().setVisible(False)
        self.points_table.horizontalHeader().setStretchLastSection(True)
        self.points_table.cellChanged.connect(self._on_point_cell_changed)

        points_layout.addWidget(self.points_table)
        self._points_group.setLayout(points_layout)
        layout.addWidget(self._points_group)

        layout.addStretch()

        # Initial state
        self.ann_empty_label.setVisible(True)
        self._ann_form_widget.setVisible(False)
        self._points_group.setVisible(False)

    def refresh(self):
        """Update display from current state."""
        self._refresh_image_info()
        self._refresh_annotation_info()

    def _refresh_image_info(self):
        img = self.state.current_image
        if not img:
            self.lbl_filename.setText("-")
            self.lbl_dimensions.setText("-")
            self.lbl_status.setText("-")
            self.lbl_blur.setText("-")
            self.blur_bar.setValue(0)
            self.blur_bar.setStyleSheet("")
            self.lbl_scene.setText("-")
            return

        self.lbl_filename.setText(img.file_name)
        self.lbl_dimensions.setText(f"{img.width} × {img.height}")

        color = T.STATUS_COLORS.get(img.status.value, T.ON_SURFACE)
        self.lbl_status.setText(f'<span style="color:{color}">{img.status.value}</span>')

        if img.blur_score is not None:
            score = int(img.blur_score)
            rating = "sharp" if score > 200 else "ok" if score > 50 else "blurry"
            bar_color = T.SUCCESS if score > 200 else T.WARNING if score > 50 else T.ERROR
            self.lbl_blur.setText(f"{score} ({rating})")
            self.blur_bar.setValue(min(score, 500))
            self.blur_bar.setStyleSheet(
                f"QProgressBar::chunk {{ background-color: {bar_color}; border-radius: 0px; }}"
            )
        else:
            self.lbl_blur.setText("-")
            self.blur_bar.setValue(0)

        self.lbl_scene.setText(img.scene_class or "-")

    def _refresh_annotation_info(self):
        ann = self.state.selected_annotation
        if not ann:
            self.ann_empty_label.setVisible(True)
            self._ann_form_widget.setVisible(False)
            self._points_group.setVisible(False)
            return

        self.ann_empty_label.setVisible(False)
        self._ann_form_widget.setVisible(True)

        self._updating = True  # block signal feedback

        self.lbl_ann_type.setText(ann.annotation_type.value.upper())

        # Populate label combo from project label classes
        self.cmb_ann_label.blockSignals(True)
        self.cmb_ann_label.clear()
        current_idx = 0
        if self.state.project and self.state.project.label_classes:
            for i, lc in enumerate(self.state.project.label_classes):
                self.cmb_ann_label.addItem(lc.name, lc.id)
                if lc.id == ann.label_id:
                    current_idx = i
        else:
            # Fallback: show current label name
            self.cmb_ann_label.addItem(ann.label_name, ann.label_id)
        self.cmb_ann_label.setCurrentIndex(current_idx)
        self.cmb_ann_label.blockSignals(False)

        self.lbl_ann_conf.setText(f"{ann.confidence:.1%}" if ann.confidence else "-")
        self.lbl_ann_auto.setText("Yes AUTO" if ann.is_auto else "No MANUAL")
        self.lbl_ann_track.setText(str(ann.track_id) if ann.track_id else "-")

        # BBox spinboxes
        has_bbox = ann.bbox is not None
        self._bbox_widget.setVisible(has_bbox)
        if has_bbox:
            self.spin_x.blockSignals(True)
            self.spin_y.blockSignals(True)
            self.spin_w.blockSignals(True)
            self.spin_h.blockSignals(True)
            self.spin_x.setValue(ann.bbox.x)
            self.spin_y.setValue(ann.bbox.y)
            self.spin_w.setValue(ann.bbox.width)
            self.spin_h.setValue(ann.bbox.height)
            self.spin_x.setEnabled(True)
            self.spin_y.setEnabled(True)
            self.spin_w.setEnabled(True)
            self.spin_h.setEnabled(True)
            self.spin_x.blockSignals(False)
            self.spin_y.blockSignals(False)
            self.spin_w.blockSignals(False)
            self.spin_h.blockSignals(False)

        self.txt_comment.setText(ann.comment or "")

        # Points table for polygon/polyline/keypoint
        self._refresh_points_table(ann)

        self._updating = False

    def _refresh_points_table(self, ann):
        """Populate or hide the coordinate table based on annotation type."""
        self.points_table.blockSignals(True)

        show_table = False

        if ann.annotation_type in (AnnotationType.POLYGON, AnnotationType.POLYLINE):
            if ann.polyline and ann.polyline.points:
                show_table = True
                pts = ann.polyline.points
                self.points_table.setColumnCount(3)
                self.points_table.setHorizontalHeaderLabels(["Index", "X", "Y"])
                self.points_table.setRowCount(len(pts))
                for i, pt in enumerate(pts):
                    idx_item = QTableWidgetItem(str(i))
                    idx_item.setFlags(idx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.points_table.setItem(i, 0, idx_item)
                    self.points_table.setItem(i, 1, QTableWidgetItem(f"{pt.x:.4f}"))
                    self.points_table.setItem(i, 2, QTableWidgetItem(f"{pt.y:.4f}"))

        elif ann.annotation_type == AnnotationType.KEYPOINT:
            if ann.keypoints and ann.keypoints.points:
                show_table = True
                pts = ann.keypoints.points
                self.points_table.setColumnCount(4)
                self.points_table.setHorizontalHeaderLabels(["Index", "X", "Y", "Vis"])
                self.points_table.setRowCount(len(pts))
                for i, kp in enumerate(pts):
                    idx_item = QTableWidgetItem(str(i))
                    idx_item.setFlags(idx_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.points_table.setItem(i, 0, idx_item)
                    self.points_table.setItem(i, 1, QTableWidgetItem(f"{kp.x:.4f}"))
                    self.points_table.setItem(i, 2, QTableWidgetItem(f"{kp.y:.4f}"))
                    self.points_table.setItem(i, 3, QTableWidgetItem(str(kp.visibility)))

        self._points_group.setVisible(show_table)

        if show_table:
            header = self.points_table.horizontalHeader()
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            for col in range(1, self.points_table.columnCount()):
                header.setSectionResizeMode(col, QHeaderView.ResizeMode.Stretch)

        self.points_table.blockSignals(False)

    # ── Callbacks ──────────────────────────────────────────

    def _on_bbox_changed(self):
        """Handle bbox spinbox value change."""
        if self._updating:
            return
        ann = self.state.selected_annotation
        if not ann or not ann.bbox:
            return

        self.state._push_undo()

        ann.bbox.x = self.spin_x.value()
        ann.bbox.y = self.spin_y.value()
        ann.bbox.width = self.spin_w.value()
        ann.bbox.height = self.spin_h.value()

        self.state._dirty = True
        self._notify_canvas()

    def _on_label_changed(self, index: int):
        """Handle label class reassignment from combo box."""
        if self._updating:
            return
        ann = self.state.selected_annotation
        if not ann or index < 0:
            return
        if not self.state.project or not self.state.project.label_classes:
            return

        label_id = self.cmb_ann_label.itemData(index)
        # Find the matching label class
        label_class = None
        for lc in self.state.project.label_classes:
            if lc.id == label_id:
                label_class = lc
                break
        if not label_class or label_class.id == ann.label_id:
            return

        self.state.reassign_annotation_label(ann, label_class)
        self._notify_canvas()

    def _on_point_cell_changed(self, row: int, col: int):
        """Handle edits in the polygon/keypoint coordinate table."""
        if self._updating:
            return
        ann = self.state.selected_annotation
        if not ann:
            return

        item = self.points_table.item(row, col)
        if not item:
            return

        try:
            value = float(item.text())
        except ValueError:
            # Revert invalid input on next refresh
            self.refresh()
            return

        self.state._push_undo()

        if ann.annotation_type in (AnnotationType.POLYGON, AnnotationType.POLYLINE):
            if ann.polyline and row < len(ann.polyline.points):
                pt = ann.polyline.points[row]
                if col == 1:
                    pt.x = value
                elif col == 2:
                    pt.y = value

        elif ann.annotation_type == AnnotationType.KEYPOINT:
            if ann.keypoints and row < len(ann.keypoints.points):
                kp = ann.keypoints.points[row]
                if col == 1:
                    kp.x = value
                elif col == 2:
                    kp.y = value
                elif col == 3:
                    kp.visibility = int(value)

        self.state._dirty = True
        self._notify_canvas()

    def _on_comment_changed(self):
        if self.state.selected_annotation:
            self.state.selected_annotation.comment = self.txt_comment.text() or None

    def _notify_canvas(self):
        """Request canvas repaint. Walk up to main window and call refresh."""
        # Traverse parent hierarchy to find the main window and trigger
        # a canvas update. This is a lightweight approach that avoids
        # introducing new signals.
        widget = self.parent()
        while widget is not None:
            if hasattr(widget, "refresh_canvas"):
                widget.refresh_canvas()
                return
            widget = widget.parent() if hasattr(widget, "parent") else None
