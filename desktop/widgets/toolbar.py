"""
LABELOX — Tool settings panel (compact flat layout).
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import desktop.theme as T
from desktop.app import AppState


def _section_header(title: str) -> QWidget:
    """Thin uppercase section divider."""
    w = QWidget()
    row = QHBoxLayout(w)
    row.setContentsMargins(0, 4, 0, 2)
    row.setSpacing(6)
    lbl = QLabel(title.upper())
    lbl.setStyleSheet(T.section_header_style())
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet(f"color: {T.OUTLINE_VARIANT};")
    row.addWidget(lbl)
    row.addWidget(line, 1)
    return w


class ToolbarPanel(QWidget):
    """Right sidebar — tool configuration."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)

        # ── Zoom ──
        layout.addWidget(_section_header("Zoom"))
        zoom_row = QHBoxLayout()
        zoom_row.setSpacing(4)
        btn_fit = QPushButton("Fit to View")
        btn_fit.clicked.connect(self._on_fit_view)
        btn_100 = QPushButton("100%")
        btn_100.clicked.connect(self._on_zoom_100)
        zoom_row.addWidget(btn_fit, 1)
        zoom_row.addWidget(btn_100)
        layout.addLayout(zoom_row)

        # ── Auto-Annotate ──
        layout.addWidget(_section_header("Auto-Annotate"))

        model_row = QHBoxLayout()
        model_row.setSpacing(4)
        model_row.addWidget(QLabel("Model:"))
        self.model_combo = QComboBox()
        self.model_combo.addItems(["yolov8n.pt", "yolov8s.pt", "yolov8m.pt", "yolov8l.pt", "yolov8x.pt"])
        model_row.addWidget(self.model_combo, 1)
        layout.addLayout(model_row)

        custom_model_row = QHBoxLayout()
        custom_model_row.setSpacing(4)
        self.custom_model_edit = QLineEdit()
        self.custom_model_edit.setPlaceholderText("Custom .pt path...")
        self.custom_model_browse = QPushButton("...")
        self.custom_model_browse.setFixedWidth(30)
        self.custom_model_browse.clicked.connect(self._on_browse_model)
        custom_model_row.addWidget(self.custom_model_edit, 1)
        custom_model_row.addWidget(self.custom_model_browse)
        layout.addLayout(custom_model_row)

        conf_row = QHBoxLayout()
        conf_row.setSpacing(4)
        conf_row.addWidget(QLabel("Conf:"))
        self.conf_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_slider.setRange(5, 95)
        self.conf_slider.setValue(25)
        self.conf_label = QLabel("0.25")
        self.conf_label.setStyleSheet(f"color: {T.SECONDARY}; font-weight: bold; min-width: 30px;")
        self.conf_slider.valueChanged.connect(
            lambda v: self.conf_label.setText(f"{v / 100:.2f}")
        )
        conf_row.addWidget(self.conf_slider, 1)
        conf_row.addWidget(self.conf_label)
        layout.addLayout(conf_row)

        # ── Display ──
        layout.addWidget(_section_header("Display"))
        bbox_row = QHBoxLayout()
        bbox_row.setSpacing(4)
        bbox_row.addWidget(QLabel("Min BBox (px):"))
        self.min_bbox_spin = QSpinBox()
        self.min_bbox_spin.setRange(1, 50)
        self.min_bbox_spin.setValue(5)
        bbox_row.addWidget(self.min_bbox_spin)
        bbox_row.addStretch()
        layout.addLayout(bbox_row)

        opacity_lbl = QLabel("Annotation Opacity:")
        layout.addWidget(opacity_lbl)
        opacity_row = QHBoxLayout()
        opacity_row.setSpacing(4)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(0, 255)
        self.opacity_slider.setValue(48)
        self.opacity_value_label = QLabel("48")
        self.opacity_value_label.setStyleSheet(
            f"color: {T.SECONDARY}; font-weight: bold; min-width: 30px;"
        )
        self.opacity_slider.valueChanged.connect(self._on_opacity_changed)
        opacity_row.addWidget(self.opacity_slider, 1)
        opacity_row.addWidget(self.opacity_value_label)
        layout.addLayout(opacity_row)

        self.show_labels_cb = QCheckBox("Show labels")
        self.show_labels_cb.setChecked(True)
        self.show_labels_cb.toggled.connect(self._on_show_labels_toggled)
        layout.addWidget(self.show_labels_cb)

        self.show_confidence_cb = QCheckBox("Show confidence")
        self.show_confidence_cb.setChecked(True)
        self.show_confidence_cb.toggled.connect(self._on_show_confidence_toggled)
        layout.addWidget(self.show_confidence_cb)

        # ── Confidence Filter ──
        layout.addWidget(_section_header("Confidence Filter"))

        filter_row = QHBoxLayout()
        filter_row.setSpacing(4)
        filter_row.addWidget(QLabel("Min:"))
        self.conf_filter_slider = QSlider(Qt.Orientation.Horizontal)
        self.conf_filter_slider.setRange(0, 100)
        self.conf_filter_slider.setValue(0)
        self.conf_filter_slider.setToolTip(
            "Hide auto-annotations below this confidence.\nManual annotations are always shown."
        )
        self.conf_filter_slider.valueChanged.connect(self._on_conf_filter_changed)
        self.conf_filter_label = QLabel("0.00")
        self.conf_filter_label.setStyleSheet(f"color: {T.SECONDARY}; font-weight: bold; min-width: 30px;")
        filter_row.addWidget(self.conf_filter_slider, 1)
        filter_row.addWidget(self.conf_filter_label)
        layout.addLayout(filter_row)

        self.conf_filter_manual_cb = QCheckBox("Always show manual")
        self.conf_filter_manual_cb.setChecked(True)
        self.conf_filter_manual_cb.setToolTip("Manual annotations bypass the confidence filter")
        layout.addWidget(self.conf_filter_manual_cb)

        layout.addStretch()

    def _find_canvas(self):
        parent = self.parent()
        while parent:
            if hasattr(parent, "canvas"):
                return parent.canvas
            parent = parent.parent()
        return None

    def _on_conf_filter_changed(self, value: int):
        threshold = value / 100.0
        self.conf_filter_label.setText(f"{threshold:.2f}")
        self.state.confidence_threshold = threshold
        canvas = self._find_canvas()
        if canvas:
            canvas.refresh_annotations()

    def _on_fit_view(self):
        canvas = self._find_canvas()
        if canvas:
            canvas.fit_to_view()

    def _on_zoom_100(self):
        canvas = self._find_canvas()
        if canvas:
            canvas.resetTransform()
            canvas._zoom_factor = 1.0
            canvas._update_zoom_display()

    def _on_opacity_changed(self, value: int):
        self.opacity_value_label.setText(str(value))
        self.state.annotation_opacity = value
        canvas = self._find_canvas()
        if canvas:
            canvas.refresh_annotations()

    def _on_show_labels_toggled(self, checked: bool):
        self.state.show_labels = checked
        canvas = self._find_canvas()
        if canvas:
            canvas.refresh_annotations()

    def _on_show_confidence_toggled(self, checked: bool):
        self.state.show_confidence = checked
        canvas = self._find_canvas()
        if canvas:
            canvas.refresh_annotations()

    def _on_browse_model(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "Select Model", "", "PyTorch Model (*.pt)"
        )
        if path:
            self.custom_model_edit.setText(path)
            if self.model_combo.findText(path) == -1:
                self.model_combo.addItem(path)
            self.model_combo.setCurrentText(path)
