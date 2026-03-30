"""
LABELOX — Object counting, spatial density heatmap, and class co-occurrence widget.
"""

from __future__ import annotations

import numpy as np
from PyQt6.QtCore import Qt, QRectF
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from loguru import logger

import desktop.theme as T
from desktop.app import AppState


# ─── Heatmap painter ─────────────────────────────────────────

HEATMAP_COLORS = T.HEATMAP_COLORS


def _hex_to_rgb(hex_str: str) -> tuple[int, int, int]:
    h = hex_str.lstrip('#')
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _interpolate_color(t: float) -> QColor:
    """Interpolate heatmap color for value t in [0, 1]."""
    t = max(0.0, min(1.0, t))
    n = len(HEATMAP_COLORS) - 1
    idx = t * n
    lo = int(idx)
    hi = min(lo + 1, n)
    frac = idx - lo
    lo_rgb = _hex_to_rgb(HEATMAP_COLORS[lo])
    hi_rgb = _hex_to_rgb(HEATMAP_COLORS[hi])
    r = int(lo_rgb[0] + frac * (hi_rgb[0] - lo_rgb[0]))
    g = int(lo_rgb[1] + frac * (hi_rgb[1] - lo_rgb[1]))
    b = int(lo_rgb[2] + frac * (hi_rgb[2] - lo_rgb[2]))
    return QColor(r, g, b)


class HeatmapWidget(QWidget):
    """Custom-painted 2D density heatmap."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: np.ndarray | None = None
        self._title = ""
        self.setMinimumHeight(200)

    def set_data(self, data: np.ndarray, title: str = ""):
        self._data = data
        self._title = title
        self.update()

    def paintEvent(self, event):
        if self._data is None:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        rows, cols = self._data.shape
        cell_w = w / cols
        cell_h = (h - 20) / rows  # reserve 20px for title

        # Title
        if self._title:
            painter.setPen(QPen(QColor(T.ON_SURFACE_VARIANT)))
            painter.setFont(QFont("sans-serif", 10, QFont.Weight.Bold))
            painter.drawText(0, 0, w, 18, Qt.AlignmentFlag.AlignCenter, self._title)

        y_offset = 20

        for r in range(rows):
            for c in range(cols):
                val = float(self._data[r, c])
                color = _interpolate_color(val)
                painter.setBrush(QBrush(color))
                painter.setPen(Qt.PenStyle.NoPen)
                rect = QRectF(c * cell_w, y_offset + r * cell_h, cell_w, cell_h)
                painter.drawRect(rect)

                # Show count if non-zero and cells are big enough
                if val > 0 and cell_w > 20 and cell_h > 14:
                    painter.setPen(QPen(QColor(T.SURFACE) if val > 0.5 else QColor(T.ON_SURFACE_VARIANT)))
                    painter.setFont(QFont("sans-serif", 7))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, f"{val:.1f}")
                    painter.setPen(Qt.PenStyle.NoPen)

        painter.end()


# ─── Co-occurrence matrix painter ────────────────────────────

class CooccurrenceWidget(QWidget):
    """Custom-painted co-occurrence matrix."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._matrix: np.ndarray | None = None
        self._class_names: list[str] = []
        self.setMinimumHeight(150)

    def set_data(self, matrix: np.ndarray, class_names: list[str]):
        self._matrix = matrix
        self._class_names = class_names
        n = len(class_names)
        self.setMinimumHeight(max(150, n * 24 + 40))
        self.update()

    def paintEvent(self, event):
        if self._matrix is None or not self._class_names:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        n = len(self._class_names)
        w = self.width()
        h = self.height()

        label_w = min(80, w // 3)
        cell_size = min((w - label_w) / max(n, 1), (h - 24) / max(n, 1), 30)

        max_val = float(self._matrix.max()) if self._matrix.max() > 0 else 1.0

        # Header labels
        painter.setPen(QPen(QColor(T.ON_SURFACE_VARIANT)))
        painter.setFont(QFont("sans-serif", 8))
        for j, name in enumerate(self._class_names):
            x = label_w + j * cell_size
            painter.save()
            painter.translate(x + cell_size / 2, 0)
            painter.rotate(45)
            painter.drawText(0, 0, name[:8])
            painter.restore()

        y_start = 24

        for i, name in enumerate(self._class_names):
            # Row label
            painter.setPen(QPen(QColor(T.ON_SURFACE_VARIANT)))
            painter.setFont(QFont("sans-serif", 8))
            painter.drawText(0, int(y_start + i * cell_size), int(label_w - 4), int(cell_size),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, name[:10])

            for j in range(n):
                val = int(self._matrix[i, j])
                t = val / max_val
                color = _interpolate_color(t)
                rect = QRectF(label_w + j * cell_size, y_start + i * cell_size, cell_size - 1, cell_size - 1)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(color))
                painter.drawRect(rect)

                if val > 0 and cell_size > 18:
                    painter.setPen(QPen(QColor(T.SURFACE) if t > 0.5 else QColor(T.ON_SURFACE_VARIANT)))
                    painter.setFont(QFont("sans-serif", 7))
                    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, str(val))

        painter.end()


# ─── Main analytics widget ──────────────────────────────────

class AnalyticsWidget(QWidget):
    """Dock panel — object density, counts, and co-occurrence."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._density_data = None
        self._cooccurrence_data = None
        self._worker = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Header
        header_row = QHBoxLayout()
        header = QLabel("ANALYTICS")
        header.setStyleSheet(f"font-weight: bold; font-size: 12px; color: {T.SECONDARY}; border-radius: 0px;")
        header_row.addWidget(header)
        header_row.addStretch()
        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self._on_refresh)
        header_row.addWidget(btn_refresh)
        layout.addLayout(header_row)

        # Tabs
        self.tabs = QTabWidget()
        layout.addWidget(self.tabs, 1)

        # ── Tab 1: Density Heatmap ──
        heatmap_tab = QWidget()
        hm_layout = QVBoxLayout(heatmap_tab)
        hm_layout.setContentsMargins(4, 4, 4, 4)
        hm_layout.setSpacing(4)

        class_row = QHBoxLayout()
        class_row.addWidget(QLabel("Class:"))
        self.class_combo = QComboBox()
        self.class_combo.addItem("All Classes", "all")
        self.class_combo.currentIndexChanged.connect(self._on_class_filter_changed)
        class_row.addWidget(self.class_combo, 1)
        hm_layout.addLayout(class_row)

        self.heatmap = HeatmapWidget()
        hm_layout.addWidget(self.heatmap, 1)

        self.density_summary = QLabel("")
        self.density_summary.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 10px; border-radius: 0px;")
        hm_layout.addWidget(self.density_summary)

        self.tabs.addTab(heatmap_tab, "Density")

        # ── Tab 2: Object Counts ──
        counts_tab = QWidget()
        ct_layout = QVBoxLayout(counts_tab)
        ct_layout.setContentsMargins(4, 4, 4, 4)

        self.counts_table = QTableWidget()
        self.counts_table.setAlternatingRowColors(True)
        self.counts_table.setSortingEnabled(True)
        ct_layout.addWidget(self.counts_table, 1)

        self.tabs.addTab(counts_tab, "Counts")

        # ── Tab 3: Co-occurrence ──
        cooc_tab = QWidget()
        co_layout = QVBoxLayout(cooc_tab)
        co_layout.setContentsMargins(4, 4, 4, 4)

        self.cooccurrence = CooccurrenceWidget()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setWidget(self.cooccurrence)
        co_layout.addWidget(scroll, 1)

        self.tabs.addTab(cooc_tab, "Co-occurrence")

    def _on_refresh(self):
        if not self.state.project:
            return

        from desktop.workers import AnalyticsWorker
        self._worker = AnalyticsWorker(
            project_id=self.state.project.id,
            parent=self,
        )
        self._worker.finished.connect(self._on_finished)
        self._worker.error.connect(self._on_error)
        self._worker.start()

    def _on_finished(self, density: dict, cooccurrence: dict):
        self._density_data = density
        self._cooccurrence_data = cooccurrence

        # Update class filter combo
        self.class_combo.blockSignals(True)
        self.class_combo.clear()
        self.class_combo.addItem("All Classes", "all")
        for cls_name in sorted(density.get("class_totals", {}).keys()):
            count = density["class_totals"][cls_name]
            self.class_combo.addItem(f"{cls_name} ({count})", cls_name)
        self.class_combo.blockSignals(False)

        # Show all-class heatmap
        self.heatmap.set_data(density["heatmap"], "Object Density — All Classes")
        self.density_summary.setText(
            f"{density['total_objects']} objects across {len(density['per_image_counts'])} images"
        )

        # Counts table
        self._populate_counts_table(density)

        # Co-occurrence
        self.cooccurrence.set_data(cooccurrence["matrix"], cooccurrence["class_names"])

        logger.info(f"Analytics refreshed: {density['total_objects']} objects")

    def _on_error(self, msg: str):
        logger.error(f"Analytics failed: {msg}")

    def _on_class_filter_changed(self):
        if not self._density_data:
            return
        cls = self.class_combo.currentData()
        if cls == "all":
            self.heatmap.set_data(self._density_data["heatmap"], "Object Density — All Classes")
        else:
            per_class = self._density_data.get("per_class_heatmaps", {})
            if cls in per_class:
                self.heatmap.set_data(per_class[cls], f"Object Density — {cls}")

    def _populate_counts_table(self, density: dict):
        per_image = density["per_image_counts"]
        all_classes = sorted(density.get("class_totals", {}).keys())

        if not per_image or not all_classes:
            self.counts_table.setRowCount(0)
            self.counts_table.setColumnCount(0)
            return

        # Get image names for display
        from core.database import ImageDB
        image_names = {}
        for img_id in per_image:
            db_img = self.state.db_session.query(ImageDB).filter_by(id=img_id).first()
            if db_img:
                image_names[img_id] = db_img.file_name

        cols = ["Image"] + all_classes + ["Total"]
        self.counts_table.setColumnCount(len(cols))
        self.counts_table.setHorizontalHeaderLabels(cols)
        self.counts_table.setRowCount(len(per_image))

        for row, (img_id, class_counts) in enumerate(per_image.items()):
            name = image_names.get(img_id, img_id[:8])
            self.counts_table.setItem(row, 0, QTableWidgetItem(name))
            total = 0
            for ci, cls in enumerate(all_classes):
                count = class_counts.get(cls, 0)
                total += count
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.DisplayRole, count)
                self.counts_table.setItem(row, ci + 1, item)
            item = QTableWidgetItem()
            item.setData(Qt.ItemDataRole.DisplayRole, total)
            self.counts_table.setItem(row, len(cols) - 1, item)

        self.counts_table.horizontalHeader().setSectionResizeMode(
            0, QHeaderView.ResizeMode.Stretch
        )
