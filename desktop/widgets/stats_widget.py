"""
LABELOX — Statistics dashboard with charts.

Uses QPainter-based custom charts (no external dependency).
Falls back gracefully if pyqtgraph is available.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import Qt, QRectF, QTimer
from PyQt6.QtGui import QBrush, QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from desktop.app import AppState
import desktop.theme as T

# ─── Theme colors ─────────────────────────────────────────

CHART_COLORS = T.CHART_COLORS


class StatsWidget(QWidget):
    """Statistics dashboard with donut chart, bar chart, and key metrics."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._stats = None
        self._setup_ui()

        self._refresh_timer = QTimer(self)
        self._refresh_timer.setInterval(10000)  # 10 seconds
        self._refresh_timer.timeout.connect(self.refresh)
        self._refresh_timer.start()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # Header
        header_row = QHBoxLayout()
        header = QLabel("PROJECT STATISTICS")
        header.setStyleSheet(f"font-weight: bold; font-size: 12px; color: {T.SECONDARY};")
        header_row.addWidget(header)
        header_row.addStretch()

        btn_refresh = QPushButton("Refresh")
        btn_refresh.clicked.connect(self.refresh)
        header_row.addWidget(btn_refresh)
        layout.addLayout(header_row)

        # Scroll area for content
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        self._content_layout = QVBoxLayout(content)
        self._content_layout.setSpacing(8)
        scroll.setWidget(content)
        layout.addWidget(scroll, 1)

        # ── Key metrics ──
        self.metrics_grid = QGridLayout()
        self._metric_labels: dict[str, QLabel] = {}

        metrics = [
            ("total_images", "Total Images"),
            ("annotated", "Annotated"),
            ("reviewed", "Reviewed"),
            ("remaining", "Remaining"),
            ("completion", "Completion"),
            ("auto_pct", "Auto %"),
        ]

        for i, (key, title) in enumerate(metrics):
            frame = QFrame()
            frame.setStyleSheet(
                f"QFrame {{ background: {T.SURFACE_CONTAINER_LOW}; border: none; "
                "border-radius: 0px; padding: 4px; }"
            )
            fl = QVBoxLayout(frame)
            fl.setContentsMargins(4, 3, 4, 3)

            title_lbl = QLabel(title)
            title_lbl.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 11px;")
            title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fl.addWidget(title_lbl)

            value_lbl = QLabel("-")
            value_lbl.setStyleSheet(f"color: {T.ON_SURFACE}; font-size: 16px; font-weight: bold;")
            value_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            fl.addWidget(value_lbl)

            self._metric_labels[key] = value_lbl
            self.metrics_grid.addWidget(frame, i // 3, i % 3)

        self._content_layout.addLayout(self.metrics_grid)

        # ── Progress donut ──
        self.donut = DonutChart()
        self.donut.setMinimumHeight(140)
        self._content_layout.addWidget(self.donut)

        # ── Annotations per class bar chart ──
        bar_label = QLabel("Annotations per Class")
        bar_label.setStyleSheet(f"font-weight: bold; color: {T.ON_SURFACE};")
        self._content_layout.addWidget(bar_label)

        self.bar_chart = HorizontalBarChart()
        self.bar_chart.setMinimumHeight(150)
        self._content_layout.addWidget(self.bar_chart)

        # ── Per-annotator table ──
        annotator_label = QLabel("Annotator Productivity")
        annotator_label.setStyleSheet(f"font-weight: bold; color: {T.ON_SURFACE};")
        self._content_layout.addWidget(annotator_label)

        self.annotator_info = QLabel("-")
        self.annotator_info.setWordWrap(True)
        self.annotator_info.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 12px;")
        self._content_layout.addWidget(self.annotator_info)

        self._content_layout.addStretch()

    def refresh(self):
        """Reload stats from database."""
        if not self.isVisible():
            return
        if not self.state.project:
            return

        from core.stats_engine import get_project_stats
        self._stats = get_project_stats(self.state.project.id, self.state.db_session)
        s = self._stats

        # Key metrics
        self._metric_labels["total_images"].setText(str(s.total_images))
        self._metric_labels["annotated"].setText(str(s.annotated_images))
        self._metric_labels["reviewed"].setText(str(s.reviewed_images))
        remaining = s.total_images - s.annotated_images - s.reviewed_images
        self._metric_labels["remaining"].setText(str(max(0, remaining)))
        self._metric_labels["completion"].setText(f"{s.completion_percent:.0f}%")
        self._metric_labels["auto_pct"].setText(f"{s.auto_annotation_percent:.0f}%")

        # Donut chart
        unlabeled = s.total_images - s.annotated_images - s.reviewed_images - s.rejected_images
        self.donut.set_data([
            ("Unlabeled", max(0, unlabeled), T.ON_SURFACE_VARIANT),
            ("Annotated", s.annotated_images, T.WARNING),
            ("Reviewed", s.reviewed_images, T.SUCCESS),
            ("Rejected", s.rejected_images, T.ERROR),
        ])

        # Bar chart
        bar_data = []
        for i, (cls_name, count) in enumerate(sorted(s.annotations_per_class.items(), key=lambda x: -x[1])):
            color = CHART_COLORS[i % len(CHART_COLORS)]
            bar_data.append((cls_name, count, color))
        self.bar_chart.set_data(bar_data)

        # Annotator info
        if s.annotators:
            lines = []
            for a in s.annotators:
                acc = f"{a.accuracy_percent:.0f}%" if a.accuracy_percent is not None else "N/A"
                lines.append(
                    f"  {a.annotator_name}: {a.images_annotated} images, "
                    f"{a.annotations_created} annotations, accuracy: {acc}"
                )
            self.annotator_info.setText("\n".join(lines))
        else:
            self.annotator_info.setText("No annotation data yet.")


class DonutChart(QWidget):
    """Custom donut/pie chart widget."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: list[tuple[str, int, str]] = []  # (label, value, color)

    def set_data(self, data: list[tuple[str, int, str]]):
        self._data = data
        self.update()

    def paintEvent(self, event):
        if not self._data:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        h = self.height()
        size = min(w, h) - 20
        cx = w // 2
        cy = h // 2

        total = sum(v for _, v, _ in self._data)
        if total == 0:
            return

        rect = QRectF(cx - size // 2, cy - size // 2, size, size)
        inner_size = size * 0.55
        inner_rect = QRectF(cx - inner_size / 2, cy - inner_size / 2, inner_size, inner_size)

        start_angle = 90 * 16  # Start at top
        for label, value, color in self._data:
            if value <= 0:
                continue
            span = int(value / total * 360 * 16)

            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(color)))
            painter.drawPie(rect, start_angle, span)
            start_angle += span

        # Inner circle (donut hole)
        painter.setBrush(QBrush(QColor(T.SURFACE)))
        painter.drawEllipse(inner_rect)

        # Center text
        painter.setPen(QPen(QColor(T.ON_SURFACE)))
        font = QFont()
        font.setPointSize(16)
        font.setBold(True)
        painter.setFont(font)
        pct = sum(v for l, v, _ in self._data if l != "Unlabeled") / total * 100 if total else 0
        painter.drawText(inner_rect, Qt.AlignmentFlag.AlignCenter, f"{pct:.0f}%")

        # Legend
        legend_y = cy + size // 2 + 5
        font.setPointSize(9)
        font.setBold(False)
        painter.setFont(font)

        legend_x = 10
        for label, value, color in self._data:
            painter.setBrush(QBrush(QColor(color)))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRect(legend_x, legend_y, 10, 10)

            painter.setPen(QPen(QColor(T.ON_SURFACE_VARIANT)))
            text = f"{label}: {value}"
            painter.drawText(legend_x + 14, legend_y + 10, text)
            legend_x += len(text) * 7 + 30

        painter.end()


class HorizontalBarChart(QWidget):
    """Custom horizontal bar chart widget."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._data: list[tuple[str, int, str]] = []

    def set_data(self, data: list[tuple[str, int, str]]):
        self._data = data
        # Adjust height based on data
        needed = max(150, len(data) * 22 + 20)
        self.setMinimumHeight(needed)
        self.update()

    def paintEvent(self, event):
        if not self._data:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        max_val = max(v for _, v, _ in self._data) if self._data else 1
        label_width = 120
        bar_area = w - label_width - 60

        y = 10
        bar_h = 20
        gap = 6

        font = QFont()
        font.setPointSize(10)
        painter.setFont(font)

        for label, value, color in self._data:
            # Label
            painter.setPen(QPen(QColor(T.ON_SURFACE_VARIANT)))
            painter.drawText(4, y, label_width - 8, bar_h, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)

            # Bar
            bar_w = int((value / max_val) * bar_area) if max_val > 0 else 0
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(color)))
            painter.drawRect(label_width, y, max(bar_w, 2), bar_h)

            # Value text
            painter.setPen(QPen(QColor(T.ON_SURFACE)))
            painter.drawText(label_width + bar_w + 6, y, 50, bar_h, Qt.AlignmentFlag.AlignVCenter, str(value))

            y += bar_h + gap

        painter.end()
