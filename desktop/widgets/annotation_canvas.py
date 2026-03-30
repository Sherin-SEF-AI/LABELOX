"""
LABELOX — Main annotation canvas built on QGraphicsView.

Supports bbox, polygon, polyline, keypoint, cuboid_3D, and mask (SAM) tools.
Annotation interaction: select, move, resize handles, vertex drag, hover.
Zoom, pan, undo/redo, grid overlay.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone

from PyQt6.QtCore import Qt, QPointF, QRectF, QLineF, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
    QWheelEvent,
)
from PyQt6.QtWidgets import (
    QApplication,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsRectItem,
    QGraphicsScene,
    QGraphicsView,
    QMenu,
    QMessageBox,
)

from loguru import logger

from desktop.app import AppState
import desktop.theme as T
from core.models import (
    Annotation,
    AnnotationType,
    BBoxAnnotation,
    Cuboid3DAnnotation,
    KeypointAnnotation,
    KeypointPoint,
    MaskAnnotation,
    Point,
    PolylineAnnotation,
)

# ─── Constants ───────────────────────────────────────────

COLORS = T.ANNOTATION_COLORS
HANDLE_SIZE = 8
HANDLE_HIT_RADIUS = 12
VERTEX_HIT_RADIUS = 10
SELECTED_COLOR = "#ffffff"
HOVER_COLOR = T.PRIMARY


class AnnotationCanvas(QGraphicsView):
    """Main annotation drawing surface with full tool support and interaction."""

    annotation_created = pyqtSignal(object)  # Annotation
    annotation_selected = pyqtSignal(object)  # Annotation or None
    mouse_moved = pyqtSignal(float, float)  # scene x, y (only when image loaded)

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state

        # Scene
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        # Image
        self._pixmap_item: QGraphicsPixmapItem | None = None
        self._image_w: int = 0
        self._image_h: int = 0

        # ── Drawing state ──
        self._drawing = False
        self._draw_start: QPointF | None = None
        self._temp_rect: QGraphicsRectItem | None = None

        # Polygon / polyline
        self._polygon_points: list[QPointF] = []
        self._temp_polygon_lines: list[QGraphicsLineItem] = []

        # Keypoint
        self._keypoint_points: list[QPointF] = []
        self._keypoint_temp_items: list[QGraphicsItem] = []

        # Cuboid 3D
        self._cuboid_points: list[QPointF] = []
        self._cuboid_temp_items: list[QGraphicsItem] = []

        # SAM / Mask
        self._sam_active = False
        self._sam_pos_points: list[tuple[float, float]] = []  # normalized
        self._sam_neg_points: list[tuple[float, float]] = []  # normalized
        self._sam_temp_items: list[QGraphicsItem] = []
        self._sam_current_mask: MaskAnnotation | None = None

        # ── Interaction state (select mode) ──
        self._hover_ann_id: str | None = None

        self._dragging_move = False
        self._drag_ann: Annotation | None = None
        self._drag_start_scene: QPointF | None = None
        self._drag_last_scene: QPointF | None = None

        self._resizing = False
        self._resize_handle: str | None = None  # tl, tr, bl, br, t, b, l, r
        self._resize_ann: Annotation | None = None
        self._resize_origin_rect: QRectF | None = None

        self._dragging_vertex = False
        self._vertex_ann: Annotation | None = None
        self._vertex_idx: int = -1

        # Multi-select rubber-band
        self._rubber_band_active = False
        self._rubber_band_start = None
        self._rubber_band_rect_item = None

        # Snap-to-edge visual indicator
        self._snap_indicator_items: list[QGraphicsItem] = []

        # Grid
        self._show_grid = False
        self._grid_items: list = []

        # Zoom
        self._zoom_factor = 1.0
        self._min_zoom = 0.01
        self._max_zoom = 16.0

        # SAM worker thread
        self._sam_worker = None

        # Annotation items on scene {ann_id: [QGraphicsItem, ...]}
        self._ann_items: dict[str, list[QGraphicsItem]] = {}
        self._empty_state_item = None

        # Show empty state initially
        self._show_empty_state()

        # View settings
        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setBackgroundBrush(QBrush(QColor(T.SURFACE)))
        self.setMouseTracking(True)  # needed for hover

    # ═══════════════════════════════════════════════════════
    # IMAGE LOADING
    # ═══════════════════════════════════════════════════════

    def _show_empty_state(self):
        """Add centered hint text to scene when no image is loaded."""
        self._scene.setSceneRect(0, 0, 800, 600)
        txt = self._scene.addSimpleText("Drop images here\nor click  + Import Images")
        txt.setBrush(QBrush(QColor(T.ON_SURFACE_MUTED)))
        font = txt.font()
        font.setPointSize(14)
        txt.setFont(font)
        br = txt.boundingRect()
        txt.setPos(400 - br.width() / 2, 300 - br.height() / 2)
        self._empty_state_item = txt

    def load_image(self, path: str) -> bool:
        """Load an image file into the canvas."""
        if not os.path.isfile(path):
            return False

        pixmap = QPixmap(path)
        if pixmap.isNull():
            return False

        self._scene.clear()
        self._ann_items.clear()
        self._grid_items.clear()
        self._empty_state_item = None  # cleared by scene.clear() above
        self._clear_all_temp()

        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._image_w = pixmap.width()
        self._image_h = pixmap.height()
        self._scene.setSceneRect(0, 0, self._image_w, self._image_h)

        self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self._zoom_factor = self.transform().m11()
        self._update_zoom_display()

        if self._show_grid:
            self._draw_grid()

        # Reset SAM state for new image
        self._sam_active = False
        self._sam_pos_points.clear()
        self._sam_neg_points.clear()
        self._sam_current_mask = None

        return True

    # ═══════════════════════════════════════════════════════
    # ANNOTATION RENDERING
    # ═══════════════════════════════════════════════════════

    def refresh_annotations(self):
        """Re-render all annotations from state."""
        for items in self._ann_items.values():
            for item in items:
                self._scene.removeItem(item)
        self._ann_items.clear()

        if not self._image_w:
            return

        for ann in self.state.annotations:
            # Per-class visibility: skip hidden label classes
            if ann.label_name in self.state.hidden_label_classes:
                continue

            # Confidence filter: skip auto-annotations below threshold
            # (always show manual annotations and the selected one)
            threshold = getattr(self.state, "confidence_threshold", 0.0)
            if threshold > 0.0 and ann not in self.state.selected_annotations:
                if ann.confidence is not None and ann.confidence < threshold:
                    # Only skip if manual bypass is NOT checked or annotation is auto
                    if ann.is_auto:
                        continue

            color = self._get_annotation_color(ann)
            is_selected = (ann in self.state.selected_annotations)
            is_hover = (ann.id == self._hover_ann_id and not is_selected)

            if is_selected:
                pen_color = SELECTED_COLOR
                pen_width = 3
            elif is_hover:
                pen_color = HOVER_COLOR
                pen_width = 2.5
            else:
                pen_color = color
                pen_width = 2

            items: list[QGraphicsItem] = []

            if ann.annotation_type == AnnotationType.BBOX and ann.bbox:
                self._render_bbox(ann, color, pen_color, pen_width, is_selected, items)
            elif ann.annotation_type in (AnnotationType.POLYGON, AnnotationType.POLYLINE) and ann.polyline:
                self._render_polyline(ann, color, pen_color, pen_width, is_selected, items)
            elif ann.annotation_type == AnnotationType.KEYPOINT and ann.keypoints:
                self._render_keypoints(ann, color, pen_color, pen_width, items)
            elif ann.annotation_type == AnnotationType.CUBOID_3D and ann.cuboid_3d:
                self._render_cuboid(ann, color, pen_color, pen_width, items)
            elif ann.annotation_type == AnnotationType.MASK and ann.mask:
                self._render_mask(ann, color, pen_color, pen_width, items)

            self._ann_items[ann.id] = items

    # ── Per-type renderers ──

    def _render_bbox(self, ann, color, pen_color, pen_width, is_selected, items):
        rect = self._bbox_to_scene_rect(ann.bbox)
        pen = QPen(QColor(pen_color), pen_width)
        fill_color = QColor(color)
        fill_color.setAlpha(self.state.annotation_opacity)
        brush = QBrush(fill_color)
        r = self._scene.addRect(rect, pen, brush)
        r.setData(0, ann.id)
        items.append(r)

        # Label text
        parts = []
        if self.state.show_labels:
            parts.append(ann.label_name)
        if self.state.show_confidence and ann.confidence is not None:
            parts.append(f"{ann.confidence:.0%}")
        label_text = " ".join(parts)
        if label_text:
            text = self._scene.addSimpleText(label_text)
            text.setBrush(QBrush(QColor(pen_color)))
            text.setPos(rect.x(), rect.y() - 16)
            items.append(text)

        # Resize handles when selected
        if is_selected:
            self._draw_resize_handles(rect, items)

    def _render_polyline(self, ann, color, pen_color, pen_width, is_selected, items):
        points = [
            QPointF(p.x * self._image_w, p.y * self._image_h)
            for p in ann.polyline.points
        ]
        if len(points) < 2:
            return

        pen = QPen(QColor(pen_color), pen_width)

        if ann.polyline.is_closed and len(points) >= 3:
            polygon = QPolygonF(points)
            fill_color = QColor(color)
            fill_color.setAlpha(self.state.annotation_opacity)
            brush = QBrush(fill_color)
            p_item = self._scene.addPolygon(polygon, pen, brush)
            p_item.setData(0, ann.id)
            items.append(p_item)
        else:
            for i in range(len(points) - 1):
                line = self._scene.addLine(QLineF(points[i], points[i + 1]), pen)
                line.setData(0, ann.id)
                items.append(line)

        # Vertex dots (larger when selected for dragging)
        dot_size = 7 if is_selected else 4
        for pt in points:
            dot = self._scene.addEllipse(
                pt.x() - dot_size / 2, pt.y() - dot_size / 2,
                dot_size, dot_size,
                QPen(QColor(pen_color)), QBrush(QColor(pen_color)),
            )
            items.append(dot)

    def _render_keypoints(self, ann, color, pen_color, pen_width, items):
        kp = ann.keypoints
        drawn_pts: list[QPointF] = []

        for pt in kp.points:
            sx = pt.x * self._image_w
            sy = pt.y * self._image_h

            # Visibility-based style
            if pt.visibility == 0:
                dot_color = T.ON_SURFACE_MUTED
                dot_size = 6
            elif pt.visibility == 1:
                dot_color = color + "80"  # occluded = semi-transparent
                dot_size = 8
            else:
                dot_color = color
                dot_size = 10

            dot = self._scene.addEllipse(
                sx - dot_size / 2, sy - dot_size / 2,
                dot_size, dot_size,
                QPen(QColor(pen_color), 1), QBrush(QColor(dot_color)),
            )
            dot.setData(0, ann.id)
            items.append(dot)

            # Point label
            txt = self._scene.addSimpleText(pt.label)
            txt.setBrush(QBrush(QColor(T.ON_SURFACE_VARIANT)))
            txt.setScale(0.8)
            txt.setPos(sx + dot_size / 2 + 2, sy - 6)
            items.append(txt)

            drawn_pts.append(QPointF(sx, sy))

        # Skeleton connections
        skel_pen = QPen(QColor(color), 1.5, Qt.PenStyle.DashLine)
        for pair in kp.skeleton:
            if len(pair) == 2:
                i, j = pair
                if 0 <= i < len(drawn_pts) and 0 <= j < len(drawn_pts):
                    line = self._scene.addLine(QLineF(drawn_pts[i], drawn_pts[j]), skel_pen)
                    items.append(line)

        # Overall label
        if drawn_pts:
            parts = []
            if self.state.show_labels:
                parts.append(ann.label_name)
            if self.state.show_confidence and ann.confidence is not None:
                parts.append(f"{ann.confidence:.0%}")
            label_text = " ".join(parts)
            if label_text:
                text = self._scene.addSimpleText(label_text)
                text.setBrush(QBrush(QColor(pen_color)))
                text.setPos(drawn_pts[0].x(), drawn_pts[0].y() - 18)
                items.append(text)

    def _render_cuboid(self, ann, color, pen_color, pen_width, items):
        c = ann.cuboid_3d
        w, h = self._image_w, self._image_h

        # Front face corners
        ftl = QPointF(c.front_top_left.x * w, c.front_top_left.y * h)
        ftr = QPointF(c.front_top_right.x * w, c.front_top_right.y * h)
        fbr = QPointF(c.front_bottom_right.x * w, c.front_bottom_right.y * h)
        fbl = QPointF(c.front_bottom_left.x * w, c.front_bottom_left.y * h)

        # Back face corners
        btl = QPointF(c.back_top_left.x * w, c.back_top_left.y * h)
        btr = QPointF(c.back_top_right.x * w, c.back_top_right.y * h)
        bbr = QPointF(c.back_bottom_right.x * w, c.back_bottom_right.y * h)
        bbl = QPointF(c.back_bottom_left.x * w, c.back_bottom_left.y * h)

        front_pen = QPen(QColor(pen_color), pen_width)
        back_pen = QPen(QColor(pen_color), max(1, pen_width - 0.5), Qt.PenStyle.DashLine)
        connect_pen = QPen(QColor(color), max(1, pen_width - 0.5))

        # Front face (solid)
        for p1, p2 in [(ftl, ftr), (ftr, fbr), (fbr, fbl), (fbl, ftl)]:
            line = self._scene.addLine(QLineF(p1, p2), front_pen)
            line.setData(0, ann.id)
            items.append(line)

        # Back face (dashed)
        for p1, p2 in [(btl, btr), (btr, bbr), (bbr, bbl), (bbl, btl)]:
            line = self._scene.addLine(QLineF(p1, p2), back_pen)
            items.append(line)

        # Connecting edges
        for p1, p2 in [(ftl, btl), (ftr, btr), (fbl, bbl), (fbr, bbr)]:
            line = self._scene.addLine(QLineF(p1, p2), connect_pen)
            items.append(line)

        # Corner dots
        for pt in [ftl, ftr, fbr, fbl, btl, btr, bbr, bbl]:
            dot = self._scene.addEllipse(
                pt.x() - 3, pt.y() - 3, 6, 6,
                QPen(QColor(pen_color)), QBrush(QColor(pen_color)),
            )
            items.append(dot)

        # Label
        parts = []
        if self.state.show_labels:
            parts.append(ann.label_name)
        if self.state.show_confidence and ann.confidence is not None:
            parts.append(f"{ann.confidence:.0%}")
        label_text = " ".join(parts)
        if label_text:
            text = self._scene.addSimpleText(label_text)
            text.setBrush(QBrush(QColor(pen_color)))
            text.setPos(ftl.x(), ftl.y() - 16)
            items.append(text)

    def _render_mask(self, ann, color, pen_color, pen_width, items):
        contours = self._mask_to_contours(ann.mask)
        pen = QPen(QColor(pen_color), pen_width)
        fill_color = QColor(color)
        fill_color.setAlpha(self.state.annotation_opacity)
        brush = QBrush(fill_color)

        for contour_pts in contours:
            if len(contour_pts) >= 3:
                polygon = QPolygonF(contour_pts)
                p_item = self._scene.addPolygon(polygon, pen, brush)
                p_item.setData(0, ann.id)
                items.append(p_item)

        # Label
        if contours and contours[0]:
            parts = []
            if self.state.show_labels:
                parts.append(ann.label_name)
            if self.state.show_confidence and ann.confidence is not None:
                parts.append(f"{ann.confidence:.0%}")
            label_text = " ".join(parts)
            if label_text:
                text = self._scene.addSimpleText(label_text)
                text.setBrush(QBrush(QColor(pen_color)))
                text.setPos(contours[0][0].x(), contours[0][0].y() - 16)
                items.append(text)

    # ── Resize handles ──

    def _draw_resize_handles(self, rect: QRectF, items: list):
        """Draw 8 resize handles around a bbox rect."""
        handle_positions = self._get_handle_positions(rect)
        hs = HANDLE_SIZE
        for name, pos in handle_positions.items():
            handle = self._scene.addRect(
                pos.x() - hs / 2, pos.y() - hs / 2, hs, hs,
                QPen(QColor(T.ON_SURFACE), 1),
                QBrush(QColor(T.PRIMARY_CONTAINER)),
            )
            handle.setData(1, f"handle:{name}")
            items.append(handle)

    def _get_handle_positions(self, rect: QRectF) -> dict[str, QPointF]:
        l, t, r, b = rect.left(), rect.top(), rect.right(), rect.bottom()
        cx, cy = (l + r) / 2, (t + b) / 2
        return {
            "tl": QPointF(l, t), "tr": QPointF(r, t),
            "bl": QPointF(l, b), "br": QPointF(r, b),
            "t": QPointF(cx, t), "b": QPointF(cx, b),
            "l": QPointF(l, cy), "r": QPointF(r, cy),
        }

    # ── Rendering helpers ──

    def _bbox_to_scene_rect(self, bbox: BBoxAnnotation) -> QRectF:
        return QRectF(
            bbox.x * self._image_w, bbox.y * self._image_h,
            bbox.width * self._image_w, bbox.height * self._image_h,
        )

    def _get_annotation_color(self, ann: Annotation) -> str:
        if self.state.project:
            for lc in self.state.project.label_classes:
                if lc.name == ann.label_name:
                    return lc.color
        return COLORS[hash(ann.label_name) % len(COLORS)]

    def _mask_to_contours(self, mask_ann: MaskAnnotation) -> list[list[QPointF]]:
        """Decode mask annotation to polygon contours for rendering."""
        # Try polygon_points first (COCO format: [x1,y1,x2,y2,...] in pixels)
        if mask_ann.polygon_points:
            contours = []
            for poly in mask_ann.polygon_points:
                pts = [QPointF(poly[i], poly[i + 1]) for i in range(0, len(poly) - 1, 2)]
                if pts:
                    contours.append(pts)
            return contours

        # Try RLE decode → contour extraction
        try:
            import numpy as np
            from pycocotools import mask as mask_utils
            import cv2

            binary = mask_utils.decode(mask_ann.rle)
            contour_results, _ = cv2.findContours(
                binary.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
            )
            contours = []
            for c in contour_results:
                pts = [QPointF(float(pt[0][0]), float(pt[0][1])) for pt in c]
                if len(pts) >= 3:
                    contours.append(pts)
            return contours
        except Exception:
            pass

        # Fallback: bounds rect
        bounds = mask_ann.rle.get("bounds")
        if bounds:
            x1, y1, x2, y2 = bounds
            return [[QPointF(x1, y1), QPointF(x2, y1), QPointF(x2, y2), QPointF(x1, y2)]]

        return []

    # ═══════════════════════════════════════════════════════
    # MOUSE EVENTS
    # ═══════════════════════════════════════════════════════

    def mousePressEvent(self, event):
        button = event.button()
        scene_pos = self.mapToScene(event.pos())
        tool = self.state.current_tool

        # Middle button → pan
        if button == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
            fake = type(event)(
                event.type(), event.localPos(), Qt.MouseButton.LeftButton,
                Qt.MouseButton.LeftButton, event.modifiers(),
            )
            super().mousePressEvent(fake)
            return

        # Right button → SAM negative point
        if button == Qt.MouseButton.RightButton:
            if tool == "mask" and self._is_within_image(scene_pos):
                self._on_sam_click(scene_pos, positive=False)
                return
            super().mousePressEvent(event)
            return

        # Left button
        if button == Qt.MouseButton.LeftButton:
            if not self._is_within_image(scene_pos):
                super().mousePressEvent(event)
                return

            if tool == "select":
                self._on_select_press(scene_pos, event.pos())
            elif tool == "bbox":
                self._start_bbox_draw(scene_pos)
            elif tool in ("polyline", "polygon", "smart_polygon"):
                self._add_polygon_point(scene_pos)
            elif tool == "mask":
                self._on_sam_click(scene_pos, positive=True)
            elif tool == "keypoint":
                self._add_keypoint_point(scene_pos)
            elif tool == "cuboid_3d":
                self._add_cuboid_point(scene_pos)
            else:
                super().mousePressEvent(event)
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        scene_pos = self.mapToScene(event.pos())

        # Emit coordinate signal when image is loaded
        if self._image_w and self._image_h:
            self.mouse_moved.emit(scene_pos.x(), scene_pos.y())

        # Rubber-band multi-select drag
        if self._rubber_band_active and self._rubber_band_start and self._rubber_band_rect_item:
            rect = QRectF(self._rubber_band_start, scene_pos).normalized()
            self._rubber_band_rect_item.setRect(rect)
            return

        # Bbox drawing
        if self._drawing and self._draw_start and self._temp_rect:
            snapped = self._find_snap_point(scene_pos)
            rect = QRectF(self._draw_start, self._clamp_to_image(snapped)).normalized()
            self._temp_rect.setRect(rect)
            return

        # Annotation move
        if self._dragging_move and self._drag_ann and self._drag_last_scene:
            delta = scene_pos - self._drag_last_scene
            self._update_annotation_move(delta)
            self._drag_last_scene = scene_pos
            return

        # Handle resize
        if self._resizing and self._resize_ann and self._resize_handle:
            self._update_handle_resize(scene_pos)
            return

        # Vertex drag
        if self._dragging_vertex and self._vertex_ann:
            self._update_vertex_drag(scene_pos)
            return

        # Hover effects in select mode
        if self.state.current_tool == "select":
            self._update_hover(event.pos())

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.setDragMode(QGraphicsView.DragMode.NoDrag)
            return

        if event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())

            # Finish rubber-band multi-select
            if self._rubber_band_active:
                if self._rubber_band_rect_item and self._rubber_band_start:
                    band_rect = QRectF(self._rubber_band_start, scene_pos).normalized()
                    # Only select if the band has meaningful size
                    if band_rect.width() > 3 or band_rect.height() > 3:
                        hits = []
                        for ann in self.state.annotations:
                            if ann.label_name in self.state.hidden_label_classes:
                                continue
                            ann_rect = self._get_annotation_scene_rect(ann)
                            if ann_rect and band_rect.intersects(ann_rect):
                                hits.append(ann)
                        self.state.selected_annotations = hits
                        self.annotation_selected.emit(self.state.selected_annotation)
                    self._scene.removeItem(self._rubber_band_rect_item)
                self._rubber_band_active = False
                self._rubber_band_start = None
                self._rubber_band_rect_item = None
                self.refresh_annotations()
                return

            # Finish bbox drawing
            if self._drawing:
                self._drawing = False
                self._clear_snap_indicators()
                if self._temp_rect:
                    self._scene.removeItem(self._temp_rect)
                    self._temp_rect = None
                if self._draw_start:
                    snapped = self._find_snap_point(scene_pos)
                    self._clear_snap_indicators()
                    self._finish_bbox(self._draw_start, self._clamp_to_image(snapped))
                    self._draw_start = None
                return

            # Finish annotation move
            if self._dragging_move:
                self._finish_annotation_move()
                return

            # Finish handle resize
            if self._resizing:
                self._finish_handle_resize()
                return

            # Finish vertex drag
            if self._dragging_vertex:
                self._finish_vertex_drag()
                return

        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event):
        tool = self.state.current_tool

        if tool in ("polyline", "polygon", "smart_polygon") and self._polygon_points:
            if tool == "smart_polygon":
                self._finish_smart_polygon()
            else:
                self._finish_polygon(closed=(tool == "polygon"))
            return

        if tool == "keypoint" and self._keypoint_points:
            self._finish_keypoints()
            return

        if tool == "mask" and self._sam_current_mask:
            self._accept_sam_mask()
            return

        super().mouseDoubleClickEvent(event)

    # ═══════════════════════════════════════════════════════
    # DRAWING TOOLS
    # ═══════════════════════════════════════════════════════

    # ── Bbox ──

    def _start_bbox_draw(self, scene_pos: QPointF):
        self._drawing = True
        self._draw_start = scene_pos
        self._temp_rect = self._scene.addRect(
            QRectF(scene_pos, scene_pos),
            QPen(QColor(T.PRIMARY_CONTAINER), 2, Qt.PenStyle.DashLine),
        )

    def _finish_bbox(self, p1: QPointF, p2: QPointF):
        if not self.state.current_label_class or not self._image_w:
            return
        rect = QRectF(p1, p2).normalized()
        if rect.width() < 5 and rect.height() < 5:
            return

        bbox = BBoxAnnotation(
            x=rect.x() / self._image_w,
            y=rect.y() / self._image_h,
            width=rect.width() / self._image_w,
            height=rect.height() / self._image_h,
        )
        self._create_annotation(AnnotationType.BBOX, bbox=bbox)

    # ── Polygon / Polyline ──

    def _add_polygon_point(self, scene_pos: QPointF):
        scene_pos = self._find_snap_point(scene_pos)
        self._polygon_points.append(scene_pos)

        if len(self._polygon_points) >= 2:
            p1 = self._polygon_points[-2]
            p2 = self._polygon_points[-1]
            line = self._scene.addLine(QLineF(p1, p2), QPen(QColor(T.SUCCESS), 2))
            self._temp_polygon_lines.append(line)

        # Check if closing polygon (viewport-space distance for zoom independence)
        if self.state.current_tool in ("polygon", "smart_polygon") and len(self._polygon_points) >= 3:
            first_vp = self.mapFromScene(self._polygon_points[0])
            click_vp = self.mapFromScene(scene_pos)
            if (click_vp - first_vp).manhattanLength() < 20:
                if self.state.current_tool == "smart_polygon":
                    self._finish_smart_polygon()
                else:
                    self._finish_polygon(closed=True)

    def _finish_polygon(self, closed: bool):
        for line in self._temp_polygon_lines:
            self._scene.removeItem(line)
        self._temp_polygon_lines.clear()

        if len(self._polygon_points) < 2:
            self._polygon_points.clear()
            return
        if not self.state.current_label_class or not self._image_w:
            self._polygon_points.clear()
            return

        points = [
            Point(x=p.x() / self._image_w, y=p.y() / self._image_h)
            for p in self._polygon_points
        ]
        self._polygon_points.clear()

        self._create_annotation(
            AnnotationType.POLYGON if closed else AnnotationType.POLYLINE,
            polyline=PolylineAnnotation(points=points, is_closed=closed),
        )

    # ── Smart Polygon (SAM-refined) ──

    def _finish_smart_polygon(self):
        """Collect rough polygon points, send to SAM for refinement."""
        for line in self._temp_polygon_lines:
            self._scene.removeItem(line)
        self._temp_polygon_lines.clear()

        if len(self._polygon_points) < 3:
            self._polygon_points.clear()
            return
        if not self.state.current_label_class or not self._image_w:
            self._polygon_points.clear()
            return

        # Convert to normalized coords
        rough = [
            (p.x() / self._image_w, p.y() / self._image_h)
            for p in self._polygon_points
        ]
        self._polygon_points.clear()

        # Show "Refining..." overlay
        self._smart_poly_label = self._scene.addSimpleText("Refining with SAM...")
        self._smart_poly_label.setBrush(QBrush(QColor(T.SUCCESS)))
        self._smart_poly_label.setPos(10, 10)
        self._smart_poly_label.setZValue(999)

        from desktop.workers import SamRefinePolygonWorker
        self._smart_poly_worker = SamRefinePolygonWorker(
            rough_points=rough,
            image_path=self.state.current_image.file_path,
            image_width=self._image_w,
            image_height=self._image_h,
            parent=self,
        )
        self._smart_poly_worker.finished.connect(self._on_smart_polygon_refined)
        self._smart_poly_worker.error.connect(self._on_smart_polygon_error)
        self._smart_poly_worker.start()

    def _on_smart_polygon_refined(self, refined_points: list):
        """Create annotation from SAM-refined polygon."""
        if hasattr(self, "_smart_poly_label") and self._smart_poly_label:
            self._scene.removeItem(self._smart_poly_label)
            self._smart_poly_label = None

        if len(refined_points) < 3:
            logger.warning("SAM refinement returned < 3 points")
            return

        points = [Point(x=p[0], y=p[1]) for p in refined_points]
        self._create_annotation(
            AnnotationType.POLYGON,
            polyline=PolylineAnnotation(points=points, is_closed=True),
        )

    def _on_smart_polygon_error(self, msg: str):
        if hasattr(self, "_smart_poly_label") and self._smart_poly_label:
            self._scene.removeItem(self._smart_poly_label)
            self._smart_poly_label = None
        logger.error(f"Smart polygon refinement failed: {msg}")

    # ── SAM / Mask ──

    def _on_sam_click(self, scene_pos: QPointF, positive: bool):
        """Handle SAM tool click: collect point and run prediction."""
        nx = scene_pos.x() / self._image_w
        ny = scene_pos.y() / self._image_h

        if positive:
            self._sam_pos_points.append((nx, ny))
        else:
            self._sam_neg_points.append((nx, ny))

        # Show click marker
        color = T.SUCCESS if positive else T.ERROR
        dot = self._scene.addEllipse(
            scene_pos.x() - 4, scene_pos.y() - 4, 8, 8,
            QPen(QColor(T.ON_SURFACE), 1), QBrush(QColor(color)),
        )
        self._sam_temp_items.append(dot)

        self._sam_active = True
        self._run_sam_prediction()

    def _run_sam_prediction(self):
        """Run SAM prediction with accumulated positive/negative points (async via worker thread)."""
        if not self.state.current_image or not self._sam_pos_points:
            return

        QApplication.setOverrideCursor(QCursor(Qt.CursorShape.WaitCursor))

        from desktop.workers import SamPredictionWorker
        self._sam_worker = SamPredictionWorker(
            image_path=self.state.current_image.file_path,
            positive_points=list(self._sam_pos_points),
            negative_points=list(self._sam_neg_points),
            image_width=self._image_w,
            image_height=self._image_h,
            parent=self,
        )
        self._sam_worker.finished.connect(self._on_sam_prediction_done)
        self._sam_worker.error.connect(self._on_sam_prediction_error)
        self._sam_worker.start()

    def _on_sam_prediction_done(self, mask_ann):
        """Handle successful SAM prediction from worker thread."""
        QApplication.restoreOverrideCursor()
        self._sam_current_mask = mask_ann
        self._render_sam_preview(mask_ann)

    def _on_sam_prediction_error(self, msg):
        """Handle SAM prediction error from worker thread."""
        QApplication.restoreOverrideCursor()
        QMessageBox.warning(
            self, "SAM Error",
            f"SAM prediction failed:\n{msg}\n\nEnsure SAM model is downloaded.",
        )

    def _render_sam_preview(self, mask_ann: MaskAnnotation):
        """Render SAM mask preview as semi-transparent polygon overlay."""
        # Remove old preview polygons but keep click dots (ellipses)
        old_preview = [
            item for item in self._sam_temp_items
            if isinstance(item, QGraphicsPolygonItem)
        ]
        for item in old_preview:
            self._scene.removeItem(item)
            self._sam_temp_items.remove(item)

        color = self._get_current_label_color()
        contours = self._mask_to_contours(mask_ann)
        pen = QPen(QColor(color), 2)
        brush = QBrush(QColor(color + "50"))

        for contour_pts in contours:
            if len(contour_pts) >= 3:
                polygon = QPolygonF(contour_pts)
                p_item = self._scene.addPolygon(polygon, pen, brush)
                self._sam_temp_items.append(p_item)

    def _accept_sam_mask(self):
        """Accept current SAM mask prediction as a new annotation."""
        if not self._sam_current_mask or not self.state.current_label_class:
            return

        self._create_annotation(AnnotationType.MASK, mask=self._sam_current_mask)
        self._clear_sam_state()

    def _clear_sam_state(self):
        for item in self._sam_temp_items:
            self._scene.removeItem(item)
        self._sam_temp_items.clear()
        self._sam_pos_points.clear()
        self._sam_neg_points.clear()
        self._sam_current_mask = None
        self._sam_active = False

    # ── Keypoint ──

    def _add_keypoint_point(self, scene_pos: QPointF):
        """Add a keypoint at click position."""
        self._keypoint_points.append(scene_pos)
        idx = len(self._keypoint_points)

        color = self._get_current_label_color()
        dot = self._scene.addEllipse(
            scene_pos.x() - 5, scene_pos.y() - 5, 10, 10,
            QPen(QColor("#ffffff"), 1), QBrush(QColor(color)),
        )
        self._keypoint_temp_items.append(dot)

        # Point label
        txt = self._scene.addSimpleText(f"pt{idx}")
        txt.setBrush(QBrush(QColor(T.ON_SURFACE)))
        txt.setPos(scene_pos.x() + 7, scene_pos.y() - 6)
        self._keypoint_temp_items.append(txt)

        # Skeleton line to previous point
        if len(self._keypoint_points) >= 2:
            p1 = self._keypoint_points[-2]
            p2 = self._keypoint_points[-1]
            line = self._scene.addLine(
                QLineF(p1, p2),
                QPen(QColor(color), 1.5, Qt.PenStyle.DashLine),
            )
            self._keypoint_temp_items.append(line)

    def _finish_keypoints(self):
        """Create keypoint annotation from placed points."""
        for item in self._keypoint_temp_items:
            self._scene.removeItem(item)
        self._keypoint_temp_items.clear()

        if not self._keypoint_points or not self.state.current_label_class:
            self._keypoint_points.clear()
            return

        kp_points = []
        for i, pt in enumerate(self._keypoint_points):
            kp_points.append(KeypointPoint(
                x=pt.x() / self._image_w,
                y=pt.y() / self._image_h,
                label=f"pt{i + 1}",
                visibility=2,  # visible
            ))

        # Auto-skeleton: sequential connections
        skeleton = [[i, i + 1] for i in range(len(kp_points) - 1)]

        self._keypoint_points.clear()
        self._create_annotation(
            AnnotationType.KEYPOINT,
            keypoints=KeypointAnnotation(points=kp_points, skeleton=skeleton),
        )

    # ── Cuboid 3D ──

    def _add_cuboid_point(self, scene_pos: QPointF):
        """Add a cuboid corner. 8 clicks total: 4 front (FTL,FTR,FBR,FBL), 4 back."""
        self._cuboid_points.append(scene_pos)
        n = len(self._cuboid_points)

        is_front = n <= 4
        color = T.WARNING if is_front else T.SECONDARY
        dot = self._scene.addEllipse(
            scene_pos.x() - 4, scene_pos.y() - 4, 8, 8,
            QPen(QColor(T.ON_SURFACE), 1), QBrush(QColor(color)),
        )
        self._cuboid_temp_items.append(dot)

        # Corner label
        labels = ["FTL", "FTR", "FBR", "FBL", "BTL", "BTR", "BBR", "BBL"]
        if n <= len(labels):
            txt = self._scene.addSimpleText(labels[n - 1])
            txt.setBrush(QBrush(QColor(T.ON_SURFACE)))
            txt.setScale(0.7)
            txt.setPos(scene_pos.x() + 6, scene_pos.y() - 6)
            self._cuboid_temp_items.append(txt)

        # Draw face outline when complete
        if n == 4:
            pts = self._cuboid_points[:4]
            pen = QPen(QColor(T.WARNING), 2)
            for i in range(4):
                line = self._scene.addLine(QLineF(pts[i], pts[(i + 1) % 4]), pen)
                self._cuboid_temp_items.append(line)

        if n == 8:
            # Draw back face outline
            pts = self._cuboid_points[4:8]
            pen = QPen(QColor(T.SECONDARY), 2, Qt.PenStyle.DashLine)
            for i in range(4):
                line = self._scene.addLine(QLineF(pts[i], pts[(i + 1) % 4]), pen)
                self._cuboid_temp_items.append(line)
            # Draw connecting edges
            conn_pen = QPen(QColor(T.ON_SURFACE_VARIANT), 1.5)
            for i in range(4):
                line = self._scene.addLine(
                    QLineF(self._cuboid_points[i], self._cuboid_points[i + 4]), conn_pen,
                )
                self._cuboid_temp_items.append(line)
            self._finish_cuboid()

    def _finish_cuboid(self):
        """Create cuboid annotation from 8 placed corners."""
        for item in self._cuboid_temp_items:
            self._scene.removeItem(item)
        self._cuboid_temp_items.clear()

        if len(self._cuboid_points) != 8 or not self.state.current_label_class:
            self._cuboid_points.clear()
            return

        pts = self._cuboid_points
        w, h = self._image_w, self._image_h

        cuboid = Cuboid3DAnnotation(
            front_top_left=Point(x=pts[0].x() / w, y=pts[0].y() / h),
            front_top_right=Point(x=pts[1].x() / w, y=pts[1].y() / h),
            front_bottom_right=Point(x=pts[2].x() / w, y=pts[2].y() / h),
            front_bottom_left=Point(x=pts[3].x() / w, y=pts[3].y() / h),
            back_top_left=Point(x=pts[4].x() / w, y=pts[4].y() / h),
            back_top_right=Point(x=pts[5].x() / w, y=pts[5].y() / h),
            back_bottom_right=Point(x=pts[6].x() / w, y=pts[6].y() / h),
            back_bottom_left=Point(x=pts[7].x() / w, y=pts[7].y() / h),
        )

        self._cuboid_points.clear()
        self._create_annotation(AnnotationType.CUBOID_3D, cuboid_3d=cuboid)

    # ── Shared annotation factory ──

    def _create_annotation(self, ann_type: AnnotationType, **kwargs):
        """Create and register a new annotation."""
        if not self.state.current_label_class:
            return
        now = datetime.now(timezone.utc)
        ann = Annotation(
            image_id=self.state.current_image.id if self.state.current_image else "",
            label_id=self.state.current_label_class.id,
            label_name=self.state.current_label_class.name,
            annotation_type=ann_type,
            created_by=self.state.annotator_name,
            created_at=now,
            updated_at=now,
            **kwargs,
        )
        self.state.add_annotation(ann)
        self.refresh_annotations()
        self.annotation_created.emit(ann)

    # ═══════════════════════════════════════════════════════
    # ANNOTATION INTERACTION (Select Mode)
    # ═══════════════════════════════════════════════════════

    def _on_select_press(self, scene_pos: QPointF, view_pos):
        """Handle left click in select mode with multi-select support."""
        modifiers = QApplication.keyboardModifiers()
        shift_held = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        selected = self.state.selected_annotation

        # 1. Check resize handle hit on selected bbox (single selection only)
        if selected and selected.bbox and len(self.state.selected_annotations) == 1:
            handle = self._find_handle_at(scene_pos, selected)
            if handle:
                self._start_handle_resize(selected, handle)
                return

        # 2. Check vertex hit on selected polygon/polyline (single selection only)
        if selected and selected.polyline and len(self.state.selected_annotations) == 1:
            vidx = self._find_vertex_at(scene_pos, selected)
            if vidx >= 0:
                self._start_vertex_drag(selected, vidx)
                return

        # 3. Try to select / start moving
        ann = self._try_select_at(view_pos)
        if ann:
            if shift_held:
                # Toggle annotation in multi-selection
                if ann in self.state.selected_annotations:
                    self.state.selected_annotations.remove(ann)
                else:
                    self.state.selected_annotations.append(ann)
                self.refresh_annotations()
                self.annotation_selected.emit(self.state.selected_annotation)
            elif ann in self.state.selected_annotations:
                # Already selected → start move (works for single or batch)
                self._start_annotation_move(ann, scene_pos)
            else:
                self.state.selected_annotations = [ann]
                self.refresh_annotations()
                self.annotation_selected.emit(ann)
        else:
            if shift_held:
                # Shift+click on empty space: do nothing to preserve selection
                return
            # Click on empty space: clear selection and start rubber-band
            self.state.selected_annotations = []
            self.refresh_annotations()
            self.annotation_selected.emit(None)
            self._rubber_band_active = True
            self._rubber_band_start = scene_pos
            pen = QPen(QColor(T.PRIMARY), 1, Qt.PenStyle.DashLine)
            self._rubber_band_rect_item = self._scene.addRect(
                QRectF(scene_pos, scene_pos), pen,
            )
            self._rubber_band_rect_item.setZValue(1000)

    def _try_select_at(self, view_pos) -> Annotation | None:
        """Find annotation under viewport position."""
        item = self.itemAt(view_pos)
        while item:
            ann_id = item.data(0)
            if ann_id:
                for ann in self.state.annotations:
                    if ann.id == ann_id:
                        return ann
            item = item.parentItem()
        return None

    def _find_handle_at(self, scene_pos: QPointF, ann: Annotation) -> str | None:
        """Check if scene_pos hits a bbox resize handle."""
        if not ann.bbox:
            return None
        rect = self._bbox_to_scene_rect(ann.bbox)
        handles = self._get_handle_positions(rect)
        for name, pos in handles.items():
            dx = scene_pos.x() - pos.x()
            dy = scene_pos.y() - pos.y()
            if (dx * dx + dy * dy) < HANDLE_HIT_RADIUS ** 2:
                return name
        return None

    def _find_vertex_at(self, scene_pos: QPointF, ann: Annotation) -> int:
        """Check if scene_pos hits a polygon/polyline vertex. Returns index or -1."""
        if not ann.polyline:
            return -1
        for i, pt in enumerate(ann.polyline.points):
            sx = pt.x * self._image_w
            sy = pt.y * self._image_h
            dx = scene_pos.x() - sx
            dy = scene_pos.y() - sy
            if (dx * dx + dy * dy) < VERTEX_HIT_RADIUS ** 2:
                return i
        return -1

    # ── Annotation move ──

    def _start_annotation_move(self, ann: Annotation, scene_pos: QPointF):
        self.state._push_undo()
        self._dragging_move = True
        self._drag_ann = ann
        self._drag_start_scene = scene_pos
        self._drag_last_scene = scene_pos

    def _update_annotation_move(self, delta: QPointF):
        """Move all visual items for the dragged annotation(s)."""
        if not self._drag_ann:
            return
        # Batch move: move all selected annotations if multiple selected
        move_anns = self.state.selected_annotations if len(self.state.selected_annotations) > 1 else [self._drag_ann]
        for ann in move_anns:
            items = self._ann_items.get(ann.id, [])
            for item in items:
                item.moveBy(delta.x(), delta.y())

    def _finish_annotation_move(self):
        """Apply accumulated move delta to annotation data (supports batch)."""
        if not self._drag_ann or not self._drag_start_scene or not self._drag_last_scene:
            self._dragging_move = False
            return

        total_delta = self._drag_last_scene - self._drag_start_scene
        dx_norm = total_delta.x() / self._image_w
        dy_norm = total_delta.y() / self._image_h

        # Apply delta to all selected annotations (batch move)
        move_anns = self.state.selected_annotations if len(self.state.selected_annotations) > 1 else [self._drag_ann]
        for ann in move_anns:
            self._apply_move_delta(ann, dx_norm, dy_norm)

        self._dragging_move = False
        self._drag_ann = None
        self._drag_start_scene = None
        self._drag_last_scene = None
        self.refresh_annotations()

    @staticmethod
    def _apply_move_delta(ann: Annotation, dx_norm: float, dy_norm: float):
        """Apply normalized move delta to a single annotation's data."""
        if ann.bbox:
            ann.bbox.x += dx_norm
            ann.bbox.y += dy_norm
        elif ann.polyline:
            for pt in ann.polyline.points:
                pt.x += dx_norm
                pt.y += dy_norm
        elif ann.keypoints:
            for pt in ann.keypoints.points:
                pt.x += dx_norm
                pt.y += dy_norm
        elif ann.cuboid_3d:
            c = ann.cuboid_3d
            for corner in [c.front_top_left, c.front_top_right, c.front_bottom_left,
                           c.front_bottom_right, c.back_top_left, c.back_top_right,
                           c.back_bottom_left, c.back_bottom_right]:
                corner.x += dx_norm
                corner.y += dy_norm

    # ── Bbox resize via handles ──

    def _start_handle_resize(self, ann: Annotation, handle: str):
        self.state._push_undo()
        self._resizing = True
        self._resize_handle = handle
        self._resize_ann = ann
        self._resize_origin_rect = self._bbox_to_scene_rect(ann.bbox)

    def _update_handle_resize(self, scene_pos: QPointF):
        """Update bbox visual during handle drag."""
        if not self._resize_ann or not self._resize_origin_rect or not self._resize_handle:
            return

        pos = self._clamp_to_image(scene_pos)
        rect = self._resize_origin_rect
        h = self._resize_handle
        l, t, r, b = rect.left(), rect.top(), rect.right(), rect.bottom()
        mx, my = pos.x(), pos.y()

        new_rects = {
            "tl": QRectF(QPointF(mx, my), QPointF(r, b)),
            "tr": QRectF(QPointF(l, my), QPointF(mx, b)),
            "bl": QRectF(QPointF(mx, t), QPointF(r, my)),
            "br": QRectF(QPointF(l, t), QPointF(mx, my)),
            "t":  QRectF(QPointF(l, my), QPointF(r, b)),
            "b":  QRectF(QPointF(l, t), QPointF(r, my)),
            "l":  QRectF(QPointF(mx, t), QPointF(r, b)),
            "r":  QRectF(QPointF(l, t), QPointF(mx, b)),
        }
        new_rect = new_rects.get(h)
        if not new_rect:
            return
        new_rect = new_rect.normalized()

        # Update the visual rect item (data(1) is None → it's the main rect, not a handle)
        items = self._ann_items.get(self._resize_ann.id, [])
        for item in items:
            if isinstance(item, QGraphicsRectItem) and item.data(1) is None:
                item.setRect(new_rect)
                break

    def _finish_handle_resize(self):
        """Apply resized rect to annotation data."""
        if not self._resize_ann or not self._resize_handle:
            self._resizing = False
            return

        # Read final rect from visual item
        items = self._ann_items.get(self._resize_ann.id, [])
        current_rect = None
        for item in items:
            if isinstance(item, QGraphicsRectItem) and item.data(1) is None:
                current_rect = item.rect()
                break

        if current_rect and self._resize_ann.bbox:
            self._resize_ann.bbox.x = current_rect.x() / self._image_w
            self._resize_ann.bbox.y = current_rect.y() / self._image_h
            self._resize_ann.bbox.width = current_rect.width() / self._image_w
            self._resize_ann.bbox.height = current_rect.height() / self._image_h

        self._resizing = False
        self._resize_handle = None
        self._resize_ann = None
        self._resize_origin_rect = None
        self.refresh_annotations()

    # ── Polygon vertex drag ──

    def _start_vertex_drag(self, ann: Annotation, vertex_idx: int):
        self.state._push_undo()
        self._dragging_vertex = True
        self._vertex_ann = ann
        self._vertex_idx = vertex_idx

    def _update_vertex_drag(self, scene_pos: QPointF):
        """Update vertex position during drag."""
        if not self._vertex_ann or not self._vertex_ann.polyline:
            return
        pos = self._clamp_to_image(scene_pos)
        self._vertex_ann.polyline.points[self._vertex_idx].x = pos.x() / self._image_w
        self._vertex_ann.polyline.points[self._vertex_idx].y = pos.y() / self._image_h
        self.refresh_annotations()

    def _finish_vertex_drag(self):
        self._dragging_vertex = False
        self._vertex_ann = None
        self._vertex_idx = -1
        self.refresh_annotations()

    # ── Hover highlighting ──

    def _update_hover(self, view_pos):
        """Update hover highlight for annotation under cursor."""
        item = self.itemAt(view_pos)
        new_hover_id = None
        while item:
            ann_id = item.data(0)
            if ann_id:
                new_hover_id = ann_id
                break
            item = item.parentItem()

        if new_hover_id != self._hover_ann_id:
            self._hover_ann_id = new_hover_id
            self.refresh_annotations()

    # ═══════════════════════════════════════════════════════
    # CANCEL / CLEAR
    # ═══════════════════════════════════════════════════════

    def cancel_current_drawing(self):
        """Cancel all in-progress drawing / SAM / interaction."""
        self._drawing = False
        self._draw_start = None
        if self._temp_rect:
            self._scene.removeItem(self._temp_rect)
            self._temp_rect = None

        for line in self._temp_polygon_lines:
            self._scene.removeItem(line)
        self._temp_polygon_lines.clear()
        self._polygon_points.clear()

        for item in self._keypoint_temp_items:
            self._scene.removeItem(item)
        self._keypoint_temp_items.clear()
        self._keypoint_points.clear()

        for item in self._cuboid_temp_items:
            self._scene.removeItem(item)
        self._cuboid_temp_items.clear()
        self._cuboid_points.clear()

        self._clear_sam_state()

        self._dragging_move = False
        self._resizing = False
        self._dragging_vertex = False

        # Rubber-band cleanup
        if self._rubber_band_rect_item:
            self._scene.removeItem(self._rubber_band_rect_item)
            self._rubber_band_rect_item = None
        self._rubber_band_active = False
        self._rubber_band_start = None

        # Snap indicator cleanup
        self._clear_snap_indicators()

    def _clear_all_temp(self):
        """Remove all temporary drawing state (called on image load)."""
        self.cancel_current_drawing()

    # ═══════════════════════════════════════════════════════
    # ZOOM / PAN
    # ═══════════════════════════════════════════════════════

    def wheelEvent(self, event: QWheelEvent):
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        new_zoom = self._zoom_factor * factor
        if self._min_zoom <= new_zoom <= self._max_zoom:
            self._zoom_factor = new_zoom
            self.scale(factor, factor)
            self._update_zoom_display()

    def _update_zoom_display(self):
        from desktop.mainwindow import MainWindow
        parent = self.parent()
        while parent and not isinstance(parent, MainWindow):
            parent = parent.parent()
        if parent and hasattr(parent, "status_zoom"):
            parent.status_zoom.setText(f"{self._zoom_factor * 100:.0f}%")

    def fit_to_view(self):
        """Fit image to canvas view."""
        if self._scene.sceneRect():
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            transform = self.transform()
            self._zoom_factor = transform.m11()
            self._update_zoom_display()

    # ═══════════════════════════════════════════════════════
    # GRID
    # ═══════════════════════════════════════════════════════

    def toggle_grid(self):
        self._show_grid = not self._show_grid
        if self._show_grid:
            self._draw_grid()
        else:
            for item in self._grid_items:
                self._scene.removeItem(item)
            self._grid_items.clear()

    def _draw_grid(self):
        for item in self._grid_items:
            self._scene.removeItem(item)
        self._grid_items.clear()

        if not self._image_w:
            return

        pen = QPen(QColor(255, 255, 255, 32), 1)
        step = max(self._image_w, self._image_h) / 10

        for i in range(1, 10):
            x = i * step
            if x < self._image_w:
                line = self._scene.addLine(x, 0, x, self._image_h, pen)
                self._grid_items.append(line)
            y = i * step
            if y < self._image_h:
                line = self._scene.addLine(0, y, self._image_w, y, pen)
                self._grid_items.append(line)

    # ═══════════════════════════════════════════════════════
    # HELPERS
    # ═══════════════════════════════════════════════════════

    def _get_annotation_scene_rect(self, ann: Annotation) -> QRectF | None:
        """Return the bounding rectangle of an annotation in scene coordinates."""
        if ann.bbox:
            return self._bbox_to_scene_rect(ann.bbox)
        elif ann.polyline and ann.polyline.points:
            xs = [p.x * self._image_w for p in ann.polyline.points]
            ys = [p.y * self._image_h for p in ann.polyline.points]
            return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        elif ann.keypoints and ann.keypoints.points:
            xs = [p.x * self._image_w for p in ann.keypoints.points]
            ys = [p.y * self._image_h for p in ann.keypoints.points]
            return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        elif ann.cuboid_3d:
            c = ann.cuboid_3d
            corners = [c.front_top_left, c.front_top_right, c.front_bottom_right,
                       c.front_bottom_left, c.back_top_left, c.back_top_right,
                       c.back_bottom_right, c.back_bottom_left]
            xs = [p.x * self._image_w for p in corners]
            ys = [p.y * self._image_h for p in corners]
            return QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))
        return None

    def _find_snap_point(self, scene_pos: QPointF, threshold: int = 10) -> QPointF:
        """Find nearest edge/vertex from existing annotations to snap to.

        Collects snap candidates from all visible annotation bboxes (edges)
        and polygon vertices. Distance is measured in view-space pixels so the
        threshold is consistent regardless of zoom level.
        """
        self._clear_snap_indicators()

        if not self._image_w:
            return scene_pos

        candidates: list[tuple[float, float]] = []  # (scene_x, scene_y)

        for ann in self.state.annotations:
            if ann.label_name in self.state.hidden_label_classes:
                continue

            # Bbox edges: snap to each edge coordinate
            if ann.bbox:
                bx = ann.bbox.x * self._image_w
                by = ann.bbox.y * self._image_h
                bw = ann.bbox.width * self._image_w
                bh = ann.bbox.height * self._image_h
                # Vertical edges (x snap lines) at scene_pos.y
                candidates.append((bx, scene_pos.y()))
                candidates.append((bx + bw, scene_pos.y()))
                # Horizontal edges (y snap lines) at scene_pos.x
                candidates.append((scene_pos.x(), by))
                candidates.append((scene_pos.x(), by + bh))
                # Corners
                for cx, cy in [(bx, by), (bx + bw, by), (bx, by + bh), (bx + bw, by + bh)]:
                    candidates.append((cx, cy))

            # Polygon / polyline vertices
            if ann.polyline:
                for pt in ann.polyline.points:
                    candidates.append((pt.x * self._image_w, pt.y * self._image_h))

            # Keypoint vertices
            if ann.keypoints:
                for pt in ann.keypoints.points:
                    candidates.append((pt.x * self._image_w, pt.y * self._image_h))

        # Grid line snap candidates
        if self._show_grid and self._image_w and self._image_h:
            divisions = 10
            for i in range(1, divisions):
                gx = i * self._image_w / divisions
                candidates.append((gx, scene_pos.y()))
                gy = i * self._image_h / divisions
                candidates.append((scene_pos.x(), gy))

        if not candidates:
            return scene_pos

        # Find closest candidate in VIEW space
        view_pos = self.mapFromScene(scene_pos)
        best_dist = float("inf")
        best_scene = scene_pos

        for cx, cy in candidates:
            cand_view = self.mapFromScene(QPointF(cx, cy))
            dx = view_pos.x() - cand_view.x()
            dy = view_pos.y() - cand_view.y()
            dist = (dx * dx + dy * dy) ** 0.5
            if dist < best_dist:
                best_dist = dist
                best_scene = QPointF(cx, cy)

        if best_dist <= threshold:
            # Draw snap indicator (small colored dot)
            snap_dot = self._scene.addEllipse(
                best_scene.x() - 4, best_scene.y() - 4, 8, 8,
                QPen(QColor(T.WARNING), 2),
                QBrush(QColor(T.WARNING + "80")),
            )
            snap_dot.setZValue(999)
            self._snap_indicator_items.append(snap_dot)
            return best_scene

        return scene_pos

    def _clear_snap_indicators(self):
        """Remove any visible snap indicator items from the scene."""
        for item in self._snap_indicator_items:
            self._scene.removeItem(item)
        self._snap_indicator_items.clear()

    def _is_within_image(self, pos: QPointF) -> bool:
        return 0 <= pos.x() <= self._image_w and 0 <= pos.y() <= self._image_h

    def _clamp_to_image(self, pos: QPointF) -> QPointF:
        """Clamp a scene position to image bounds."""
        return QPointF(
            max(0, min(self._image_w, pos.x())),
            max(0, min(self._image_h, pos.y())),
        )

    def _get_current_label_color(self) -> str:
        if self.state.current_label_class:
            return self.state.current_label_class.color
        return COLORS[0]

    # ═══════════════════════════════════════════════════════
    # RIGHT-CLICK CONTEXT MENU
    # ═══════════════════════════════════════════════════════

    def contextMenuEvent(self, event):
        scene_pos = self.mapToScene(event.pos())
        ann = self._find_annotation_at(scene_pos)
        if not ann:
            super().contextMenuEvent(event)
            return

        menu = QMenu(self)

        # Delete
        delete_action = menu.addAction("Delete")
        delete_action.triggered.connect(lambda: self._context_delete(ann))

        # Copy
        copy_action = menu.addAction("Copy")
        copy_action.triggered.connect(lambda: self._context_copy(ann))

        # Change Label submenu
        if self.state.project and self.state.project.label_classes:
            label_menu = menu.addMenu("Change Label")
            for lc in self.state.project.label_classes:
                action = label_menu.addAction(lc.name)
                action.triggered.connect(lambda checked, l=lc: self._context_change_label(ann, l))

        # Properties
        props_action = menu.addAction("Properties")
        props_action.triggered.connect(lambda: self._context_properties(ann))

        menu.exec(event.globalPos())

    def _find_annotation_at(self, scene_pos):
        """Find annotation whose bounding rect contains scene_pos."""
        for ann in self.state.annotations:
            if ann.label_name in self.state.hidden_label_classes:
                continue
            rect = self._get_annotation_scene_rect(ann)
            if rect and rect.contains(scene_pos):
                return ann
        return None

    def _context_delete(self, ann):
        self.state._push_undo()
        self.state.annotations.remove(ann)
        self.refresh_annotations()

    def _context_copy(self, ann):
        self.state.selected_annotations = [ann]
        self.state.copy_selected()

    def _context_change_label(self, ann, label_class):
        self.state.reassign_annotation_label(ann, label_class)
        self.refresh_annotations()

    def _context_properties(self, ann):
        self.state.selected_annotations = [ann]
        self.refresh_annotations()

    # ═══════════════════════════════════════════════════════
    # ZOOM TO SELECTION
    # ═══════════════════════════════════════════════════════

    def zoom_to_selection(self):
        if not self.state.selected_annotations:
            return
        union_rect = QRectF()
        for ann in self.state.selected_annotations:
            rect = self._get_annotation_scene_rect(ann)
            if rect:
                union_rect = union_rect.united(rect)
        if not union_rect.isNull():
            union_rect.adjust(-20, -20, 20, 20)
            self.fitInView(union_rect, Qt.AspectRatioMode.KeepAspectRatio)
            self._zoom_factor = self.transform().m11()
            self._update_zoom_display()

    # ═══════════════════════════════════════════════════════
    # ARROW KEY NUDGE
    # ═══════════════════════════════════════════════════════

    def keyPressEvent(self, event):
        if not self.state.selected_annotations:
            super().keyPressEvent(event)
            return

        key = event.key()
        dx, dy = 0.0, 0.0
        nudge = 0.001  # normalized

        if key == Qt.Key.Key_Left:
            dx = -nudge
        elif key == Qt.Key.Key_Right:
            dx = nudge
        elif key == Qt.Key.Key_Up:
            dy = -nudge
        elif key == Qt.Key.Key_Down:
            dy = nudge
        else:
            super().keyPressEvent(event)
            return

        self.state._push_undo()

        for ann in self.state.selected_annotations:
            if ann.bbox:
                ann.bbox.x = max(0.0, min(1.0 - ann.bbox.width, ann.bbox.x + dx))
                ann.bbox.y = max(0.0, min(1.0 - ann.bbox.height, ann.bbox.y + dy))
            elif ann.polyline:
                for pt in ann.polyline.points:
                    pt.x = max(0.0, min(1.0, pt.x + dx))
                    pt.y = max(0.0, min(1.0, pt.y + dy))
            elif ann.keypoints:
                for pt in ann.keypoints.points:
                    pt.x = max(0.0, min(1.0, pt.x + dx))
                    pt.y = max(0.0, min(1.0, pt.y + dy))
            elif ann.cuboid_3d:
                c = ann.cuboid_3d
                for corner in [c.front_top_left, c.front_top_right, c.front_bottom_left,
                               c.front_bottom_right, c.back_top_left, c.back_top_right,
                               c.back_bottom_left, c.back_bottom_right]:
                    corner.x = max(0.0, min(1.0, corner.x + dx))
                    corner.y = max(0.0, min(1.0, corner.y + dy))

        self.refresh_annotations()

    # ═══════════════════════════════════════════════════════
    # ANNOTATION COUNT OVERLAY (zoom-independent)
    # ═══════════════════════════════════════════════════════

    def drawForeground(self, painter, rect):
        super().drawForeground(painter, rect)
        if not self._image_w:
            return
        count = len(self.state.annotations)
        text = f"{count} annotation{'s' if count != 1 else ''}"
        vp = self.viewport().rect()
        bottom_left = self.mapToScene(vp.bottomLeft())
        painter.setPen(QPen(QColor("#88ffffff")))
        font = painter.font()
        font.setPointSize(10)
        painter.setFont(font)
        painter.drawText(int(bottom_left.x() + 8), int(bottom_left.y() - 8), text)

    # ═══════════════════════════════════════════════════════
    # ZOOM HELPER
    # ═══════════════════════════════════════════════════════

    def _update_zoom_after_scale(self, factor):
        self._zoom_factor *= factor
        self._zoom_factor = max(self._min_zoom, min(self._max_zoom, self._zoom_factor))
        self._update_zoom_display()

    def update_cursor(self):
        tool = self.state.current_tool
        if tool in ("bbox", "polyline", "polygon", "smart_polygon", "keypoint", "mask", "cuboid_3d"):
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
        elif tool == "select":
            self.setCursor(QCursor(Qt.CursorShape.ArrowCursor))
        else:
            self.setCursor(QCursor(Qt.CursorShape.CrossCursor))
