"""
LABELOX — Image browser sidebar: paginated list with status badges.
Multi-select + context menu for batch operations.
"""

from __future__ import annotations

import os

from PyQt6.QtCore import Qt, QSize, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from loguru import logger
from desktop.app import AppState
from core.models import ImageStatus
import desktop.theme as T
from desktop.theme import STATUS_COLORS


STATUS_LABELS = {
    "all": "All",
    ImageStatus.UNLABELED.value: "Unlabeled",
    ImageStatus.IN_PROGRESS.value: "In Progress",
    ImageStatus.ANNOTATED.value: "Annotated",
    ImageStatus.REVIEWED.value: "Reviewed",
    ImageStatus.REJECTED.value: "Rejected",
    "skipped": "Skipped",
}

# Max images to show in the list at once (prevents OOM)
PAGE_SIZE = 200


class ImageBrowser(QWidget):
    """Left sidebar — image list with filters, pagination, and multi-select."""

    image_selected = pyqtSignal(int)  # index in image_list

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._current_page = 0
        self._filtered_images: list = []
        self._thumbnail_cache: dict[str, QIcon] = {}
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(4)

        # Search
        self.search_input = QLineEdit()
        self.search_input.setPlaceholderText("Search images...")
        self.search_input.textChanged.connect(self._on_filter_changed)
        layout.addWidget(self.search_input)

        # Filter bar
        filter_row = QHBoxLayout()
        self.status_filter = QComboBox()
        for key, label in STATUS_LABELS.items():
            self.status_filter.addItem(label, key)
        self.status_filter.currentIndexChanged.connect(self._on_filter_changed)
        filter_row.addWidget(QLabel("Filter:"))
        filter_row.addWidget(self.status_filter, 1)
        layout.addLayout(filter_row)

        # View mode + Sort row
        view_sort_row = QHBoxLayout()

        view_sort_row.addWidget(QLabel("View:"))
        self.view_mode_combo = QComboBox()
        self.view_mode_combo.addItems(["List", "Grid"])
        self.view_mode_combo.currentIndexChanged.connect(self._on_view_mode_changed)
        view_sort_row.addWidget(self.view_mode_combo)

        view_sort_row.addWidget(QLabel("Sort:"))
        self.sort_combo = QComboBox()
        self.sort_combo.addItems([
            "Name (A-Z)",
            "Name (Z-A)",
            "Annotations (most)",
            "Annotations (least)",
            "Status",
        ])
        self.sort_combo.currentIndexChanged.connect(self._on_filter_changed)
        view_sort_row.addWidget(self.sort_combo, 1)

        layout.addLayout(view_sort_row)

        # Smart Queue row
        queue_row = QHBoxLayout()
        queue_row.setSpacing(4)
        self.btn_smart_queue = QPushButton("Smart Queue")
        self.btn_smart_queue.setToolTip("Reorder images by annotation priority (most informative first)")
        self.btn_smart_queue.clicked.connect(self._on_smart_queue)
        queue_row.addWidget(self.btn_smart_queue, 1)
        self.btn_reset_order = QPushButton("Reset")
        self.btn_reset_order.setToolTip("Reset to original order")
        self.btn_reset_order.clicked.connect(self._on_reset_order)
        self.btn_reset_order.setEnabled(False)
        self.btn_reset_order.setFixedWidth(50)
        queue_row.addWidget(self.btn_reset_order)
        layout.addLayout(queue_row)

        # Stats line
        self.stats_label = QLabel("0 images")
        self.stats_label.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 11px;")
        layout.addWidget(self.stats_label)

        # Image list — ExtendedSelection for Ctrl/Shift click
        self.thumb_list = QListWidget()
        self.thumb_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.thumb_list.itemClicked.connect(self._on_item_clicked)
        self.thumb_list.itemDoubleClicked.connect(self._on_item_double_clicked)
        self.thumb_list.itemSelectionChanged.connect(self._on_selection_changed)
        # Context menu
        self.thumb_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.thumb_list.customContextMenuRequested.connect(self._show_context_menu)
        layout.addWidget(self.thumb_list, 1)

        # Selection count label
        self.selection_label = QLabel("")
        self.selection_label.setStyleSheet(f"color: {T.SUCCESS}; font-size: 11px;")
        layout.addWidget(self.selection_label)

        # Pagination
        page_row = QHBoxLayout()
        self.btn_prev_page = QPushButton("<")
        self.btn_prev_page.setFixedWidth(30)
        self.btn_prev_page.clicked.connect(self._prev_page)
        self.btn_next_page = QPushButton(">")
        self.btn_next_page.setFixedWidth(30)
        self.btn_next_page.clicked.connect(self._next_page)
        self.page_label = QLabel("")
        self.page_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.page_label.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 11px;")
        page_row.addWidget(self.btn_prev_page)
        page_row.addWidget(self.page_label, 1)
        page_row.addWidget(self.btn_next_page)

        # Jump-to-frame
        page_row.addWidget(QLabel("Go to:"))
        self.jump_spinbox = QSpinBox()
        self.jump_spinbox.setMinimum(1)
        self.jump_spinbox.setMaximum(1)
        self.jump_spinbox.setFixedWidth(60)
        self.jump_spinbox.editingFinished.connect(self._on_jump_to_frame)
        page_row.addWidget(self.jump_spinbox)

        layout.addLayout(page_row)

        # Import button
        btn_import = QPushButton("+ Import Images")
        btn_import.setStyleSheet(T.primary_button_style())
        btn_import.setToolTip("Import images or drop a folder onto this window")
        btn_import.clicked.connect(self._on_import)
        layout.addWidget(btn_import)

    def refresh(self):
        """Reload image list from state."""
        self._current_page = 0
        self._apply_filter()

    def highlight_current(self):
        """Highlight the currently loaded image."""
        if not self.state.current_image:
            return
        for i in range(self.thumb_list.count()):
            item = self.thumb_list.item(i)
            if item and item.data(Qt.ItemDataRole.UserRole + 1) == self.state.current_image_index:
                self.thumb_list.setCurrentItem(item)
                break

    def _on_filter_changed(self):
        self._current_page = 0
        self._apply_filter()

    def _apply_filter(self):
        """Filter images and populate current page."""
        images = self.state.image_list

        status_key = self.status_filter.currentData()
        if status_key and status_key != "all":
            images = [img for img in images if img.status.value == status_key]

        search = self.search_input.text().strip().lower()
        if search:
            images = [img for img in images if search in img.file_name.lower()]

        # Sort based on selected sort option
        sort_option = self.sort_combo.currentText()
        if sort_option == "Name (A-Z)":
            images.sort(key=lambda img: img.file_name.lower())
        elif sort_option == "Name (Z-A)":
            images.sort(key=lambda img: img.file_name.lower(), reverse=True)
        elif sort_option == "Annotations (most)":
            images.sort(
                key=lambda img: getattr(img, "annotated_count", 0) or 0,
                reverse=True,
            )
        elif sort_option == "Annotations (least)":
            images.sort(
                key=lambda img: getattr(img, "annotated_count", 0) or 0,
            )
        elif sort_option == "Status":
            images.sort(key=lambda img: img.status.value)

        self._filtered_images = images

        # Update jump spinbox range
        total = len(self._filtered_images)
        self.jump_spinbox.setMaximum(max(1, total))

        self._populate_page()

    def _status_icon(self, status) -> QIcon:
        color = STATUS_COLORS.get(status.value if hasattr(status, 'value') else status, T.ON_SURFACE_VARIANT)
        size = 12
        pix = QPixmap(size, size)
        pix.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(color))
        painter.drawRect(2, 2, 8, 8)
        painter.end()
        return QIcon(pix)

    def _populate_page(self):
        self.thumb_list.clear()

        total_filtered = len(self._filtered_images)
        annotated = sum(
            1 for img in self.state.image_list
            if img.status in (ImageStatus.ANNOTATED, ImageStatus.REVIEWED)
        )
        rejected = sum(
            1 for img in self.state.image_list
            if img.status.value == "rejected"
        )
        self.stats_label.setText(f"{total_filtered} shown  ·  {annotated} done  ·  {rejected} rej")

        total_pages = max(1, (total_filtered + PAGE_SIZE - 1) // PAGE_SIZE)
        self._current_page = max(0, min(self._current_page, total_pages - 1))
        start = self._current_page * PAGE_SIZE
        end = min(start + PAGE_SIZE, total_filtered)
        page_images = self._filtered_images[start:end]

        if total_filtered == 0:
            self.page_label.setText("")
        else:
            self.page_label.setText(f"{start + 1}–{end} of {total_filtered}")
        self.btn_prev_page.setEnabled(self._current_page > 0)
        self.btn_next_page.setEnabled(self._current_page < total_pages - 1)

        for img in page_images:
            item = QListWidgetItem()
            # Show priority indicator if scores exist
            priority = self.state.priority_scores.get(img.id)
            if priority is not None:
                if priority >= 0.7:
                    prefix = "[!] "
                elif priority >= 0.4:
                    prefix = "[~] "
                else:
                    prefix = "[.] "
                item.setText(f"{prefix}{img.file_name}")
            else:
                item.setText(f"  {img.file_name}")
            if self.view_mode_combo.currentText() == "Grid":
                item.setIcon(self._get_thumbnail(img))
            else:
                item.setIcon(self._status_icon(img.status))
            dims = f"{img.width}x{img.height}" if img.width and img.height else "unknown size"
            tooltip = f"{img.file_path}\nStatus: {img.status.value}\nSize: {dims}"
            if priority is not None:
                tooltip += f"\nPriority: {priority:.2f}"
            item.setToolTip(tooltip)
            item.setData(Qt.ItemDataRole.UserRole, img)
            try:
                full_idx = self.state.image_list.index(img)
            except ValueError:
                full_idx = -1
            item.setData(Qt.ItemDataRole.UserRole + 1, full_idx)
            self.thumb_list.addItem(item)

    def _get_thumbnail(self, img) -> QIcon:
        """Return cached thumbnail icon for an image, generating lazily."""
        cache_key = img.id
        if cache_key in self._thumbnail_cache:
            return self._thumbnail_cache[cache_key]

        try:
            pix = QPixmap(img.file_path)
            if not pix.isNull():
                pix = pix.scaled(
                    80, 80,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
                icon = QIcon(pix)
            else:
                icon = self._status_icon(img.status)
        except Exception:
            icon = self._status_icon(img.status)

        self._thumbnail_cache[cache_key] = icon
        return icon

    def _on_view_mode_changed(self):
        """Toggle between list and grid view modes."""
        if self.view_mode_combo.currentText() == "Grid":
            self.thumb_list.setViewMode(QListView.ViewMode.IconMode)
            self.thumb_list.setIconSize(QSize(80, 80))
            self.thumb_list.setGridSize(QSize(100, 100))
        else:
            self.thumb_list.setViewMode(QListView.ViewMode.ListMode)
            self.thumb_list.setIconSize(QSize())
            self.thumb_list.setGridSize(QSize())
        self._populate_page()

    def _on_jump_to_frame(self):
        """Jump to a specific frame number across all filtered images."""
        frame_num = self.jump_spinbox.value()
        if frame_num < 1 or frame_num > len(self._filtered_images):
            return

        # Calculate which page this frame is on (0-indexed)
        target_idx = frame_num - 1
        target_page = target_idx // PAGE_SIZE
        item_on_page = target_idx % PAGE_SIZE

        self._current_page = target_page
        self._populate_page()

        # Select the item on the page
        if item_on_page < self.thumb_list.count():
            self.thumb_list.setCurrentRow(item_on_page)
            item = self.thumb_list.item(item_on_page)
            if item:
                self._on_item_clicked(item)

    def _prev_page(self):
        if self._current_page > 0:
            self._current_page -= 1
            self._populate_page()

    def _next_page(self):
        total_pages = max(1, (len(self._filtered_images) + PAGE_SIZE - 1) // PAGE_SIZE)
        if self._current_page < total_pages - 1:
            self._current_page += 1
            self._populate_page()

    def _get_selected_images(self) -> list:
        """Return ImageRecord list for all currently selected list items."""
        images = []
        for item in self.thumb_list.selectedItems():
            img = item.data(Qt.ItemDataRole.UserRole)
            if img:
                images.append(img)
        return images

    def _on_item_clicked(self, item: QListWidgetItem):
        """Single click — load image only when exactly one item selected."""
        selected = self.thumb_list.selectedItems()
        if len(selected) == 1:
            idx = item.data(Qt.ItemDataRole.UserRole + 1)
            if idx is not None and idx >= 0:
                if self.state.load_image(idx):
                    self.image_selected.emit(idx)
                    parent = self.parent()
                    while parent:
                        if hasattr(parent, "_update_image_display"):
                            parent._update_image_display()
                            break
                        parent = parent.parent()

    def _on_item_double_clicked(self, item: QListWidgetItem):
        self._on_item_clicked(item)

    def _on_selection_changed(self):
        selected_items = self.thumb_list.selectedItems()
        count = len(selected_items)
        if count > 1:
            self.selection_label.setText(f"{count} selected  (right-click for actions)")
        else:
            self.selection_label.setText("")

        # Update state with selected image IDs
        ids = []
        for item in selected_items:
            img = item.data(Qt.ItemDataRole.UserRole)
            if img:
                ids.append(img.id)
        self.state.selected_image_ids = ids

    # ─── Context menu ─────────────────────────────────────

    def _show_context_menu(self, pos):
        selected = self._get_selected_images()
        if not selected:
            return

        count = len(selected)
        menu = QMenu(self)
        menu.addAction(f"Mark {count} as Annotated").triggered.connect(
            lambda: self._batch_set_status(selected, ImageStatus.ANNOTATED)
        )
        menu.addAction(f"Mark {count} as Skipped").triggered.connect(
            lambda: self._batch_set_status(selected, ImageStatus.SKIPPED)
        )
        menu.addAction(f"Mark {count} as Unlabeled").triggered.connect(
            lambda: self._batch_set_status(selected, ImageStatus.UNLABELED)
        )
        menu.addSeparator()

        # Propagation options (only when current image has annotations)
        if self.state.current_image and self.state.annotations:
            propagate_menu = menu.addMenu(f"Propagate to {count} image(s)...")
            propagate_menu.addAction("Interpolate (fast)").triggered.connect(
                lambda: self._propagate_to_images(selected, "interpolate")
            )
            propagate_menu.addAction("Detect & Match (YOLO)").triggered.connect(
                lambda: self._propagate_to_images(selected, "detect_and_match")
            )
            propagate_menu.addAction("Detect & Refine (YOLO + SAM)").triggered.connect(
                lambda: self._propagate_to_images(selected, "detect_and_refine")
            )
            propagate_menu.addAction("Copy (exact)").triggered.connect(
                lambda: self._propagate_to_images(selected, "copy")
            )

            copy_menu = menu.addMenu(f"Copy annotations to {count} image(s)...")
            copy_menu.addAction("No transform").triggered.connect(
                lambda: self._copy_annotations_to(selected, "none")
            )
            copy_menu.addAction("Flip horizontal").triggered.connect(
                lambda: self._copy_annotations_to(selected, "flip_h")
            )
            copy_menu.addAction("Flip vertical").triggered.connect(
                lambda: self._copy_annotations_to(selected, "flip_v")
            )
            menu.addSeparator()

        menu.addAction(f"Delete all annotations on {count} image(s)").triggered.connect(
            lambda: self._batch_delete_annotations(selected)
        )
        menu.exec(self.thumb_list.mapToGlobal(pos))

    def _batch_set_status(self, images: list, status: ImageStatus):
        from core.database import ImageDB
        ids = [img.id for img in images]
        try:
            self.state.db_session.query(ImageDB).filter(
                ImageDB.id.in_(ids)
            ).update({"status": status.value}, synchronize_session=False)
            self.state.db_session.commit()
            self.state.reload_image_list()
            self.refresh()
            self._notify_status_bar(f"Marked {len(ids)} images as {status.value}")
        except Exception as e:
            logger.error(f"Batch status update failed: {e}")

    def _batch_delete_annotations(self, images: list):
        count = len(images)
        reply = QMessageBox.question(
            self,
            "Delete Annotations",
            f"Delete ALL annotations on {count} image(s)?\nThis cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        from core.annotation_engine import save_annotations
        for img in images:
            try:
                save_annotations(img.id, [], "batch_delete", self.state.db_session)
            except Exception as e:
                logger.error(f"Failed to delete annotations for {img.id}: {e}")

        self.state.db_session.commit()
        self.state.reload_image_list()
        self.refresh()
        self._notify_status_bar(f"Deleted annotations on {count} images")

        # Refresh canvas if current image was affected
        if self.state.current_image and self.state.current_image.id in {img.id for img in images}:
            self.state.annotations.clear()
            parent = self.parent()
            while parent:
                if hasattr(parent, "canvas"):
                    parent.canvas.refresh_annotations()
                    break
                parent = parent.parent()

    def _propagate_to_images(self, target_images: list, strategy: str):
        """Propagate annotations from current image to selected images."""
        if not self.state.current_image or not self.state.annotations:
            return

        self._notify_status_bar(f"Propagating ({strategy}) to {len(target_images)} images...")

        from desktop.workers import PropagateWorker
        self._propagate_worker = PropagateWorker(
            source_annotations=list(self.state.annotations),
            target_images=target_images,
            strategy=strategy,
            parent=self,
        )
        self._propagate_worker.finished.connect(self._on_propagate_finished)
        self._propagate_worker.error.connect(
            lambda msg: self._notify_status_bar(f"Propagation failed: {msg}")
        )
        self._propagate_worker.start()

    def _on_propagate_finished(self, results: dict):
        from core.annotation_engine import save_annotations
        total = 0
        for image_id, anns in results.items():
            if anns:
                save_annotations(image_id, anns, "propagation", self.state.db_session)
                total += len(anns)

        self.state.reload_image_list()
        self.refresh()
        self._notify_status_bar(f"Propagated {total} annotations to {len(results)} images")

    # ─── Smart Queue ─────────────────────────────────────────

    def _on_smart_queue(self):
        if not self.state.project:
            return

        self.btn_smart_queue.setEnabled(False)
        self._notify_status_bar("Computing priority scores...")

        from desktop.workers import ActiveLearnerWorker
        self._active_learner_worker = ActiveLearnerWorker(
            project_id=self.state.project.id,
            parent=self,
        )
        self._active_learner_worker.finished.connect(self._on_smart_queue_finished)
        self._active_learner_worker.error.connect(self._on_smart_queue_error)
        self._active_learner_worker.start()

    def _on_smart_queue_finished(self, results: list):
        self.btn_smart_queue.setEnabled(True)

        if not results:
            self._notify_status_bar("No images to prioritize")
            return

        # Store scores in state
        for image_id, score, breakdown in results:
            self.state.priority_scores[image_id] = score

        # Reorder filtered images by priority score (high first)
        score_map = {image_id: score for image_id, score, _ in results}
        self._filtered_images.sort(
            key=lambda img: score_map.get(img.id, 0.0),
            reverse=True,
        )

        self._current_page = 0
        self._populate_page()
        self.btn_reset_order.setEnabled(True)

        top_score = results[0][1] if results else 0
        self._notify_status_bar(f"Smart Queue: {len(results)} images ranked (top={top_score:.2f})")

    def _on_smart_queue_error(self, msg: str):
        self.btn_smart_queue.setEnabled(True)
        self._notify_status_bar(f"Smart Queue failed: {msg}")

    def _on_reset_order(self):
        self.state.priority_scores.clear()
        self.btn_reset_order.setEnabled(False)
        self._apply_filter()
        self._notify_status_bar("Image order reset")

    # ─── Propagation ─────────────────────────────────────────

    def _copy_annotations_to(self, target_images: list, transform: str):
        """Copy current annotations to selected images with optional transform."""
        if not self.state.current_image or not self.state.annotations:
            return

        from core.annotation_engine import copy_annotations_with_transform, save_annotations
        total = 0
        for img in target_images:
            if img.id == self.state.current_image.id:
                continue
            new_anns = copy_annotations_with_transform(
                source_annotations=self.state.annotations,
                target_image_id=img.id,
                transform=transform,
            )
            if new_anns:
                save_annotations(img.id, new_anns, "copy_transform", self.state.db_session)
                total += len(new_anns)

        self.state.reload_image_list()
        self.refresh()
        self._notify_status_bar(f"Copied {total} annotations to {len(target_images)} images ({transform})")

    def _notify_status_bar(self, msg: str):
        parent = self.parent()
        while parent:
            if hasattr(parent, "statusBar"):
                parent.statusBar().showMessage(msg, 3000)
                break
            parent = parent.parent()

    def _on_import(self):
        logger.debug("ImageBrowser _on_import clicked")
        parent = self.parent()
        while parent:
            if hasattr(parent, "_on_import_images"):
                parent._on_import_images()
                break
            parent = parent.parent()
