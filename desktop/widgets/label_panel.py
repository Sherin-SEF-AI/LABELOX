"""
LABELOX — Label class panel: class list, hotkeys, annotations list.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QAction, QColor
from PyQt6.QtWidgets import (
    QColorDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

import desktop.theme as T
from desktop.app import AppState


class LabelPanel(QWidget):
    """Right sidebar — class selection and annotation list."""

    label_selected = pyqtSignal(object)  # LabelClass

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # ── Label classes ──
        header = QLabel("LABEL CLASSES")
        header.setStyleSheet(f"font-weight: bold; font-size: 12px; color: {T.SECONDARY}; border-radius: 0px;")
        layout.addWidget(header)

        self.class_list = QListWidget()
        self.class_list.setAlternatingRowColors(True)
        self.class_list.currentRowChanged.connect(self._on_class_selected)
        self.class_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.class_list.customContextMenuRequested.connect(self._on_class_context_menu)
        layout.addWidget(self.class_list)

        # Empty state for class list
        self.class_empty_label = QLabel("No label classes.\nClick + to add one.")
        self.class_empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.class_empty_label.setStyleSheet(f"color: {T.ON_SURFACE_MUTED}; font-size: 11px; border-radius: 0px;")
        self.class_empty_label.setVisible(False)
        layout.addWidget(self.class_empty_label)

        # Class action buttons row
        class_btn_row = QHBoxLayout()
        btn_add = QPushButton("+ Add")
        btn_add.setToolTip("Add new label class")
        btn_add.clicked.connect(self._on_add_class)
        class_btn_row.addWidget(btn_add)

        btn_del_class = QPushButton("Remove")
        btn_del_class.setProperty("danger", True)
        btn_del_class.setToolTip("Delete selected label class")
        btn_del_class.clicked.connect(self._on_delete_class)
        class_btn_row.addWidget(btn_del_class)
        layout.addLayout(class_btn_row)

        # Visibility toggle buttons row
        vis_btn_row = QHBoxLayout()
        btn_show_all = QPushButton("Show All")
        btn_show_all.setToolTip("Make all label classes visible on canvas")
        btn_show_all.clicked.connect(self._on_show_all)
        vis_btn_row.addWidget(btn_show_all)

        btn_hide_all = QPushButton("Hide All")
        btn_hide_all.setToolTip("Hide all label classes from canvas")
        btn_hide_all.clicked.connect(self._on_hide_all)
        vis_btn_row.addWidget(btn_hide_all)
        layout.addLayout(vis_btn_row)

        # ── Annotations on current image ──
        layout.addSpacing(10)
        ann_header = QLabel("ANNOTATIONS THIS IMAGE")
        ann_header.setStyleSheet(f"font-weight: bold; font-size: 12px; color: {T.WARNING}; border-radius: 0px;")
        layout.addWidget(ann_header)

        self.ann_list = QListWidget()
        self.ann_list.setAlternatingRowColors(True)
        self.ann_list.currentRowChanged.connect(self._on_annotation_selected)
        layout.addWidget(self.ann_list)

        # Delete button (uses global danger QSS)
        btn_delete = QPushButton("Delete Selected")
        btn_delete.setProperty("danger", True)
        btn_delete.setToolTip("Delete selected annotation")
        btn_delete.clicked.connect(self._on_delete_annotation)
        layout.addWidget(btn_delete)

    def refresh(self):
        """Refresh class list and annotation list."""
        self._refresh_classes()
        self._refresh_annotations()

    def _refresh_classes(self):
        self.class_list.clear()
        if not self.state.project:
            has_classes = False
        else:
            for idx, lc in enumerate(self.state.project.label_classes):
                # Show position number + optional hotkey letter
                num_key = f"[{idx + 1}]"
                hotkey = f"[{lc.hotkey}]" if lc.hotkey else ""
                key_display = f"{num_key}{hotkey} " if hotkey else f"{num_key} "
                # Annotation count for this class on current image
                count = sum(
                    1 for a in self.state.annotations
                    if a.label_id == lc.id or a.label_name == lc.name
                )
                count_badge = f"  [{count}]" if count else ""

                # Visibility indicator
                is_hidden = lc.name in self.state.hidden_label_classes
                vis_tag = "[H] " if is_hidden else "[V] "

                text = f"{vis_tag}{key_display}● {lc.name}{count_badge}"
                item = QListWidgetItem(text)
                item.setData(Qt.ItemDataRole.UserRole, lc)

                if is_hidden:
                    item.setForeground(QColor(T.ON_SURFACE_VARIANT))
                    font = item.font()
                    font.setStrikeOut(True)
                    item.setFont(font)
                else:
                    item.setForeground(QColor(lc.color))

                self.class_list.addItem(item)
            has_classes = self.class_list.count() > 0

        # Show/hide empty state
        self.class_empty_label.setVisible(not has_classes)
        self.class_list.setVisible(has_classes or not self.state.project)

        # Select first class
        if self.class_list.count() > 0:
            self.class_list.setCurrentRow(0)

    def _refresh_annotations(self):
        self.ann_list.clear()
        for ann in self.state.annotations:
            badge = "[A]" if ann.is_auto else "[M]"
            conf = f" ({ann.confidence:.0%})" if ann.confidence else ""
            text = f"{badge} {ann.label_name}{conf} [{ann.annotation_type.value}]"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, ann)

            # Color from label class
            color = T.ON_SURFACE
            if self.state.project:
                for lc in self.state.project.label_classes:
                    if lc.name == ann.label_name:
                        color = lc.color
                        break
            item.setForeground(QColor(color))
            self.ann_list.addItem(item)

    def _on_class_selected(self, row: int):
        if row < 0:
            return
        item = self.class_list.item(row)
        if item:
            lc = item.data(Qt.ItemDataRole.UserRole)
            self.state.current_label_class = lc
            self.label_selected.emit(lc)

    def _on_annotation_selected(self, row: int):
        if row < 0:
            return
        item = self.ann_list.item(row)
        if item:
            ann = item.data(Qt.ItemDataRole.UserRole)
            self.state.selected_annotation = ann
            self._trigger_canvas_refresh()

    # ── Visibility helpers ──

    def _trigger_canvas_refresh(self):
        """Walk up the parent chain to find the canvas and refresh it."""
        parent = self.parent()
        while parent:
            if hasattr(parent, "canvas"):
                parent.canvas.refresh_annotations()
                break
            parent = parent.parent()

    def _on_class_context_menu(self, pos):
        item = self.class_list.itemAt(pos)
        if not item:
            return
        lc = item.data(Qt.ItemDataRole.UserRole)
        if not lc:
            return

        menu = QMenu(self)
        is_hidden = lc.name in self.state.hidden_label_classes
        action_text = f"Show '{lc.name}'" if is_hidden else f"Hide '{lc.name}'"
        toggle_action = QAction(action_text, self)
        toggle_action.triggered.connect(lambda: self._toggle_class_visibility(lc.name))
        menu.addAction(toggle_action)
        menu.exec(self.class_list.mapToGlobal(pos))

    def _toggle_class_visibility(self, class_name: str):
        self.state.toggle_class_visibility(class_name)
        self._refresh_classes()
        self._trigger_canvas_refresh()

    def _on_show_all(self):
        if not self.state.project:
            return
        self.state.hidden_label_classes.clear()
        self._refresh_classes()
        self._trigger_canvas_refresh()

    def _on_hide_all(self):
        if not self.state.project:
            return
        for lc in self.state.project.label_classes:
            self.state.hidden_label_classes.add(lc.name)
        self._refresh_classes()
        self._trigger_canvas_refresh()

    def _on_add_class(self):
        from PyQt6.QtWidgets import QInputDialog
        name, ok = QInputDialog.getText(self, "Add Label Class", "Class name:")
        if ok and name:
            color = QColorDialog.getColor(QColor(T.PRIMARY_CONTAINER), self)
            if color.isValid():
                from core.models import LabelClass, AnnotationType
                lc = LabelClass(
                    name=name,
                    color=color.name(),
                    annotation_types=[AnnotationType.BBOX, AnnotationType.POLYGON],
                )
                if self.state.project:
                    from core.project_manager import add_label_class
                    add_label_class(self.state.project.id, lc, self.state.db_session)
                    # Reload project
                    from core.project_manager import get_project
                    self.state.project = get_project(self.state.project.id, self.state.db_session)
                self.refresh()

    def _on_delete_class(self):
        row = self.class_list.currentRow()
        if row < 0:
            return
        item = self.class_list.item(row)
        if not item:
            return
        lc = item.data(Qt.ItemDataRole.UserRole)
        if not lc:
            return
        count = sum(
            1 for a in self.state.annotations
            if a.label_id == lc.id or a.label_name == lc.name
        )
        msg = f"Delete class '{lc.name}'?"
        if count:
            msg += f"\nThis will remove {count} annotation{'s' if count != 1 else ''} on the current image."
        reply = QMessageBox.question(
            self, "Delete Class", msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            if self.state.project:
                from core.project_manager import delete_label_class
                try:
                    delete_label_class(self.state.project.id, lc.id, self.state.db_session)
                    from core.project_manager import get_project
                    self.state.project = get_project(self.state.project.id, self.state.db_session)
                except Exception:
                    pass
            self.refresh()

    def _on_delete_annotation(self):
        if self.state.selected_annotation:
            self.state.delete_selected_annotation()
            self._refresh_annotations()
            self._trigger_canvas_refresh()
