"""
LABELOX — Review panel: queue display, approve/reject/correct workflow.

Keyboard: Y=approve, N=reject, E=edit+approve.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

import desktop.theme as T
from desktop.app import AppState
from core.models import ImageStatus, ReviewDecision


class ReviewWidget(QWidget):
    """Review queue panel with approve/reject/correct actions."""

    review_submitted = pyqtSignal(str, str)  # image_id, decision

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._queue: list = []
        self._current_review_idx = -1
        self._setup_ui()
        self._setup_shortcuts()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # Header row with queue count
        header_row = QHBoxLayout()
        header = QLabel("REVIEW QUEUE")
        header.setStyleSheet(T.section_header_style())
        header_row.addWidget(header)
        header_row.addStretch()
        self.queue_count_label = QLabel("0 items")
        self.queue_count_label.setStyleSheet(
            f"color: {T.ON_SURFACE_MUTED}; font-size: 11px;"
        )
        header_row.addWidget(self.queue_count_label)
        layout.addLayout(header_row)

        # Reviewer name
        reviewer_row = QHBoxLayout()
        reviewer_row.addWidget(QLabel("Reviewer:"))
        self.reviewer_label = QLabel(self.state.annotator_name)
        self.reviewer_label.setStyleSheet(
            f"color: {T.PRIMARY_CONTAINER}; font-weight: bold;"
        )
        reviewer_row.addWidget(self.reviewer_label, 1)
        layout.addLayout(reviewer_row)

        # Filter
        filter_row = QHBoxLayout()
        filter_row.addWidget(QLabel("Filter:"))
        self.filter_combo = QComboBox()
        self.filter_combo.addItems(["All annotators", "Low confidence first"])
        self.filter_combo.currentIndexChanged.connect(self._on_filter_changed)
        filter_row.addWidget(self.filter_combo, 1)
        layout.addLayout(filter_row)

        # Queue list
        self.queue_list = QListWidget()
        self.queue_list.currentRowChanged.connect(self._on_queue_item_selected)
        layout.addWidget(self.queue_list, 1)

        # Stats
        self.stats_label = QLabel("0 images to review")
        self.stats_label.setStyleSheet(
            f"color: {T.ON_SURFACE_MUTED}; font-size: 11px;"
        )
        layout.addWidget(self.stats_label)

        # Current image info
        info_label = QLabel("CURRENT IMAGE")
        info_label.setStyleSheet(T.section_header_style())
        layout.addWidget(info_label)

        self.img_info = QLabel("-")
        self.img_info.setWordWrap(True)
        layout.addWidget(self.img_info)

        # Rejection reason dropdown + optional free text
        layout.addWidget(QLabel("Reason:"))
        self.reason_combo = QComboBox()
        self.reason_combo.addItems([
            "-- select reason --",
            "Missing annotations",
            "Wrong class",
            "Imprecise boundaries",
            "Duplicate annotation",
            "Other",
        ])
        self.reason_combo.currentIndexChanged.connect(self._on_reason_changed)
        layout.addWidget(self.reason_combo)

        self.comment_input = QTextEdit()
        self.comment_input.setMaximumHeight(50)
        self.comment_input.setPlaceholderText("Additional notes (optional)...")
        self.comment_input.setVisible(False)
        layout.addWidget(self.comment_input)

        # Action buttons
        btn_row = QHBoxLayout()

        self.btn_approve = QPushButton("APPROVE [Y]")
        self.btn_approve.setStyleSheet(
            f"background-color: {T.SUCCESS}; color: {T.ON_PRIMARY}; "
            f"font-weight: bold; border-radius: 0px;"
        )
        self.btn_approve.setToolTip("Approve this image [Y]")
        self.btn_approve.clicked.connect(self._on_approve)
        btn_row.addWidget(self.btn_approve)

        self.btn_reject = QPushButton("REJECT [N]")
        self.btn_reject.setStyleSheet(
            f"background-color: {T.ERROR}; color: {T.ON_PRIMARY}; "
            f"font-weight: bold; border-radius: 0px;"
        )
        self.btn_reject.setToolTip("Reject this image [N]")
        self.btn_reject.clicked.connect(self._on_reject)
        btn_row.addWidget(self.btn_reject)

        self.btn_needs_work = QPushButton("EDIT [E]")
        self.btn_needs_work.setStyleSheet(
            f"background-color: {T.WARNING}; color: {T.ON_PRIMARY}; "
            f"font-weight: bold; border-radius: 0px;"
        )
        self.btn_needs_work.setToolTip("Mark as needs work [E]")
        self.btn_needs_work.clicked.connect(self._on_needs_work)
        btn_row.addWidget(self.btn_needs_work)

        self.btn_skip = QPushButton("SKIP [X]")
        self.btn_skip.setStyleSheet(
            f"background-color: {T.SURFACE_CONTAINER_LOW}; color: {T.ON_SURFACE}; "
            f"font-weight: bold; border-radius: 0px;"
        )
        self.btn_skip.setToolTip("Skip this image without reviewing [X]")
        self.btn_skip.clicked.connect(self._on_skip)
        btn_row.addWidget(self.btn_skip)

        layout.addLayout(btn_row)

        # Batch approve button
        self.btn_batch_approve = QPushButton("Batch Approve All")
        self.btn_batch_approve.setStyleSheet(
            f"background-color: {T.SUCCESS}; color: {T.ON_PRIMARY}; "
            f"font-weight: bold; border-radius: 0px;"
        )
        self.btn_batch_approve.setToolTip("Approve all remaining items in the queue")
        self.btn_batch_approve.clicked.connect(self._on_batch_approve)
        layout.addWidget(self.btn_batch_approve)

        # Load queue button
        btn_load = QPushButton("Load Review Queue")
        btn_load.setStyleSheet(T.primary_button_style())
        btn_load.clicked.connect(self.load_queue)
        layout.addWidget(btn_load)

    def _setup_shortcuts(self):
        QShortcut(QKeySequence("Y"), self).activated.connect(self._on_approve)
        QShortcut(QKeySequence("N"), self).activated.connect(self._on_reject)
        QShortcut(QKeySequence("E"), self).activated.connect(self._on_needs_work)
        QShortcut(QKeySequence("X"), self).activated.connect(self._on_skip)

    def _on_reason_changed(self, idx: int):
        """Show free-text field only when 'Other' is selected."""
        self.comment_input.setVisible(self.reason_combo.currentText() == "Other")

    # ─── Queue management ─────────────────────────────────

    def load_queue(self):
        """Load review queue from database."""
        if not self.state.project:
            return

        from core.review_engine import get_review_queue
        self._queue = get_review_queue(
            self.state.project.id,
            self.state.annotator_name,
            self.state.db_session,
        )

        # Sort by low confidence if filter selected
        if self.filter_combo.currentText() == "Low confidence first":
            self._sort_queue_by_confidence()

        self.queue_list.clear()
        for img in self._queue:
            ann_count = len(img.annotations)
            auto_count = sum(1 for a in img.annotations if a.is_auto)
            text = f"{img.file_name} -- {ann_count} ann ({auto_count} auto)"
            item = QListWidgetItem(text)

            # Color code by confidence
            if img.annotations:
                confs = [a.confidence for a in img.annotations if a.confidence]
                if confs:
                    avg_conf = sum(confs) / len(confs)
                    if avg_conf < 0.5:
                        item.setForeground(QColor(T.ERROR))
                    elif avg_conf < 0.75:
                        item.setForeground(QColor(T.WARNING))
                    else:
                        item.setForeground(QColor(T.SUCCESS))

            item.setData(Qt.ItemDataRole.UserRole, img)
            self.queue_list.addItem(item)

        count = len(self._queue)
        self.stats_label.setText(f"{count} images to review")
        self.queue_count_label.setText(f"{count} item{'s' if count != 1 else ''}")

        if self._queue:
            self.queue_list.setCurrentRow(0)

    def _sort_queue_by_confidence(self):
        """Sort queue by ascending average confidence (low confidence first)."""
        def _avg_confidence(img):
            confs = [a.confidence for a in img.annotations if a.confidence]
            return sum(confs) / len(confs) if confs else 1.0
        self._queue.sort(key=_avg_confidence)

    def _on_filter_changed(self):
        """Re-sort and reload queue display when filter changes."""
        if self.filter_combo.currentText() == "Low confidence first":
            self._sort_queue_by_confidence()
        self._repopulate_queue_list()

    def _repopulate_queue_list(self):
        """Rebuild the queue list widget from current _queue."""
        self.queue_list.clear()
        for img in self._queue:
            ann_count = len(img.annotations)
            auto_count = sum(1 for a in img.annotations if a.is_auto)
            text = f"{img.file_name} -- {ann_count} ann ({auto_count} auto)"
            item = QListWidgetItem(text)
            if img.annotations:
                confs = [a.confidence for a in img.annotations if a.confidence]
                if confs:
                    avg_conf = sum(confs) / len(confs)
                    if avg_conf < 0.5:
                        item.setForeground(QColor(T.ERROR))
                    elif avg_conf < 0.75:
                        item.setForeground(QColor(T.WARNING))
                    else:
                        item.setForeground(QColor(T.SUCCESS))
            item.setData(Qt.ItemDataRole.UserRole, img)
            self.queue_list.addItem(item)

        count = len(self._queue)
        self.stats_label.setText(f"{count} images to review")
        self.queue_count_label.setText(f"{count} item{'s' if count != 1 else ''}")
        if self._queue:
            self.queue_list.setCurrentRow(0)

    def _on_queue_item_selected(self, row: int):
        if row < 0 or row >= len(self._queue):
            return

        self._current_review_idx = row
        img = self._queue[row]

        # Load in canvas
        for i, list_img in enumerate(self.state.image_list):
            if list_img.id == img.id:
                self.state.load_image(i)
                self._notify_parent()
                break

        # Update info
        ann_count = len(img.annotations)
        auto_count = sum(1 for a in img.annotations if a.is_auto)
        assigned = img.assigned_to or "unassigned"
        self.img_info.setText(
            f"File: {img.file_name}\n"
            f"Annotations: {ann_count} ({auto_count} auto)\n"
            f"Annotator: {assigned}\n"
            f"Status: {img.status.value}"
        )

    # ─── Review actions ───────────────────────────────────

    def _submit_review(self, decision: ReviewDecision):
        if self._current_review_idx < 0 or self._current_review_idx >= len(self._queue):
            return

        img = self._queue[self._current_review_idx]
        reason = self.reason_combo.currentText()
        if reason.startswith("--"):
            reason = ""
        extra = self.comment_input.toPlainText().strip()
        comment = (f"{reason}: {extra}" if reason and extra else reason or extra) or None

        from core.review_engine import submit_review
        corrected = (
            list(self.state.annotations)
            if decision == ReviewDecision.NEEDS_WORK
            else None
        )
        submit_review(
            image_id=img.id,
            decision=decision,
            comment=comment,
            reviewer_name=self.state.annotator_name,
            corrected_annotations=corrected,
            db_session=self.state.db_session,
        )

        self.review_submitted.emit(img.id, decision.value)
        self.reason_combo.setCurrentIndex(0)
        self.comment_input.clear()

        # Remove from queue and advance
        self._queue.pop(self._current_review_idx)
        self.queue_list.takeItem(self._current_review_idx)
        self.stats_label.setText(f"{len(self._queue)} images to review")

        # Auto-advance
        if self._queue:
            next_idx = min(self._current_review_idx, len(self._queue) - 1)
            self.queue_list.setCurrentRow(next_idx)
        else:
            self._current_review_idx = -1
            self.img_info.setText("Queue empty!")

    def _on_approve(self):
        self._submit_review(ReviewDecision.APPROVED)

    def _on_reject(self):
        self._submit_review(ReviewDecision.REJECTED)

    def _on_needs_work(self):
        self._submit_review(ReviewDecision.NEEDS_WORK)

    def _on_skip(self):
        """Advance to the next item in the queue without submitting a review."""
        if not self._queue:
            return
        next_idx = self._current_review_idx + 1
        if next_idx >= len(self._queue):
            next_idx = 0
        self.queue_list.setCurrentRow(next_idx)

    def _on_batch_approve(self):
        """Approve all remaining items in the review queue."""
        if not self._queue:
            return

        count = len(self._queue)
        reply = QMessageBox.question(
            self, "Batch Approve",
            f"Approve all {count} remaining item{'s' if count != 1 else ''} in the queue?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        from core.review_engine import submit_review
        for img in list(self._queue):
            submit_review(
                image_id=img.id,
                decision=ReviewDecision.APPROVED,
                comment=None,
                reviewer_name=self.state.annotator_name,
                corrected_annotations=None,
                db_session=self.state.db_session,
            )
            self.review_submitted.emit(img.id, ReviewDecision.APPROVED.value)

        self._queue.clear()
        self.queue_list.clear()
        self._current_review_idx = -1
        self.stats_label.setText("0 images to review")
        self.queue_count_label.setText("0 items")
        self.img_info.setText("Queue empty!")

    def _notify_parent(self):
        parent = self.parent()
        while parent:
            if hasattr(parent, "_update_image_display"):
                parent._update_image_display()
                break
            parent = parent.parent()
