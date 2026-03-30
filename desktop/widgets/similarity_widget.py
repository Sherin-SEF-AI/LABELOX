"""
LABELOX — Similar Image Finder panel.

Build CLIP embedding index → find visually similar images →
suggest labels from annotated neighbours.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPixmap
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)
from loguru import logger

import desktop.theme as T
from desktop.app import AppState


def _section_header(title: str) -> QWidget:
    """Thin uppercase section divider."""
    w = QWidget()
    row = QHBoxLayout(w)
    row.setContentsMargins(0, 3, 0, 1)
    row.setSpacing(6)
    lbl = QLabel(title.upper())
    lbl.setStyleSheet(T.section_header_style())
    line = QFrame()
    line.setFrameShape(QFrame.Shape.HLine)
    line.setStyleSheet(f"color: {T.OUTLINE_VARIANT};")
    row.addWidget(lbl)
    row.addWidget(line, 1)
    return w


class _SimilarCard(QFrame):
    """Clickable card for one similar image result — fills panel width."""

    def __init__(self, image_record, score: float, state: AppState, parent=None):
        super().__init__(parent)
        self._image_record = image_record
        self._state = state

        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.setStyleSheet(
            f"QFrame {{ border: 1px solid {T.OUTLINE_VARIANT}; border-radius: 0px; background: {T.SURFACE_CONTAINER_LOW}; }}"
            f"QFrame:hover {{ border-color: {T.PRIMARY_CONTAINER}; background: {T.SURFACE_BRIGHT}; }}"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(4, 3, 4, 3)
        layout.setSpacing(6)

        # Thumbnail
        thumb_label = QLabel()
        thumb_label.setFixedSize(80, 52)
        thumb_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        thumb_label.setStyleSheet(f"border: none; background: {T.SURFACE_CONTAINER_LOW};")
        try:
            pix = QPixmap(image_record.file_path)
            if not pix.isNull():
                pix = pix.scaled(80, 52, Qt.AspectRatioMode.KeepAspectRatio,
                                 Qt.TransformationMode.SmoothTransformation)
                thumb_label.setPixmap(pix)
            else:
                thumb_label.setText("–")
        except Exception:
            thumb_label.setText("–")
        layout.addWidget(thumb_label)

        # Info column
        info = QVBoxLayout()
        info.setContentsMargins(0, 0, 0, 0)
        info.setSpacing(1)

        # Filename (elided)
        name_label = QLabel()
        name_label.setStyleSheet(f"border: none; font-size: 10px; color: {T.ON_SURFACE};")
        name_label.setToolTip(image_record.file_path)
        fm = name_label.fontMetrics()
        elided = fm.elidedText(image_record.file_name, Qt.TextElideMode.ElideMiddle, 150)
        name_label.setText(elided)
        info.addWidget(name_label)

        # Similarity score
        pct = int(score * 100)
        color = T.SUCCESS if pct >= 90 else T.WARNING if pct >= 70 else T.ERROR
        score_label = QLabel(f"{pct}% similar")
        score_label.setStyleSheet(f"border: none; font-size: 10px; font-weight: bold; color: {color};")
        info.addWidget(score_label)

        # Ann count
        ann_count = len(image_record.annotations) if image_record.annotations else 0
        ann_label = QLabel(f"{ann_count} ann" if ann_count else "no annotations")
        ann_label.setStyleSheet(f"border: none; font-size: 9px; color: {T.ON_SURFACE_MUTED};")
        info.addWidget(ann_label)

        layout.addLayout(info, 1)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            try:
                idx = self._state.image_list.index(self._image_record)
                if self._state.load_image(idx):
                    parent = self.parent()
                    while parent:
                        if hasattr(parent, "_update_image_display"):
                            parent._update_image_display()
                            break
                        parent = parent.parent()
            except (ValueError, Exception) as e:
                logger.warning(f"SimilarCard click nav failed: {e}")
        super().mousePressEvent(event)


class SimilarityWidget(QWidget):
    """Dock panel — build CLIP index and find visually similar images."""

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._index = None           # EmbeddingIndex
        self._embeddings: dict = {}  # {image_id: np.ndarray}
        self._worker = None
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(3)

        # ── Index section ────────────────────────────────────
        layout.addWidget(_section_header("Embedding Index"))

        self.index_status = QLabel("Not built")
        self.index_status.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 10px;")
        layout.addWidget(self.index_status)

        self.build_progress = QProgressBar()
        self.build_progress.setRange(0, 100)
        self.build_progress.setValue(0)
        self.build_progress.setVisible(False)
        self.build_progress.setFixedHeight(5)
        self.build_progress.setTextVisible(False)
        layout.addWidget(self.build_progress)

        self.build_status_label = QLabel("")
        self.build_status_label.setStyleSheet(f"color: {T.ON_SURFACE_VARIANT}; font-size: 9px;")
        self.build_status_label.setVisible(False)
        layout.addWidget(self.build_status_label)

        self.btn_build = QPushButton("Build Index")
        self.btn_build.setToolTip("Compute CLIP embeddings for all project images")
        self.btn_build.clicked.connect(self._on_build_index)
        layout.addWidget(self.btn_build)

        # ── Search section ───────────────────────────────────
        layout.addWidget(_section_header("Find Similar"))

        topk_row = QHBoxLayout()
        topk_row.setSpacing(4)
        topk_row.addWidget(QLabel("Results:"))
        self.topk_slider = QSlider(Qt.Orientation.Horizontal)
        self.topk_slider.setRange(3, 20)
        self.topk_slider.setValue(10)
        self.topk_label = QLabel("10")
        self.topk_label.setStyleSheet(f"color: {T.SECONDARY}; font-weight: bold; min-width: 20px;")
        self.topk_slider.valueChanged.connect(
            lambda v: self.topk_label.setText(str(v))
        )
        topk_row.addWidget(self.topk_slider, 1)
        topk_row.addWidget(self.topk_label)
        layout.addLayout(topk_row)

        sim_row = QHBoxLayout()
        sim_row.setSpacing(4)
        sim_row.addWidget(QLabel("Min sim:"))
        self.sim_slider = QSlider(Qt.Orientation.Horizontal)
        self.sim_slider.setRange(50, 99)
        self.sim_slider.setValue(70)
        self.sim_label = QLabel("0.70")
        self.sim_label.setStyleSheet(f"color: {T.SECONDARY}; font-weight: bold; min-width: 30px;")
        self.sim_slider.valueChanged.connect(
            lambda v: self.sim_label.setText(f"{v / 100:.2f}")
        )
        sim_row.addWidget(self.sim_slider, 1)
        sim_row.addWidget(self.sim_label)
        layout.addLayout(sim_row)

        self.only_annotated_cb = QCheckBox("Only annotated")
        self.only_annotated_cb.setChecked(True)
        layout.addWidget(self.only_annotated_cb)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(4)
        self.btn_find = QPushButton("Find Similar")
        self.btn_find.setToolTip("Search for visually similar images to the currently loaded image")
        self.btn_find.setEnabled(False)
        self.btn_find.clicked.connect(self._on_find_similar)
        btn_row.addWidget(self.btn_find, 1)
        self.btn_suggest = QPushButton("Suggest Labels")
        self.btn_suggest.setToolTip("Copy annotations from similar images onto the current image")
        self.btn_suggest.setEnabled(False)
        self.btn_suggest.clicked.connect(self._on_suggest_labels)
        btn_row.addWidget(self.btn_suggest, 1)
        layout.addLayout(btn_row)

        # ── Results ──────────────────────────────────────────
        layout.addWidget(_section_header("Results"))

        self.results_empty = QLabel("Build index, then click \"Find Similar\"")
        self.results_empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.results_empty.setStyleSheet(f"color: {T.ON_SURFACE_MUTED}; font-size: 10px;")
        layout.addWidget(self.results_empty)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        self._results_container = QWidget()
        self._results_layout = QVBoxLayout(self._results_container)
        self._results_layout.setContentsMargins(0, 0, 0, 0)
        self._results_layout.setSpacing(3)
        self._results_layout.addStretch()
        scroll.setWidget(self._results_container)
        scroll.setVisible(False)
        self._results_scroll = scroll
        layout.addWidget(scroll, 1)

    # ─── Build index ──────────────────────────────────────────

    def _on_build_index(self):
        if not self.state.project:
            return
        if not self.state.image_list:
            self.index_status.setText("No images in project")
            return

        self.btn_build.setEnabled(False)
        self.btn_find.setEnabled(False)
        self.build_progress.setValue(0)
        self.build_progress.setVisible(True)
        self.build_status_label.setText("Loading CLIP model...")
        self.build_status_label.setVisible(True)
        self.index_status.setText(f"Building index for {len(self.state.image_list)} images...")

        from desktop.workers import SimilarityIndexWorker
        self._worker = SimilarityIndexWorker(
            image_records=list(self.state.image_list),
            parent=self,
        )
        self._worker.progress.connect(self._on_build_progress)
        self._worker.finished.connect(self._on_build_finished)
        self._worker.error.connect(self._on_build_error)
        self._worker.start()

    def _on_build_progress(self, current: int, total: int):
        if total > 0:
            self.build_progress.setValue(int(current / total * 100))
        self.build_status_label.setText(f"Processing {current} / {total}...")

    def _on_build_finished(self, index, embeddings: dict):
        self._index = index
        self._embeddings = embeddings

        n = index.size
        self.index_status.setText(f"Index ready — {n} images")
        self.index_status.setStyleSheet(f"color: {T.SUCCESS}; font-size: 10px;")
        self.build_progress.setValue(100)
        self.build_status_label.setVisible(False)
        self.btn_build.setEnabled(True)
        self.btn_find.setEnabled(True)
        self.btn_suggest.setEnabled(True)

        logger.info(f"Similarity index built: {n} images")

    def _on_build_error(self, msg: str):
        self.index_status.setText(f"Error: {msg}")
        self.index_status.setStyleSheet(f"color: {T.ERROR}; font-size: 10px;")
        self.build_progress.setVisible(False)
        self.build_status_label.setVisible(False)
        self.btn_build.setEnabled(True)
        logger.error(f"Similarity index build failed: {msg}")

    # ─── Find similar ─────────────────────────────────────────

    def _on_find_similar(self):
        if not self._index or not self.state.current_image:
            return

        img = self.state.current_image
        emb = self._embeddings.get(img.id)
        if emb is None:
            self._show_results_error("Current image not in index. Rebuild index.")
            return

        from core.similarity_engine import find_similar_images
        top_k = self.topk_slider.value()
        min_sim = self.sim_slider.value() / 100.0
        only_annotated = self.only_annotated_cb.isChecked()

        results = find_similar_images(
            query_image_id=img.id,
            query_embedding=emb,
            index=self._index,
            image_records=self.state.image_list,
            top_k=top_k,
            only_annotated=only_annotated,
        )

        # Filter by min similarity
        results = [(r, s) for r, s in results if s >= min_sim]

        self._display_results(results)
        self.btn_suggest.setEnabled(bool(results))

        # Store last results for suggest
        self._last_results = results

        # Update status bar
        parent = self.parent()
        while parent:
            if hasattr(parent, "statusBar"):
                parent.statusBar().showMessage(f"Found {len(results)} similar images", 3000)
                break
            parent = parent.parent()

    def _display_results(self, results: list):
        # Clear existing cards (except the stretch at the end)
        while self._results_layout.count() > 1:
            item = self._results_layout.takeAt(0)
            if item.widget():
                item.widget().deleteLater()

        if not results:
            self._results_scroll.setVisible(False)
            self.results_empty.setText("No similar images found.\nTry lowering the minimum similarity.")
            self.results_empty.setVisible(True)
            return

        self.results_empty.setVisible(False)
        self._results_scroll.setVisible(True)

        for img_record, score in results:
            card = _SimilarCard(img_record, score, self.state, self._results_container)
            self._results_layout.insertWidget(self._results_layout.count() - 1, card)

    def _show_results_error(self, msg: str):
        self.results_empty.setText(msg)
        self.results_empty.setVisible(True)
        self._results_scroll.setVisible(False)

    # ─── Suggest labels ───────────────────────────────────────

    def _on_suggest_labels(self):
        if not hasattr(self, "_last_results") or not self._last_results:
            return
        if not self.state.current_image:
            return

        from core.similarity_engine import suggest_labels_from_similar
        from core.annotation_engine import save_annotations

        min_sim = self.sim_slider.value() / 100.0
        suggestions = suggest_labels_from_similar(
            similar_images=self._last_results,
            min_similarity=min_sim,
        )

        if not suggestions:
            parent = self.parent()
            while parent:
                if hasattr(parent, "statusBar"):
                    parent.statusBar().showMessage("No label suggestions from similar images", 3000)
                    break
                parent = parent.parent()
            return

        from PyQt6.QtWidgets import QMessageBox
        reply = QMessageBox.question(
            self, "Apply Suggested Labels",
            f"Apply {len(suggestions)} suggested annotations from similar images?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        # Set image_id and add to current annotations
        for ann in suggestions:
            ann.image_id = self.state.current_image.id

        # Append to existing (don't replace)
        self.state.annotations.extend(suggestions)
        save_annotations(
            self.state.current_image.id,
            self.state.annotations,
            "similarity_suggest",
            self.state.db_session,
        )

        # Refresh canvas + label panel
        parent = self.parent()
        while parent:
            if hasattr(parent, "canvas"):
                parent.canvas.refresh_annotations()
            if hasattr(parent, "label_panel"):
                parent.label_panel.refresh()
            if hasattr(parent, "statusBar"):
                parent.statusBar().showMessage(
                    f"Added {len(suggestions)} suggestions from {len(self._last_results)} similar images",
                    4000
                )
                break
            parent = parent.parent()

        logger.info(f"Suggested {len(suggestions)} annotations from similar images")
