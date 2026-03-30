"""
LABELOX — Timeline widget for video sequence navigation.

Enhanced scrubber with progress fill, frame ticks, keyframe markers,
playback controls with speed selector and loop toggle.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, QTimer, QRectF, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QBrush
from PyQt6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from desktop.app import AppState
from core.models import ImageStatus
import desktop.theme as T


class TimelineWidget(QWidget):
    """Bottom panel — sequence scrubber with keyframe markers and playback."""

    frame_changed = pyqtSignal(int)  # frame index

    def __init__(self, state: AppState, parent=None):
        super().__init__(parent)
        self.state = state
        self._playing = False
        self._looping = False
        self._play_timer = QTimer(self)
        self._play_timer.timeout.connect(self._on_play_tick)
        self._play_fps = 5
        self._speed_options = [1, 2, 5, 10, 15, 24, 30]
        self._speed_index = 2  # default 5 fps
        self._sequence_images: list = []
        self._keyframe_indices: set[int] = set()
        self._setup_ui()

    def _setup_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 2, 8, 2)
        layout.setSpacing(2)

        # ── Scrubber (top) ──
        self.scrubber = KeyframeScrubber(self)
        self.scrubber.setMinimumHeight(36)
        self.scrubber.frame_selected.connect(self._on_scrubber_frame)
        layout.addWidget(self.scrubber)

        # ── Controls row (below scrubber) ──
        controls = QHBoxLayout()
        controls.setSpacing(2)

        # Transport buttons
        btn_style_transport = (
            f"background: {T.SURFACE_CONTAINER}; color: {T.ON_SURFACE}; "
            f"border: none; border-bottom: 2px solid transparent; border-radius: 0px; "
            f"padding: 4px 8px; font-family: {T.FONT_MONO}; font-size: 13px; font-weight: bold;"
        )

        self.btn_first = QPushButton("|<")
        self.btn_first.setFixedSize(36, 28)
        self.btn_first.setStyleSheet(btn_style_transport)
        self.btn_first.setToolTip("First frame")
        self.btn_first.clicked.connect(self._go_first)
        controls.addWidget(self.btn_first)

        self.btn_prev = QPushButton("<")
        self.btn_prev.setFixedSize(36, 28)
        self.btn_prev.setStyleSheet(btn_style_transport)
        self.btn_prev.setToolTip("Previous frame")
        self.btn_prev.clicked.connect(self._go_prev)
        controls.addWidget(self.btn_prev)

        self.btn_play = QPushButton(">")
        self.btn_play.setFixedSize(44, 28)
        self.btn_play.setStyleSheet(
            f"background: {T.PRIMARY_CONTAINER}; color: {T.ON_PRIMARY}; "
            f"border: none; border-bottom: 2px solid {T.PRIMARY}; border-radius: 0px; "
            f"padding: 4px 8px; font-family: {T.FONT_MONO}; font-size: 14px; font-weight: bold;"
        )
        self.btn_play.setToolTip("Play / Pause")
        self.btn_play.clicked.connect(self._toggle_play)
        controls.addWidget(self.btn_play)

        self.btn_next = QPushButton(">")
        self.btn_next.setFixedSize(36, 28)
        self.btn_next.setStyleSheet(btn_style_transport)
        self.btn_next.setToolTip("Next frame")
        self.btn_next.clicked.connect(self._go_next)
        controls.addWidget(self.btn_next)

        self.btn_last = QPushButton(">|")
        self.btn_last.setFixedSize(36, 28)
        self.btn_last.setStyleSheet(btn_style_transport)
        self.btn_last.setToolTip("Last frame")
        self.btn_last.clicked.connect(self._go_last)
        controls.addWidget(self.btn_last)

        controls.addSpacing(8)

        # Speed control
        self.btn_speed_down = QPushButton("-")
        self.btn_speed_down.setFixedSize(24, 24)
        self.btn_speed_down.setStyleSheet(btn_style_transport)
        self.btn_speed_down.setToolTip("Decrease playback speed")
        self.btn_speed_down.clicked.connect(self._speed_down)
        controls.addWidget(self.btn_speed_down)

        self.speed_label = QLabel(f"{self._play_fps} fps")
        self.speed_label.setStyleSheet(T.mono_label_style())
        self.speed_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.speed_label.setFixedWidth(52)
        self.speed_label.setToolTip("Playback speed")
        controls.addWidget(self.speed_label)

        self.btn_speed_up = QPushButton("+")
        self.btn_speed_up.setFixedSize(24, 24)
        self.btn_speed_up.setStyleSheet(btn_style_transport)
        self.btn_speed_up.setToolTip("Increase playback speed")
        self.btn_speed_up.clicked.connect(self._speed_up)
        controls.addWidget(self.btn_speed_up)

        controls.addSpacing(4)

        # Loop toggle
        self.btn_loop = QPushButton("LOOP")
        self.btn_loop.setFixedSize(48, 24)
        self.btn_loop.setCheckable(True)
        self.btn_loop.setStyleSheet(
            f"QPushButton {{ background: {T.SURFACE_CONTAINER}; color: {T.ON_SURFACE_MUTED}; "
            f"border: none; border-bottom: 2px solid transparent; border-radius: 0px; "
            f"padding: 2px 6px; font-size: 10px; font-weight: 600; font-family: {T.FONT_MONO}; }}"
            f"QPushButton:checked {{ background: {T.SECONDARY_CONTAINER}; color: {T.SECONDARY}; "
            f"border-bottom: 2px solid {T.SECONDARY}; }}"
            f"QPushButton:hover {{ border-bottom: 2px solid {T.ON_SURFACE_VARIANT}; color: {T.ON_SURFACE}; }}"
        )
        self.btn_loop.setToolTip("Toggle loop playback")
        self.btn_loop.toggled.connect(self._toggle_loop)
        controls.addWidget(self.btn_loop)

        controls.addSpacing(12)

        # Frame info
        self.frame_label = QLabel("Frame: - / -")
        self.frame_label.setStyleSheet(
            f"color: {T.ON_SURFACE}; font-weight: bold; font-family: {T.FONT_MONO}; font-size: 12px;"
        )
        controls.addWidget(self.frame_label)

        controls.addSpacing(8)

        self.ts_label = QLabel("")
        self.ts_label.setStyleSheet(T.mono_label_style())
        controls.addWidget(self.ts_label)

        controls.addStretch()

        # Keyframe / copy / interpolate buttons
        self.btn_set_keyframe = QPushButton("SET KF")
        self.btn_set_keyframe.setStyleSheet(
            f"background: {T.WARNING}; color: {T.ON_PRIMARY}; border: none; "
            f"border-bottom: 2px solid #d4a017; border-radius: 0px; "
            f"padding: 4px 10px; font-weight: 600; font-size: 11px;"
        )
        self.btn_set_keyframe.setToolTip("Mark current frame as keyframe")
        self.btn_set_keyframe.clicked.connect(self._on_set_keyframe)
        controls.addWidget(self.btn_set_keyframe)

        self.btn_copy_forward = QPushButton("COPY FWD")
        self.btn_copy_forward.setStyleSheet(
            f"background: {T.SURFACE_CONTAINER_HIGHEST}; color: {T.ON_SURFACE}; "
            f"border: none; border-bottom: 2px solid transparent; border-radius: 0px; "
            f"padding: 4px 10px; font-weight: 600; font-size: 11px;"
        )
        self.btn_copy_forward.setToolTip("Copy annotations to next frame")
        self.btn_copy_forward.clicked.connect(self._on_copy_forward)
        controls.addWidget(self.btn_copy_forward)

        self.btn_interpolate = QPushButton("INTERP")
        self.btn_interpolate.setStyleSheet(
            f"background: {T.SURFACE_CONTAINER_HIGHEST}; color: {T.ON_SURFACE}; "
            f"border: none; border-bottom: 2px solid transparent; border-radius: 0px; "
            f"padding: 4px 10px; font-weight: 600; font-size: 11px;"
        )
        self.btn_interpolate.setToolTip("Interpolate between nearest keyframes")
        self.btn_interpolate.clicked.connect(self._on_interpolate)
        controls.addWidget(self.btn_interpolate)

        layout.addLayout(controls)

    # ─── Data loading ─────────────────────────────────────

    def load_sequence(self, sequence_id: str | None = None):
        """Load images for the current sequence."""
        if not self.state.project:
            return

        if sequence_id:
            self._sequence_images = [
                img for img in self.state.image_list
                if img.sequence_id == sequence_id
            ]
            self._sequence_images.sort(key=lambda x: x.frame_index or 0)
        else:
            # Use full image list as pseudo-sequence
            self._sequence_images = list(self.state.image_list)

        self._keyframe_indices.clear()
        # Mark frames with annotations as keyframes
        for i, img in enumerate(self._sequence_images):
            if img.status in (ImageStatus.ANNOTATED, ImageStatus.REVIEWED):
                self._keyframe_indices.add(i)

        total = len(self._sequence_images)
        self.scrubber.set_frame_count(total)
        self.scrubber.set_keyframes(self._keyframe_indices)
        self._update_display()

    def _get_current_seq_index(self) -> int:
        """Get index of current image within the sequence."""
        if not self.state.current_image:
            return -1
        for i, img in enumerate(self._sequence_images):
            if img.id == self.state.current_image.id:
                return i
        return -1

    # ─── Navigation ───────────────────────────────────────

    def _go_to_seq_frame(self, seq_idx: int):
        if 0 <= seq_idx < len(self._sequence_images):
            target = self._sequence_images[seq_idx]
            # Find in main image list
            for i, img in enumerate(self.state.image_list):
                if img.id == target.id:
                    if self.state.load_image(i):
                        self.frame_changed.emit(seq_idx)
                        self._update_display()
                        self._notify_parent()
                    break

    def _go_first(self):
        self._go_to_seq_frame(0)

    def _go_prev(self):
        idx = self._get_current_seq_index()
        self._go_to_seq_frame(max(0, idx - 1))

    def _go_next(self):
        idx = self._get_current_seq_index()
        self._go_to_seq_frame(idx + 1)

    def _go_last(self):
        self._go_to_seq_frame(len(self._sequence_images) - 1)

    # ─── Playback ─────────────────────────────────────────

    def _toggle_play(self):
        self._playing = not self._playing
        if self._playing:
            self.btn_play.setText("||")
            self.btn_play.setStyleSheet(
                f"background: {T.ERROR}; color: {T.ON_PRIMARY}; "
                f"border: none; border-bottom: 2px solid #cc4444; border-radius: 0px; "
                f"padding: 4px 8px; font-family: {T.FONT_MONO}; font-size: 14px; font-weight: bold;"
            )
            self._play_timer.start(int(1000 / self._play_fps))
        else:
            self.btn_play.setText(">")
            self.btn_play.setStyleSheet(
                f"background: {T.PRIMARY_CONTAINER}; color: {T.ON_PRIMARY}; "
                f"border: none; border-bottom: 2px solid {T.PRIMARY}; border-radius: 0px; "
                f"padding: 4px 8px; font-family: {T.FONT_MONO}; font-size: 14px; font-weight: bold;"
            )
            self._play_timer.stop()

    def _on_play_tick(self):
        idx = self._get_current_seq_index()
        if idx + 1 >= len(self._sequence_images):
            if self._looping:
                self._go_to_seq_frame(0)
            else:
                self._toggle_play()  # stop at end
            return
        self._go_next()

    def _speed_down(self):
        if self._speed_index > 0:
            self._speed_index -= 1
            self._apply_speed()

    def _speed_up(self):
        if self._speed_index < len(self._speed_options) - 1:
            self._speed_index += 1
            self._apply_speed()

    def _apply_speed(self):
        self._play_fps = self._speed_options[self._speed_index]
        self.speed_label.setText(f"{self._play_fps} fps")
        if self._playing:
            self._play_timer.setInterval(int(1000 / self._play_fps))

    def _toggle_loop(self, checked: bool):
        self._looping = checked

    def _on_scrubber_frame(self, frame_idx: int):
        self._go_to_seq_frame(frame_idx)

    # ─── Keyframe / tracking ──────────────────────────────

    def _on_set_keyframe(self):
        idx = self._get_current_seq_index()
        if idx >= 0:
            if idx in self._keyframe_indices:
                self._keyframe_indices.discard(idx)
            else:
                self._keyframe_indices.add(idx)
            self.scrubber.set_keyframes(self._keyframe_indices)
            self.scrubber.update()

    def _on_copy_forward(self):
        """Copy annotations from current frame to next."""
        if not self.state.current_image:
            return
        idx = self._get_current_seq_index()
        if idx < 0 or idx + 1 >= len(self._sequence_images):
            return

        target = self._sequence_images[idx + 1]
        from core.annotation_engine import copy_annotations_to_next_frame
        copy_annotations_to_next_frame(
            self.state.current_image.id, target.id, self.state.db_session,
        )
        self._go_next()

    def _on_interpolate(self):
        """Interpolate between the two nearest keyframes around current position."""
        idx = self._get_current_seq_index()
        if idx < 0:
            return

        sorted_kf = sorted(self._keyframe_indices)
        if len(sorted_kf) < 2:
            return

        # Find bounding keyframes
        kf_before = None
        kf_after = None
        for k in sorted_kf:
            if k <= idx:
                kf_before = k
            if k > idx and kf_after is None:
                kf_after = k

        if kf_before is None or kf_after is None or kf_before == kf_after:
            return

        # Get annotations at keyframes
        from core.annotation_engine import get_annotations
        anns_a = get_annotations(self._sequence_images[kf_before].id, self.state.db_session)
        anns_b = get_annotations(self._sequence_images[kf_after].id, self.state.db_session)

        intermediate_ids = [
            self._sequence_images[i].id
            for i in range(kf_before + 1, kf_after)
        ]

        if not intermediate_ids:
            return

        from core.tracker import interpolate_between_keyframes
        results = interpolate_between_keyframes(
            (self._sequence_images[kf_before].id, anns_a),
            (self._sequence_images[kf_after].id, anns_b),
            intermediate_ids,
        )

        # Save interpolated annotations
        from core.annotation_engine import save_annotations
        for img_id, anns in results.items():
            save_annotations(img_id, anns, "interpolated", self.state.db_session)

        self.load_sequence()  # refresh keyframes

    # ─── Display ──────────────────────────────────────────

    def _update_display(self):
        idx = self._get_current_seq_index()
        total = len(self._sequence_images)
        self.frame_label.setText(f"{idx + 1} / {total}" if idx >= 0 else "- / -")
        self.scrubber.set_current_frame(idx)

        if idx >= 0 and self._sequence_images[idx].timestamp_ns:
            ts = self._sequence_images[idx].timestamp_ns
            seconds = ts / 1_000_000_000
            mins, secs = divmod(int(seconds), 60)
            hrs, mins = divmod(mins, 60)
            self.ts_label.setText(f"{hrs:02d}:{mins:02d}:{secs:02d}")
        else:
            self.ts_label.setText("")

    def _notify_parent(self):
        parent = self.parent()
        while parent:
            if hasattr(parent, "_update_image_display"):
                parent._update_image_display()
                break
            parent = parent.parent()


class KeyframeScrubber(QWidget):
    """Custom scrubber bar with progress fill, frame ticks, and keyframe markers."""

    frame_selected = pyqtSignal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._frame_count = 0
        self._current_frame = -1
        self._keyframes: set[int] = set()
        self._hover_frame = -1
        self.setMinimumHeight(36)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)

    def set_frame_count(self, count: int):
        self._frame_count = count
        self.update()

    def set_current_frame(self, idx: int):
        self._current_frame = idx
        self.update()

    def set_keyframes(self, keyframes: set[int]):
        self._keyframes = set(keyframes)
        self.update()

    def paintEvent(self, event):
        if self._frame_count <= 0:
            return

        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        w = self.width()
        h = self.height()
        margin = 6
        track_w = w - margin * 2

        # Track area
        track_h = 12
        track_y = 10

        # Track background
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(T.SURFACE_CONTAINER_HIGHEST)))
        painter.drawRect(margin, track_y, track_w, track_h)

        # Progress fill (gradient)
        if 0 <= self._current_frame < self._frame_count:
            progress_ratio = (self._current_frame + 1) / self._frame_count
            fill_w = int(progress_ratio * track_w)
            if fill_w > 0:
                grad = QLinearGradient(margin, 0, margin + fill_w, 0)
                grad.setColorAt(0.0, QColor(T.SECONDARY_CONTAINER))
                grad.setColorAt(1.0, QColor(T.PRIMARY_CONTAINER))
                painter.setBrush(QBrush(grad))
                painter.drawRect(margin, track_y, fill_w, track_h)

        # Frame tick marks (every N frames based on density)
        tick_y = track_y + track_h + 2
        if self._frame_count > 1:
            # Determine tick interval
            if self._frame_count <= 20:
                tick_interval = 1
            elif self._frame_count <= 100:
                tick_interval = 5
            elif self._frame_count <= 500:
                tick_interval = 25
            elif self._frame_count <= 2000:
                tick_interval = 100
            else:
                tick_interval = 500

            tick_pen = QPen(QColor(T.ON_SURFACE_MUTED), 1)
            painter.setPen(tick_pen)
            label_font = QFont()
            label_font.setPixelSize(8)
            label_font.setFamily("JetBrains Mono")
            painter.setFont(label_font)

            for i in range(0, self._frame_count, tick_interval):
                x = margin + (i / max(1, self._frame_count - 1)) * track_w
                painter.drawLine(int(x), tick_y, int(x), tick_y + 4)

                # Label every few ticks
                major = tick_interval * 5
                if major == 0:
                    major = tick_interval
                if i % major == 0 or i == 0:
                    txt = str(i + 1)
                    painter.drawText(int(x) - 8, tick_y + 12, txt)

        # Keyframe markers (diamond/triangle on track)
        painter.setPen(Qt.PenStyle.NoPen)
        for kf in self._keyframes:
            x = margin + (kf / max(1, self._frame_count - 1)) * track_w
            # Amber keyframe marker
            painter.setBrush(QBrush(QColor(T.WARNING)))
            painter.drawRect(int(x) - 2, track_y - 3, 4, track_h + 6)

        # Hover indicator
        if 0 <= self._hover_frame < self._frame_count and self._hover_frame != self._current_frame:
            hx = margin + (self._hover_frame / max(1, self._frame_count - 1)) * track_w
            painter.setPen(QPen(QColor(T.ON_SURFACE_VARIANT), 1, Qt.PenStyle.DashLine))
            painter.drawLine(int(hx), track_y - 2, int(hx), track_y + track_h + 2)

        # Current position — playhead
        if 0 <= self._current_frame < self._frame_count:
            x = margin + (self._current_frame / max(1, self._frame_count - 1)) * track_w

            # Playhead line
            painter.setPen(QPen(QColor(T.PRIMARY), 2))
            painter.drawLine(int(x), 2, int(x), track_y + track_h + 2)

            # Thumb (square)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QBrush(QColor(T.PRIMARY)))
            thumb_w = 10
            thumb_h = track_h + 8
            painter.drawRect(
                int(x) - thumb_w // 2,
                track_y - 4,
                thumb_w,
                thumb_h,
            )

            # Inner accent line on thumb
            painter.setPen(QPen(QColor(T.ON_PRIMARY), 1))
            painter.drawLine(int(x), track_y - 2, int(x), track_y + track_h + 2)

        painter.end()

    def _frame_from_x(self, x: int) -> int:
        margin = 6
        track_w = self.width() - margin * 2
        ratio = max(0.0, min(1.0, (x - margin) / max(1, track_w)))
        return int(ratio * (self._frame_count - 1))

    def mousePressEvent(self, event):
        if self._frame_count <= 0:
            return
        frame = self._frame_from_x(event.pos().x())
        self.frame_selected.emit(frame)

    def mouseMoveEvent(self, event):
        if self._frame_count > 0:
            self._hover_frame = self._frame_from_x(event.pos().x())
            self.update()
            QToolTip.showText(
                event.globalPosition().toPoint(),
                f"Frame {self._hover_frame + 1} / {self._frame_count}",
            )
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.mousePressEvent(event)

    def leaveEvent(self, event):
        self._hover_frame = -1
        self.update()
