"""
LABELOX Desktop — Main window with dock-based layout and dark theme.
"""

from __future__ import annotations

import os

from PyQt6.QtCore import Qt, QSize, QSettings
from PyQt6.QtGui import QAction, QKeySequence, QIcon
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDockWidget,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMenuBar,
    QMessageBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
from loguru import logger

from desktop.app import AppState
import desktop.theme as T
from desktop.theme import SYNTHETIC_ARCHITECT_QSS, SyntheticArchitectStyle


class MainWindow(QMainWindow):
    """Main application window with dock layout."""

    def __init__(self, state: AppState, parent=None, splash=None):
        super().__init__(parent)
        self.state = state
        self.settings = QSettings("Labelox", "Labelox")

        # Annotator login
        self._init_annotator()

        self.setWindowTitle("LABELOX — AI-Powered Annotation Platform")
        self.setMinimumSize(1280, 720)
        self.resize(1600, 900)

        # Apply Synthetic Architect stylesheet
        self.setStyleSheet(SYNTHETIC_ARCHITECT_QSS)

        # Build UI
        self._create_actions()
        self._create_menu_bar()
        self._create_toolbar()
        self._create_central_widget()
        self._create_dock_widgets()
        self._create_status_bar()
        self._setup_shortcuts()

        # Restore saved layout
        settings = QSettings("Labelox", "Labelox")
        if settings.contains("geometry"):
            self.restoreGeometry(settings.value("geometry"))
        if settings.contains("windowState"):
            self.restoreState(settings.value("windowState"))

        # Enable drag-and-drop
        self.setAcceptDrops(True)

        logger.info("MainWindow initialized")

        if splash:
            splash.finish(self)

    # ─── Actions ──────────────────────────────────────────

    def _create_actions(self):
        # File
        self.act_new_project = QAction("New Project...", self)
        self.act_new_project.setShortcut(QKeySequence("Ctrl+N"))
        self.act_new_project.triggered.connect(self._on_new_project)

        self.act_open_project = QAction("Open Project...", self)
        self.act_open_project.setShortcut(QKeySequence("Ctrl+O"))
        self.act_open_project.triggered.connect(self._on_open_project)

        self.act_import_images = QAction("Import Images...", self)
        self.act_import_images.setShortcut(QKeySequence("Ctrl+I"))
        self.act_import_images.triggered.connect(self._on_import_images)

        self.act_import_annotations = QAction("Import Annotations...", self)
        self.act_import_annotations.setShortcut(QKeySequence("Ctrl+Shift+I"))
        self.act_import_annotations.triggered.connect(self._on_import_annotations)

        self.act_export = QAction("Export...", self)
        self.act_export.setShortcut(QKeySequence("Ctrl+E"))
        self.act_export.triggered.connect(self._on_export)

        self.act_save = QAction("Save Annotations", self)
        self.act_save.setShortcut(QKeySequence("Ctrl+S"))
        self.act_save.triggered.connect(self._on_save)

        self.act_close_project = QAction("Close Project", self)
        self.act_close_project.setShortcut(QKeySequence("Ctrl+W"))
        self.act_close_project.triggered.connect(self._on_close_project)

        self.act_quit = QAction("Quit", self)
        self.act_quit.setShortcut(QKeySequence("Ctrl+Q"))
        self.act_quit.triggered.connect(self.close)

        # Edit
        self.act_undo = QAction("Undo", self)
        self.act_undo.setShortcut(QKeySequence("Ctrl+Z"))
        self.act_undo.triggered.connect(self._on_undo)
        self.act_undo.setEnabled(False)

        self.act_redo = QAction("Redo", self)
        self.act_redo.setShortcut(QKeySequence("Ctrl+Y"))
        self.act_redo.triggered.connect(self._on_redo)
        self.act_redo.setEnabled(False)

        self.act_copy = QAction("Copy Annotation", self)
        self.act_copy.setShortcut(QKeySequence("Ctrl+C"))
        self.act_copy.triggered.connect(self._on_copy)

        self.act_paste = QAction("Paste Annotation", self)
        self.act_paste.setShortcut(QKeySequence("Ctrl+V"))
        self.act_paste.triggered.connect(self._on_paste)

        self.act_select_all = QAction("Select All", self)
        self.act_select_all.setShortcut(QKeySequence("Ctrl+A"))
        self.act_select_all.triggered.connect(self._on_select_all)

        self.act_delete = QAction("Delete Annotation", self)
        self.act_delete.setShortcut(QKeySequence("Delete"))
        self.act_delete.triggered.connect(self._on_delete)

        # Tools
        self.act_bbox = QAction("Bounding Box [B]", self)
        self.act_bbox.setCheckable(True)
        self.act_bbox.setChecked(True)
        self.act_bbox.setToolTip("Bounding Box [B]\nDraw rectangular annotations")

        self.act_mask = QAction("Mask/SAM [M]", self)
        self.act_mask.setCheckable(True)
        self.act_mask.setToolTip("SAM Mask [M]\nAI click-to-segment — left=positive, right=negative, double-click=accept")

        self.act_polyline = QAction("Polyline [L]", self)
        self.act_polyline.setCheckable(True)
        self.act_polyline.setToolTip("Polyline [L]\nDraw open polyline paths, double-click to finish")

        self.act_keypoint = QAction("Keypoint [K]", self)
        self.act_keypoint.setCheckable(True)
        self.act_keypoint.setToolTip("Keypoint [K]\nPlace keypoints, double-click to finish skeleton")

        self.act_cuboid = QAction("Cuboid 3D [C]", self)
        self.act_cuboid.setCheckable(True)
        self.act_cuboid.setToolTip("Cuboid 3D [C]\nClick 8 corners: 4 front (FTL→FBL), 4 back (BTL→BBL)")

        self.act_classify = QAction("Classify [F]", self)
        self.act_classify.setCheckable(True)
        self.act_classify.setToolTip("Scene Classification [F]\nTag entire image with a scene class")

        self.act_select = QAction("Select [V]", self)
        self.act_select.setCheckable(True)
        self.act_select.setToolTip("Select [V]\nSelect, move, resize, and edit annotations")

        self.act_polygon = QAction("Polygon [P]", self)
        self.act_polygon.setCheckable(True)
        self.act_polygon.setToolTip("Polygon [P]\nDraw closed polygon regions, double-click or snap to start to close")

        self.act_smart_polygon = QAction("Smart Polygon [Shift+P]", self)
        self.act_smart_polygon.setCheckable(True)
        self.act_smart_polygon.setToolTip("Smart Polygon [Shift+P]\nDraw rough outline, SAM snaps to object boundary")

        # AI
        self.act_auto_annotate = QAction("Auto-Annotate...", self)
        self.act_auto_annotate.triggered.connect(self._on_auto_annotate)

        self.act_find_similar = QAction("Find Similar Images", self)
        self.act_find_similar.setShortcut(QKeySequence("Ctrl+Shift+F"))
        self.act_find_similar.setToolTip("Find visually similar images using CLIP embeddings")

        self.act_validate = QAction("Validate Annotations...", self)
        self.act_validate.setShortcut(QKeySequence("Ctrl+Shift+V"))
        self.act_validate.setToolTip("Scan annotations for quality issues")
        self.act_validate.triggered.connect(self._on_validate)

        # Preferences
        self.act_preferences = QAction("Preferences...", self)
        self.act_preferences.setShortcut(QKeySequence("Ctrl+,"))
        self.act_preferences.triggered.connect(self._on_preferences)

        # View — Zoom actions
        self.act_zoom_in = QAction("Zoom In", self)
        self.act_zoom_in.setShortcut(QKeySequence("Ctrl+="))
        self.act_zoom_in.triggered.connect(self._on_zoom_in)

        self.act_zoom_out = QAction("Zoom Out", self)
        self.act_zoom_out.setShortcut(QKeySequence("Ctrl+-"))
        self.act_zoom_out.triggered.connect(self._on_zoom_out)

        self.act_fit_to_view = QAction("Fit to View", self)
        self.act_fit_to_view.setShortcut(QKeySequence("Ctrl+0"))
        self.act_fit_to_view.triggered.connect(self._on_fit_to_view)

        self.act_zoom_to_selection = QAction("Zoom to Selection", self)
        self.act_zoom_to_selection.setShortcut(QKeySequence("Ctrl+J"))
        self.act_zoom_to_selection.triggered.connect(self._on_zoom_to_selection)

        # Fullscreen
        self.act_fullscreen = QAction("Fullscreen", self)
        self.act_fullscreen.setCheckable(True)
        self.act_fullscreen.setShortcut(QKeySequence("F11"))
        self.act_fullscreen.triggered.connect(self._on_toggle_fullscreen)

    # ─── Menu bar ─────────────────────────────────────────

    def _create_menu_bar(self):
        mb = self.menuBar()

        file_menu = mb.addMenu("File")
        file_menu.addAction(self.act_new_project)
        file_menu.addAction(self.act_open_project)
        self.recent_menu = QMenu("Recent Projects", self)
        file_menu.addMenu(self.recent_menu)
        self._populate_recent_menu()
        file_menu.addSeparator()
        file_menu.addAction(self.act_import_images)
        file_menu.addAction(self.act_import_annotations)
        file_menu.addAction(self.act_export)
        file_menu.addSeparator()
        file_menu.addAction(self.act_save)
        file_menu.addAction(self.act_close_project)
        file_menu.addSeparator()
        self.act_switch_annotator = QAction("Switch Annotator...", self)
        self.act_switch_annotator.triggered.connect(self._on_switch_annotator)
        file_menu.addAction(self.act_switch_annotator)
        file_menu.addSeparator()
        file_menu.addAction(self.act_quit)

        edit_menu = mb.addMenu("Edit")
        edit_menu.addAction(self.act_undo)
        edit_menu.addAction(self.act_redo)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_copy)
        edit_menu.addAction(self.act_paste)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_preferences)
        edit_menu.addSeparator()
        edit_menu.addAction(self.act_select_all)
        edit_menu.addAction(self.act_delete)

        tools_menu = mb.addMenu("Tools")
        tools_menu.addAction(self.act_select)
        tools_menu.addSeparator()
        tools_menu.addAction(self.act_bbox)
        tools_menu.addAction(self.act_polygon)
        tools_menu.addAction(self.act_smart_polygon)
        tools_menu.addAction(self.act_mask)
        tools_menu.addAction(self.act_polyline)
        tools_menu.addAction(self.act_keypoint)
        tools_menu.addAction(self.act_cuboid)
        tools_menu.addAction(self.act_classify)

        ai_menu = mb.addMenu("AI")
        ai_menu.addAction(self.act_auto_annotate)
        ai_menu.addAction(self.act_find_similar)
        ai_menu.addSeparator()
        ai_menu.addAction(self.act_validate)

        view_menu = mb.addMenu("View")
        self._view_menu = view_menu  # populate after docks created

        # Help menu
        help_menu = mb.addMenu("Help")
        act_shortcuts = QAction("Keyboard Shortcuts...", self)
        act_shortcuts.triggered.connect(self._show_shortcuts_dialog)
        help_menu.addAction(act_shortcuts)
        act_about = QAction("About LABELOX...", self)
        act_about.triggered.connect(self._show_about_dialog)
        help_menu.addAction(act_about)

    # ─── Toolbar ──────────────────────────────────────────

    def _create_toolbar(self):
        tb = QToolBar("Tools")
        tb.setObjectName("main_toolbar")
        tb.setMovable(False)
        tb.setIconSize(QSize(20, 20))

        tb.addAction(self.act_select)
        tb.addSeparator()
        tb.addAction(self.act_bbox)
        tb.addAction(self.act_polygon)
        tb.addAction(self.act_smart_polygon)
        tb.addAction(self.act_mask)
        tb.addAction(self.act_polyline)
        tb.addAction(self.act_keypoint)
        tb.addAction(self.act_cuboid)
        tb.addAction(self.act_classify)
        tb.addSeparator()
        tb.addAction(self.act_auto_annotate)

        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)

    # ─── Central widget (canvas) ──────────────────────────

    def _create_central_widget(self):
        from desktop.widgets.annotation_canvas import AnnotationCanvas

        self.canvas = AnnotationCanvas(self.state, self)
        self.setCentralWidget(self.canvas)
        self.canvas.mouse_moved.connect(self._on_canvas_mouse_moved)

    # ─── Dock widgets ─────────────────────────────────────

    def _create_dock_widgets(self):
        from desktop.widgets.image_browser import ImageBrowser
        from desktop.widgets.label_panel import LabelPanel
        from desktop.widgets.properties_panel import PropertiesPanel
        from desktop.widgets.toolbar import ToolbarPanel
        from desktop.widgets.timeline_widget import TimelineWidget
        from desktop.widgets.review_widget import ReviewWidget
        from desktop.widgets.stats_widget import StatsWidget

        # Left: Image browser
        self.image_browser = ImageBrowser(self.state, self)
        dock_browser = QDockWidget("Image Browser", self)
        dock_browser.setObjectName("dock_browser")
        dock_browser.setWidget(self.image_browser)
        dock_browser.setMinimumWidth(240)
        self.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock_browser)

        # Right: Label panel
        self.label_panel = LabelPanel(self.state, self)
        dock_labels = QDockWidget("Labels", self)
        dock_labels.setObjectName("dock_labels")
        dock_labels.setWidget(self.label_panel)
        dock_labels.setMinimumWidth(260)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_labels)

        # Right: Properties panel (tabbed with labels)
        self.properties_panel = PropertiesPanel(self.state, self)
        dock_props = QDockWidget("Properties", self)
        dock_props.setObjectName("dock_props")
        dock_props.setWidget(self.properties_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_props)
        self.tabifyDockWidget(dock_labels, dock_props)
        dock_labels.raise_()

        # Right: Tools panel
        self.toolbar_panel = ToolbarPanel(self.state, self)
        dock_tools = QDockWidget("Tool Settings", self)
        dock_tools.setObjectName("dock_tools")
        dock_tools.setWidget(self.toolbar_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_tools)

        # Right: Review panel (tabbed with tool settings)
        self.review_panel = ReviewWidget(self.state, self)
        dock_review = QDockWidget("Review", self)
        dock_review.setObjectName("dock_review")
        dock_review.setWidget(self.review_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_review)
        self.tabifyDockWidget(dock_tools, dock_review)
        dock_tools.raise_()

        # Right: Stats panel (tabbed with review)
        self.stats_panel = StatsWidget(self.state, self)
        dock_stats = QDockWidget("Statistics", self)
        dock_stats.setObjectName("dock_stats")
        dock_stats.setWidget(self.stats_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_stats)
        self.tabifyDockWidget(dock_review, dock_stats)

        # Right: Analytics panel (tabbed with stats)
        from desktop.widgets.analytics_widget import AnalyticsWidget
        self.analytics_panel = AnalyticsWidget(self.state, self)
        dock_analytics = QDockWidget("Analytics", self)
        dock_analytics.setObjectName("dock_analytics")
        dock_analytics.setWidget(self.analytics_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_analytics)
        self.tabifyDockWidget(dock_stats, dock_analytics)
        self._dock_analytics = dock_analytics

        # Right: Similarity panel (tabbed with analytics)
        from desktop.widgets.similarity_widget import SimilarityWidget
        self.similarity_panel = SimilarityWidget(self.state, self)
        dock_similarity = QDockWidget("Similarity", self)
        dock_similarity.setObjectName("dock_similarity")
        dock_similarity.setWidget(self.similarity_panel)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, dock_similarity)
        self.tabifyDockWidget(dock_analytics, dock_similarity)
        self._dock_similarity = dock_similarity
        self.act_find_similar.triggered.connect(
            lambda: (dock_similarity.raise_(), dock_similarity.show(),
                     self.similarity_panel._on_find_similar())
        )

        # Bottom: Timeline
        self.timeline = TimelineWidget(self.state, self)
        dock_timeline = QDockWidget("Timeline", self)
        dock_timeline.setObjectName("dock_timeline")
        dock_timeline.setWidget(self.timeline)
        dock_timeline.setMaximumHeight(100)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, dock_timeline)

        # Connect review panel signal
        self.review_panel.review_submitted.connect(self._on_review_submitted)

        # View menu — zoom actions
        self._view_menu.addAction(self.act_zoom_in)
        self._view_menu.addAction(self.act_zoom_out)
        self._view_menu.addAction(self.act_fit_to_view)
        self._view_menu.addAction(self.act_zoom_to_selection)
        self._view_menu.addSeparator()
        self._view_menu.addAction(self.act_fullscreen)
        self._view_menu.addSeparator()

        # View menu toggle actions
        self._view_menu.addAction(dock_browser.toggleViewAction())
        self._view_menu.addAction(dock_labels.toggleViewAction())
        self._view_menu.addAction(dock_props.toggleViewAction())
        self._view_menu.addAction(dock_tools.toggleViewAction())
        self._view_menu.addAction(dock_review.toggleViewAction())
        self._view_menu.addAction(dock_stats.toggleViewAction())
        self._view_menu.addAction(dock_analytics.toggleViewAction())
        self._view_menu.addAction(dock_similarity.toggleViewAction())
        self._view_menu.addAction(dock_timeline.toggleViewAction())

    # ─── Status bar ───────────────────────────────────────

    def _create_status_bar(self):
        sb = QStatusBar()
        self.setStatusBar(sb)

        self.status_project = QLabel("No project")
        self.status_image = QLabel("No image")
        self.status_annotations = QLabel("0 annotations")

        # Tool indicator with accent color
        self.status_tool = QLabel("● BBOX")
        self.status_tool.setStyleSheet(f"color: {T.SECONDARY}; font-weight: bold;")

        self.status_zoom = QLabel("100%")

        # Coordinate display (monospace)
        self.coord_label = QLabel("")
        self.coord_label.setObjectName("coord_label")
        self.coord_label.setStyleSheet(T.mono_label_style())
        self.coord_label.setMinimumWidth(120)

        def _vsep():
            sep = QFrame()
            sep.setFrameShape(QFrame.Shape.VLine)
            sep.setStyleSheet(f"color: {T.OUTLINE_VARIANT};")
            return sep

        self.status_annotator = QLabel("")
        self._update_annotator_display()

        sb.addWidget(self.status_project, 1)
        sb.addWidget(_vsep())
        sb.addWidget(self.status_image, 1)
        sb.addWidget(_vsep())
        sb.addWidget(self.status_annotations, 1)
        sb.addPermanentWidget(self.status_annotator)
        sb.addPermanentWidget(_vsep())
        sb.addPermanentWidget(self.coord_label)
        sb.addPermanentWidget(_vsep())
        sb.addPermanentWidget(self.status_tool)
        sb.addPermanentWidget(_vsep())
        sb.addPermanentWidget(self.status_zoom)

        # Connect canvas mouse signal after canvas is created
        # (done in _create_central_widget → canvas already exists at this point)

    # ─── Keyboard shortcuts ───────────────────────────────

    def _setup_shortcuts(self):
        from PyQt6.QtGui import QShortcut

        tool_map = {
            "V": ("select", self.act_select),
            "B": ("bbox", self.act_bbox),
            "P": ("polygon", self.act_polygon),
            "Shift+P": ("smart_polygon", self.act_smart_polygon),
            "M": ("mask", self.act_mask),
            "L": ("polyline", self.act_polyline),
            "K": ("keypoint", self.act_keypoint),
            "C": ("cuboid_3d", self.act_cuboid),
            "F": ("classification", self.act_classify),
        }

        for key, (tool, action) in tool_map.items():
            sc = QShortcut(QKeySequence(key), self)
            sc.activated.connect(lambda t=tool, a=action: self._set_tool(t, a))

        # Number keys 1-9 → assign nth label class
        for n in range(1, 10):
            QShortcut(QKeySequence(str(n)), self).activated.connect(
                lambda checked=False, num=n: self._assign_label_by_number(num)
            )

        # Navigation
        QShortcut(QKeySequence("D"), self).activated.connect(self._on_next_image)
        QShortcut(QKeySequence("A"), self).activated.connect(self._on_prev_image)
        QShortcut(QKeySequence("S"), self).activated.connect(self._on_save)
        QShortcut(QKeySequence("Space"), self).activated.connect(self._on_mark_complete)
        QShortcut(QKeySequence("Z"), self).activated.connect(self._on_undo)
        QShortcut(QKeySequence("Escape"), self).activated.connect(self._on_cancel)
        QShortcut(QKeySequence("Tab"), self).activated.connect(self._on_cycle_annotation)
        QShortcut(QKeySequence("G"), self).activated.connect(self._on_toggle_grid)

    # ─── Tool switching ───────────────────────────────────

    def _set_tool(self, tool: str, action: QAction):
        # Uncheck all tool actions
        for act in (self.act_select, self.act_bbox, self.act_polygon, self.act_smart_polygon,
                     self.act_mask, self.act_polyline, self.act_keypoint, self.act_cuboid, self.act_classify):
            act.setChecked(False)
        action.setChecked(True)
        self.state.set_tool(tool)
        tool_display = tool.replace("_", " ").upper()
        self.status_tool.setText(f"● {tool_display}")
        self.canvas.update_cursor()

    def _assign_label_by_number(self, n: int):
        """Select the nth label class by position (1=first, 2=second...).
        If an annotation is selected, also reassign its label."""
        if not self.state.project or not self.state.project.label_classes:
            return
        classes = self.state.project.label_classes
        idx = n - 1
        if 0 <= idx < len(classes):
            lc = classes[idx]
            self.state.current_label_class = lc
            self.label_panel.class_list.setCurrentRow(idx)
            self.status_tool.setText(f"● {lc.name.upper()}")
            # Reassign selected annotation's label
            if self.state.selected_annotation is not None:
                self.state.reassign_annotation_label(self.state.selected_annotation, lc)
                self.canvas.refresh_annotations()

    def _on_canvas_mouse_moved(self, x: float, y: float):
        """Update coordinate display in status bar."""
        if x >= 0 and y >= 0:
            self.coord_label.setText(f"x: {x:.0f}  y: {y:.0f}")

    # ─── Slots ────────────────────────────────────────────

    def _on_new_project(self):
        from desktop.widgets.project_panel import NewProjectDialog
        dialog = NewProjectDialog(self.state, self)
        if dialog.exec():
            self._update_project_display()
            if self.state.project:
                self._update_recent_projects(str(self.state.project.id), self.state.project.name)

    def _on_open_project(self):
        from desktop.widgets.project_panel import OpenProjectDialog
        dialog = OpenProjectDialog(self.state, self)
        if dialog.exec():
            self._update_project_display()
            if self.state.project:
                self._update_recent_projects(str(self.state.project.id), self.state.project.name)

    def _on_import_images(self):
        logger.debug("_on_import_images called")
        if not self.state.project:
            QMessageBox.warning(self, "No Project", "Create or open a project first.")
            return
        logger.debug(f"Project active: {self.state.project.name}")

        dialog = QFileDialog(self, "Import Images")
        dialog.setFileMode(QFileDialog.FileMode.ExistingFiles)
        dialog.setNameFilters(["Images (*.jpg *.jpeg *.png *.bmp *.tiff *.webp)", "All Files (*)"])
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setViewMode(QFileDialog.ViewMode.List)

        if dialog.exec():
            paths = dialog.selectedFiles()
            logger.info(f"Import dialog returned {len(paths)} files")
            if paths:
                self._import_paths(paths)
        else:
            logger.debug("Import dialog cancelled")

    def _import_paths(self, paths: list[str]):
        """Run import for a list of file paths."""
        if not self.state.project:
            return
        # Filter to image files only
        valid_ext = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.webp'}
        image_paths = []
        for p in paths:
            ext = os.path.splitext(p)[1].lower()
            if ext in valid_ext:
                image_paths.append(p)
            elif os.path.isdir(p):
                # Support dropping folders
                for f in os.listdir(p):
                    if os.path.splitext(f)[1].lower() in valid_ext:
                        image_paths.append(os.path.join(p, f))

        if not image_paths:
            QMessageBox.information(self, "No Images", "No valid image files found.")
            return

        logger.info(f"Importing {len(image_paths)} images")
        self.statusBar().showMessage(f"Importing {len(image_paths)} images...")
        from desktop.workers import ImportWorker
        worker = ImportWorker(image_paths, self.state)
        self._run_worker(worker)

    def _on_import_annotations(self):
        if not self.state.project:
            QMessageBox.warning(self, "No Project", "Open a project first.")
            return
        from desktop.widgets.import_annotations_widget import ImportAnnotationsDialog
        dialog = ImportAnnotationsDialog(self.state, self)
        dialog.exec()

    def _on_export(self):
        if not self.state.project:
            QMessageBox.warning(self, "No Project", "No project loaded.")
            return
        from desktop.widgets.export_widget import ExportDialog
        dialog = ExportDialog(self.state, self)
        dialog.exec()

    def _on_save(self):
        self.state.save_current_annotations()
        self.state._dirty = False
        self._update_window_title()
        self.statusBar().showMessage("Annotations saved", 2000)
        if hasattr(self, 'stats_panel'):
            self.stats_panel.refresh()

    def _on_undo(self):
        if self.state.undo():
            self.canvas.refresh_annotations()
        self._update_undo_redo_state()

    def _on_redo(self):
        if self.state.redo():
            self.canvas.refresh_annotations()
        self._update_undo_redo_state()

    def _on_delete(self):
        if hasattr(self.state, 'delete_selected_annotations'):
            self.state.delete_selected_annotations()
        else:
            self.state.delete_selected_annotation()
        self.canvas.refresh_annotations()
        self._update_undo_redo_state()

    def _on_next_image(self):
        if self.state.next_image():
            self._update_image_display()

    def _on_prev_image(self):
        if self.state.prev_image():
            self._update_image_display()

    def _on_mark_complete(self):
        if self.state.current_image:
            from core.database import ImageDB
            from core.models import ImageStatus
            img = self.state.db_session.query(ImageDB).filter_by(id=self.state.current_image.id).first()
            if img:
                img.status = ImageStatus.ANNOTATED.value
                self.state.db_session.commit()
            self._on_save()
            self._on_next_image()

    def _on_cancel(self):
        self.canvas.cancel_current_drawing()

    def _on_cycle_annotation(self):
        if not self.state.annotations:
            return
        if self.state.selected_annotation is None:
            self.state.selected_annotation = self.state.annotations[0]
        else:
            idx = self.state.annotations.index(self.state.selected_annotation)
            idx = (idx + 1) % len(self.state.annotations)
            self.state.selected_annotation = self.state.annotations[idx]
        self.canvas.refresh_annotations()

    def _on_toggle_grid(self):
        self.canvas.toggle_grid()

    def _on_auto_annotate(self):
        if not self.state.project:
            QMessageBox.warning(self, "No Project", "No project loaded.")
            return
        from desktop.widgets.auto_annotate_widget import AutoAnnotateDialog
        dialog = AutoAnnotateDialog(self.state, self)
        dialog.exec()

    def _on_validate(self):
        if not self.state.project:
            QMessageBox.warning(self, "No Project", "No project loaded.")
            return
        from desktop.widgets.validator_widget import ValidatorDialog
        dialog = ValidatorDialog(self.state, self)
        dialog.exec()

    def _on_review_submitted(self, image_id: str, decision: str):
        """Handle review submission — refresh display."""
        self.state.reload_image_list()
        self._update_image_display()
        self.statusBar().showMessage(f"Review: {decision}", 2000)

    # ─── Drag and drop ───────────────────────────────────

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dragMoveEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        if not event.mimeData().hasUrls():
            return
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if paths:
            logger.info(f"Dropped {len(paths)} items")
            self._import_paths(paths)

    # ─── Display updates ──────────────────────────────────

    def _update_window_title(self):
        """Update window title with dirty marker and project name."""
        dirty_marker = "* " if self.state.is_dirty else ""
        if self.state.project:
            self.setWindowTitle(f"{dirty_marker}LABELOX — {self.state.project.name}")
        else:
            self.setWindowTitle(f"{dirty_marker}LABELOX — AI-Powered Annotation Platform")

    def _update_project_display(self):
        if self.state.project:
            self.status_project.setText(f"Project: {self.state.project.name}")
            self._update_window_title()
            self.image_browser.refresh()
            self.label_panel.refresh()
            self.timeline.load_sequence()

    def _update_image_display(self):
        if self.state.current_image:
            idx = self.state.current_image_index + 1
            total = len(self.state.image_list)
            self.status_image.setText(f"Image {idx} / {total}")
            self.status_annotations.setText(f"{len(self.state.annotations)} annotations")
            self._update_window_title()
            self.canvas.load_image(self.state.current_image.file_path)
            self.canvas.refresh_annotations()
            self.properties_panel.refresh()
            self.image_browser.highlight_current()
            self.timeline._update_display()
            # Update zoom display
            if hasattr(self.canvas, '_zoom_factor'):
                self.status_zoom.setText(f"{int(self.canvas._zoom_factor * 100)}%")
            self._update_undo_redo_state()

    # ─── Copy / Paste ─────────────────────────────────────

    def _on_copy(self):
        self.state.copy_selected()
        self.statusBar().showMessage("Annotation copied", 1500)

    def _on_paste(self):
        self.state.paste_clipboard()
        self.canvas.refresh_annotations()
        self.statusBar().showMessage("Annotation pasted", 1500)
        self._update_undo_redo_state()

    def _on_select_all(self):
        if self.state.annotations:
            self.state.selected_annotations = list(self.state.annotations)
            self.canvas.refresh_annotations()

    # ─── Annotator ────────────────────────────────────────

    def _init_annotator(self):
        """Check for saved annotator name; prompt if missing."""
        name = self.settings.value("annotator_name", "")
        if not name:
            name, ok = QInputDialog.getText(
                self, "Annotator Login",
                "Enter your annotator name:")
            if ok and name.strip():
                name = name.strip()
            else:
                name = "Anonymous"
        self.settings.setValue("annotator_name", name)
        self.state.annotator_name = name

    def _on_switch_annotator(self):
        name, ok = QInputDialog.getText(
            self, "Switch Annotator",
            "Enter new annotator name:",
            text=getattr(self.state, 'annotator_name', ''))
        if ok and name.strip():
            name = name.strip()
            self.settings.setValue("annotator_name", name)
            self.state.annotator_name = name
            self._update_annotator_display()
            self.statusBar().showMessage(f"Switched to annotator: {name}", 2000)

    def _update_annotator_display(self):
        name = getattr(self.state, 'annotator_name', 'Anonymous')
        if hasattr(self, 'status_annotator'):
            self.status_annotator.setText(f"Annotator: {name}")

    # ─── Recent Projects ─────────────────────────────────

    def _update_recent_projects(self, project_id: str, project_name: str):
        """Add a project to the recent list (max 8 entries)."""
        recent = self.settings.value("recent_projects", []) or []
        # Remove existing entry for same project
        recent = [r for r in recent if r.get("id") != project_id]
        recent.insert(0, {"id": project_id, "name": project_name})
        recent = recent[:8]
        self.settings.setValue("recent_projects", recent)
        self._populate_recent_menu()

    def _populate_recent_menu(self):
        """Rebuild the Recent Projects submenu from QSettings."""
        self.recent_menu.clear()
        recent = self.settings.value("recent_projects", []) or []
        if not recent:
            act = QAction("(No recent projects)", self)
            act.setEnabled(False)
            self.recent_menu.addAction(act)
            return
        for entry in recent:
            pid = entry.get("id", "")
            pname = entry.get("name", "Unknown")
            act = QAction(pname, self)
            act.triggered.connect(lambda checked=False, _id=pid: self._open_recent_project(_id))
            self.recent_menu.addAction(act)

    def _open_recent_project(self, project_id: str):
        """Load a project by ID from the recent list."""
        try:
            self.state.load_project(project_id)
            self._update_project_display()
            self.statusBar().showMessage(f"Opened project: {self.state.project.name}", 2000)
        except Exception as e:
            logger.error(f"Failed to open recent project {project_id}: {e}")
            QMessageBox.warning(self, "Error", f"Could not open project: {e}")

    # ─── Unsaved changes ─────────────────────────────────

    def closeEvent(self, event):
        if self.state.is_dirty:
            reply = QMessageBox.question(
                self, "Unsaved Changes",
                "You have unsaved annotations. Save before closing?",
                QMessageBox.StandardButton.Save |
                QMessageBox.StandardButton.Discard |
                QMessageBox.StandardButton.Cancel)
            if reply == QMessageBox.StandardButton.Save:
                self._on_save()
                settings = QSettings("Labelox", "Labelox")
                settings.setValue("geometry", self.saveGeometry())
                settings.setValue("windowState", self.saveState())
                event.accept()
            elif reply == QMessageBox.StandardButton.Discard:
                settings = QSettings("Labelox", "Labelox")
                settings.setValue("geometry", self.saveGeometry())
                settings.setValue("windowState", self.saveState())
                event.accept()
            else:
                event.ignore()
        else:
            settings = QSettings("Labelox", "Labelox")
            settings.setValue("geometry", self.saveGeometry())
            settings.setValue("windowState", self.saveState())
            event.accept()

    # ─── Close Project ────────────────────────────────────

    def _on_close_project(self):
        """Close the current project, checking for unsaved changes."""
        if self.state.is_dirty:
            reply = QMessageBox.question(
                self, "Unsaved Changes",
                "You have unsaved annotations. Save before closing the project?",
                QMessageBox.StandardButton.Save |
                QMessageBox.StandardButton.Discard |
                QMessageBox.StandardButton.Cancel)
            if reply == QMessageBox.StandardButton.Save:
                self._on_save()
            elif reply == QMessageBox.StandardButton.Cancel:
                return

        self.state.close_project()
        self.canvas.scene().clear()
        self.image_browser.refresh()
        self.label_panel.refresh()
        self.status_project.setText("No project")
        self.status_image.setText("No image")
        self.status_annotations.setText("0 annotations")
        self._update_window_title()
        self.statusBar().showMessage("Project closed", 2000)

    # ─── View handlers ───────────────────────────────────

    def _on_toggle_fullscreen(self, checked):
        if checked:
            self.showFullScreen()
        else:
            self.showNormal()

    def _on_zoom_in(self):
        self.canvas.scale(1.25, 1.25)
        self.canvas._update_zoom_after_scale(1.25)

    def _on_zoom_out(self):
        self.canvas.scale(0.8, 0.8)
        self.canvas._update_zoom_after_scale(0.8)

    def _on_fit_to_view(self):
        self.canvas.fit_to_view()

    def _on_zoom_to_selection(self):
        self.canvas.zoom_to_selection()

    # ─── Undo/Redo state ─────────────────────────────────

    def _update_undo_redo_state(self):
        self.act_undo.setEnabled(bool(self.state.undo_stack))
        self.act_redo.setEnabled(bool(self.state.redo_stack))

    # ─── Preferences ─────────────────────────────────────

    def _on_preferences(self):
        from desktop.widgets.preferences_dialog import PreferencesDialog
        settings = QSettings("Labelox", "Labelox")
        dlg = PreferencesDialog(self.state, settings, self)
        if dlg.exec():
            self.state.annotator_name = settings.value("annotator_name", "default")
            # Update status bar
            if hasattr(self, 'status_annotator'):
                self.status_annotator.setText(f"Annotator: {self.state.annotator_name}")

    # ─── Help dialogs ────────────────────────────────────

    def _show_shortcuts_dialog(self):
        """Show a dialog listing all keyboard shortcuts."""
        dlg = QDialog(self)
        dlg.setWindowTitle("Keyboard Shortcuts")
        dlg.setMinimumSize(500, 500)
        layout = QVBoxLayout(dlg)

        shortcuts = [
            ("V", "Select tool"),
            ("B", "Bounding Box tool"),
            ("P", "Polygon tool"),
            ("Shift+P", "Smart Polygon tool"),
            ("M", "Mask / SAM tool"),
            ("L", "Polyline tool"),
            ("K", "Keypoint tool"),
            ("C", "Cuboid 3D tool"),
            ("F", "Classify (scene classification)"),
            ("1-9", "Select label class (or reassign selected annotation)"),
            ("D", "Next image"),
            ("A", "Previous image"),
            ("S", "Save annotations"),
            ("Space", "Mark image complete and advance"),
            ("Ctrl+Z", "Undo"),
            ("Ctrl+Y", "Redo"),
            ("Ctrl+C", "Copy annotation"),
            ("Ctrl+V", "Paste annotation"),
            ("Ctrl+A", "Select all annotations"),
            ("G", "Toggle grid overlay"),
            ("Tab", "Cycle through annotations"),
            ("Escape", "Cancel current drawing"),
            ("Delete", "Delete selected annotation(s)"),
            ("Ctrl+N", "New project"),
            ("Ctrl+O", "Open project"),
            ("Ctrl+S", "Save annotations"),
            ("Ctrl+I", "Import images"),
            ("Ctrl+E", "Export"),
            ("Ctrl+Q", "Quit"),
        ]

        table = QTableWidget(len(shortcuts), 2)
        table.setHorizontalHeaderLabels(["Shortcut", "Action"])
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        table.verticalHeader().setVisible(False)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)

        for row, (key, desc) in enumerate(shortcuts):
            table.setItem(row, 0, QTableWidgetItem(key))
            table.setItem(row, 1, QTableWidgetItem(desc))

        layout.addWidget(table)
        btn_box = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok)
        btn_box.accepted.connect(dlg.accept)
        layout.addWidget(btn_box)
        dlg.exec()

    def _show_about_dialog(self):
        QMessageBox.about(
            self, "About LABELOX",
            "<h2>LABELOX</h2>"
            "<p>Version 1.0.0</p>"
            "<p>AI-Powered Annotation Platform for computer vision datasets.</p>"
            "<p>Built for small teams annotating autonomous vehicle and robotics "
            "datasets with AI-assisted tools including YOLOv8 auto-annotation "
            "and SAM click-to-mask segmentation.</p>"
        )

    # ─── Worker helper ────────────────────────────────────

    def _run_worker(self, worker):
        """Run a QThread worker with progress feedback."""
        # Keep reference so worker isn't garbage collected
        self._active_worker = worker
        worker.finished.connect(lambda: self._on_worker_done(worker))
        if hasattr(worker, 'error'):
            worker.error.connect(lambda msg: self._on_worker_error(msg))
        if hasattr(worker, 'progress'):
            worker.progress.connect(self._on_worker_progress)
        worker.start()

    def _on_worker_done(self, worker):
        self._active_worker = None
        self.state.reload_image_list()
        self._update_project_display()
        self.statusBar().showMessage("Operation complete", 3000)
        if hasattr(self, 'stats_panel'):
            self.stats_panel.refresh()

    def _on_worker_error(self, msg: str):
        self._active_worker = None
        QMessageBox.warning(self, "Error", msg)

    def _on_worker_progress(self, *args):
        if args:
            self.statusBar().showMessage(f"Processing... {args[0]}" + (f"/{args[1]}" if len(args) > 1 else ""))
