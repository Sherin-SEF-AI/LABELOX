"""
LABELOX Desktop -- Synthetic Architect Design System.

Centralized design tokens, helper functions, QProxyStyle override,
and the global QSS stylesheet. Every widget imports from here.
"""

from __future__ import annotations


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SURFACE HIERARCHY
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SURFACE = "#111125"
SURFACE_CONTAINER_LOW = "#1a1a2e"
SURFACE_CONTAINER = "#1e1e32"
SURFACE_CONTAINER_HIGHEST = "#333348"
SURFACE_BRIGHT = "#3d3d52"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  ACTIONS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PRIMARY = "#ffb2b7"
PRIMARY_CONTAINER = "#fc536d"
ON_PRIMARY = "#1a1a2e"
SECONDARY = "#a9c8fc"
SECONDARY_CONTAINER = "#2a3a5e"
ON_SECONDARY_CONTAINER = "#a9c8fc"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  SEMANTIC
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ERROR = "#ff6b6b"
SUCCESS = "#6ee7b7"
WARNING = "#fbbf24"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  TEXT
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ON_SURFACE = "#e0e0e8"
ON_SURFACE_VARIANT = "#9a9ab0"
ON_SURFACE_MUTED = "#6a6a80"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  STRUCTURE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
OUTLINE_VARIANT = "rgba(90, 64, 66, 0.15)"
INVERSE_SURFACE = "#e0e0e8"
INVERSE_ON_SURFACE = "#111125"

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  FONTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
FONT_SANS = '"Inter", "Segoe UI", "Helvetica Neue", sans-serif'
FONT_MONO = '"JetBrains Mono", "Consolas", monospace'

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  PALETTE LISTS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CHART_COLORS = [
    "#fc536d",  # primary container
    "#a9c8fc",  # secondary
    "#6ee7b7",  # success
    "#fbbf24",  # warning
    "#ffb2b7",  # primary
    "#9a9ab0",  # on_surface_variant
    "#2a3a5e",  # secondary container
    "#ff6b6b",  # error
    "#3d3d52",  # surface bright
    "#e0e0e8",  # on surface
]

HEATMAP_COLORS = [
    SURFACE,                 # 0 — empty
    SECONDARY_CONTAINER,     # low
    WARNING,                 # medium
    PRIMARY_CONTAINER,       # high
    ON_SURFACE,              # max
]

ANNOTATION_COLORS = [
    "#fc536d",  # warm pink
    "#a9c8fc",  # cool blue
    "#6ee7b7",  # mint
    "#fbbf24",  # amber
    "#ffb2b7",  # blush
    "#9a9ab0",  # lavender
    "#ff6b6b",  # coral
    "#e0e0e8",  # silver
    "#3d3d52",  # graphite
    "#2a3a5e",  # navy
]

STATUS_COLORS = {
    "unlabeled":   ON_SURFACE_MUTED,
    "in_progress": WARNING,
    "annotated":   SECONDARY,
    "reviewed":    SUCCESS,
    "rejected":    ERROR,
}


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  HELPER FUNCTIONS (return inline QSS strings)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def section_header_style() -> str:
    """11px UPPERCASE header with wide letter-spacing."""
    return (
        f"font-family: {FONT_SANS}; font-size: 11px; font-weight: 600; "
        f"color: {ON_SURFACE_MUTED}; text-transform: uppercase; "
        f"letter-spacing: 0.05em; padding: 6px 0px 2px 0px;"
    )


def mono_label_style() -> str:
    """Monospace data label in secondary blue."""
    return (
        f"font-family: {FONT_MONO}; font-size: 12px; color: {SECONDARY};"
    )


def chip_style(bg: str | None = None, fg: str | None = None) -> str:
    """Small chip/badge — sharp corners, tinted background."""
    _bg = bg or SECONDARY_CONTAINER
    _fg = fg or ON_SECONDARY_CONTAINER
    return (
        f"background: {_bg}; color: {_fg}; border-radius: 0px; "
        f"padding: 2px 6px; font-size: 11px; font-family: {FONT_MONO};"
    )


def primary_button_style() -> str:
    """Primary CTA button override."""
    return (
        f"background: {PRIMARY}; color: {ON_PRIMARY}; border: none; "
        f"border-radius: 0px; padding: 6px 16px; font-weight: 600;"
    )


def danger_button_style() -> str:
    """Destructive/error button override."""
    return (
        f"background: {ERROR}; color: {ON_PRIMARY}; border: none; "
        f"border-radius: 0px; padding: 6px 16px; font-weight: 600;"
    )


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  QProxyStyle — tooltip delay override
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

from PyQt6.QtWidgets import QProxyStyle, QStyle


class SyntheticArchitectStyle(QProxyStyle):
    """Override tooltip wake-up delay to 50 ms."""

    def styleHint(self, hint, option=None, widget=None, returnData=None):
        if hint == QStyle.StyleHint.SH_ToolTip_WakeUpDelay:
            return 50
        return super().styleHint(hint, option, widget, returnData)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLOBAL QSS
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

SYNTHETIC_ARCHITECT_QSS = f"""
/* ── Base ──────────────────────────────────────────────── */
QWidget {{
    background: {SURFACE};
    color: {ON_SURFACE};
    font-family: {FONT_SANS};
    font-size: 12px;
    border: none;
    border-radius: 0px;
}}

/* ── Menu Bar ──────────────────────────────────────────── */
QMenuBar {{
    background: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE};
    border: none;
    border-bottom: 1px solid {OUTLINE_VARIANT};
    padding: 2px 0px;
}}
QMenuBar::item {{
    background: transparent;
    padding: 4px 10px;
    border-radius: 0px;
}}
QMenuBar::item:selected {{
    background: {SURFACE_BRIGHT};
}}

/* ── Menus ─────────────────────────────────────────────── */
QMenu {{
    background: {SURFACE_CONTAINER};
    color: {ON_SURFACE};
    border: 1px solid {OUTLINE_VARIANT};
    border-radius: 0px;
    padding: 4px 0px;
}}
QMenu::item {{
    padding: 6px 24px 6px 12px;
    border-radius: 0px;
}}
QMenu::item:selected {{
    background: {PRIMARY_CONTAINER};
    color: {ON_PRIMARY};
}}
QMenu::separator {{
    height: 1px;
    background: {OUTLINE_VARIANT};
    margin: 4px 8px;
}}

/* ── Toolbar ───────────────────────────────────────────── */
QToolBar {{
    background: {SURFACE_CONTAINER_LOW};
    border: none;
    border-bottom: 1px solid {OUTLINE_VARIANT};
    spacing: 2px;
    padding: 2px;
}}
QToolBar::separator {{
    width: 1px;
    background: {OUTLINE_VARIANT};
    margin: 4px 4px;
}}

/* ── Dock Widgets ──────────────────────────────────────── */
QDockWidget {{
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
    border: none;
}}
QDockWidget::title {{
    background: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE_MUTED};
    font-size: 11px;
    font-weight: 600;
    text-transform: uppercase;
    padding: 6px 8px;
    border: none;
    border-bottom: 1px solid {OUTLINE_VARIANT};
}}

/* ── Buttons ───────────────────────────────────────────── */
QPushButton {{
    background: {SURFACE_CONTAINER_HIGHEST};
    color: {ON_SURFACE};
    border: 1px solid transparent;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 6px 14px;
    font-weight: 500;
    min-height: 20px;
}}
QPushButton:hover {{
    background: {SURFACE_BRIGHT};
    border-bottom: 2px solid {PRIMARY};
    color: {PRIMARY};
}}
QPushButton:pressed {{
    background: {SURFACE_CONTAINER};
    border-bottom: 2px solid {PRIMARY_CONTAINER};
    padding-top: 7px;
    padding-bottom: 5px;
}}
QPushButton:focus {{
    border: 1px solid {PRIMARY};
    border-bottom: 2px solid {PRIMARY};
}}
QPushButton:disabled {{
    color: {ON_SURFACE_MUTED};
    background: {SURFACE_CONTAINER};
    border-bottom: 2px solid transparent;
}}
QPushButton:checked {{
    background: {PRIMARY_CONTAINER};
    color: {ON_PRIMARY};
    border-bottom: 2px solid {PRIMARY};
}}

/* ── Tool Buttons (toolbar) ─────────────────────────────── */
QToolBar QToolButton {{
    background-color: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE};
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 6px 10px;
    min-width: 28px;
    min-height: 28px;
    font-weight: 500;
}}
QToolBar QToolButton:hover {{
    background-color: {SURFACE_BRIGHT};
    border-bottom: 2px solid {PRIMARY};
    color: {PRIMARY};
}}
QToolBar QToolButton:pressed {{
    background-color: {SURFACE_CONTAINER};
    border-bottom: 2px solid {PRIMARY_CONTAINER};
}}
QToolBar QToolButton:checked {{
    background-color: {PRIMARY_CONTAINER};
    color: {ON_PRIMARY};
    border-bottom: 2px solid {PRIMARY};
}}

/* ── Line Edit / Text Edit ─────────────────────────────── */
QLineEdit, QTextEdit, QPlainTextEdit {{
    background: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE};
    border: none;
    border-bottom: 1px solid {ON_SURFACE_MUTED};
    border-radius: 0px;
    padding: 4px 6px;
    selection-background-color: {SECONDARY_CONTAINER};
}}
QLineEdit:focus, QTextEdit:focus, QPlainTextEdit:focus {{
    border-bottom: 1px solid {PRIMARY};
}}

/* ── Spin Box / Combo Box ──────────────────────────────── */
QSpinBox, QDoubleSpinBox {{
    background: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE};
    border: none;
    border-bottom: 1px solid {ON_SURFACE_MUTED};
    border-radius: 0px;
    padding: 3px 6px;
}}
QSpinBox:focus, QDoubleSpinBox:focus {{
    border-bottom: 1px solid {PRIMARY};
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
    background: {SURFACE_CONTAINER_HIGHEST};
    border: none;
    border-radius: 0px;
    width: 16px;
}}
QSpinBox::up-button:hover, QSpinBox::down-button:hover,
QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{
    background: {SURFACE_BRIGHT};
}}

QComboBox {{
    background: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE};
    border: none;
    border-bottom: 1px solid {ON_SURFACE_MUTED};
    border-radius: 0px;
    padding: 4px 8px;
}}
QComboBox:focus {{
    border-bottom: 1px solid {PRIMARY};
}}
QComboBox::drop-down {{
    border: none;
    border-radius: 0px;
    background: {SURFACE_CONTAINER_HIGHEST};
    width: 20px;
}}
QComboBox QAbstractItemView {{
    background: {SURFACE_CONTAINER};
    color: {ON_SURFACE};
    border: 1px solid {OUTLINE_VARIANT};
    border-radius: 0px;
    selection-background-color: {PRIMARY_CONTAINER};
    selection-color: {ON_PRIMARY};
}}
QComboBox::down-arrow {{
    image: none;
    width: 0;
    height: 0;
    border-left: 5px solid transparent;
    border-right: 5px solid transparent;
    border-top: 6px solid {ON_SURFACE_VARIANT};
}}
QComboBox::down-arrow:hover {{
    border-top-color: {PRIMARY};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: none;
    width: 0;
    height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-bottom: 5px solid {ON_SURFACE_VARIANT};
}}
QSpinBox::up-arrow:hover, QDoubleSpinBox::up-arrow:hover {{
    border-bottom-color: {PRIMARY};
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: none;
    width: 0;
    height: 0;
    border-left: 4px solid transparent;
    border-right: 4px solid transparent;
    border-top: 5px solid {ON_SURFACE_VARIANT};
}}
QSpinBox::down-arrow:hover, QDoubleSpinBox::down-arrow:hover {{
    border-top-color: {PRIMARY};
}}

/* ── List / Tree / Table ───────────────────────────────── */
QListWidget, QListView {{
    background: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE};
    border: none;
    border-radius: 0px;
    outline: none;
}}
QListWidget::item, QListView::item {{
    padding: 4px 8px;
    border-radius: 0px;
    border: none;
}}
QListWidget::item:selected, QListView::item:selected {{
    background: {SECONDARY_CONTAINER};
    color: {ON_SECONDARY_CONTAINER};
}}
QListWidget::item:hover, QListView::item:hover {{
    background: {SURFACE_BRIGHT};
}}

QTreeWidget, QTreeView {{
    background: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE};
    border: none;
    border-radius: 0px;
    outline: none;
}}
QTreeWidget::item, QTreeView::item {{
    padding: 3px 6px;
    border-radius: 0px;
}}
QTreeWidget::item:selected, QTreeView::item:selected {{
    background: {SECONDARY_CONTAINER};
    color: {ON_SECONDARY_CONTAINER};
}}

QTableWidget, QTableView {{
    background: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE};
    border: none;
    border-radius: 0px;
    gridline-color: {OUTLINE_VARIANT};
    alternate-background-color: {SURFACE_CONTAINER};
    outline: none;
}}
QTableWidget::item, QTableView::item {{
    padding: 4px 6px;
    border-radius: 0px;
}}
QTableWidget::item:selected, QTableView::item:selected {{
    background: {SECONDARY_CONTAINER};
    color: {ON_SECONDARY_CONTAINER};
}}

QHeaderView::section {{
    background: {SURFACE_CONTAINER};
    color: {ON_SURFACE_VARIANT};
    border: none;
    border-right: 1px solid {OUTLINE_VARIANT};
    border-bottom: 1px solid {OUTLINE_VARIANT};
    padding: 4px 8px;
    font-weight: 600;
    font-size: 11px;
    border-radius: 0px;
}}

/* ── Tab Bar ───────────────────────────────────────────── */
QTabWidget::pane {{
    border: none;
    border-top: 1px solid {OUTLINE_VARIANT};
    background: {SURFACE};
}}
QTabBar::tab {{
    background: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE_VARIANT};
    border: none;
    border-bottom: 2px solid transparent;
    padding: 6px 16px;
    font-size: 11px;
    font-weight: 500;
    border-radius: 0px;
}}
QTabBar::tab:selected {{
    background: {SURFACE_CONTAINER};
    color: {ON_SURFACE};
    border-bottom: 2px solid {PRIMARY};
}}
QTabBar::tab:hover:!selected {{
    background: {SURFACE_BRIGHT};
    color: {ON_SURFACE};
}}

/* ── Scroll Bars ───────────────────────────────────────── */
QScrollBar:vertical {{
    background: {SURFACE};
    width: 8px;
    margin: 0;
    border: none;
    border-radius: 0px;
}}
QScrollBar::handle:vertical {{
    background: {SURFACE_BRIGHT};
    min-height: 30px;
    border-radius: 0px;
}}
QScrollBar::handle:vertical:hover {{
    background: {SECONDARY};
}}
QScrollBar::handle:vertical:pressed {{
    background: {PRIMARY_CONTAINER};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0px;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: none;
}}

QScrollBar:horizontal {{
    background: {SURFACE};
    height: 8px;
    margin: 0;
    border: none;
    border-radius: 0px;
}}
QScrollBar::handle:horizontal {{
    background: {SURFACE_BRIGHT};
    min-width: 30px;
    border-radius: 0px;
}}
QScrollBar::handle:horizontal:hover {{
    background: {SECONDARY};
}}
QScrollBar::handle:horizontal:pressed {{
    background: {PRIMARY_CONTAINER};
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0px;
}}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
    background: none;
}}

/* ── Sliders ───────────────────────────────────────────── */
QSlider::groove:horizontal {{
    background: {SURFACE_BRIGHT};
    height: 4px;
    border-radius: 0px;
}}
QSlider::handle:horizontal {{
    background: {PRIMARY_CONTAINER};
    width: 12px;
    height: 12px;
    margin: -4px 0;
    border-radius: 0px;
}}
QSlider::groove:vertical {{
    background: {SURFACE_BRIGHT};
    width: 4px;
    border-radius: 0px;
}}
QSlider::handle:vertical {{
    background: {PRIMARY_CONTAINER};
    width: 12px;
    height: 12px;
    margin: 0 -4px;
    border-radius: 0px;
}}
QSlider::handle:horizontal:hover {{
    background: {PRIMARY};
    border: 1px solid {PRIMARY};
}}
QSlider::handle:horizontal:pressed {{
    background: {PRIMARY};
    border: 2px solid {ON_SURFACE};
}}
QSlider::handle:vertical:hover {{
    background: {PRIMARY};
    border: 1px solid {PRIMARY};
}}
QSlider::handle:vertical:pressed {{
    background: {PRIMARY};
    border: 2px solid {ON_SURFACE};
}}

/* ── Progress Bar ──────────────────────────────────────── */
QProgressBar {{
    background: {SURFACE_CONTAINER_LOW};
    border: none;
    border-radius: 0px;
    text-align: center;
    color: {ON_SURFACE};
    font-size: 11px;
    min-height: 16px;
}}
QProgressBar::chunk {{
    background: {SUCCESS};
    border-radius: 0px;
}}

/* ── Check Box / Radio Button ──────────────────────────── */
QCheckBox {{
    spacing: 6px;
    color: {ON_SURFACE};
}}
QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {ON_SURFACE_MUTED};
    border-radius: 0px;
    background: {SURFACE_CONTAINER_LOW};
}}
QCheckBox::indicator:checked {{
    background: {PRIMARY_CONTAINER};
    border-color: {PRIMARY_CONTAINER};
}}
QCheckBox::indicator:hover {{
    border-color: {PRIMARY};
}}
QCheckBox::indicator:pressed {{
    background: {SURFACE_BRIGHT};
    border-color: {PRIMARY};
}}
QCheckBox::indicator:indeterminate {{
    background: {SECONDARY};
    border-color: {SECONDARY};
}}

QRadioButton {{
    spacing: 6px;
    color: {ON_SURFACE};
}}
QRadioButton::indicator {{
    width: 14px;
    height: 14px;
    border: 1px solid {ON_SURFACE_MUTED};
    border-radius: 0px;
    background: {SURFACE_CONTAINER_LOW};
}}
QRadioButton::indicator:checked {{
    background: {PRIMARY_CONTAINER};
    border-color: {PRIMARY_CONTAINER};
}}
QRadioButton::indicator:hover {{
    border-color: {PRIMARY};
}}
QRadioButton::indicator:pressed {{
    background: {SURFACE_BRIGHT};
    border-color: {PRIMARY};
}}

/* ── Group Box ─────────────────────────────────────────── */
QGroupBox {{
    border: 1px solid {OUTLINE_VARIANT};
    border-top: 2px solid {SECONDARY_CONTAINER};
    margin-top: 8px;
    padding-top: 12px;
    background: {SURFACE_CONTAINER_LOW};
    font-weight: 600;
    border-radius: 0px;
}}
QGroupBox::title {{
    subcontrol-origin: margin;
    subcontrol-position: top left;
    color: {ON_SURFACE_MUTED};
    font-size: 11px;
    padding: 0 4px;
}}

/* ── Tooltip ───────────────────────────────────────────── */
QToolTip {{
    background: {INVERSE_SURFACE};
    color: {INVERSE_ON_SURFACE};
    border: none;
    border-radius: 0px;
    padding: 4px 8px;
    font-size: 11px;
}}

/* ── Splitter ──────────────────────────────────────────── */
QSplitter::handle {{
    background: {OUTLINE_VARIANT};
    width: 1px;
    height: 1px;
}}

/* ── Status Bar ────────────────────────────────────────── */
QStatusBar {{
    background: {SURFACE_CONTAINER_LOW};
    color: {ON_SURFACE_VARIANT};
    border-top: 1px solid {OUTLINE_VARIANT};
    font-size: 11px;
}}
QStatusBar::item {{
    border: none;
}}

/* ── Dialog ────────────────────────────────────────────── */
QDialog {{
    background: {SURFACE_CONTAINER};
    border-radius: 0px;
}}

/* ── Label (default) ───────────────────────────────────── */
QLabel {{
    background: transparent;
    border: none;
}}
"""
