"""
LABELOX Desktop — Application entry point.
"""

import argparse
import sys
import os

# Ensure project root is on path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loguru import logger


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        prog="labelox",
        description="LABELOX — AI-Powered Annotation Platform (Desktop)",
    )
    parser.add_argument(
        "--project",
        type=str,
        default=None,
        help="Project ID or name to auto-open on launch",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug-level console logging",
    )
    return parser.parse_args()


def _setup_logging(debug: bool) -> None:
    """Configure loguru sinks for stderr and file."""
    logger.remove()

    stderr_level = "DEBUG" if debug else "INFO"
    logger.add(
        sys.stderr,
        level=stderr_level,
        format="<green>{time:HH:mm:ss}</green> | <level>{level:<8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> - <level>{message}</level>",
    )

    # Determine log file path
    log_path: str | None = None
    try:
        log_dir = os.path.expanduser("~/.local/share/Labelox/")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir, "labelox.log")
    except OSError:
        log_path = "data/labelox.log"

    logger.add(
        log_path,
        rotation="10 MB",
        retention="7 days",
        level="INFO",
    )
    logger.debug(f"Log file: {log_path}")


def main():
    """Launch the LABELOX desktop application."""
    args = _parse_args()
    _setup_logging(args.debug)

    logger.info("Starting LABELOX Desktop")

    # Initialize database
    try:
        from core.database import init_db
        init_db()
        logger.info("Database initialized")
    except Exception as exc:
        print(f"[LABELOX] Fatal: failed to initialize database — {exc}", file=sys.stderr)
        sys.exit(1)

    # Launch Qt app
    from PyQt6.QtWidgets import QApplication, QSplashScreen
    from PyQt6.QtCore import Qt
    from PyQt6.QtGui import QPixmap, QColor, QPainter, QFont

    app = QApplication(sys.argv)
    app.setApplicationName("LABELOX")
    app.setOrganizationName("LABELOX")

    # --- Splash screen ---
    pixmap = QPixmap(480, 300)
    pixmap.fill(QColor("#1a1a2e"))

    painter = QPainter(pixmap)
    painter.setPen(QColor("white"))
    font = QFont("Arial", 36, QFont.Weight.Bold)
    painter.setFont(font)
    painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "LABELOX")
    painter.end()

    splash = QSplashScreen(pixmap)
    splash.showMessage(
        "Loading...",
        Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
        QColor("white"),
    )
    splash.show()
    app.processEvents()

    # Apply Synthetic Architect style (Fusion base + 50ms tooltip delay)
    from desktop.theme import SyntheticArchitectStyle
    app.setStyle(SyntheticArchitectStyle("Fusion"))

    from desktop.app import AppState
    from desktop.mainwindow import MainWindow

    state = AppState()

    # Auto-open project if requested
    if args.project:
        _auto_open_project(state, args.project)

    window = MainWindow(state)
    window.show()
    splash.finish(window)

    logger.info("Main window displayed")
    sys.exit(app.exec())


def _auto_open_project(state, project_ref: str) -> None:
    """Try to load a project by ID first, then by name."""
    from core.project_manager import get_project, list_projects

    # Try by ID
    proj = get_project(project_ref, state.db_session)
    if proj:
        state.project = proj
        logger.info(f"Auto-opened project by ID: {proj.name}")
        return

    # Try by name
    for proj in list_projects(state.db_session):
        if proj.name.lower() == project_ref.lower():
            state.project = proj
            logger.info(f"Auto-opened project by name: {proj.name}")
            return

    logger.warning(f"Project not found: {project_ref!r}")


if __name__ == "__main__":
    main()
