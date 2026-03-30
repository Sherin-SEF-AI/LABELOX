# LABELOX

**AI-Powered Data Annotation Platform for Computer Vision**

LABELOX is a production-grade, AI-assisted annotation platform built for computer vision datasets. Designed for small teams (2-5 annotators) working on autonomous vehicle, robotics, and surveillance datasets.

**Author:** Sherin Joseph Roy
**Repository:** [https://github.com/Sherin-SEF-AI/LABELOX.git](https://github.com/Sherin-SEF-AI/LABELOX.git)
**License:** MIT

![LABELOX Demo](assets/demo.gif)

---

## Table of Contents

- [Features](#features)
- [Screenshots](#screenshots)
- [System Requirements](#system-requirements)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [User Guide](#user-guide)
  - [Creating a Project](#1-creating-a-project)
  - [Importing Images](#2-importing-images)
  - [Annotation Tools](#3-annotation-tools)
  - [AI-Powered Features](#4-ai-powered-features)
  - [Label Management](#5-label-management)
  - [Image Navigation](#6-image-navigation)
  - [Review Workflow](#7-review-workflow)
  - [Validation](#8-validation)
  - [Export](#9-export)
  - [Import Annotations](#10-import-annotations)
  - [Timeline and Video Sequences](#11-timeline-and-video-sequences)
  - [Similarity Search](#12-similarity-search)
  - [Statistics and Analytics](#13-statistics-and-analytics)
  - [Preferences and Settings](#14-preferences-and-settings)
- [Keyboard Shortcuts](#keyboard-shortcuts)
- [Command-Line Options](#command-line-options)
- [Project Structure](#project-structure)
- [Tech Stack](#tech-stack)
- [Web Application (Planned)](#web-application-planned)
- [Contributing](#contributing)

---

## Features

### Annotation Tools
- **Bounding Box** -- Rectangle annotations with drag-to-draw
- **Polygon** -- Multi-point closed shapes for irregular objects
- **Smart Polygon** -- SAM-assisted polygon with automatic edge refinement
- **Mask/SAM** -- Click-to-segment using Segment Anything Model
- **Polyline** -- Open path annotations for lanes, edges, boundaries
- **Keypoint** -- Skeleton annotations with visibility states (visible/occluded/invisible)
- **Cuboid 3D** -- 8-point 3D bounding boxes with perspective rendering
- **Classification** -- Image-level scene tagging

### AI-Powered Features
- **Auto-Annotation (YOLOv8)** -- Batch inference with 5 model sizes (nano to xlarge)
- **SAM Click-to-Mask** -- Interactive segmentation with positive/negative click prompts
- **CLIP Similarity Search** -- Find visually similar images and transfer labels
- **Active Learning** -- Smart queue that prioritizes uncertain/novel images
- **Scene Classification** -- Zero-shot classification into 11 scene categories
- **Object Tracking** -- IoU-based multi-object tracking across video frames

### Export Formats
- YOLO (with `dataset.yaml`, train/val split)
- COCO JSON (full schema with segmentation and keypoints)
- CVAT XML (boxes, polygons, polylines)
- Pascal VOC (per-image XML)
- CSV (flat format with all metadata)

### Import Formats
- YOLO label files
- COCO JSON
- CVAT XML
- Pascal VOC
- ROVIX video session format

### Workflow
- **Review/QA** -- Three-tier decisions: Approve, Reject, Needs Work
- **Validation** -- 6 automated quality checks (tiny boxes, overlaps, missing detections, etc.)
- **Multi-select** -- Rubber-band and Shift+click selection with batch operations
- **Copy/Paste** -- Duplicate annotations across images
- **Undo/Redo** -- 50-level undo stack per image
- **Arrow Key Nudge** -- Pixel-precise annotation positioning
- **Snap-to-Edge** -- Snap to existing annotation edges and grid lines
- **Per-class Visibility** -- Show/hide annotation layers by class
- **Right-click Context Menu** -- Delete, Copy, Change Label, Properties

### UI
- **Synthetic Architect** dark theme with industrial precision aesthetic
- **Keyboard-first** workflow with 30+ shortcuts
- **Thumbnail grid** and list view modes
- **Timeline** with keyframe scrubber for video sequences
- **Dock layout** that saves/restores on restart
- **Fullscreen mode** (F11)
- **Splash screen** on startup

---

## System Requirements

- **OS:** Linux (Ubuntu 22.04+), macOS, Windows 10+
- **Python:** 3.11 or later
- **RAM:** 8 GB minimum (16 GB recommended for large models)
- **GPU:** NVIDIA GPU with CUDA recommended for AI features (CPU fallback available)
- **Storage:** 2 GB for application + models

---

## Installation

### Option 1: Automated Setup

```bash
git clone https://github.com/Sherin-SEF-AI/LABELOX.git
cd LABELOX
chmod +x setup.sh
./setup.sh
```

The setup script will:
1. Check Python version (3.11+ required)
2. Create a virtual environment (`.venv`)
3. Install all dependencies
4. Download SAM and CLIP models from HuggingFace
5. Initialize the SQLite database
6. Create required directories

### Option 2: Manual Setup

```bash
git clone https://github.com/Sherin-SEF-AI/LABELOX.git
cd LABELOX

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Initialize database
python3 -c "from core.database import init_db; init_db()"

# Create data directories
mkdir -p data/projects data/models
```

---

## Quick Start

### Launch the Application

```bash
# Activate virtual environment (if using venv)
source .venv/bin/activate

# Launch LABELOX
python3 desktop/main.py
```

### First Run

1. The application will display a splash screen while loading
2. Enter your annotator name when prompted (saved for future sessions)
3. Create a new project: **File > New Project** (Ctrl+N)
4. Import images: **File > Import Images** (Ctrl+I)
5. Define label classes in the **Labels** panel (right side)
6. Select an annotation tool and start annotating
7. Save your work: **Ctrl+S**

---

## User Guide

### 1. Creating a Project

1. Go to **File > New Project** or press **Ctrl+N**
2. Enter a project name and optional description
3. Select annotation types to enable (bbox, polygon, mask, etc.)
4. Click **Create**

To open an existing project: **File > Open Project** (Ctrl+O) or use the **Recent Projects** submenu.

To close the current project: **File > Close Project** (Ctrl+W).

### 2. Importing Images

**From Files:**
1. Go to **File > Import Images** (Ctrl+I)
2. Select image files (JPG, PNG, BMP, TIFF, WebP) or folders
3. Images are registered in the database and appear in the Image Browser

**Drag and Drop:**
- Drag image files or folders directly onto the application window

**Supported Formats:** JPEG, PNG, BMP, TIFF, WebP

### 3. Annotation Tools

Select tools from the toolbar at the top of the window or use keyboard shortcuts.

#### Bounding Box (B)
1. Press **B** or click the Bounding Box button
2. Click and drag on the image to draw a rectangle
3. Release to complete the annotation
4. Resize using the 8 handles around the box

#### Polygon (P)
1. Press **P** to activate
2. Click to place vertices
3. Double-click or click near the starting point to close the shape
4. Each vertex can be dragged to adjust

#### Smart Polygon (Shift+P)
1. Press **Shift+P** to activate
2. Draw a rough polygon outline
3. SAM automatically refines edges to follow object boundaries
4. Accept or redraw as needed

#### Mask/SAM (M)
1. Press **M** to activate SAM mode
2. **Left-click** to mark positive points (inside the object)
3. **Right-click** to mark negative points (outside the object)
4. The mask updates in real-time with each click
5. **Double-click** to accept the mask

#### Polyline (L)
1. Press **L** to activate
2. Click to place points along the line
3. Double-click to finish (open path)

#### Keypoint (K)
1. Press **K** to activate
2. Click to place keypoints on the image
3. Each point has a visibility state: visible, occluded, or invisible
4. Skeleton connections are drawn automatically

#### Cuboid 3D (C)
1. Press **C** to activate
2. Click 8 points to define the front face (4 points) and back face (4 points)
3. Perspective connection lines are drawn automatically
4. Front face rendered in amber, back face in blue

#### Classification (F)
1. Press **F** to activate
2. Select a classification label from the panel
3. The entire image is tagged with that class

#### Common Operations
- **Select (V):** Click to select an annotation, drag to move it
- **Multi-select:** Hold **Shift** and click to add/remove from selection, or drag a rubber-band rectangle
- **Delete:** Select annotation(s) and press **Delete**
- **Copy/Paste:** **Ctrl+C** to copy, **Ctrl+V** to paste (with small offset)
- **Arrow nudge:** Use arrow keys to move selected annotation by 1 pixel
- **Right-click:** Context menu with Delete, Copy, Change Label, Properties
- **Snap-to-edge:** Annotations snap to edges of existing annotations and grid lines while drawing

### 4. AI-Powered Features

#### Auto-Annotation (YOLOv8)
1. Go to **AI > Auto-Annotate** or click the Auto-Annotate button in the toolbar
2. Select target: **All unlabeled**, **Selected images**, or **All in project**
3. Choose a YOLO model size (nano = fastest, xlarge = most accurate)
4. Set confidence threshold (default 0.25)
5. Click **Run** -- processing happens in a background thread
6. Review auto-generated bounding boxes (marked with confidence scores)

**Custom Models:** Browse for your own `.pt` model file using the "..." button in Tool Settings.

#### SAM Click-to-Mask
- Works automatically in **Mask/SAM (M)** tool mode
- Model loads on first use and is cached for the session
- Runs in a background thread -- UI remains responsive
- Supports multi-point refinement with positive and negative clicks

#### Smart Queue (Active Learning)
1. In the Image Browser, click **Smart Queue**
2. Images are re-ordered by annotation priority:
   - High uncertainty (YOLO detections with borderline confidence)
   - Novel scenes (dissimilar from already-annotated images via CLIP)
3. Priority scores shown as badges: `[!]` high, `[~]` medium, `[.]` low

#### Scene Classification
- Zero-shot classification using CLIP
- 11 scene categories: urban road, highway, residential, rural, intersection, parking, indoor, construction, waterlogged, speed bump zone
- Shown in the Properties panel for each image

### 5. Label Management

The **Labels** panel (right side) manages annotation classes.

#### Adding a Label Class
1. Click **+ Add**
2. Enter a class name (e.g., "car", "pedestrian", "traffic_sign")
3. Choose a color from the color picker
4. The class is added to the project

#### Assigning Labels
- **Before drawing:** Click a label class in the panel to make it active, then draw
- **Number keys (1-9):** Quick-assign the Nth label class
- **Reassigning:** Select an annotation, then press 1-9 to change its class
- **From Properties panel:** Use the label dropdown to reassign

#### Visibility Toggle
- **Right-click** a label class and select **Hide/Show** to toggle visibility on the canvas
- **Show All / Hide All** buttons toggle all classes at once
- Hidden annotations are not rendered but remain in the data

### 6. Image Navigation

#### Image Browser (Left Panel)
- **Search:** Type in the search box to filter by filename
- **Filter:** Dropdown to show All, Unlabeled, In Progress, Annotated, Reviewed, Rejected, Skipped
- **Sort:** By name, annotation count, or status
- **View mode:** Toggle between List and Grid (thumbnail) view
- **Go to:** Type an image number in the spinbox to jump directly
- **Pagination:** Navigate pages with < > buttons (200 images per page)

#### Navigation Shortcuts
- **D** -- Next image
- **A** -- Previous image
- **Space** -- Mark as complete and advance

#### Zoom and Pan
- **Scroll wheel** -- Zoom in/out
- **Ctrl+=** -- Zoom in
- **Ctrl+-** -- Zoom out
- **Ctrl+0** -- Fit to view
- **Ctrl+J** -- Zoom to selection (fit view to selected annotations)
- **Middle-mouse drag** -- Pan the canvas
- **F11** -- Toggle fullscreen
- **G** -- Toggle grid overlay

### 7. Review Workflow

The review system provides QA oversight for annotation quality.

#### Setting Up Review
1. Open the **Review** panel (right side)
2. Click **Load Review Queue** to populate the queue
3. Filter: **All annotators** or **Low confidence first** (prioritizes uncertain auto-annotations)

#### Reviewing Images
For each image in the queue:
1. Examine annotations on the canvas
2. Choose an action:
   - **APPROVE [Y]** -- Marks image as reviewed, passes QA
   - **REJECT [N]** -- Sends image back to the annotator with a reason
   - **EDIT [E]** -- Mark as needs work, edit annotations directly
   - **SKIP [X]** -- Skip to next without making a decision
3. Select a rejection reason if rejecting: Missing labels, Wrong class, Poor boundary, Overlap issues, etc.

#### Batch Operations
- **Batch Approve All** -- Approve all remaining images in the queue (with confirmation dialog)

### 8. Validation

Automated quality checks catch common annotation errors.

1. Go to **Tools > Validate** (Ctrl+Shift+V)
2. Click **Run Validation**
3. Results show issues grouped by severity:

| Check | Severity | What It Catches |
|-------|----------|-----------------|
| Tiny boxes | Warning | Annotations smaller than 0.5% of image area |
| Oversized boxes | Warning | Annotations larger than 80% of image area |
| Extreme aspect ratio | Warning | Width/height ratio exceeding 10:1 |
| Same-class overlaps | Error | IoU > 0.7 between annotations of the same class |
| Low confidence | Error | Auto-annotations with confidence below 0.3 |
| Missing detections | Error | High-confidence YOLO detections without matching annotations |

4. Double-click any issue to navigate directly to that image and annotation

### 9. Export

Export your annotated dataset in industry-standard formats.

1. Go to **File > Export** (Ctrl+E)
2. Select output format:
   - **YOLO** -- `images/` + `labels/` directories with `dataset.yaml`
   - **COCO JSON** -- Full COCO schema with categories, images, annotations
   - **CVAT XML** -- Compatible with CVAT annotation tool
   - **Pascal VOC** -- Per-image XML files
   - **CSV** -- Flat file with all metadata
3. Choose output directory
4. Configure options:
   - **Include images** -- Copy image files to output
   - **Include auto-annotations** -- Include AI-generated annotations
   - **Only reviewed images** -- Export only QA-approved images
   - **Train/Val split** -- Configurable ratio (default 80/20)
5. Click **Export** -- runs in the background with progress feedback

### 10. Import Annotations

Import annotations from other tools or previous exports.

1. Go to **File > Import Annotations** (Ctrl+Shift+I)
2. Select format: YOLO, COCO JSON, CVAT XML, Pascal VOC, or ROVIX
3. Browse to the annotation file or directory
4. Annotations are matched to existing images by filename
5. Coordinates are automatically normalized

### 11. Timeline and Video Sequences

The **Timeline** panel (bottom) supports video frame sequences.

#### Playback Controls
- **|<** -- Jump to first frame
- **<** -- Previous frame
- **>** (Play/Pause) -- Auto-advance through frames
- **>** -- Next frame
- **>|** -- Jump to last frame

#### Speed Control
- **-/+** buttons cycle through: 1, 2, 5, 10, 15, 24, 30 fps
- **LOOP** -- Toggle continuous playback

#### Keyframes
- **SET KF** -- Mark current frame as a keyframe
- **COPY FWD** -- Copy annotations to the next frame
- **INTERP** -- Interpolate annotations between keyframes

#### Scrubber
- Click or drag the scrubber bar to seek to any frame
- Yellow heatmap shows annotation density across the sequence
- Blue markers indicate keyframes

### 12. Similarity Search

Find visually similar images using CLIP embeddings.

1. Open the **Similarity** panel (right side)
2. Click **Build Index** to compute CLIP embeddings for all images (one-time)
3. Click **Find Similar** on any image
4. Results show the most visually similar images with similarity scores
5. Click **Suggest Labels** to transfer annotations from similar images (with confirmation dialog)

### 13. Statistics and Analytics

#### Statistics Panel
- **Completion metrics:** Total images, annotated, reviewed, remaining
- **Donut chart:** Visual breakdown by status
- **Bar chart:** Annotations per class
- **Annotator productivity:** Per-person image count, annotation count, accuracy
- Auto-refreshes every 10 seconds when visible

#### Analytics Panel
- **Spatial density heatmap:** Where in the image annotations concentrate
- **Class co-occurrence matrix:** Which classes appear together
- **Per-image annotation counts table**

### 14. Preferences and Settings

Open **Edit > Preferences** (Ctrl+,) to configure:

| Setting | Description |
|---------|-------------|
| Annotator Name | Your identity shown in annotations and status bar |
| Auto-save | Automatically save when navigating between images |
| Default YOLO Model | Model used for auto-annotation (nano to xlarge) |
| Grid Divisions | Number of grid lines when grid overlay is enabled |
| Undo Stack Limit | Maximum undo history depth (default 50) |

#### Tool Settings Panel
- **Annotation Opacity** -- Slider to control fill transparency (0-255)
- **Show Labels** -- Toggle annotation label text on/off
- **Show Confidence** -- Toggle confidence percentage on/off
- **Confidence Filter** -- Hide auto-annotations below a threshold
- **Min BBox Size** -- Minimum bounding box size in pixels

---

## Keyboard Shortcuts

### Tool Selection
| Key | Tool |
|-----|------|
| V | Select (move, edit) |
| B | Bounding Box |
| P | Polygon |
| Shift+P | Smart Polygon (SAM-assisted) |
| M | Mask / SAM |
| L | Polyline |
| K | Keypoint |
| C | Cuboid 3D |
| F | Classification |

### Navigation
| Key | Action |
|-----|--------|
| D | Next image |
| A | Previous image |
| Space | Mark complete and advance |
| Tab | Cycle through annotations |
| 1-9 | Assign Nth label class |

### Editing
| Key | Action |
|-----|--------|
| Ctrl+Z | Undo |
| Ctrl+Y | Redo |
| Ctrl+C | Copy annotation |
| Ctrl+V | Paste annotation |
| Ctrl+A | Select all |
| Delete | Delete selected |
| Escape | Cancel current operation |
| Arrow keys | Nudge selected annotation |

### View
| Key | Action |
|-----|--------|
| Ctrl+= | Zoom in |
| Ctrl+- | Zoom out |
| Ctrl+0 | Fit to view |
| Ctrl+J | Zoom to selection |
| F11 | Fullscreen toggle |
| G | Toggle grid overlay |

### File Operations
| Key | Action |
|-----|--------|
| Ctrl+N | New project |
| Ctrl+O | Open project |
| Ctrl+I | Import images |
| Ctrl+Shift+I | Import annotations |
| Ctrl+E | Export |
| Ctrl+S | Save annotations |
| Ctrl+W | Close project |
| Ctrl+, | Preferences |
| Ctrl+Q | Quit |

### Review (when Review panel is focused)
| Key | Action |
|-----|--------|
| Y | Approve |
| N | Reject |
| E | Edit / Needs Work |
| X | Skip |

---

## Command-Line Options

```bash
python3 desktop/main.py [OPTIONS]

Options:
  --project NAME    Auto-open a project by name or ID on launch
  --debug           Enable debug-level console logging
  --help            Show help message
```

**Examples:**
```bash
# Normal launch
python3 desktop/main.py

# Launch with verbose logging
python3 desktop/main.py --debug

# Auto-open a specific project
python3 desktop/main.py --project "kalamasery"
```

---

## Project Structure

```
LABELOX/
├── core/                          # Shared business logic (no UI imports)
│   ├── models.py                  # Pydantic v2 data models
│   ├── database.py                # SQLAlchemy ORM + SQLite
│   ├── annotation_engine.py       # CRUD for annotations
│   ├── auto_annotator.py          # YOLOv8 batch inference
│   ├── sam_engine.py              # SAM click-to-mask
│   ├── similarity_engine.py       # CLIP embeddings + FAISS index
│   ├── classifier.py              # Zero-shot scene classification
│   ├── active_learner.py          # Priority scoring
│   ├── tracker.py                 # Multi-object tracking
│   ├── exporter.py                # 5 export formats
│   ├── importer.py                # 5 import formats
│   ├── validator.py               # 6 quality checks
│   ├── review_engine.py           # QA workflow
│   ├── project_manager.py         # Project CRUD
│   ├── image_manager.py           # Image operations
│   ├── stats_engine.py            # Metrics computation
│   ├── analytics.py               # Spatial density + co-occurrence
│   └── utils.py                   # IoU, bbox transforms, helpers
│
├── desktop/                       # PyQt6 desktop application
│   ├── main.py                    # Entry point (CLI args, splash, logging)
│   ├── app.py                     # AppState (central state container)
│   ├── mainwindow.py              # Main window, menus, docks, shortcuts
│   ├── theme.py                   # Synthetic Architect dark theme
│   ├── workers.py                 # Background QThread workers
│   └── widgets/                   # UI components
│       ├── annotation_canvas.py   # Drawing surface (zoom, pan, tools)
│       ├── image_browser.py       # Thumbnail grid with filters
│       ├── label_panel.py         # Label class management
│       ├── properties_panel.py    # Annotation coordinate editor
│       ├── toolbar.py             # Tool settings (opacity, filters)
│       ├── timeline_widget.py     # Video frame scrubber
│       ├── review_widget.py       # QA review queue
│       ├── stats_widget.py        # Annotator statistics
│       ├── analytics_widget.py    # Heatmaps and co-occurrence
│       ├── similarity_widget.py   # CLIP search results
│       ├── validator_widget.py    # Validation results table
│       ├── export_widget.py       # Export dialog
│       ├── auto_annotate_widget.py# YOLO batch dialog
│       ├── import_annotations_widget.py
│       ├── project_panel.py       # New/Open project dialogs
│       └── preferences_dialog.py  # Settings dialog
│
├── web/                           # Web application (planned)
│   ├── backend/                   # FastAPI REST API
│   └── frontend/                  # React + Vite frontend
│
├── data/                          # Runtime data (created on first run)
│   ├── labelox.db                 # SQLite database
│   └── projects/                  # Project files
│
├── setup.sh                       # Automated setup script
├── requirements.txt               # Desktop dependencies
├── requirements-web.txt           # Web dependencies
├── pyproject.toml                 # Package metadata
├── CLAUDE.md                      # Project specification
└── README.md                      # This file
```

---

## Tech Stack

### Desktop Application
| Component | Technology |
|-----------|------------|
| UI Framework | PyQt6 |
| Image Processing | Pillow, OpenCV |
| Object Detection | YOLOv8 (ultralytics) |
| Segmentation | Segment Anything Model (SAM) |
| Similarity Search | CLIP + FAISS |
| Deep Learning | PyTorch, torchvision |
| Database | SQLite via SQLAlchemy |
| Data Models | Pydantic v2 |
| Logging | Loguru |
| Config | TOML, QSettings |

### Shared Core
- All AI models loaded once and cached for the session
- All annotation logic is framework-agnostic (no UI imports in `core/`)
- Both desktop and web targets share identical business logic

---

## Web Application (Planned)

The web application is designed for real-time multi-user collaboration.

**Planned Stack:**
- **Backend:** FastAPI + PostgreSQL + Redis + Celery
- **Frontend:** React 18 + Vite + TailwindCSS + Konva.js + Zustand
- **Real-time:** WebSocket for live collaboration sync

**Status:** Architecture defined, implementation pending. Desktop app is the primary delivery target.

---

## Database

LABELOX uses SQLite for local storage with SQLAlchemy ORM.

**Tables:**
| Table | Purpose |
|-------|---------|
| projects | Project metadata and settings |
| label_classes | Label definitions (name, color, hotkey, annotation types) |
| images | Image records with status, dimensions, blur score, scene class |
| annotations | All annotation geometries stored as JSON |
| annotators | Team member profiles and roles |
| sequences | Video frame sequence metadata |
| review_history | QA decisions with timestamps |
| annotation_sessions | Time tracking for productivity |
| export_history | Export audit trail |

**Location:** `data/labelox.db` (default) or configure via `$DATABASE_URL` environment variable.

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make your changes
4. Run syntax checks: `python3 -m py_compile desktop/main.py`
5. Commit: `git commit -m "Add my feature"`
6. Push: `git push origin feature/my-feature`
7. Open a Pull Request

### Development Setup

```bash
# Install with dev dependencies
pip install -e ".[dev]"

# Run linter
ruff check .

# Run tests
pytest
```

---

## Acknowledgments

- [Ultralytics](https://github.com/ultralytics/ultralytics) for YOLOv8
- [Meta AI](https://github.com/facebookresearch/segment-anything) for Segment Anything Model
- [OpenAI](https://github.com/openai/CLIP) for CLIP
- [PyQt6](https://www.riverbankcomputing.com/software/pyqt/) for the desktop UI framework

---

**Built with precision for computer vision teams.**
