"""
LABELOX — Image import, thumbnail management, and sequence detection.
"""

from __future__ import annotations

import csv
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from loguru import logger
from sqlalchemy.orm import Session

from core.database import ImageDB, SequenceDB
from core.models import AutoAnnotateStatus, ImageRecord, ImageStatus
from core.utils import (
    SUPPORTED_EXTENSIONS,
    compute_blur_score,
    compute_md5,
    extract_exif,
    generate_thumbnail,
    get_file_size,
    get_image_dimensions,
    is_supported_image,
)


# ─── Progress callback type ──────────────────────────────

ProgressCallback = Callable[[int, int, str], None]  # (current, total, filename)


# ─── Import images ────────────────────────────────────────


def import_images(
    source_paths: list[str],
    project_id: str,
    db_session: Session,
    progress_callback: ProgressCallback | None = None,
) -> list[ImageRecord]:
    """
    Import images from files or folders.

    Per image:
    1. Validate file readable, not corrupted
    2. Read dimensions via PIL
    3. Compute MD5 hash — skip if already imported
    4. Generate 160x90 thumbnail
    5. Compute blur score (Laplacian variance)
    6. Extract EXIF metadata if present
    7. Detect sequences from filename patterns
    8. Insert ImageRecord into database
    """
    # Expand directories to file list
    all_files = _expand_paths(source_paths)
    if not all_files:
        logger.warning("No supported image files found in source paths")
        return []

    # Get existing MD5s for dedup
    existing_hashes = _get_existing_hashes(project_id, db_session)

    # Determine thumbnail directory
    project_dir = _get_project_dir(project_id)
    thumb_dir = os.path.join(project_dir, "thumbs")
    os.makedirs(thumb_dir, exist_ok=True)

    created: list[ImageRecord] = []
    total = len(all_files)

    for i, file_path in enumerate(all_files):
        file_name = os.path.basename(file_path)
        if progress_callback:
            progress_callback(i + 1, total, file_name)

        try:
            # 1. Validate
            if not is_supported_image(file_path):
                logger.debug(f"Skipping unsupported file: {file_name}")
                continue

            # 2. Read dimensions
            width, height = get_image_dimensions(file_path)

            # 3. MD5 dedup
            md5 = compute_md5(file_path)
            if md5 in existing_hashes:
                logger.debug(f"Skipping duplicate: {file_name} (MD5={md5[:8]}...)")
                continue
            existing_hashes.add(md5)

            # 4. Thumbnail
            thumb_path = os.path.join(thumb_dir, f"{md5}.jpg")
            if not os.path.exists(thumb_path):
                generate_thumbnail(file_path, thumb_path)

            # 5. Blur score
            try:
                blur = compute_blur_score(file_path)
            except Exception:
                blur = None

            # 6. EXIF
            exif = extract_exif(file_path)

            # 7. Build record
            file_size = get_file_size(file_path)
            now = datetime.now(timezone.utc)

            record = ImageRecord(
                project_id=project_id,
                file_path=os.path.abspath(file_path),
                file_name=file_name,
                width=width,
                height=height,
                file_size_bytes=file_size,
                thumbnail_path=thumb_path,
                blur_score=blur,
                metadata={"md5": md5, "exif": exif},
                created_at=now,
                updated_at=now,
            )

            # 8. Insert into DB
            db_row = ImageDB.from_pydantic(record)
            db_session.add(db_row)
            created.append(record)

        except Exception as e:
            logger.error(f"Failed to import {file_path}: {e}")
            continue

    # Commit all at once
    if created:
        db_session.commit()
        logger.info(f"Imported {len(created)}/{total} images into project {project_id}")

    # Detect sequences after import
    if created:
        _detect_and_assign_sequences(project_id, created, db_session)

    return created


# ─── Import from ROVIX EuRoC session ─────────────────────


def import_from_rovix_session(
    euroc_session_dir: str,
    project_id: str,
    cameras: list[str] | None = None,
    db_session: Session | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[ImageRecord]:
    """
    Import directly from ROVIX EuRoC format.
    Reads cam0/data/*.jpg + cam0/timestamps.csv
    Preserves timestamp_ns, frame_index, sequence_id.
    """
    if cameras is None:
        cameras = ["cam0"]

    all_records: list[ImageRecord] = []

    for cam in cameras:
        cam_dir = os.path.join(euroc_session_dir, cam)
        data_dir = os.path.join(cam_dir, "data")

        if not os.path.isdir(data_dir):
            logger.warning(f"Camera data dir not found: {data_dir}")
            continue

        # Read timestamps if available
        timestamps: dict[str, int] = {}
        ts_file = os.path.join(cam_dir, "timestamps.csv")
        if os.path.isfile(ts_file):
            timestamps = _read_euroc_timestamps(ts_file)

        # Collect image files sorted by name
        image_files = sorted(
            f for f in os.listdir(data_dir) if is_supported_image(f)
        )
        if not image_files:
            continue

        # Create a sequence for this camera
        sequence_id = f"{os.path.basename(euroc_session_dir)}_{cam}"

        # Import images with sequence metadata
        source_paths = [os.path.join(data_dir, f) for f in image_files]
        records = import_images(source_paths, project_id, db_session, progress_callback)

        # Assign sequence and frame metadata
        for idx, record in enumerate(records):
            fname_stem = Path(record.file_name).stem
            ts = timestamps.get(fname_stem)

            db_row = db_session.query(ImageDB).filter_by(id=record.id).first()
            if db_row:
                db_row.sequence_id = sequence_id
                db_row.frame_index = idx
                if ts is not None:
                    db_row.timestamp_ns = ts

        db_session.commit()
        all_records.extend(records)

    return all_records


# ─── Thumbnail access ────────────────────────────────────


def get_thumbnail(image_id: str, db_session: Session) -> str | None:
    """Return path to thumbnail, generate if missing."""
    db_row = db_session.query(ImageDB).filter_by(id=image_id).first()
    if not db_row:
        return None

    if db_row.thumbnail_path and os.path.exists(db_row.thumbnail_path):
        return db_row.thumbnail_path

    # Regenerate
    project_dir = _get_project_dir(db_row.project_id)
    thumb_dir = os.path.join(project_dir, "thumbs")
    md5 = compute_md5(db_row.file_path)
    thumb_path = os.path.join(thumb_dir, f"{md5}.jpg")

    try:
        generate_thumbnail(db_row.file_path, thumb_path)
        db_row.thumbnail_path = thumb_path
        db_session.commit()
        return thumb_path
    except Exception as e:
        logger.error(f"Failed to generate thumbnail for {image_id}: {e}")
        return None


# ─── Sequence detection ───────────────────────────────────

# Patterns that indicate sequential frames
_FRAME_PATTERNS = [
    re.compile(r"(\d{4,})"),           # 000001.jpg, frame000001.jpg
    re.compile(r"frame[_-]?(\d+)"),    # frame_001, frame-001, frame001
    re.compile(r"img[_-]?(\d+)"),      # img_001, img-001
]


def detect_sequences(
    images: list[ImageRecord],
) -> dict[str, list[str]]:
    """
    Group images into sequences by:
    1. Filename numeric pattern (000001, 000002...)
    2. Timestamp proximity (< 1s gap = same sequence)
    3. Parent folder grouping

    Returns: {sequence_id: [image_id, ...]}
    """
    if not images:
        return {}

    # Group by parent folder first
    folder_groups: dict[str, list[ImageRecord]] = {}
    for img in images:
        folder = os.path.dirname(img.file_path)
        folder_groups.setdefault(folder, []).append(img)

    sequences: dict[str, list[str]] = {}
    seq_counter = 0

    for folder, group in folder_groups.items():
        # Try to find numeric pattern in filenames
        numbered: list[tuple[int, ImageRecord]] = []
        for img in group:
            stem = Path(img.file_name).stem
            for pattern in _FRAME_PATTERNS:
                m = pattern.search(stem)
                if m:
                    numbered.append((int(m.group(1)), img))
                    break

        if len(numbered) >= 3:
            # Sort by frame number and check for consecutive-ish numbering
            numbered.sort(key=lambda x: x[0])
            seq_id = f"seq_{seq_counter:04d}"
            seq_counter += 1
            sequences[seq_id] = [img.id for _, img in numbered]
            continue

        # Try timestamp proximity
        ts_group = [img for img in group if img.timestamp_ns is not None]
        if len(ts_group) >= 3:
            ts_group.sort(key=lambda x: x.timestamp_ns)
            current_seq = [ts_group[0].id]
            for prev, curr in zip(ts_group, ts_group[1:]):
                gap_ns = curr.timestamp_ns - prev.timestamp_ns
                if gap_ns < 1_000_000_000:  # < 1 second
                    current_seq.append(curr.id)
                else:
                    if len(current_seq) >= 3:
                        seq_id = f"seq_{seq_counter:04d}"
                        seq_counter += 1
                        sequences[seq_id] = current_seq
                    current_seq = [curr.id]
            if len(current_seq) >= 3:
                seq_id = f"seq_{seq_counter:04d}"
                seq_counter += 1
                sequences[seq_id] = current_seq

    return sequences


# ─── Internal helpers ─────────────────────────────────────


def _expand_paths(paths: list[str]) -> list[str]:
    """Expand directories to individual image file paths."""
    files = []
    for p in paths:
        if os.path.isfile(p):
            if is_supported_image(p):
                files.append(p)
        elif os.path.isdir(p):
            for root, _, filenames in os.walk(p):
                for fn in sorted(filenames):
                    fp = os.path.join(root, fn)
                    if is_supported_image(fp):
                        files.append(fp)
    return files


def _get_existing_hashes(project_id: str, db_session: Session) -> set[str]:
    """Get set of MD5 hashes already imported in this project."""
    rows = db_session.query(ImageDB.metadata_json).filter_by(project_id=project_id).all()
    hashes = set()
    for (meta_json,) in rows:
        if meta_json:
            import json
            meta = json.loads(meta_json)
            if "md5" in meta:
                hashes.add(meta["md5"])
    return hashes


def _get_project_dir(project_id: str) -> str:
    """Get or create the project data directory."""
    project_root = Path(__file__).parent.parent
    project_dir = project_root / "data" / "projects" / project_id
    project_dir.mkdir(parents=True, exist_ok=True)
    return str(project_dir)


def _detect_and_assign_sequences(
    project_id: str,
    records: list[ImageRecord],
    db_session: Session,
) -> None:
    """Run sequence detection and update DB records."""
    sequences = detect_sequences(records)
    if not sequences:
        return

    import uuid as _uuid

    for seq_name, image_ids in sequences.items():
        # Use UUID to avoid collisions on re-import
        seq_id = str(_uuid.uuid4())

        # Check if sequence with this name already exists for this project
        existing = db_session.query(SequenceDB).filter_by(
            project_id=project_id, name=seq_name,
        ).first()
        if existing:
            seq_id = existing.id
            existing.frame_count = len(image_ids)
        else:
            seq_db = SequenceDB(
                id=seq_id,
                project_id=project_id,
                name=seq_name,
                frame_count=len(image_ids),
            )
            db_session.add(seq_db)

        # Update image records
        for idx, img_id in enumerate(image_ids):
            db_row = db_session.query(ImageDB).filter_by(id=img_id).first()
            if db_row:
                db_row.sequence_id = seq_id
                db_row.frame_index = idx

    db_session.commit()
    logger.info(f"Detected {len(sequences)} sequences in project {project_id}")


def _read_euroc_timestamps(csv_path: str) -> dict[str, int]:
    """Read EuRoC timestamps.csv → {filename_stem: timestamp_ns}."""
    timestamps = {}
    with open(csv_path, "r") as f:
        reader = csv.reader(f)
        for row in reader:
            if len(row) >= 2:
                try:
                    ts_ns = int(row[0].strip())
                    fname = row[1].strip()
                    stem = Path(fname).stem
                    timestamps[stem] = ts_ns
                except (ValueError, IndexError):
                    continue
            elif len(row) == 1:
                # Sometimes timestamp IS the filename
                try:
                    ts_ns = int(row[0].strip())
                    timestamps[str(ts_ns)] = ts_ns
                except ValueError:
                    continue
    return timestamps
