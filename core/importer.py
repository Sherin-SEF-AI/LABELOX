"""
LABELOX — Import existing annotations from external formats.

YOLO, COCO JSON, CVAT XML, Pascal VOC.
"""

from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from xml.etree import ElementTree as ET

from loguru import logger

from core.models import (
    Annotation,
    AnnotationType,
    BBoxAnnotation,
    KeypointAnnotation,
    KeypointPoint,
    MaskAnnotation,
    Point,
    PolylineAnnotation,
)


# ─── YOLO Import ─────────────────────────────────────────


def import_yolo(
    label_dir: str,
    image_dir: str,
    classes_file: str,
) -> dict[str, list[Annotation]]:
    """
    Import YOLO format annotations.
    classes_file: path to file with one class name per line, or dataset.yaml.
    Returns {image_filename: [Annotation, ...]}.
    """
    class_names = _read_yolo_classes(classes_file)
    if not class_names:
        logger.error(f"No classes found in {classes_file}")
        return {}

    results: dict[str, list[Annotation]] = {}
    now = datetime.now(timezone.utc)

    for label_file in sorted(Path(label_dir).glob("*.txt")):
        stem = label_file.stem
        # Find matching image
        image_filename = _find_image_for_stem(stem, image_dir)
        if not image_filename:
            continue

        annotations = []
        with open(label_file) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    continue

                class_id = int(parts[0])
                if class_id >= len(class_names):
                    continue

                label_name = class_names[class_id]
                cx, cy, w, h = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])

                ann = Annotation(
                    image_id="",  # to be set by caller
                    label_id=str(class_id),
                    label_name=label_name,
                    annotation_type=AnnotationType.BBOX,
                    bbox=BBoxAnnotation(
                        x=cx - w / 2,
                        y=cy - h / 2,
                        width=w,
                        height=h,
                    ),
                    is_auto=False,
                    created_by="imported",
                    created_at=now,
                    updated_at=now,
                )
                annotations.append(ann)

        if annotations:
            results[image_filename] = annotations

    logger.info(f"Imported YOLO: {sum(len(v) for v in results.values())} annotations across {len(results)} images")
    return results


# ─── COCO JSON Import ────────────────────────────────────


def import_coco_json(json_path: str) -> dict[str, list[Annotation]]:
    """
    Import COCO JSON format annotations.
    Returns {image_filename: [Annotation, ...]}.
    """
    with open(json_path) as f:
        coco = json.load(f)

    # Build lookups
    cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
    img_map = {i["id"]: i for i in coco.get("images", [])}

    results: dict[str, list[Annotation]] = {}
    now = datetime.now(timezone.utc)

    for coco_ann in coco.get("annotations", []):
        img_info = img_map.get(coco_ann["image_id"])
        if not img_info:
            continue

        image_filename = img_info["file_name"]
        img_w = img_info.get("width", 1)
        img_h = img_info.get("height", 1)
        cat_name = cat_map.get(coco_ann["category_id"], "unknown")

        ann = Annotation(
            image_id="",
            label_id=str(coco_ann["category_id"]),
            label_name=cat_name,
            annotation_type=AnnotationType.BBOX,
            created_by="imported",
            created_at=now,
            updated_at=now,
        )

        # Bbox (COCO: [x, y, w, h] in absolute pixels)
        if "bbox" in coco_ann and coco_ann["bbox"]:
            bx, by, bw, bh = coco_ann["bbox"]
            ann.bbox = BBoxAnnotation(
                x=bx / img_w,
                y=by / img_h,
                width=bw / img_w,
                height=bh / img_h,
            )

        # Segmentation (polygon or RLE)
        seg = coco_ann.get("segmentation")
        if seg:
            if isinstance(seg, dict) and "counts" in seg:
                # RLE mask
                ann.annotation_type = AnnotationType.MASK
                ann.mask = MaskAnnotation(rle=seg)
            elif isinstance(seg, list) and seg:
                # Polygon(s) — take the first
                if isinstance(seg[0], list):
                    flat = seg[0]
                    points = [
                        Point(x=flat[i] / img_w, y=flat[i + 1] / img_h)
                        for i in range(0, len(flat), 2)
                    ]
                    if points:
                        ann.annotation_type = AnnotationType.POLYGON
                        ann.polyline = PolylineAnnotation(points=points, is_closed=True)

        # Keypoints
        if "keypoints" in coco_ann and coco_ann["keypoints"]:
            kps_flat = coco_ann["keypoints"]
            kps = []
            for i in range(0, len(kps_flat), 3):
                kps.append(KeypointPoint(
                    x=kps_flat[i] / img_w,
                    y=kps_flat[i + 1] / img_h,
                    label=f"kp_{i // 3}",
                    visibility=int(kps_flat[i + 2]),
                ))
            if kps:
                ann.annotation_type = AnnotationType.KEYPOINT
                ann.keypoints = KeypointAnnotation(points=kps, skeleton=[])

        # Confidence
        if "score" in coco_ann:
            ann.confidence = float(coco_ann["score"])
            ann.is_auto = True

        results.setdefault(image_filename, []).append(ann)

    logger.info(f"Imported COCO: {sum(len(v) for v in results.values())} annotations across {len(results)} images")
    return results


# ─── CVAT XML Import ─────────────────────────────────────


def import_cvat_xml(xml_path: str) -> dict[str, list[Annotation]]:
    """
    Import CVAT XML 1.1 format.
    Returns {image_filename: [Annotation, ...]}.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()

    results: dict[str, list[Annotation]] = {}
    now = datetime.now(timezone.utc)

    for image_el in root.findall("image"):
        image_name = image_el.get("name", "")
        img_w = int(image_el.get("width", 1))
        img_h = int(image_el.get("height", 1))
        annotations = []

        # Boxes
        for box in image_el.findall("box"):
            label = box.get("label", "unknown")
            xtl = float(box.get("xtl", 0))
            ytl = float(box.get("ytl", 0))
            xbr = float(box.get("xbr", 0))
            ybr = float(box.get("ybr", 0))

            ann = Annotation(
                image_id="",
                label_id=label,
                label_name=label,
                annotation_type=AnnotationType.BBOX,
                bbox=BBoxAnnotation(
                    x=xtl / img_w,
                    y=ytl / img_h,
                    width=(xbr - xtl) / img_w,
                    height=(ybr - ytl) / img_h,
                ),
                created_by="imported",
                created_at=now,
                updated_at=now,
            )
            score = box.get("score")
            if score:
                ann.confidence = float(score)
                ann.is_auto = True
            annotations.append(ann)

        # Polygons
        for poly in image_el.findall("polygon"):
            label = poly.get("label", "unknown")
            points_str = poly.get("points", "")
            points = _parse_cvat_points(points_str, img_w, img_h)
            if points:
                ann = Annotation(
                    image_id="",
                    label_id=label,
                    label_name=label,
                    annotation_type=AnnotationType.POLYGON,
                    polyline=PolylineAnnotation(points=points, is_closed=True),
                    created_by="imported",
                    created_at=now,
                    updated_at=now,
                )
                annotations.append(ann)

        # Polylines
        for pline in image_el.findall("polyline"):
            label = pline.get("label", "unknown")
            points_str = pline.get("points", "")
            points = _parse_cvat_points(points_str, img_w, img_h)
            if points:
                ann = Annotation(
                    image_id="",
                    label_id=label,
                    label_name=label,
                    annotation_type=AnnotationType.POLYLINE,
                    polyline=PolylineAnnotation(points=points, is_closed=False),
                    created_by="imported",
                    created_at=now,
                    updated_at=now,
                )
                annotations.append(ann)

        if annotations:
            results[image_name] = annotations

    logger.info(f"Imported CVAT XML: {sum(len(v) for v in results.values())} annotations across {len(results)} images")
    return results


# ─── Pascal VOC Import ───────────────────────────────────


def import_pascal_voc(xml_dir: str) -> dict[str, list[Annotation]]:
    """
    Import Pascal VOC XML format (one XML per image).
    Returns {image_filename: [Annotation, ...]}.
    """
    results: dict[str, list[Annotation]] = {}
    now = datetime.now(timezone.utc)

    xml_files = sorted(Path(xml_dir).glob("*.xml"))
    for xml_file in xml_files:
        try:
            tree = ET.parse(xml_file)
            root = tree.getroot()
        except ET.ParseError:
            logger.warning(f"Failed to parse {xml_file}")
            continue

        filename_el = root.find("filename")
        if filename_el is None:
            continue
        image_filename = filename_el.text or ""

        size_el = root.find("size")
        img_w = int(size_el.findtext("width", "1")) if size_el is not None else 1
        img_h = int(size_el.findtext("height", "1")) if size_el is not None else 1

        annotations = []
        for obj in root.findall("object"):
            label = obj.findtext("name", "unknown")
            bndbox = obj.find("bndbox")
            if bndbox is None:
                continue

            xmin = float(bndbox.findtext("xmin", "0"))
            ymin = float(bndbox.findtext("ymin", "0"))
            xmax = float(bndbox.findtext("xmax", "0"))
            ymax = float(bndbox.findtext("ymax", "0"))

            ann = Annotation(
                image_id="",
                label_id=label,
                label_name=label,
                annotation_type=AnnotationType.BBOX,
                bbox=BBoxAnnotation(
                    x=xmin / img_w,
                    y=ymin / img_h,
                    width=(xmax - xmin) / img_w,
                    height=(ymax - ymin) / img_h,
                ),
                created_by="imported",
                created_at=now,
                updated_at=now,
                attributes={
                    "truncated": obj.findtext("truncated", "0") == "1",
                    "difficult": obj.findtext("difficult", "0") == "1",
                },
            )
            annotations.append(ann)

        if annotations:
            results[image_filename] = annotations

    logger.info(f"Imported VOC: {sum(len(v) for v in results.values())} annotations across {len(results)} images")
    return results


# ─── ROVIX import ─────────────────────────────────────────


def import_from_rovix(session_dir: str) -> dict[str, list[Annotation]]:
    """
    Import ROVIX auto-label output (CVAT XML format).
    Looks for annotations.xml in the session directory.
    Preserves confidence scores.
    """
    xml_path = os.path.join(session_dir, "annotations.xml")
    if not os.path.isfile(xml_path):
        # Try common alternative paths
        for alt in ("output/annotations.xml", "labels/annotations.xml"):
            alt_path = os.path.join(session_dir, alt)
            if os.path.isfile(alt_path):
                xml_path = alt_path
                break
        else:
            logger.error(f"No annotations.xml found in {session_dir}")
            return {}

    return import_cvat_xml(xml_path)


# ─── Helpers ──────────────────────────────────────────────


def _read_yolo_classes(classes_file: str) -> list[str]:
    """Read class names from a .txt or .yaml file."""
    path = Path(classes_file)

    if path.suffix in (".yaml", ".yml"):
        # Parse dataset.yaml
        try:
            import yaml
        except ImportError:
            # Fallback: simple parsing for names field
            with open(classes_file) as f:
                content = f.read()
            # Look for names: ['class1', 'class2', ...]
            for line in content.split("\n"):
                line = line.strip()
                if line.startswith("names:"):
                    names_str = line[len("names:"):].strip()
                    try:
                        return json.loads(names_str.replace("'", '"'))
                    except json.JSONDecodeError:
                        pass
            return []

        with open(classes_file) as f:
            data = yaml.safe_load(f)
        names = data.get("names", [])
        if isinstance(names, dict):
            return [names[k] for k in sorted(names.keys())]
        return list(names)

    # Plain text: one class per line
    with open(classes_file) as f:
        return [line.strip() for line in f if line.strip()]


def _find_image_for_stem(stem: str, image_dir: str) -> str | None:
    """Find an image file matching a label file stem."""
    from core.utils import SUPPORTED_EXTENSIONS
    for ext in SUPPORTED_EXTENSIONS:
        candidate = os.path.join(image_dir, stem + ext)
        if os.path.isfile(candidate):
            return stem + ext
    return None


def _parse_cvat_points(
    points_str: str,
    img_w: int,
    img_h: int,
) -> list[Point]:
    """Parse CVAT points string 'x1,y1;x2,y2;...' to normalized Points."""
    points = []
    for pair in points_str.split(";"):
        pair = pair.strip()
        if not pair:
            continue
        parts = pair.split(",")
        if len(parts) == 2:
            x = float(parts[0]) / img_w
            y = float(parts[1]) / img_h
            points.append(Point(x=x, y=y))
    return points
