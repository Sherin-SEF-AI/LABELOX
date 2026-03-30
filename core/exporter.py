"""
LABELOX — Export annotations in all supported formats.

YOLO, COCO JSON, CVAT XML, Pascal VOC XML, CSV.
"""

from __future__ import annotations

import csv
import json
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional
from xml.dom import minidom
from xml.etree import ElementTree as ET

from loguru import logger

from core.models import (
    Annotation,
    AnnotationType,
    ExportFormat,
    ExportResult,
    ImageRecord,
    LabelClass,
    Project,
)


# ─── Train/Val split helper ──────────────────────────────


def _train_val_split(
    images: list[ImageRecord],
    train_ratio: float = 0.8,
    seed: int = 42,
) -> tuple[list[ImageRecord], list[ImageRecord]]:
    """Deterministic train/val split."""
    shuffled = list(images)
    random.Random(seed).shuffle(shuffled)
    split_idx = int(len(shuffled) * train_ratio)
    return shuffled[:split_idx], shuffled[split_idx:]


def _class_name_to_id(label_classes: list[LabelClass]) -> dict[str, int]:
    """Map label class name → integer ID (0-indexed)."""
    return {lc.name: i for i, lc in enumerate(label_classes)}


# ─── YOLO Export ──────────────────────────────────────────


def export_yolo(
    project: Project,
    images: list[ImageRecord],
    annotations: dict[str, list[Annotation]],
    output_dir: str,
    include_images: bool = True,
    split: tuple[float, float] = (0.8, 0.2),
) -> ExportResult:
    """
    YOLO format export:
    output_dir/
    ├── images/{train,val}/
    ├── labels/{train,val}/
    └── dataset.yaml
    """
    start = time.time()
    class_map = _class_name_to_id(project.label_classes)
    class_names = [lc.name for lc in project.label_classes]

    train_imgs, val_imgs = _train_val_split(images, split[0])

    # Create directories
    for subset in ("train", "val"):
        os.makedirs(os.path.join(output_dir, "images", subset), exist_ok=True)
        os.makedirs(os.path.join(output_dir, "labels", subset), exist_ok=True)

    files_created = []
    total_anns = 0

    for subset, img_list in [("train", train_imgs), ("val", val_imgs)]:
        for img in img_list:
            img_anns = annotations.get(img.id, [])

            # Write label file
            label_path = os.path.join(output_dir, "labels", subset, Path(img.file_name).stem + ".txt")
            with open(label_path, "w") as f:
                for ann in img_anns:
                    if ann.bbox and ann.label_name in class_map:
                        cid = class_map[ann.label_name]
                        cx = ann.bbox.x + ann.bbox.width / 2
                        cy = ann.bbox.y + ann.bbox.height / 2
                        f.write(f"{cid} {cx:.6f} {cy:.6f} {ann.bbox.width:.6f} {ann.bbox.height:.6f}\n")
                        total_anns += 1
            files_created.append(label_path)

            # Copy image
            if include_images:
                dest = os.path.join(output_dir, "images", subset, img.file_name)
                if os.path.isfile(img.file_path) and not os.path.exists(dest):
                    shutil.copy2(img.file_path, dest)
                files_created.append(dest)

    # Write dataset.yaml
    yaml_path = os.path.join(output_dir, "dataset.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {os.path.abspath(output_dir)}\n")
        f.write("train: images/train\n")
        f.write("val: images/val\n")
        f.write(f"nc: {len(class_names)}\n")
        f.write(f"names: {class_names}\n")
    files_created.append(yaml_path)

    return ExportResult(
        format=ExportFormat.YOLO,
        output_dir=output_dir,
        total_images=len(images),
        total_annotations=total_anns,
        train_images=len(train_imgs),
        val_images=len(val_imgs),
        files_created=files_created,
        export_time_seconds=time.time() - start,
    )


# ─── COCO Export ──────────────────────────────────────────


def export_coco(
    project: Project,
    images: list[ImageRecord],
    annotations: dict[str, list[Annotation]],
    output_dir: str,
    split: tuple[float, float] = (0.8, 0.2),
) -> ExportResult:
    """
    COCO JSON format:
    output_dir/
    ├── images/{train2024,val2024}/
    └── annotations/{instances_train2024.json, instances_val2024.json}
    """
    start = time.time()
    class_map = _class_name_to_id(project.label_classes)
    train_imgs, val_imgs = _train_val_split(images, split[0])

    for subset in ("train2024", "val2024"):
        os.makedirs(os.path.join(output_dir, "images", subset), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "annotations"), exist_ok=True)

    files_created = []
    total_anns = 0

    # Build categories
    categories = []
    for lc in project.label_classes:
        categories.append({
            "id": class_map[lc.name],
            "name": lc.name,
            "supercategory": lc.supercategory or "none",
        })

    for subset_name, img_list in [("train2024", train_imgs), ("val2024", val_imgs)]:
        coco = {
            "info": {
                "description": f"{project.name} - {subset_name}",
                "version": "1.0",
                "year": datetime.now(timezone.utc).year,
                "contributor": "LABELOX",
                "date_created": datetime.now(timezone.utc).isoformat(),
            },
            "licenses": [],
            "categories": categories,
            "images": [],
            "annotations": [],
        }

        ann_id = 1
        for img_idx, img in enumerate(img_list):
            coco["images"].append({
                "id": img_idx + 1,
                "file_name": img.file_name,
                "width": img.width,
                "height": img.height,
                "date_captured": img.created_at.isoformat() if img.created_at else "",
            })

            # Copy image
            dest = os.path.join(output_dir, "images", subset_name, img.file_name)
            if os.path.isfile(img.file_path) and not os.path.exists(dest):
                shutil.copy2(img.file_path, dest)

            for ann in annotations.get(img.id, []):
                if ann.label_name not in class_map:
                    continue

                coco_ann = {
                    "id": ann_id,
                    "image_id": img_idx + 1,
                    "category_id": class_map[ann.label_name],
                    "iscrowd": 0,
                }

                if ann.bbox:
                    # COCO bbox is [x, y, width, height] in absolute pixels
                    bx = ann.bbox.x * img.width
                    by = ann.bbox.y * img.height
                    bw = ann.bbox.width * img.width
                    bh = ann.bbox.height * img.height
                    coco_ann["bbox"] = [round(bx, 2), round(by, 2), round(bw, 2), round(bh, 2)]
                    coco_ann["area"] = round(bw * bh, 2)
                    coco_ann["segmentation"] = []

                if ann.mask:
                    coco_ann["segmentation"] = ann.mask.rle
                    if ann.mask.polygon_points:
                        coco_ann["segmentation"] = ann.mask.polygon_points

                if ann.keypoints:
                    kps = []
                    num_visible = 0
                    for kp in ann.keypoints.points:
                        kps.extend([
                            round(kp.x * img.width, 2),
                            round(kp.y * img.height, 2),
                            kp.visibility,
                        ])
                        if kp.visibility > 0:
                            num_visible += 1
                    coco_ann["keypoints"] = kps
                    coco_ann["num_keypoints"] = num_visible

                coco["annotations"].append(coco_ann)
                ann_id += 1
                total_anns += 1

        # Write JSON
        json_path = os.path.join(output_dir, "annotations", f"instances_{subset_name}.json")
        with open(json_path, "w") as f:
            json.dump(coco, f, indent=2)
        files_created.append(json_path)

    return ExportResult(
        format=ExportFormat.COCO,
        output_dir=output_dir,
        total_images=len(images),
        total_annotations=total_anns,
        train_images=len(train_imgs),
        val_images=len(val_imgs),
        files_created=files_created,
        export_time_seconds=time.time() - start,
    )


# ─── CVAT XML Export ──────────────────────────────────────


def export_cvat_xml(
    project: Project,
    images: list[ImageRecord],
    annotations: dict[str, list[Annotation]],
    output_path: str,
) -> ExportResult:
    """CVAT XML 1.1 format."""
    start = time.time()
    total_anns = 0

    root = ET.Element("annotations")
    ET.SubElement(root, "version").text = "1.1"

    # Meta
    meta = ET.SubElement(root, "meta")
    task = ET.SubElement(meta, "task")
    ET.SubElement(task, "name").text = project.name
    ET.SubElement(task, "size").text = str(len(images))

    labels_el = ET.SubElement(task, "labels")
    for lc in project.label_classes:
        label_el = ET.SubElement(labels_el, "label")
        ET.SubElement(label_el, "name").text = lc.name
        ET.SubElement(label_el, "color").text = lc.color

    # Images and annotations
    for img_idx, img in enumerate(images):
        img_el = ET.SubElement(root, "image")
        img_el.set("id", str(img_idx))
        img_el.set("name", img.file_name)
        img_el.set("width", str(img.width))
        img_el.set("height", str(img.height))

        for ann in annotations.get(img.id, []):
            if ann.bbox:
                box_el = ET.SubElement(img_el, "box")
                box_el.set("label", ann.label_name)
                box_el.set("xtl", f"{ann.bbox.x * img.width:.2f}")
                box_el.set("ytl", f"{ann.bbox.y * img.height:.2f}")
                box_el.set("xbr", f"{(ann.bbox.x + ann.bbox.width) * img.width:.2f}")
                box_el.set("ybr", f"{(ann.bbox.y + ann.bbox.height) * img.height:.2f}")
                if ann.confidence is not None:
                    box_el.set("score", f"{ann.confidence:.4f}")
                total_anns += 1

            elif ann.polyline and ann.polyline.is_closed:
                poly_el = ET.SubElement(img_el, "polygon")
                poly_el.set("label", ann.label_name)
                points_str = ";".join(
                    f"{p.x * img.width:.2f},{p.y * img.height:.2f}"
                    for p in ann.polyline.points
                )
                poly_el.set("points", points_str)
                total_anns += 1

            elif ann.polyline and not ann.polyline.is_closed:
                line_el = ET.SubElement(img_el, "polyline")
                line_el.set("label", ann.label_name)
                points_str = ";".join(
                    f"{p.x * img.width:.2f},{p.y * img.height:.2f}"
                    for p in ann.polyline.points
                )
                line_el.set("points", points_str)
                total_anns += 1

    # Pretty-print and write
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    xml_str = minidom.parseString(ET.tostring(root, encoding="unicode")).toprettyxml(indent="  ")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(xml_str)

    return ExportResult(
        format=ExportFormat.CVAT_XML,
        output_dir=os.path.dirname(output_path),
        total_images=len(images),
        total_annotations=total_anns,
        files_created=[output_path],
        export_time_seconds=time.time() - start,
    )


# ─── Pascal VOC Export ────────────────────────────────────


def export_pascal_voc(
    project: Project,
    images: list[ImageRecord],
    annotations: dict[str, list[Annotation]],
    output_dir: str,
) -> ExportResult:
    """Pascal VOC XML format — one XML file per image."""
    start = time.time()
    os.makedirs(output_dir, exist_ok=True)
    total_anns = 0
    files_created = []

    for img in images:
        root = ET.Element("annotation")
        ET.SubElement(root, "folder").text = os.path.basename(output_dir)
        ET.SubElement(root, "filename").text = img.file_name
        ET.SubElement(root, "path").text = img.file_path

        source = ET.SubElement(root, "source")
        ET.SubElement(source, "database").text = "LABELOX"

        size = ET.SubElement(root, "size")
        ET.SubElement(size, "width").text = str(img.width)
        ET.SubElement(size, "height").text = str(img.height)
        ET.SubElement(size, "depth").text = "3"

        ET.SubElement(root, "segmented").text = "0"

        for ann in annotations.get(img.id, []):
            if not ann.bbox:
                continue

            obj = ET.SubElement(root, "object")
            ET.SubElement(obj, "name").text = ann.label_name
            ET.SubElement(obj, "pose").text = "Unspecified"
            ET.SubElement(obj, "truncated").text = str(int(ann.attributes.get("truncated", False)))
            ET.SubElement(obj, "difficult").text = "0"

            bndbox = ET.SubElement(obj, "bndbox")
            ET.SubElement(bndbox, "xmin").text = str(int(ann.bbox.x * img.width))
            ET.SubElement(bndbox, "ymin").text = str(int(ann.bbox.y * img.height))
            ET.SubElement(bndbox, "xmax").text = str(int((ann.bbox.x + ann.bbox.width) * img.width))
            ET.SubElement(bndbox, "ymax").text = str(int((ann.bbox.y + ann.bbox.height) * img.height))
            total_anns += 1

        xml_path = os.path.join(output_dir, Path(img.file_name).stem + ".xml")
        tree = ET.ElementTree(root)
        ET.indent(tree, space="  ")
        tree.write(xml_path, encoding="unicode", xml_declaration=True)
        files_created.append(xml_path)

    return ExportResult(
        format=ExportFormat.PASCAL_VOC,
        output_dir=output_dir,
        total_images=len(images),
        total_annotations=total_anns,
        files_created=files_created,
        export_time_seconds=time.time() - start,
    )


# ─── CSV Export ───────────────────────────────────────────


def export_csv(
    project: Project,
    images: list[ImageRecord],
    annotations: dict[str, list[Annotation]],
    output_path: str,
) -> ExportResult:
    """
    Flat CSV with columns:
    image_id, image_path, label, annotation_type,
    x, y, width, height, confidence, is_auto,
    track_id, annotator, created_at
    """
    start = time.time()
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    total_anns = 0

    fieldnames = [
        "image_id", "image_path", "image_filename", "label", "annotation_type",
        "x", "y", "width", "height", "confidence", "is_auto",
        "track_id", "annotator", "created_at",
    ]

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for img in images:
            for ann in annotations.get(img.id, []):
                row = {
                    "image_id": img.id,
                    "image_path": img.file_path,
                    "image_filename": img.file_name,
                    "label": ann.label_name,
                    "annotation_type": ann.annotation_type.value,
                    "x": f"{ann.bbox.x:.6f}" if ann.bbox else "",
                    "y": f"{ann.bbox.y:.6f}" if ann.bbox else "",
                    "width": f"{ann.bbox.width:.6f}" if ann.bbox else "",
                    "height": f"{ann.bbox.height:.6f}" if ann.bbox else "",
                    "confidence": f"{ann.confidence:.4f}" if ann.confidence is not None else "",
                    "is_auto": str(ann.is_auto).lower(),
                    "track_id": str(ann.track_id) if ann.track_id is not None else "",
                    "annotator": ann.created_by,
                    "created_at": ann.created_at.isoformat() if ann.created_at else "",
                }
                writer.writerow(row)
                total_anns += 1

    return ExportResult(
        format=ExportFormat.CSV,
        output_dir=os.path.dirname(output_path),
        total_images=len(images),
        total_annotations=total_anns,
        files_created=[output_path],
        export_time_seconds=time.time() - start,
    )
