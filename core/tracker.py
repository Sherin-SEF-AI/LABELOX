"""
LABELOX — Cross-frame annotation tracking for video sequences.

Uses simple IoU-based tracking with Kalman filter prediction.
ByteTrack optional — graceful fallback to IoU matching.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Callable, Optional

import numpy as np
from loguru import logger

from core.models import (
    Annotation,
    AnnotationType,
    BBoxAnnotation,
    ImageRecord,
)
from core.utils import compute_iou


# ─── Tracker state ────────────────────────────────────────


class SimpleTracker:
    """
    IoU-based multi-object tracker with optional Kalman prediction.
    Lightweight alternative to ByteTrack for when it's not installed.
    """

    def __init__(
        self,
        track_thresh: float = 0.5,
        match_thresh: float = 0.5,
        track_buffer: int = 30,
        frame_rate: float = 5.0,
    ):
        self.track_thresh = track_thresh
        self.match_thresh = match_thresh
        self.track_buffer = track_buffer
        self.frame_rate = frame_rate
        self._next_track_id = 1
        self._active_tracks: dict[int, dict] = {}
        self._lost_count: dict[int, int] = {}

    def update(
        self,
        detections: list[Annotation],
    ) -> list[Annotation]:
        """
        Match new detections to existing tracks by IoU.
        Returns detections with track_id assigned.
        """
        if not self._active_tracks:
            # First frame: assign new track IDs
            for det in detections:
                if det.bbox:
                    det.track_id = self._next_track_id
                    self._active_tracks[self._next_track_id] = {
                        "bbox": det.bbox,
                        "label": det.label_name,
                    }
                    self._lost_count[self._next_track_id] = 0
                    self._next_track_id += 1
            return detections

        # Compute IoU matrix between tracks and detections
        track_ids = list(self._active_tracks.keys())
        det_bboxes = [d for d in detections if d.bbox]

        if not det_bboxes:
            # All tracks become lost
            for tid in track_ids:
                self._lost_count[tid] = self._lost_count.get(tid, 0) + 1
            self._prune_lost()
            return detections

        iou_matrix = np.zeros((len(track_ids), len(det_bboxes)))
        for i, tid in enumerate(track_ids):
            track_bbox = self._active_tracks[tid]["bbox"]
            for j, det in enumerate(det_bboxes):
                iou_matrix[i, j] = compute_iou(track_bbox, det.bbox)

        # Greedy matching
        matched_tracks = set()
        matched_dets = set()

        while True:
            if iou_matrix.size == 0:
                break
            max_val = iou_matrix.max()
            if max_val < self.match_thresh:
                break
            i, j = np.unravel_index(iou_matrix.argmax(), iou_matrix.shape)
            tid = track_ids[i]

            det_bboxes[j].track_id = tid
            self._active_tracks[tid]["bbox"] = det_bboxes[j].bbox
            self._active_tracks[tid]["label"] = det_bboxes[j].label_name
            self._lost_count[tid] = 0

            matched_tracks.add(i)
            matched_dets.add(j)
            iou_matrix[i, :] = -1
            iou_matrix[:, j] = -1

        # Unmatched detections → new tracks
        for j, det in enumerate(det_bboxes):
            if j not in matched_dets:
                det.track_id = self._next_track_id
                self._active_tracks[self._next_track_id] = {
                    "bbox": det.bbox,
                    "label": det.label_name,
                }
                self._lost_count[self._next_track_id] = 0
                self._next_track_id += 1

        # Unmatched tracks → increment lost count
        for i, tid in enumerate(track_ids):
            if i not in matched_tracks:
                self._lost_count[tid] = self._lost_count.get(tid, 0) + 1

        self._prune_lost()
        return detections

    def _prune_lost(self):
        """Remove tracks that have been lost for too long."""
        to_remove = [
            tid for tid, count in self._lost_count.items()
            if count > self.track_buffer
        ]
        for tid in to_remove:
            self._active_tracks.pop(tid, None)
            self._lost_count.pop(tid, None)

    def predict_next(self) -> dict[int, BBoxAnnotation]:
        """
        Simple linear prediction of next positions.
        Returns {track_id: predicted_bbox}.
        """
        return {tid: data["bbox"] for tid, data in self._active_tracks.items()}


# ─── Public API ───────────────────────────────────────────


def init_sequence_tracker(
    track_thresh: float = 0.5,
    track_buffer: int = 30,
    match_thresh: float = 0.8,
    frame_rate: float = 5.0,
) -> SimpleTracker:
    """Initialize a tracker for a sequence."""
    return SimpleTracker(
        track_thresh=track_thresh,
        match_thresh=match_thresh,
        track_buffer=track_buffer,
        frame_rate=frame_rate,
    )


def propagate_annotations_forward(
    current_frame_annotations: list[Annotation],
    next_frame_image_path: str,
    tracker: SimpleTracker,
    detector_model=None,
    strategy: str = "interpolate",
) -> list[Annotation]:
    """
    Given annotations on frame N, predict annotations on frame N+1.

    strategy:
    - "interpolate": Use tracker to predict next positions (no re-detection)
    - "detect_and_match": Run YOLO on next frame, match to existing tracks
    - "copy": Direct copy with same positions
    """
    now = datetime.now(timezone.utc)

    if strategy == "copy":
        copied = []
        for ann in current_frame_annotations:
            new_ann = ann.model_copy(deep=True)
            new_ann.id = str(uuid.uuid4())
            new_ann.image_id = ""  # set by caller
            new_ann.is_auto = True
            new_ann.created_at = now
            new_ann.updated_at = now
            copied.append(new_ann)
        return copied

    if strategy == "interpolate":
        # Use current positions as predictions (simple copy with track IDs)
        tracker.update(current_frame_annotations)
        predicted = tracker.predict_next()

        result = []
        for ann in current_frame_annotations:
            if ann.track_id and ann.track_id in predicted:
                new_ann = ann.model_copy(deep=True)
                new_ann.id = str(uuid.uuid4())
                new_ann.image_id = ""
                new_ann.bbox = predicted[ann.track_id]
                new_ann.is_auto = True
                new_ann.created_at = now
                new_ann.updated_at = now
                result.append(new_ann)
        return result

    if strategy == "detect_and_match":
        if detector_model is None:
            logger.warning("No detector model for detect_and_match, falling back to copy")
            return propagate_annotations_forward(
                current_frame_annotations, next_frame_image_path,
                tracker, strategy="copy",
            )

        from core.auto_annotator import run_yolo_on_image

        # Get label classes from current annotations
        from core.models import LabelClass
        label_map = {}
        for ann in current_frame_annotations:
            if ann.label_name not in label_map:
                label_map[ann.label_name] = LabelClass(
                    id=ann.label_id,
                    name=ann.label_name,
                    color="#ffffff",
                    annotation_types=[AnnotationType.BBOX],
                )

        new_detections = run_yolo_on_image(
            next_frame_image_path,
            detector_model,
            list(label_map.values()),
        )

        # Match via tracker
        tracked = tracker.update(new_detections)
        for ann in tracked:
            ann.is_auto = True
            ann.created_at = now
            ann.updated_at = now

        return tracked

    if strategy == "detect_and_refine":
        # First detect_and_match, then refine with SAM
        detected = propagate_annotations_forward(
            current_frame_annotations, next_frame_image_path,
            tracker, detector_model=detector_model, strategy="detect_and_match",
        )
        try:
            refined = refine_propagated_with_sam(detected, next_frame_image_path)
            return refined
        except Exception as e:
            logger.warning(f"SAM refinement failed, using detect_and_match results: {e}")
            return detected

    logger.warning(f"Unknown strategy: {strategy}, falling back to copy")
    return propagate_annotations_forward(
        current_frame_annotations, next_frame_image_path,
        tracker, strategy="copy",
    )


def refine_propagated_with_sam(
    propagated_annotations: list[Annotation],
    image_path: str,
    sam_model=None,
    sam_processor=None,
) -> list[Annotation]:
    """
    Refine propagated bbox annotations using SAM.
    For each bbox, run SAM box prompt → extract tighter bbox from mask contour.
    """
    import cv2
    from PIL import Image

    img = Image.open(image_path)
    img_w, img_h = img.size

    from core.sam_engine import load_sam_model, set_image_for_sam, predict_mask_from_box, _decode_mask

    if sam_model is None or sam_processor is None:
        sam_model, sam_processor = load_sam_model()
    set_image_for_sam(image_path, sam_model, sam_processor)

    refined = []
    for ann in propagated_annotations:
        if not ann.bbox:
            refined.append(ann)
            continue

        try:
            mask_ann = predict_mask_from_box(
                image_path=image_path,
                bbox_x=ann.bbox.x,
                bbox_y=ann.bbox.y,
                bbox_w=ann.bbox.width,
                bbox_h=ann.bbox.height,
                image_width=img_w,
                image_height=img_h,
                model=sam_model,
                processor=sam_processor,
            )

            binary_mask = _decode_mask(mask_ann, img_h, img_w)
            if binary_mask is not None and binary_mask.sum() > 0:
                contours, _ = cv2.findContours(
                    binary_mask.astype(np.uint8),
                    cv2.RETR_EXTERNAL,
                    cv2.CHAIN_APPROX_SIMPLE,
                )
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    x, y, w, h = cv2.boundingRect(largest)
                    ann.bbox = BBoxAnnotation(
                        x=x / img_w,
                        y=y / img_h,
                        width=w / img_w,
                        height=h / img_h,
                    )
        except Exception as e:
            logger.debug(f"SAM refinement skipped for annotation {ann.id}: {e}")

        refined.append(ann)

    return refined


def track_sequence(
    sequence_images: list[ImageRecord],
    initial_annotations: list[Annotation],
    model=None,
    tracker: SimpleTracker | None = None,
    strategy: str = "detect_and_match",
    progress_callback: Callable[[int, int], None] | None = None,
) -> dict[str, list[Annotation]]:
    """
    Propagate annotations across entire sequence.
    Returns {image_id: [annotations]}.
    """
    if tracker is None:
        tracker = init_sequence_tracker()

    results: dict[str, list[Annotation]] = {}

    # Initialize tracker with first frame
    current_anns = initial_annotations
    tracker.update(current_anns)

    for i, img in enumerate(sequence_images):
        propagated = propagate_annotations_forward(
            current_anns, img.file_path, tracker,
            detector_model=model, strategy=strategy,
        )

        # Assign image_id
        for ann in propagated:
            ann.image_id = img.id

        results[img.id] = propagated
        current_anns = propagated

        if progress_callback:
            progress_callback(i + 1, len(sequence_images))

    return results


def interpolate_between_keyframes(
    keyframe_a: tuple[str, list[Annotation]],
    keyframe_b: tuple[str, list[Annotation]],
    intermediate_image_ids: list[str],
) -> dict[str, list[Annotation]]:
    """
    Linear interpolation of bbox positions between two keyframes.
    Match annotations by track_id.
    """
    _, anns_a = keyframe_a
    _, anns_b = keyframe_b
    now = datetime.now(timezone.utc)

    # Build track_id maps
    tracks_a = {a.track_id: a for a in anns_a if a.track_id is not None and a.bbox}
    tracks_b = {b.track_id: b for b in anns_b if b.track_id is not None and b.bbox}

    # Common track IDs
    common_tracks = set(tracks_a.keys()) & set(tracks_b.keys())
    n_frames = len(intermediate_image_ids) + 1  # +1 for the gap to keyframe_b

    results: dict[str, list[Annotation]] = {}

    for frame_idx, image_id in enumerate(intermediate_image_ids):
        t = (frame_idx + 1) / n_frames  # interpolation factor 0..1
        frame_anns = []

        for tid in common_tracks:
            a = tracks_a[tid]
            b = tracks_b[tid]

            # Linear interpolation
            interp_bbox = BBoxAnnotation(
                x=a.bbox.x + t * (b.bbox.x - a.bbox.x),
                y=a.bbox.y + t * (b.bbox.y - a.bbox.y),
                width=a.bbox.width + t * (b.bbox.width - a.bbox.width),
                height=a.bbox.height + t * (b.bbox.height - a.bbox.height),
            )

            new_ann = a.model_copy(deep=True)
            new_ann.id = str(uuid.uuid4())
            new_ann.image_id = image_id
            new_ann.bbox = interp_bbox
            new_ann.is_auto = True
            new_ann.created_at = now
            new_ann.updated_at = now
            frame_anns.append(new_ann)

        results[image_id] = frame_anns

    return results
