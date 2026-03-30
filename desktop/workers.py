"""
LABELOX Desktop — QThread workers for async operations.
"""

from __future__ import annotations

from PyQt6.QtCore import QThread, pyqtSignal
from loguru import logger

from desktop.app import AppState


class ImportWorker(QThread):
    """Background image import."""

    progress = pyqtSignal(int, int, str)  # current, total, filename
    finished = pyqtSignal()
    error = pyqtSignal(str)

    def __init__(self, paths: list[str], state: AppState, parent=None):
        super().__init__(parent)
        self.paths = paths
        self.project_id = state.project.id

    def run(self):
        try:
            from core.image_manager import import_images
            from core.database import get_session

            # Use a fresh session for this thread (SQLAlchemy sessions aren't thread-safe)
            session = get_session()

            def on_progress(current, total, filename):
                self.progress.emit(current, total, filename)

            import_images(
                self.paths,
                self.project_id,
                session,
                progress_callback=on_progress,
            )
            session.close()
        except Exception as e:
            logger.error(f"Import failed: {e}")
            self.error.emit(str(e))
        finally:
            self.finished.emit()


class AutoAnnotateWorker(QThread):
    """Background auto-annotation."""

    progress = pyqtSignal(int, int)  # current, total
    finished = pyqtSignal(dict)  # results stats
    error = pyqtSignal(str)

    def __init__(
        self,
        state: AppState,
        image_ids: list[str],
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        parent=None,
    ):
        super().__init__(parent)
        self.project_id = state.project.id
        self.image_ids = image_ids
        self.model_path = model_path
        self.conf_threshold = conf_threshold

    def run(self):
        results = {}
        try:
            from core.auto_annotator import run_auto_annotate_project
            from core.database import get_session
            session = get_session()
            def on_progress(current, total):
                self.progress.emit(current, total)
            results = run_auto_annotate_project(
                self.project_id, self.image_ids, self.model_path,
                self.conf_threshold, session, progress_callback=on_progress,
            )
            session.close()
        except Exception as e:
            logger.error(f"Auto-annotate failed: {e}")
            self.error.emit(str(e))
        finally:
            self.finished.emit(results)


class ExportWorker(QThread):
    """Background export."""

    finished = pyqtSignal(object)  # ExportResult
    error = pyqtSignal(str)

    def __init__(self, state: AppState, export_func, kwargs: dict, parent=None):
        super().__init__(parent)
        self.state = state
        self.export_func = export_func
        self.kwargs = kwargs

    def run(self):
        try:
            result = self.export_func(**self.kwargs)
            self.finished.emit(result)
        except Exception as e:
            logger.error(f"Export failed: {e}")
            self.error.emit(str(e))


class SamPredictionWorker(QThread):
    """Background SAM mask prediction."""
    finished = pyqtSignal(object)  # MaskAnnotation or None
    error = pyqtSignal(str)

    def __init__(self, image_path: str, positive_points: list, negative_points: list,
                 image_width: int, image_height: int, parent=None):
        super().__init__(parent)
        self.image_path = image_path
        self.positive_points = positive_points
        self.negative_points = negative_points
        self.image_width = image_width
        self.image_height = image_height

    def run(self):
        try:
            from core.sam_engine import load_sam_model, set_image_for_sam, predict_mask_from_points
            model, processor = load_sam_model()
            set_image_for_sam(self.image_path, model, processor)
            mask_ann = predict_mask_from_points(
                image_path=self.image_path,
                positive_points=self.positive_points,
                negative_points=self.negative_points,
                image_width=self.image_width,
                image_height=self.image_height,
                model=model,
                processor=processor,
            )
            self.finished.emit(mask_ann)
        except Exception as e:
            logger.error(f"SAM prediction failed: {e}", exc_info=True)
            self.error.emit(str(e))


class ImportAnnotationsWorker(QThread):
    """Background annotation import from external format."""

    progress = pyqtSignal(int, int, str)   # current, total, filename
    finished = pyqtSignal(int, int)        # annotations_imported, images_matched
    error = pyqtSignal(str)

    def __init__(
        self,
        fmt: str,                 # "yolo" | "coco" | "cvat" | "voc"
        paths: dict,              # format-specific: see run()
        project_id: str,
        merge_strategy: str,      # "replace" | "keep_manual" | "skip_annotated"
        parent=None,
    ):
        super().__init__(parent)
        self.fmt = fmt
        self.paths = paths
        self.project_id = project_id
        self.merge_strategy = merge_strategy

    def run(self):
        try:
            from core.database import get_session, ImageDB, AnnotationDB
            from core.annotation_engine import save_annotations, get_annotations
            from core.models import ImageStatus

            session = get_session()

            # ── Parse annotations from file ──
            fmt = self.fmt
            if fmt == "yolo":
                from core.importer import import_yolo
                ann_map = import_yolo(
                    self.paths["label_dir"],
                    self.paths["image_dir"],
                    self.paths["classes_file"],
                )
            elif fmt == "coco":
                from core.importer import import_coco_json
                ann_map = import_coco_json(self.paths["json_path"])
            elif fmt == "cvat":
                from core.importer import import_cvat_xml
                ann_map = import_cvat_xml(self.paths["xml_path"])
            elif fmt == "voc":
                from core.importer import import_pascal_voc
                ann_map = import_pascal_voc(self.paths["xml_dir"])
            else:
                self.error.emit(f"Unknown format: {fmt}")
                return

            # ── Match annotations to project images ──
            all_images = session.query(ImageDB).filter_by(project_id=self.project_id).all()
            # Build filename → image lookup
            img_by_name = {img.file_name: img for img in all_images}
            img_by_stem = {
                img.file_name.rsplit(".", 1)[0]: img for img in all_images
            }

            total = len(ann_map)
            ann_count = 0
            matched = 0

            for i, (filename, annotations) in enumerate(ann_map.items()):
                self.progress.emit(i + 1, total, filename)

                # Find matching DB image
                db_img = img_by_name.get(filename)
                if db_img is None:
                    stem = filename.rsplit(".", 1)[0]
                    db_img = img_by_stem.get(stem)
                if db_img is None:
                    continue

                matched += 1

                # Apply merge strategy
                if self.merge_strategy == "skip_annotated":
                    if db_img.status not in (
                        ImageStatus.UNLABELED.value, ImageStatus.IN_PROGRESS.value
                    ):
                        continue
                elif self.merge_strategy == "keep_manual":
                    existing = get_annotations(db_img.id, session)
                    manual = [a for a in existing if not a.is_auto]
                    annotations = manual + annotations
                # "replace" → just use imported annotations as-is

                # Assign image_id
                for ann in annotations:
                    ann.image_id = db_img.id

                save_annotations(db_img.id, annotations, "imported", session)
                ann_count += len(annotations)

                # Update status
                if db_img.status == ImageStatus.UNLABELED.value:
                    db_img.status = ImageStatus.IN_PROGRESS.value

            session.commit()
            session.close()
            self.finished.emit(ann_count, matched)

        except Exception as e:
            logger.error(f"Annotation import failed: {e}", exc_info=True)
            self.error.emit(str(e))


class SimilarityIndexWorker(QThread):
    """Background CLIP embedding computation + index build."""

    progress = pyqtSignal(int, int)   # current, total
    finished = pyqtSignal(object, dict)  # EmbeddingIndex, {image_id: embedding}
    error = pyqtSignal(str)

    def __init__(self, image_records: list, parent=None):
        super().__init__(parent)
        self.image_records = image_records

    def run(self):
        try:
            from core.similarity_engine import compute_embeddings_batch, build_embedding_index

            # Build {image_id: file_path} and {file_path: image_id} maps
            path_to_id: dict[str, str] = {
                img.file_path: img.id for img in self.image_records
            }
            image_paths = [img.file_path for img in self.image_records]

            def on_progress(current, total):
                self.progress.emit(current, total)

            # Compute embeddings keyed by file_path
            path_embeddings = compute_embeddings_batch(
                image_paths,
                progress_callback=on_progress,
            )

            # Re-key by image_id
            id_embeddings = {
                path_to_id[p]: emb
                for p, emb in path_embeddings.items()
                if p in path_to_id
            }

            # Build index (expects {image_id: embedding})
            index = build_embedding_index(self.image_records, id_embeddings)
            self.finished.emit(index, id_embeddings)

        except Exception as e:
            logger.error(f"Similarity index build failed: {e}", exc_info=True)
            self.error.emit(str(e))


class SamRefinePolygonWorker(QThread):
    """Background SAM polygon refinement."""

    finished = pyqtSignal(list)  # refined polygon points [(x, y), ...]
    error = pyqtSignal(str)

    def __init__(
        self,
        rough_points: list[tuple[float, float]],
        image_path: str,
        image_width: int,
        image_height: int,
        parent=None,
    ):
        super().__init__(parent)
        self.rough_points = rough_points
        self.image_path = image_path
        self.image_width = image_width
        self.image_height = image_height

    def run(self):
        try:
            from core.sam_engine import load_sam_model, set_image_for_sam, refine_polygon_with_sam

            model, processor = load_sam_model()
            set_image_for_sam(self.image_path, model, processor)
            refined = refine_polygon_with_sam(
                rough_points=self.rough_points,
                image_path=self.image_path,
                image_width=self.image_width,
                image_height=self.image_height,
                model=model,
                processor=processor,
            )
            self.finished.emit(refined)
        except Exception as e:
            logger.error(f"SAM polygon refinement failed: {e}", exc_info=True)
            self.error.emit(str(e))


class ValidatorWorker(QThread):
    """Background annotation validation."""

    progress = pyqtSignal(int, int)  # current, total
    finished = pyqtSignal(object)    # ValidationReport
    error = pyqtSignal(str)

    def __init__(self, project_id: str, check_missing: bool = False, parent=None):
        super().__init__(parent)
        self.project_id = project_id
        self.check_missing = check_missing

    def run(self):
        try:
            from core.validator import validate_annotations
            from core.database import get_session

            session = get_session()

            def on_progress(current, total):
                self.progress.emit(current, total)

            report = validate_annotations(
                self.project_id,
                session,
                check_missing=self.check_missing,
                progress_callback=on_progress,
            )
            session.close()
            self.finished.emit(report)
        except Exception as e:
            logger.error(f"Validation failed: {e}", exc_info=True)
            self.error.emit(str(e))


class AnalyticsWorker(QThread):
    """Background analytics computation (density + co-occurrence)."""

    finished = pyqtSignal(dict, dict)  # density_result, cooccurrence_result
    error = pyqtSignal(str)

    def __init__(self, project_id: str, parent=None):
        super().__init__(parent)
        self.project_id = project_id

    def run(self):
        try:
            from core.analytics import compute_spatial_density, compute_class_cooccurrence
            from core.database import get_session

            session = get_session()

            density = compute_spatial_density(self.project_id, session)
            cooccurrence = compute_class_cooccurrence(self.project_id, session)

            session.close()
            self.finished.emit(density, cooccurrence)
        except Exception as e:
            logger.error(f"Analytics computation failed: {e}", exc_info=True)
            self.error.emit(str(e))


class ActiveLearnerWorker(QThread):
    """Background active learning priority scoring."""

    progress = pyqtSignal(int, int)  # current, total
    finished = pyqtSignal(list)      # [(image_id, score, breakdown), ...]
    error = pyqtSignal(str)

    def __init__(
        self,
        project_id: str,
        embedding_index=None,
        embeddings: dict | None = None,
        parent=None,
    ):
        super().__init__(parent)
        self.project_id = project_id
        self.embedding_index = embedding_index
        self.embeddings = embeddings

    def run(self):
        try:
            from core.active_learner import compute_priority_scores
            from core.database import get_session

            session = get_session()

            def on_progress(current, total):
                self.progress.emit(current, total)

            results = compute_priority_scores(
                self.project_id,
                session,
                embedding_index=self.embedding_index,
                embeddings=self.embeddings,
                progress_callback=on_progress,
            )
            session.close()
            self.finished.emit(results)
        except Exception as e:
            logger.error(f"Active learning scoring failed: {e}", exc_info=True)
            self.error.emit(str(e))


class PropagateWorker(QThread):
    """Background annotation propagation across frames."""

    progress = pyqtSignal(int, int)   # current, total
    finished = pyqtSignal(dict)       # {image_id: [Annotation]}
    error = pyqtSignal(str)

    def __init__(
        self,
        source_annotations: list,
        target_images: list,
        strategy: str = "detect_and_match",
        yolo_model_path: str = "yolov8n.pt",
        parent=None,
    ):
        super().__init__(parent)
        self.source_annotations = source_annotations
        self.target_images = target_images
        self.strategy = strategy
        self.yolo_model_path = yolo_model_path

    def run(self):
        try:
            from core.tracker import track_sequence, init_sequence_tracker

            detector_model = None
            if self.strategy in ("detect_and_match", "detect_and_refine"):
                from ultralytics import YOLO
                detector_model = YOLO(self.yolo_model_path)

            tracker = init_sequence_tracker()

            def on_progress(current, total):
                self.progress.emit(current, total)

            results = track_sequence(
                sequence_images=self.target_images,
                initial_annotations=self.source_annotations,
                model=detector_model,
                tracker=tracker,
                strategy=self.strategy,
                progress_callback=on_progress,
            )
            self.finished.emit(results)
        except Exception as e:
            logger.error(f"Propagation failed: {e}", exc_info=True)
            self.error.emit(str(e))


class ClassifyWorker(QThread):
    """Background scene classification."""

    progress = pyqtSignal(int, int)
    finished = pyqtSignal(dict)  # {image_path: scene_class}
    error = pyqtSignal(str)

    def __init__(self, image_paths: list[str], parent=None):
        super().__init__(parent)
        self.image_paths = image_paths

    def run(self):
        try:
            from core.classifier import classify_batch

            def on_progress(current, total):
                self.progress.emit(current, total)

            results = classify_batch(
                self.image_paths,
                progress_callback=on_progress,
            )
            self.finished.emit(results)
        except Exception as e:
            logger.error(f"Classification failed: {e}")
            self.error.emit(str(e))
