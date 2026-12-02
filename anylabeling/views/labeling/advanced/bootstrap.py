"""Register Advanced menu and install canvas/widget hooks (no license)."""

from __future__ import annotations

import functools
from typing import Any

from PyQt6.QtCore import QCoreApplication
from PyQt6.QtWidgets import QMessageBox

from anylabeling.views.labeling import utils
from anylabeling.views.labeling.advanced.advanced_menu_i18n import (
    bind_menu_action_i18n,
)

def install_canvas_hooks(canvas) -> None:
    """Install sticker + compare/inspector canvas helpers (idempotent)."""
    if getattr(canvas, "_advanced_hooks_installed", False):
        return
    try:
        from anylabeling.views.labeling.advanced.sticker.canvas_controller import (
            install_sticker_support,
        )

        install_sticker_support(canvas)
    except Exception:
        pass
    try:
        from anylabeling.views.labeling.advanced.compare.canvas_hooks import (
            install_compare_canvas_hooks,
        )

        install_compare_canvas_hooks(canvas)
    except Exception:
        pass
    try:
        from anylabeling.views.labeling.advanced.desensitize.canvas_controller import (
            install_desensitize_support,
        )

        install_desensitize_support(canvas)
    except Exception:
        pass
    canvas._advanced_hooks_installed = True


def _install_widget_controllers(widget) -> None:
    import weakref

    from anylabeling.views.labeling.advanced.batch_annotation_check.widget_controller import (
        install as install_batch,
    )
    from anylabeling.views.labeling.advanced.compare.ui_bar import (
        install_compare_ui_bar,
    )
    from anylabeling.views.labeling.advanced.compare.widget_controller import (
        install as install_compare,
    )
    from anylabeling.views.labeling.advanced.sticker.widget_controller import (
        install as install_sticker,
    )
    from anylabeling.views.labeling.advanced.desensitize.widget_controller import (
        install as install_desensitize,
    )

    install_compare(widget)
    install_batch(widget)
    install_sticker(widget)
    install_desensitize(widget)

    widget._inspector_enabled = False
    widget._inspector_dock = None
    widget._inspector_cache = None
    widget._inspector_labels_filter = []
    widget._inspector_crop_mode = "hbb"
    widget._inspector_obb_rectify = False
    widget._inspector_range_start = 1
    widget._inspector_range_end = 1
    widget._inspector_progress = None
    widget._inspector_thread = None
    widget._inspector_worker = None
    widget._inspector_aux_config = None
    widget._sticker_dock = None
    widget._label_jump_dialog = None
    widget._instance_occlusion_dialog = None
    widget._instance_occlusion_active = False
    widget._instance_occlusion_labels = set()
    widget._instance_occlusion_mask_area_sort = True
    widget._annotation_compare_active = False
    widget._annotation_compare_classes = []
    widget._review_marks_mode = "annotation"
    widget._compare_browse_mode = False
    widget._annotation_compare_dialog_open = False

    # Let canvas hooks resolve compare-active without fragile parent walks.
    try:
        widget.canvas._advanced_labeling_widget_ref = weakref.ref(widget)
    except Exception:
        pass

    # Dialog openers (not extracted into controllers)
    widget.open_annotation_compare = lambda *_a, **_k: _open_annotation_compare(
        widget
    )
    widget.open_model_eval = lambda *_a, **_k: _open_model_eval(widget)
    widget.open_clear_annotation_compare_results = (
        lambda *_a, **_k: _open_clear_compare(widget)
    )

    # Mode-row buttons: browse / accept / next FN / next FP
    try:
        install_compare_ui_bar(widget)
    except Exception:
        pass


def _open_dataset_statistics(widget) -> None:
    if not getattr(widget, "image_list", None):
        QMessageBox.information(
            widget,
            QCoreApplication.translate("LabelingWidget","Dataset Statistics"),
            QCoreApplication.translate("LabelingWidget","No images loaded."),
        )
        return
    try:
        from anylabeling.views.labeling.advanced.dataset_analysis.dataset_analysis_dialog import (
            open_dataset_analysis_dialog,
        )
    except Exception as e:
        QMessageBox.warning(
            widget,
            QCoreApplication.translate("LabelingWidget","Dataset Statistics"),
            QCoreApplication.translate("LabelingWidget","Failed to open dialog: %s") % str(e),
        )
        return
    open_dataset_analysis_dialog(widget)


def _guarded(widget, title: str, opener, need_images: bool = True) -> None:
    if need_images and not getattr(widget, "image_list", None):
        QMessageBox.information(
            widget,
            QCoreApplication.translate("LabelingWidget",title),
            QCoreApplication.translate("LabelingWidget","Please open an image folder first."),
        )
        return
    try:
        opener(widget)
    except Exception as e:
        QMessageBox.warning(
            widget,
            QCoreApplication.translate("LabelingWidget",title),
            QCoreApplication.translate("LabelingWidget","Failed to open: %s") % str(e),
        )


def _open_annotation_compare(widget) -> None:
    if not getattr(widget, "image_list", None):
        QMessageBox.information(
            widget,
            QCoreApplication.translate("LabelingWidget","Annotation Compare"),
            QCoreApplication.translate("LabelingWidget","No images loaded."),
        )
        return
    from anylabeling.views.labeling.advanced.compare.annotation_compare_dialog import (
        open_annotation_compare_dialog,
    )

    open_annotation_compare_dialog(widget)


def _open_model_eval(widget) -> None:
    if not getattr(widget, "image_list", None):
        QMessageBox.information(
            widget,
            QCoreApplication.translate("LabelingWidget","Model Evaluation"),
            QCoreApplication.translate("LabelingWidget","No images loaded."),
        )
        return
    from anylabeling.views.labeling.advanced.compare.model_eval_dialog import (
        open_model_eval_dialog,
    )

    open_model_eval_dialog(widget)


def _open_clear_compare(widget) -> None:
    if not widget.filename:
        QMessageBox.information(
            widget,
            QCoreApplication.translate("LabelingWidget","Clear Compare Results"),
            QCoreApplication.translate("LabelingWidget","Please load an image folder before proceeding!"),
        )
        return
    from anylabeling.views.labeling.advanced.compare.annotation_compare_dialog import (
        run_clear_compare_results_ui,
    )

    run_clear_compare_results_ui(widget)


def _open_instance_occlusion(widget) -> None:
    if not getattr(widget, "filename", None) and not (
        getattr(widget, "image_list", None) or []
    ):
        QMessageBox.information(
            widget,
            QCoreApplication.translate("LabelingWidget", "Instance Occlusion"),
            QCoreApplication.translate(
                "LabelingWidget", "Please open an image folder first."
            ),
        )
        return
    from anylabeling.views.labeling.advanced.ops.instance_mask_dialog import (
        open_instance_occlusion_dialog,
    )

    open_instance_occlusion_dialog(widget)


def _open_label_jump(widget) -> None:
    if not getattr(widget, "image_list", None):
        QMessageBox.information(
            widget,
            QCoreApplication.translate("LabelingWidget","Jump by Labels"),
            QCoreApplication.translate("LabelingWidget","Please open an image folder first."),
        )
        return
    from anylabeling.views.labeling.advanced.ops.label_jump_dialog import (
        open_label_jump_dialog,
    )

    open_label_jump_dialog(widget)


def register_advanced_menu(widget: Any) -> None:
    """
    Create Advanced menu actions on `widget` (LabelingWidget).
    Expects `widget.menus.advanced` to already exist.
    """
    install_canvas_hooks(widget.canvas)
    _install_widget_controllers(widget)

    try:
        widget.canvas.compare_review_label_clicked.connect(
            widget._on_compare_review_label_clicked
        )
    except Exception:
        pass

    action = functools.partial(utils.new_action, widget)

    open_stats = action(
        QCoreApplication.translate("LabelingWidget","Dataset Statistics"),
        lambda: _open_dataset_statistics(widget),
        tip=QCoreApplication.translate("LabelingWidget","Batch image quality metrics and annotation distribution"),
    )
    dataset_split = action(
        QCoreApplication.translate("LabelingWidget","Dataset Split…"),
        lambda: _guarded(
            widget,
            "Dataset Split",
            lambda w: __import__(
                "anylabeling.views.labeling.advanced.ops.dataset_split_dialog",
                fromlist=["open_dataset_split_dialog"],
            ).open_dataset_split_dialog(w),
            need_images=False,
        ),
        tip=QCoreApplication.translate("LabelingWidget","Write train/val/test/all.txt lists by ratio"),
    )
    batch_check = action(
        QCoreApplication.translate("LabelingWidget","Batch Annotation Check"),
        widget.toggle_annotation_inspector,
        tip=QCoreApplication.translate("LabelingWidget",
            "Build/browse crop cache and highlight annotations (batch QA)"
        ),
        checkable=True,
        enabled=True,
    )
    label_dedup = action(
        QCoreApplication.translate("LabelingWidget","Label Deduplication…"),
        lambda: _guarded(
            widget,
            "Label Deduplication",
            lambda w: __import__(
                "anylabeling.views.labeling.advanced.ops.label_dedup_dialog",
                fromlist=["open_label_dedup_dialog"],
            ).open_label_dedup_dialog(w),
        ),
        tip=QCoreApplication.translate("LabelingWidget","Remove same-class high-IoU duplicate boxes"),
    )
    dataset_rename = action(
        QCoreApplication.translate("LabelingWidget","Dataset Rename…"),
        lambda: _guarded(
            widget,
            "Dataset Rename",
            lambda w: __import__(
                "anylabeling.views.labeling.advanced.ops.dataset_rename_dialog",
                fromlist=["open_dataset_rename_dialog"],
            ).open_dataset_rename_dialog(w),
        ),
        tip=QCoreApplication.translate("LabelingWidget","Batch-rename images and sync JSON / imagePath"),
    )
    annotation_compare = action(
        QCoreApplication.translate("LabelingWidget","Annotation Compare…"),
        widget.open_annotation_compare,
        tip=QCoreApplication.translate("LabelingWidget","Compare GT JSON with YOLO predictions"),
    )
    model_eval = action(
        QCoreApplication.translate("LabelingWidget","Model Evaluation…"),
        widget.open_model_eval,
        tip=QCoreApplication.translate("LabelingWidget","Mark false negatives / false positives vs GT"),
    )
    clear_compare = action(
        QCoreApplication.translate("LabelingWidget","Clear Compare Results…"),
        widget.open_clear_annotation_compare_results,
        tip=QCoreApplication.translate("LabelingWidget","Clear annotation-compare and model-eval marks"),
    )
    sticker = action(
        QCoreApplication.translate("LabelingWidget","Sticker"),
        widget.open_sticker_mode,
        tip=QCoreApplication.translate("LabelingWidget","Auto overlay materials to address insufficient samples"),
    )
    desensitize = action(
        QCoreApplication.translate("LabelingWidget","Dataset Desensitization"),
        widget.open_desensitize_mode,
        tip=QCoreApplication.translate("LabelingWidget",
            "Pixelate masked regions on the current image for dataset privacy"
        ),
    )
    anno_filter = action(
        QCoreApplication.translate("LabelingWidget","Annotation Filter…"),
        lambda: _guarded(
            widget,
            "Annotation Filter",
            lambda w: __import__(
                "anylabeling.views.labeling.advanced.ops.annotation_filter_dialog",
                fromlist=["AnnotationFilterDialog"],
            ).AnnotationFilterDialog(w, image_paths=list(w.image_list)).exec(),
        ),
        tip=QCoreApplication.translate("LabelingWidget","Move images/JSON by bounding-box size thresholds"),
    )
    dataset_filter = action(
        QCoreApplication.translate("LabelingWidget","Dataset Filter…"),
        lambda: _guarded(
            widget,
            "Dataset Filter",
            lambda w: __import__(
                "anylabeling.views.labeling.advanced.ops.dataset_filter_dialog",
                fromlist=["open_dataset_filter_dialog"],
            ).open_dataset_filter_dialog(w),
        ),
        tip=QCoreApplication.translate("LabelingWidget",
            "Copy or move images/JSON by selected labels or empty annotations"
        ),
    )
    dataset_dedup = action(
        QCoreApplication.translate("LabelingWidget", "Dataset Dedup…"),
        lambda: _guarded(
            widget,
            "Dataset Dedup",
            lambda w: __import__(
                "anylabeling.views.labeling.advanced.dedup.dialog",
                fromlist=["open_dataset_dedup_dialog"],
            ).open_dataset_dedup_dialog(w),
        ),
        tip=QCoreApplication.translate(
            "LabelingWidget",
            "Find near-duplicate images in the open folder and delete extras",
        ),
    )
    refined_matting = action(
        QCoreApplication.translate("LabelingWidget", "Refined Matting…"),
        lambda: _guarded(
            widget,
            "Refined Matting",
            lambda w: __import__(
                "anylabeling.views.labeling.advanced.matting.dialog",
                fromlist=["open_refined_matting_dialog"],
            ).open_refined_matting_dialog(w),
        ),
        tip=QCoreApplication.translate(
            "LabelingWidget",
            "Export RGBA crops via RMBG: fine (crop then refine) or fast (full image then crop)",
        ),
    )
    dataset_augment = action(
        QCoreApplication.translate("LabelingWidget", "Image Augmentation…"),
        lambda: _guarded(
            widget,
            "Image Augmentation",
            lambda w: __import__(
                "anylabeling.views.labeling.advanced.augment.dialog",
                fromlist=["open_image_augmentation_dialog"],
            ).open_image_augmentation_dialog(w),
        ),
        tip=QCoreApplication.translate(
            "LabelingWidget",
            "Apply one photometric augmentation per image and save images with JSON",
        ),
    )
    merged_yolo_export = action(
        QCoreApplication.translate("LabelingWidget", "Merged YOLO Export…"),
        lambda: _guarded(
            widget,
            "Merged YOLO Export",
            lambda w: __import__(
                "anylabeling.views.labeling.advanced.ops.merged_yolo_export_dialog",
                fromlist=["open_merged_yolo_export_dialog"],
            ).open_merged_yolo_export_dialog(w),
        ),
        tip=QCoreApplication.translate(
            "LabelingWidget",
            "Export YOLO labels by mapping many dataset labels to each "
            "class in classes.txt",
        ),
    )
    bind_menu_action_i18n(
        widget,
        merged_yolo_export,
        "Merged YOLO Export…",
        "Export YOLO labels by mapping many dataset labels to each "
        "class in classes.txt",
    )
    label_jump = action(
        QCoreApplication.translate("LabelingWidget","Jump by Labels…"),
        lambda: _open_label_jump(widget),
        tip=QCoreApplication.translate("LabelingWidget",
            "Select labels and jump to previous/next image containing any of them"
        ),
    )
    instance_occlusion = action(
        QCoreApplication.translate("LabelingWidget", "Instance Occlusion…"),
        lambda: _open_instance_occlusion(widget),
        tip=QCoreApplication.translate(
            "LabelingWidget",
            "Show semi-transparent masks only for selected instance labels",
        ),
    )
    bind_menu_action_i18n(
        widget,
        instance_occlusion,
        "Instance Occlusion…",
        "Show semi-transparent masks only for selected instance labels",
    )

    try:
        widget.actions.batch_annotation_check = batch_check
    except Exception:
        pass

    utils.add_actions(
        widget.menus.advanced,
        (
            open_stats,
            dataset_split,
            batch_check,
            label_dedup,
            dataset_rename,
            annotation_compare,
            model_eval,
            clear_compare,
            sticker,
            desensitize,
            dataset_filter,
            anno_filter,
            dataset_dedup,
            dataset_augment,
            refined_matting,
            merged_yolo_export,
            label_jump,
            instance_occlusion,
        ),
    )
