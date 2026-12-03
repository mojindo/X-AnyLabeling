"""i18n + path helpers for compare / model-eval (bound on LabelingWidget at runtime)."""

from __future__ import annotations

import os.path as osp
from typing import Any, Optional

from PyQt6.QtCore import QCoreApplication, QObject

_COMPARE_CTX = "_CompareWidgetMethods"
_PREFLIGHT_CTX = "ComparePreflight"
_BATCH_SUMMARY_CTX = "CompareBatchSummary"
_DIALOG_SHARED_CTX = "CompareDialogShared"


def tr_preflight(source: str) -> str:
    return QCoreApplication.translate(_PREFLIGHT_CTX, source)


def tr_batch_summary(source: str) -> str:
    return QCoreApplication.translate(_BATCH_SUMMARY_CTX, source)


def tr_compare_dialog(source: str) -> str:
    return QCoreApplication.translate(_DIALOG_SHARED_CTX, source)


class CompareDialogShared(QObject):
    """Shared compare / model-eval dialog strings (harvest)."""

    def _pylupdate_catalog(self) -> None:
        self.tr("Prediction filter:")
        self.tr("Enable prediction edge filter (missed labels / false alarms only)")
        self.tr(
            "When enabled, edge-touching elongated predictions still match "
            "ground truth (false-label / miss checks unchanged). They will not "
            "be added as missed-label or false-alarm marks when unmatched."
        )
        self.tr("Edge margin (px):")
        self.tr("Aspect ratio >")
        self.tr("Edges:")
        self.tr("Left")
        self.tr("Right")
        self.tr("Top")
        self.tr("Bottom")
        self.tr("Select at least one image edge for prediction filter.")


class CompareBatchSummary(QObject):
    """Harvest strings for batch result / val-metrics summaries."""

    def _pylupdate_catalog(self) -> None:
        self.tr(
            "Processed %d image(s).\n"
            "Matched: %d, suspect missed labels: %d, suspect false labels: %d.\n"
            "Backup: %s"
        )
        self.tr(
            "Processed %d image(s).\n"
            "Matched: %d, misses: %d, false alarms: %d.\n"
            "Backup: %s"
        )
        self.tr("Created %d empty label file(s) for images without JSON.")
        self.tr("%d warning(s).")
        self.tr(
            "YOLO-val metrics (overlap=%s):\n"
            "  Precision: %s\n"
            "  Recall: %s\n"
            "  mAP50: %s\n"
            "  mAP50-95: %s\n"
            "  (%d images, %d GT, %d pred, %d class(es))"
        )


class ComparePreflight(QObject):
    """Translation catalog for compare preflight (harvest only)."""

    def _pylupdate_catalog(self) -> None:
        self.tr("classes.txt is empty.")
        self.tr("Mapping file has no mappings section.")
        self.tr("Merged export mode requires a valid label mapping.")
        self.tr(
            "classes in the mapping file differ from the selected classes.txt."
        )
        self.tr("%1 mapping(s) point to export classes not in classes.txt.")
        self.tr("No mappings apply to the selected classes.txt.")
        self.tr(
            "classes.txt has names not used as export classes in the mapping: %1"
        )
        self.tr(
            "Mapping defines export classes missing from classes.txt: %1"
        )
        self.tr("GT labels not listed in the mapping will be skipped: %1")
        self.tr(
            "No GT label names appear in classes.txt (fine-grained GT with "
            "merged classes.txt?). Enable merged export mode or fix classes.txt."
        )
        self.tr("GT labels outside classes.txt will not participate: %1")
        self.tr(
            "classes.txt includes classes with no GT boxes in this project; "
            "predictions for them will still be checked for misses."
        )


class _CompareWidgetMethods(QObject):
    """Qt translation context for review UI installed on LabelingWidget."""

    def _pylupdate_catalog(self) -> None:
        """Strings for pylupdate6 only (not called at runtime)."""
        self.tr("Browse Mode")
        self.tr(
            "Browse mode: keep unreviewed suspect marks and switch images "
            "without confirmation. Uncheck to require confirmation before switching."
        )
        self.tr("Accept This Check")
        self.tr(
            "Accept all suspect marks on this image: keep missed-label boxes "
            "as annotations; keep false-label boxes and clear their flags."
        )
        self.tr("Clear This Check")
        self.tr(
            "Clear all suspect marks on this image: delete missed-label / "
            "false-alarm boxes; keep false-label / miss boxes and remove flags."
        )
        self.tr("Clear Dataset Checks")
        self.tr(
            "Clear compare / model-eval marks on the whole dataset "
            "(same as Advanced → Clear Compare Results)."
        )
        self.tr("Prev Missed")
        self.tr("Next Missed")
        self.tr("Prev False-Label")
        self.tr("Next False-Label")
        self.tr("Open previous image with suspect missed labels (annotation compare)")
        self.tr("Open next image with suspect missed labels (annotation compare)")
        self.tr("Open previous image with suspect false labels (annotation compare)")
        self.tr("Open next image with suspect false labels (annotation compare)")
        self.tr("Mode:")
        self.tr("Shortcuts:")
        self.tr("Settings")
        self.tr("Previous")
        self.tr("Next")
        self.tr("Model Evaluation Review")
        self.tr("Annotation Compare Review")
        self.tr("Next false alarm")
        self.tr("Next miss")
        self.tr("Next missed")
        self.tr("Next false-label")
        self.tr("Browse mode on")
        self.tr("Browse mode off")
        self.tr("Prev False Alarm")
        self.tr("Next False Alarm")
        self.tr("Prev Miss")
        self.tr("Next Miss")
        self.tr("No image loaded.")
        self.tr("No unreviewed compare marks on this image.")
        self.tr("Unreviewed Compare Marks")
        self.tr("Keep markers")
        self.tr("Accept results")
        self.tr("Cancel")
        self.tr("Open previous image with model false alarms")
        self.tr("Open next image with model false alarms")
        self.tr("Open previous image with model misses")
        self.tr("Open next image with model misses")
        self.tr("Suspect missed label")
        self.tr("Suspect false label")
        self.tr("False alarm")
        self.tr("Miss")
        self.tr(
            "Open previous image with suspect missed labels"
        )
        self.tr("Open next image with suspect missed labels")
        self.tr("Open previous image with suspect false labels")
        self.tr("Open next image with suspect false labels")
        self.tr(
            "Accepted model-eval results: %d false alarm(s) kept, "
            "%d miss flag(s) cleared."
        )
        self.tr(
            "Accepted compare results: %d missed label(s) kept, "
            "%d false-label flag(s) cleared."
        )
        self.tr(
            "Clear all suspect marks on this image?\n\n"
            "• Delete pred-side marks (missed / false-alarm): %d\n"
            "• Clear GT-side flags (false-label / miss): %d"
        )
        self.tr(
            "Cleared this image: removed %d pred-side mark(s), "
            "cleared %d GT-side flag(s)."
        )
        self.tr("No more images with false alarms in this dataset.")
        self.tr("Already on the first image with false alarms in this pass.")
        self.tr("Already on the last image with false alarms in this pass.")
        self.tr("No more images with suspect missed labels in this dataset.")
        self.tr(
            "Already on the first image with suspect missed labels in this pass."
        )
        self.tr(
            "Already on the last image with suspect missed labels in this pass."
        )
        self.tr("No more images with misses in this dataset.")
        self.tr("Already on the first image with misses in this pass.")
        self.tr("Already on the last image with misses in this pass.")
        self.tr("No more images with suspect false labels in this dataset.")
        self.tr(
            "Already on the first image with suspect false labels in this pass."
        )
        self.tr(
            "Already on the last image with suspect false labels in this pass."
        )
        self.tr(
            "No more images with suspect missed/false labels in this dataset."
        )
        self.tr("Already on the last image with compare issues in this pass.")
        self.tr(
            "This image still has unreviewed suspect missed/false labels."
        )
        self.tr(
            "Merged export mode: %1 prediction-side mark(s) need a manual "
            "dataset label (reject or change label). "
            "Accept GT-side marks only on this image?"
        )
        self.tr("Choose an action before switching images:\n"
            "• Keep markers — save and switch to the next image now\n"
            "• Accept results — apply to this image and stay here; "
            "switch manually after you verify"
        )


def tr_compare(source: str) -> str:
    return QCoreApplication.translate(_COMPARE_CTX, source)


def project_browse_start(parent: Optional[Any], current: str = "") -> str:
    """Initial folder for QFileDialog — current field, then open project paths."""
    cur = (current or "").strip()
    if cur:
        if osp.isfile(cur):
            return osp.dirname(osp.abspath(cur))
        if osp.isdir(cur):
            return cur
    if parent is None:
        return ""
    out = getattr(parent, "output_dir", None)
    if out and osp.isdir(str(out)):
        return str(out)
    fn = getattr(parent, "filename", None)
    if fn and osp.isfile(fn):
        return osp.dirname(osp.abspath(fn))
    lod = getattr(parent, "last_open_dir", None)
    if lod and osp.isdir(lod):
        return str(lod)
    return ""