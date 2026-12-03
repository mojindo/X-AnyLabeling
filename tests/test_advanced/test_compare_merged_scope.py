from anylabeling.views.labeling.advanced.compare.annotation_compare import (
    merged_export_fine_label_choices,
    is_valid_merged_fn_relabel,
    REVIEW_MODE_ANNOTATION,
    REVIEW_MODE_MODEL_EVAL,
    CompareSettings,
    STATUS_MODEL_FALSE,
    STATUS_MODEL_MISS,
    STATUS_SUSPECT_FN,
    STATUS_SUSPECT_FP,
    compare_shapes,
    compute_det_val_metrics,
    get_compare_status,
)


def _rect(label: str, status=None):
    shape = {
        "label": label,
        "shape_type": "rectangle",
        "points": [[0, 0], [10, 0], [10, 10], [0, 10]],
        "attributes": {},
    }
    if status:
        shape["attributes"]["_compare_status"] = status
    return shape


def _rect_at(label, x0, y0, size=10):
    shape = {
        "label": label,
        "shape_type": "rectangle",
        "points": [
            [x0, y0],
            [x0 + size, y0],
            [x0 + size, y0 + size],
            [x0, y0 + size],
        ],
        "attributes": {},
    }
    return shape


def test_non_merged_pred_without_gt_still_flags_miss():
    settings = CompareSettings(merged_mode=False, match_thresh=0.3)
    classes = ["truck", "car"]
    gt = [_rect_at("car", 0, 0)]
    pred = [_rect_at("truck", 100, 100)]
    merged, stats = compare_shapes(gt, pred, settings, classes=classes)
    assert stats.suspect_fn == 1
    assert any(get_compare_status(s) == STATUS_SUSPECT_FN for s in merged)


def test_non_merged_gt_outside_classes_skipped():
    settings = CompareSettings(merged_mode=False)
    classes = ["car"]
    gt = [_rect("dog"), _rect("car")]
    pred = []
    merged, stats = compare_shapes(gt, pred, settings, classes=classes)
    assert stats.suspect_fp == 1
    assert sum(1 for s in merged if s["label"] == "dog" and not get_compare_status(s)) == 1


def test_merged_mode_groups_fine_gt_with_export_pred():
    mapping = {
        "person_stand": "person",
        "person_sit": "person",
    }
    settings = CompareSettings(
        merged_mode=True,
        label_to_export=mapping,
        match_thresh=0.5,
    )
    classes = ["person"]
    gt = [_rect("person_stand")]
    pred = [_rect("person")]
    merged, stats = compare_shapes(gt, pred, settings, classes=classes)
    assert stats.matched >= 1
    assert stats.suspect_fn == 0
    assert stats.suspect_fp == 0


def test_merged_mode_unmapped_gt_skipped():
    settings = CompareSettings(
        merged_mode=True,
        label_to_export={"person_stand": "person"},
    )
    classes = ["person"]
    gt = [_rect("person"), _rect("person_stand")]
    pred = []
    merged, stats = compare_shapes(gt, pred, settings, classes=classes)
    # unmapped literal "person" GT skipped; person_stand → miss
    assert stats.suspect_fp == 1
    assert any(s["label"] == "person" and not get_compare_status(s) for s in merged)


def test_cross_class_overlap_annotation_rules():
    settings = CompareSettings(merged_mode=False, match_thresh=0.3)
    classes = ["car", "truck"]
    gt = [_rect("car")]
    pred = [_rect("truck")]
    merged, stats = compare_shapes(gt, pred, settings, classes=classes)
    assert stats.suspect_fp == 1
    assert stats.suspect_fn == 0


def test_cross_class_overlap_model_eval_rules():
    settings = CompareSettings(
        merged_mode=False,
        match_thresh=0.3,
        review_mode=REVIEW_MODE_MODEL_EVAL,
    )
    classes = ["car", "truck"]
    gt = [_rect("car")]
    pred = [_rect("truck")]
    merged, stats = compare_shapes(gt, pred, settings, classes=classes)
    assert stats.suspect_fp == 0
    assert stats.suspect_fn == 1
    assert any(get_compare_status(s) == STATUS_MODEL_FALSE for s in merged)
    assert not any(get_compare_status(s) == STATUS_MODEL_MISS for s in merged)


def test_merged_fine_label_choices_exclude_export_name():
    m = {"person_stand": "person", "person_sit": "person"}
    assert merged_export_fine_label_choices("person", m) == [
        "person_sit",
        "person_stand",
    ]


def test_merged_fn_relabel_rejects_bare_export_name():
    m = {"person_stand": "person", "person_sit": "person"}
    assert not is_valid_merged_fn_relabel("person", "person", m)
    assert is_valid_merged_fn_relabel("person", "person_stand", m)
    assert is_valid_merged_fn_relabel("person", "new_fine_tag", m)


def test_merged_fine_label_choices_include_same_name():
    m = {"person": "person", "person_stand": "person"}
    assert "person" in merged_export_fine_label_choices("person", m)
    assert "person_stand" in merged_export_fine_label_choices("person", m)


def test_val_metrics_pred_class_without_gt():
    settings = CompareSettings(merged_mode=False)
    records = [(0, [], [_rect("truck")])]
    m = compute_det_val_metrics(
        records, match_mode="iou", settings=settings, classes=["truck"]
    )
    assert m.num_pred == 1
    assert m.num_gt == 0