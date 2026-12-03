from anylabeling.views.labeling.advanced.compare.annotation_compare import (
    CompareSettings,
    compare_shapes,
    filter_pred_shapes_edge_aspect,
    is_pred_edge_aspect_filtered,
)


def _rect(x0, y0, x1, y1, label="car"):
    return {
        "label": label,
        "shape_type": "rectangle",
        "points": [[x0, y0], [x1, y1]],
        "group_id": None,
        "flags": {},
    }


def test_edge_elongated_pred_is_filtered():
    settings = CompareSettings(
        pred_edge_filter_enabled=True,
        pred_edge_filter_margin=5.0,
        pred_edge_filter_aspect=3.0,
    )
    # touches left, w=400 h=50 -> ratio 8
    shape = _rect(2, 100, 402, 150)
    assert is_pred_edge_aspect_filtered(shape, 640, 480, settings)
    kept = filter_pred_shapes_edge_aspect([shape], 640, 480, settings)
    assert kept == []


def test_center_elongated_not_filtered():
    settings = CompareSettings(
        pred_edge_filter_enabled=True,
        pred_edge_filter_margin=5.0,
        pred_edge_filter_aspect=3.0,
    )
    shape = _rect(120, 200, 520, 250)
    assert not is_pred_edge_aspect_filtered(shape, 640, 480, settings)


def test_edge_square_not_filtered():
    settings = CompareSettings(
        pred_edge_filter_enabled=True,
        pred_edge_filter_margin=5.0,
        pred_edge_filter_aspect=3.0,
    )
    shape = _rect(1, 1, 101, 101)
    assert not is_pred_edge_aspect_filtered(shape, 640, 480, settings)


def test_filter_disabled_keeps_all():
    settings = CompareSettings(pred_edge_filter_enabled=False)
    shape = _rect(2, 100, 402, 150)
    assert not is_pred_edge_aspect_filtered(shape, 640, 480, settings)
    assert filter_pred_shapes_edge_aspect([shape], 640, 480, settings) == [shape]


def test_filtered_unmatched_pred_not_marked_as_missed():
    settings = CompareSettings(
        pred_edge_filter_enabled=True,
        pred_edge_filter_margin=5.0,
        pred_edge_filter_aspect=3.0,
        check_fn=True,
    )
    pred = _rect(2, 100, 402, 150)
    _, st_on = compare_shapes(
        [], [pred], settings, classes=["car"], image_size=(640, 480)
    )
    assert st_on.suspect_fn == 0

    settings_off = CompareSettings(pred_edge_filter_enabled=False, check_fn=True)
    _, st_off = compare_shapes(
        [], [pred], settings_off, classes=["car"], image_size=(640, 480)
    )
    assert st_off.suspect_fn == 1


def test_top_elongated_ignored_when_only_left_right_edges():
    settings = CompareSettings(
        pred_edge_filter_enabled=True,
        pred_edge_filter_margin=5.0,
        pred_edge_filter_aspect=3.0,
        pred_edge_filter_left=True,
        pred_edge_filter_right=True,
        pred_edge_filter_top=False,
        pred_edge_filter_bottom=False,
    )
    # touches top, tall narrow strip (aspect 4)
    shape = _rect(100, 2, 200, 402)
    assert not is_pred_edge_aspect_filtered(shape, 640, 480, settings)


def test_top_elongated_filtered_when_top_edge_enabled():
    settings = CompareSettings(
        pred_edge_filter_enabled=True,
        pred_edge_filter_margin=5.0,
        pred_edge_filter_aspect=3.0,
        pred_edge_filter_top=True,
        pred_edge_filter_left=False,
        pred_edge_filter_right=False,
        pred_edge_filter_bottom=False,
    )
    shape = _rect(100, 2, 200, 402)
    assert is_pred_edge_aspect_filtered(shape, 640, 480, settings)


def test_filtered_pred_still_matches_gt_no_false_label():
    settings = CompareSettings(
        pred_edge_filter_enabled=True,
        pred_edge_filter_margin=5.0,
        pred_edge_filter_aspect=3.0,
        match_thresh=0.3,
        match_mode="ios",
        check_fp=True,
        check_fn=True,
    )
    gt = _rect(50, 110, 150, 140)
    pred = _rect(2, 100, 402, 150)
    _, st = compare_shapes(
        [gt], [pred], settings, classes=["car"], image_size=(640, 480)
    )
    assert st.matched >= 1
    assert st.suspect_fp == 0
    assert st.suspect_fn == 0