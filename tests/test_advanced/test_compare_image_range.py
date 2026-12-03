from anylabeling.views.labeling.advanced.compare.compare_dialog_utils import (
    slice_image_paths_by_index_range,
)


def test_slice_image_paths_inclusive():
    paths = [f"/img/{i}.jpg" for i in range(5)]
    assert slice_image_paths_by_index_range(paths, 1, 5) == paths
    assert slice_image_paths_by_index_range(paths, 2, 4) == paths[1:4]
    assert slice_image_paths_by_index_range(paths, 5, 5) == [paths[4]]


def test_slice_image_paths_invalid():
    paths = ["/a.jpg", "/b.jpg"]
    assert slice_image_paths_by_index_range([], 1, 1) == []
    assert slice_image_paths_by_index_range(paths, 3, 3) == []
    assert slice_image_paths_by_index_range(paths, 2, 1) == []


def test_slice_to_clamped_to_list_length():
    paths = ["/a.jpg", "/b.jpg"]
    assert slice_image_paths_by_index_range(paths, 1, 99) == paths