import json
import os
import tempfile

from anylabeling.views.labeling.advanced.ops.dataset_split_engine import (
    ImageLabelInfo,
    classes_missing_from_train,
    load_image_label_info,
    paths_for_all_list,
    run_split,
    split_sizes,
    stratified_split_paths,
)


def _write_label(path_img: str, labels: list[str]) -> None:
    data = {
        "version": "0.4.30",
        "shapes": [
            {
                "label": lb,
                "shape_type": "rectangle",
                "points": [[0, 0], [10, 10]],
            }
            for lb in labels
        ],
        "imagePath": os.path.basename(path_img),
    }
    json_path = os.path.splitext(path_img)[0] + ".json"
    with open(json_path, "w", encoding="utf-8") as fp:
        json.dump(data, fp)


def test_split_sizes_remainder_goes_to_test():
    assert split_sizes(10, 7, 2, 1) == (7, 2, 1)
    assert split_sizes(11, 7, 2, 1) == (7, 2, 2)


def test_stratified_spreads_rare_class():
  with tempfile.TemporaryDirectory() as td:
        paths = []
        infos = []
        for i in range(9):
            p = os.path.join(td, f"a_{i}.jpg")
            open(p, "wb").close()
            _write_label(p, ["cat"])
            paths.append(p)
            infos.append(load_image_label_info(p))
        for i in range(9):
            p = os.path.join(td, f"b_{i}.jpg")
            open(p, "wb").close()
            _write_label(p, ["dog"])
            paths.append(p)
            infos.append(load_image_label_info(p))

        tr, va, te = stratified_split_paths(infos, w_train=7, w_val=2, w_test=1, seed=1)
        assert len(tr) == 12
        assert len(va) + len(te) == 6

        def count_class(split_paths, cls):
            n = 0
            for p in split_paths:
                info = load_image_label_info(p)
                if cls in info.labels:
                    n += 1
            return n

        for cls in ("cat", "dog"):
            assert 5 <= count_class(tr, cls) <= 8
            assert count_class(va, cls) >= 1
            assert count_class(te, cls) >= 0


def test_empty_images_reach_train_under_stratify():
    with tempfile.TemporaryDirectory() as td:
        paths = []
        infos = []
        for i in range(50):
            p = os.path.join(td, f"lbl_{i}.jpg")
            open(p, "wb").close()
            _write_label(p, ["obj"])
            paths.append(p)
            infos.append(load_image_label_info(p))
        for i in range(30):
            p = os.path.join(td, f"empty_{i}.jpg")
            open(p, "wb").close()
            paths.append(p)
            infos.append(load_image_label_info(p))

        tr, va, te = stratified_split_paths(
            infos, w_train=7, w_val=2, w_test=1, seed=42
        )
        empty = {p for p in paths if "empty_" in os.path.basename(p)}
        assert any(p in empty for p in tr)
        assert any(p in empty for p in va)
        assert sum(1 for p in tr if p in empty) >= 15


def test_run_split_stratify_is_deterministic():
    with tempfile.TemporaryDirectory() as td:
        paths = []
        for i in range(20):
            p = os.path.join(td, f"img_{i}.jpg")
            open(p, "wb").close()
            _write_label(p, ["x" if i % 2 == 0 else "y"])
            paths.append(p)
        a = run_split(
            paths,
            w_train=8,
            w_val=1,
            w_test=1,
            stratify=True,
            shuffle=False,
            seed=99,
        )
        b = run_split(
            paths,
            w_train=8,
            w_val=1,
            w_test=1,
            stratify=True,
            shuffle=False,
            seed=99,
        )
        assert a == b


def test_frequent_class_follows_ratio_not_test_dump():
    """A non-rare class must not stay at one train image while test grows."""
    with tempfile.TemporaryDirectory() as td:
        infos = []
        for i in range(30):
            p = os.path.join(td, f"helmet_{i}.jpg")
            open(p, "wb").close()
            _write_label(p, ["helmet"])
            infos.append(load_image_label_info(p))

        tr, va, te = stratified_split_paths(
            infos, w_train=7, w_val=2, w_test=1, seed=1, rare_threshold=10
        )

        def _n(split, cls="helmet"):
            return sum(1 for p in split if cls in load_image_label_info(p).labels)

        train_n, val_n, test_n = _n(tr), _n(va), _n(te)
        assert train_n + val_n + test_n == 30
        assert train_n >= val_n
        assert train_n > test_n
        assert train_n >= 18
        assert val_n >= 4
        assert test_n >= 2


def test_frequent_class_keeps_val_share_when_mixed_with_rare():
    """Co-occurring rare labels must not pull a frequent class entirely into train."""
    with tempfile.TemporaryDirectory() as td:
        infos = []
        for i in range(40):
            p = os.path.join(td, f"only_{i}.jpg")
            open(p, "wb").close()
            _write_label(p, ["excavator"])
            infos.append(load_image_label_info(p))
        for i in range(8):
            p = os.path.join(td, f"mix_{i}.jpg")
            open(p, "wb").close()
            _write_label(p, ["excavator", f"rare_{i % 4}"])
            infos.append(load_image_label_info(p))

        tr, va, te = stratified_split_paths(
            infos, w_train=7, w_val=2, w_test=1, seed=2, rare_threshold=10
        )

        def _n(split, cls):
            return sum(1 for p in split if cls in load_image_label_info(p).labels)

        train_n, val_n, test_n = _n(tr, "excavator"), _n(va, "excavator"), _n(te, "excavator")
        assert train_n + val_n + test_n == 48
        assert val_n + test_n >= 8
        assert not classes_missing_from_train(tr, all_infos=infos)


def test_every_class_present_in_train_with_tail_and_head():
    """Tail class only co-occurs with a frequent head class."""
    with tempfile.TemporaryDirectory() as td:
        infos = []
        for i in range(40):
            p = os.path.join(td, f"head_{i}.jpg")
            open(p, "wb").close()
            _write_label(p, ["head"])
            infos.append(load_image_label_info(p))
        for i in range(8):
            p = os.path.join(td, f"mix_{i}.jpg")
            open(p, "wb").close()
            _write_label(p, ["head", "tail"])
            infos.append(load_image_label_info(p))

        tr, va, te = stratified_split_paths(
            infos, w_train=7, w_val=2, w_test=1, seed=3, rare_threshold=10
        )
        assert not classes_missing_from_train(tr, all_infos=infos)
        tail_in_train = sum(
            1
            for p in tr
            if "tail" in load_image_label_info(p).labels
        )
        assert tail_in_train >= 1


def test_paths_for_all_list_excludes_test_when_isolated():
    all_paths = ["a.jpg", "b.jpg", "c.jpg"]
    tr, va, te = ["a.jpg"], ["b.jpg"], ["c.jpg"]
    assert paths_for_all_list(
        all_paths,
        part_train=tr,
        part_val=va,
        part_test=te,
        exclude_test_from_all=True,
    ) == ["a.jpg", "b.jpg"]
    assert paths_for_all_list(
        all_paths,
        part_train=tr,
        part_val=va,
        part_test=te,
        exclude_test_from_all=False,
    ) == all_paths