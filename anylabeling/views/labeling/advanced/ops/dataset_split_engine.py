"""Train / val / test split with optional label-stratified assignment."""

from __future__ import annotations

import json
import os.path as osp
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from anylabeling.views.labeling.advanced.ops.dataset_filter import (
    transfer_image_and_label,
)
from anylabeling.views.labeling.classifier.utils import get_label_file_path

UNLABELED = "__unlabeled__"


def split_sizes(n: int, w_train: int, w_val: int, w_test: int) -> Tuple[int, int, int]:
    total_w = w_train + w_val + w_test
    if total_w <= 0:
        raise ValueError("invalid weights")
    n_train = n * w_train // total_w
    n_val = n * w_val // total_w
    n_test = n - n_train - n_val
    return n_train, n_val, n_test


def _load_json(path: str) -> Optional[dict]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


@dataclass(frozen=True)
class ImageLabelInfo:
    path: str
    labels: frozenset[str]
    box_counts: Tuple[Tuple[str, int], ...]

    @property
    def label_set(self) -> Set[str]:
        return set(self.labels) if self.labels else {UNLABELED}


def _labels_from_annotation_data(data: dict) -> Counter[str]:
    counter: Counter[str] = Counter()
    for shape in data.get("shapes") or []:
        if not isinstance(shape, dict):
            continue
        label = shape.get("label")
        if label is None:
            continue
        name = str(label).strip()
        if name:
            counter[name] += 1
    flags = data.get("flags")
    if isinstance(flags, dict):
        for key, value in flags.items():
            if value and str(key).strip():
                counter[str(key).strip()] += 1
    return counter


def load_image_label_info(
    image_path: str, *, output_dir: Optional[str] = None
) -> ImageLabelInfo:
    label_path = get_label_file_path(image_path, output_dir)
    data = _load_json(label_path)
    if not data:
        return ImageLabelInfo(path=image_path, labels=frozenset(), box_counts=())

    counter = _labels_from_annotation_data(data)
    labels = frozenset(counter.keys())
    box_counts = tuple(sorted(counter.items(), key=lambda x: (-x[1], x[0])))
    return ImageLabelInfo(path=image_path, labels=labels, box_counts=box_counts)


def is_unlabeled_image_info(info: ImageLabelInfo) -> bool:
    return not info.labels


def load_all_image_labels(
    image_paths: Sequence[str], *, output_dir: Optional[str] = None
) -> List[ImageLabelInfo]:
    return [load_image_label_info(p, output_dir=output_dir) for p in image_paths]


@dataclass
class SplitSetStats:
    image_count: int
    unlabeled_images: int
    per_class_images: Dict[str, int]
    per_class_boxes: Dict[str, int]

    def sorted_rows(self) -> List[Tuple[str, int, int]]:
        classes = set(self.per_class_images) | set(self.per_class_boxes)
        classes.discard(UNLABELED)
        rows = []
        for name in sorted(classes):
            rows.append(
                (
                    name,
                    int(self.per_class_images.get(name, 0)),
                    int(self.per_class_boxes.get(name, 0)),
                )
            )
        return rows


def compute_split_stats(
    image_paths: Sequence[str], *, output_dir: Optional[str] = None
) -> SplitSetStats:
    per_class_images: Counter[str] = Counter()
    per_class_boxes: Counter[str] = Counter()
    unlabeled = 0
    for p in image_paths:
        info = load_image_label_info(p, output_dir=output_dir)
        if not info.labels:
            unlabeled += 1
            continue
        for lb in info.labels:
            per_class_images[lb] += 1
        for lb, cnt in info.box_counts:
            per_class_boxes[lb] += int(cnt)
    return SplitSetStats(
        image_count=len(image_paths),
        unlabeled_images=unlabeled,
        per_class_images=dict(per_class_images),
        per_class_boxes=dict(per_class_boxes),
    )


def random_split_paths(
    paths: Sequence[str],
    *,
    w_train: int,
    w_val: int,
    w_test: int,
    shuffle: bool,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    items = list(paths)
    if shuffle:
        rng = random.Random(int(seed))
        rng.shuffle(items)
    n_tr, n_v, n_te = split_sizes(len(items), w_train, w_val, w_test)
    i0 = 0
    part_train = items[i0 : i0 + n_tr]
    i0 += n_tr
    part_val = items[i0 : i0 + n_v]
    i0 += n_v
    part_test = items[i0 : i0 + n_te]
    return part_train, part_val, part_test


@dataclass(frozen=True)
class _ClassTarget:
    train_min: int
    val_min: int
    test_min: int
    is_rare: bool
    train_target: int
    val_target: int
    test_target: int


def _class_target(
    n: int,
    rare_threshold: int,
    *,
    w_train: int,
    w_val: int,
    w_test: int,
) -> _ClassTarget:
    """Per-class image quotas.

    Rare classes (image count below the threshold) keep most images in train
    and reserve one image for val and test when the class is large enough.
    Other classes follow the train/val/test weights, with train at least 1.
    """
    if n <= 0:
        return _ClassTarget(0, 0, 0, False, 0, 0, 0)
    is_rare = n < rare_threshold
    if is_rare:
        val_min = test_min = 0
        if n >= 3:
            val_min = test_min = 1
        elif n == 2:
            val_min = 1
        train_target = n - val_min - test_min
        return _ClassTarget(
            1,
            val_min,
            test_min,
            True,
            train_target,
            val_min,
            test_min,
        )
    train_target, val_target, test_target = split_sizes(n, w_train, w_val, w_test)
    if train_target < 1:
        if test_target >= val_target and test_target > 0:
            test_target -= 1
            train_target += 1
        elif val_target > 0:
            val_target -= 1
            train_target += 1
    return _ClassTarget(
        1, 0, 0, False, train_target, val_target, test_target
    )


def classes_missing_from_train(
    train_paths: Sequence[str],
    *,
    output_dir: Optional[str] = None,
    all_infos: Optional[Sequence[ImageLabelInfo]] = None,
) -> List[str]:
    """Class names that appear in the dataset but not in any train image."""
    if all_infos is None:
        return []
    all_classes: Set[str] = set()
    train_classes: Set[str] = set()
    for info in all_infos:
        all_classes |= set(info.labels)
    for p in train_paths:
        info = load_image_label_info(p, output_dir=output_dir)
        train_classes |= set(info.labels)
    return sorted(all_classes - train_classes)


def _pick_image_for_label(
    unassigned: Sequence[ImageLabelInfo],
    label: str,
    class_totals: Dict[str, int],
) -> Optional[ImageLabelInfo]:
    candidates = [info for info in unassigned if label in info.label_set]
    if not candidates:
        return None

    def _rank(info: ImageLabelInfo) -> Tuple[int, int, str]:
        others = [lb for lb in info.label_set if lb != label]
        load = sum(class_totals.get(lb, 0) for lb in others)
        return (len(info.label_set), load, info.path)

    candidates.sort(key=_rank)
    return candidates[0]


def _commit_image(
    info: ImageLabelInfo,
    split: str,
    *,
    assignments: Dict[str, List[str]],
    sizes: Dict[str, int],
    counts: Dict[str, Dict[str, int]],
) -> None:
    assignments[split].append(info.path)
    sizes[split] += 1
    for lb in info.label_set:
        counts[lb][split] += 1


def _satisfy_split_minimums(
    unassigned: List[ImageLabelInfo],
    *,
    split: str,
    cap: int,
    sizes: Dict[str, int],
    counts: Dict[str, Dict[str, int]],
    class_totals: Dict[str, int],
    targets: Dict[str, _ClassTarget],
    assignments: Dict[str, List[str]],
    rare_only: bool,
    get_min,
) -> None:
    """Reserve images so each class meets per-split minimum counts (rarest first)."""
    classes = sorted(
        class_totals.keys(),
        key=lambda lb: (class_totals[lb], lb),
    )
    progress = True
    while progress:
        progress = False
        for lb in classes:
            target = targets[lb]
            if rare_only and not target.is_rare:
                continue
            need = get_min(target) - counts[lb][split]
            if need <= 0:
                continue
            if sizes[split] >= cap:
                break
            info = _pick_image_for_label(unassigned, lb, class_totals)
            if info is None:
                continue
            unassigned.remove(info)
            _commit_image(
                info,
                split,
                assignments=assignments,
                sizes=sizes,
                counts=counts,
            )
            progress = True


def _greedy_balance_remainder(
    unassigned: Sequence[ImageLabelInfo],
    *,
    caps: Dict[str, int],
    sizes: Dict[str, int],
    counts: Dict[str, Dict[str, int]],
    class_totals: Dict[str, int],
    targets: Dict[str, _ClassTarget],
    assignments: Dict[str, List[str]],
    rng: random.Random,
) -> None:
    order = list(unassigned)
    rng.shuffle(order)
    order.sort(
        key=lambda info: min(class_totals[lb] for lb in info.label_set)
    )

    for info in order:
        labs = info.label_set
        best_split: Optional[str] = None
        best_score: Optional[float] = None
        for split in ("train", "val", "test"):
            if sizes[split] >= caps[split]:
                continue
            score = 0.0
            quota = {
                "train": "train_target",
                "val": "val_target",
                "test": "test_target",
            }[split]
            for lb in labs:
                target_cfg = targets[lb]
                target = getattr(target_cfg, quota)
                projected = counts[lb][split] + 1
                # Compare fill ratios, not raw shortages. Train's quota is the
                # largest, so "biggest shortage" kept every image in train until
                # the train cap was gone and val/test stayed near zero.
                # projected/target stays aligned across splits (about 7:2:1).
                if target <= 0:
                    score += 10.0 + projected
                else:
                    score += projected / target
            score += 0.001 * sizes[split] / max(1, caps[split])
            if best_score is None or score < best_score:
                best_score = score
                best_split = split

        if best_split is None:
            for split in ("train", "val", "test"):
                if sizes[split] < caps[split]:
                    best_split = split
                    break
        if best_split is None:
            best_split = "train"

        _commit_image(
            info,
            best_split,
            assignments=assignments,
            sizes=sizes,
            counts=counts,
        )


def _stratified_assign_group(
    infos: Sequence[ImageLabelInfo],
    *,
    caps: Dict[str, int],
    w_train: int,
    w_val: int,
    w_test: int,
    rng: random.Random,
    rare_threshold: int = 10,
) -> Dict[str, List[str]]:
    """Stratified split with train coverage and tail-class protection."""
    assignments: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    if not infos:
        return assignments

    sizes = {"train": 0, "val": 0, "test": 0}
    class_totals: Counter[str] = Counter()
    for info in infos:
        for lb in info.label_set:
            class_totals[lb] += 1

    counts: Dict[str, Dict[str, int]] = {
        lb: {"train": 0, "val": 0, "test": 0} for lb in class_totals
    }
    targets = {
        lb: _class_target(
            class_totals[lb],
            rare_threshold,
            w_train=w_train,
            w_val=w_val,
            w_test=w_test,
        )
        for lb in class_totals
    }

    unassigned = list(infos)

    _satisfy_split_minimums(
        unassigned,
        split="train",
        cap=caps["train"],
        sizes=sizes,
        counts=counts,
        class_totals=dict(class_totals),
        targets=targets,
        assignments=assignments,
        rare_only=False,
        get_min=lambda t: t.train_min,
    )
    _satisfy_split_minimums(
        unassigned,
        split="val",
        cap=caps["val"],
        sizes=sizes,
        counts=counts,
        class_totals=dict(class_totals),
        targets=targets,
        assignments=assignments,
        rare_only=True,
        get_min=lambda t: t.val_min,
    )
    _satisfy_split_minimums(
        unassigned,
        split="test",
        cap=caps["test"],
        sizes=sizes,
        counts=counts,
        class_totals=dict(class_totals),
        targets=targets,
        assignments=assignments,
        rare_only=True,
        get_min=lambda t: t.test_min,
    )

    if unassigned:
        _greedy_balance_remainder(
            unassigned,
            caps=caps,
            sizes=sizes,
            counts=counts,
            class_totals=dict(class_totals),
            targets=targets,
            assignments=assignments,
            rng=rng,
        )

    return assignments


def stratified_split_paths(
    infos: Sequence[ImageLabelInfo],
    *,
    w_train: int,
    w_val: int,
    w_test: int,
    seed: int,
    rare_threshold: int = 10,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Assign each image once to train/val/test while balancing class presence
    across splits (image counted for every class it contains).

    Images without any category are split in a dedicated pass with the same
    train/val/test ratio, then merged so empty images are not pushed entirely
    into val/test after labeled images fill train.
    """
    if not infos:
        return [], [], []

    rng = random.Random(int(seed))
    labeled = [i for i in infos if not is_unlabeled_image_info(i)]
    unlabeled = [i for i in infos if is_unlabeled_image_info(i)]

    tr_l, va_l, te_l = split_sizes(len(labeled), w_train, w_val, w_test)
    tr_u, va_u, te_u = split_sizes(len(unlabeled), w_train, w_val, w_test)

    caps_l = {"train": tr_l, "val": va_l, "test": te_l}
    caps_u = {"train": tr_u, "val": va_u, "test": te_u}

    part_l = _stratified_assign_group(
        labeled,
        caps=caps_l,
        w_train=w_train,
        w_val=w_val,
        w_test=w_test,
        rng=rng,
        rare_threshold=rare_threshold,
    )
    part_u = _stratified_assign_group(
        unlabeled,
        caps=caps_u,
        w_train=w_train,
        w_val=w_val,
        w_test=w_test,
        rng=rng,
        rare_threshold=rare_threshold,
    )

    def _merge(split: str) -> List[str]:
        merged = part_l[split] + part_u[split]
        rng.shuffle(merged)
        return merged

    return _merge("train"), _merge("val"), _merge("test")


def run_split(
    paths: Sequence[str],
    *,
    w_train: int,
    w_val: int,
    w_test: int,
    stratify: bool,
    shuffle: bool,
    seed: int,
    output_dir: Optional[str] = None,
    rare_threshold: int = 10,
) -> Tuple[List[str], List[str], List[str]]:
    if stratify:
        infos = load_all_image_labels(paths, output_dir=output_dir)
        return stratified_split_paths(
            infos,
            w_train=w_train,
            w_val=w_val,
            w_test=w_test,
            seed=seed,
            rare_threshold=max(1, int(rare_threshold)),
        )
    return random_split_paths(
        paths,
        w_train=w_train,
        w_val=w_val,
        w_test=w_test,
        shuffle=shuffle,
        seed=seed,
    )


def paths_for_all_list(
    all_paths: Sequence[str],
    *,
    part_train: Sequence[str],
    part_val: Sequence[str],
    part_test: Sequence[str],
    exclude_test_from_all: bool,
) -> List[str]:
    """Build all.txt paths; optionally omit the test split."""
    if not exclude_test_from_all:
        return list(all_paths)
    test_set = set(part_test)
    return [p for p in all_paths if p not in test_set]


def move_test_set_to_directory(
    test_paths: Sequence[str],
    dest_dir: str,
    *,
    label_output_dir: Optional[str] = None,
) -> Tuple[int, List[str]]:
    """Move test images and LabelMe JSON into ``dest_dir``."""
    moved = 0
    errors: List[str] = []
    for image_path in test_paths:
        ok, msg = transfer_image_and_label(
            image_path,
            target_dir=dest_dir,
            mode="move",
            output_dir=label_output_dir,
        )
        if ok:
            moved += 1
        else:
            errors.append("%s: %s" % (osp.basename(image_path), msg))
    return moved, errors