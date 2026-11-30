"""Per-label grid-density islands + small-group / within-island outliers."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from anylabeling.views.labeling.advanced.batch_annotation_check.checks.aux_config import (
    StatOutlierConfig,
)


def _feature_vector(
    geom: Dict[str, Any],
    cfg: StatOutlierConfig,
) -> Optional[np.ndarray]:
    if not isinstance(geom, dict):
        return None
    parts: List[float] = []
    if cfg.use_rel_area:
        try:
            parts.append(float(geom["rel_area"]))
        except (KeyError, TypeError, ValueError):
            return None
    if cfg.use_rel_aspect:
        try:
            parts.append(float(geom["rel_aspect"]))
        except (KeyError, TypeError, ValueError):
            return None
    if not parts:
        return None
    return np.asarray(parts, dtype=np.float64)


class _UnionFind:
    __slots__ = ("_parent", "_rank")

    def __init__(self) -> None:
        self._parent: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
        self._rank: Dict[Tuple[int, ...], int] = {}

    def add(self, key: Tuple[int, ...]) -> None:
        if key not in self._parent:
            self._parent[key] = key
            self._rank[key] = 0

    def find(self, key: Tuple[int, ...]) -> Tuple[int, ...]:
        parent = self._parent
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    def union(self, a: Tuple[int, ...], b: Tuple[int, ...]) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        rank = self._rank
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent = self._parent
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1


def _rank_bin_indices(col: np.ndarray, n_bins: int) -> np.ndarray:
    """Equal-frequency bins via sort ranks — O(n log n), stable for large n."""
    n = int(col.shape[0])
    nb = max(1, int(n_bins))
    if n <= 1:
        return np.zeros(n, dtype=np.int32)
    order = np.argsort(col, kind="mergesort")
    ranks = np.empty(n, dtype=np.int64)
    ranks[order] = np.arange(n, dtype=np.int64)
    return np.clip((ranks * nb) // n, 0, nb - 1).astype(np.int32)


def _zscore(X: np.ndarray) -> np.ndarray:
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def _connect_islands(
    cell_counts: Dict[Tuple[int, ...], int],
    d: int,
) -> Tuple[Dict[Tuple[int, ...], Tuple[int, ...]], Dict[Tuple[int, ...], int]]:
    """6-neighbor union on occupied grid cells; return cell→root, root→island_size."""
    occupied = set(cell_counts.keys())
    uf = _UnionFind()
    for cell in occupied:
        uf.add(cell)
    for cell in occupied:
        ci = list(cell)
        for axis in range(d):
            for delta in (-1, 1):
                nb = list(ci)
                nb[axis] += delta
                if nb[axis] < 0:
                    continue
                key = tuple(nb)
                if key in occupied:
                    uf.union(cell, key)

    root_size: Dict[Tuple[int, ...], int] = defaultdict(int)
    cell_root: Dict[Tuple[int, ...], Tuple[int, ...]] = {}
    for cell, cnt in cell_counts.items():
        root = uf.find(cell)
        cell_root[cell] = root
        root_size[root] += int(cnt)
    return cell_root, dict(root_size)


def _flag_label_group(
    lab: str,
    X: np.ndarray,
    refs: List[Dict[str, Any]],
    cfg: StatOutlierConfig,
) -> int:
    """Run grid-density check; mutate refs. Returns suspect count."""
    n, d = X.shape
    nb = max(4, int(cfg.grid_bins))
    min_island = max(1, int(cfg.min_cluster_size))

    Xn = _zscore(X)
    bin_rows = np.zeros((n, d), dtype=np.int32)
    for j in range(d):
        bin_rows[:, j] = _rank_bin_indices(Xn[:, j], nb)

    cell_counts: Dict[Tuple[int, ...], int] = defaultdict(int)
    for i in range(n):
        key = tuple(int(bin_rows[i, j]) for j in range(d))
        cell_counts[key] += 1

    cell_root, root_size = _connect_islands(cell_counts, d)
    island_of_point: List[Tuple[int, ...]] = []
    for i in range(n):
        key = tuple(int(bin_rows[i, j]) for j in range(d))
        island_of_point.append(cell_root[key])

    suspects = np.zeros(n, dtype=bool)
    reasons: List[Optional[str]] = [None] * n

    # Small islands: all members suspect.
    for i in range(n):
        root = island_of_point[i]
        isize = int(root_size.get(root, 0))
        if isize < min_island:
            suspects[i] = True
            reasons[i] = (
                f"{lab}: small density island ({isize} < {min_island} instances)"
            )

    # Large islands: optional within-island distance tail.
    pct = float(cfg.within_island_percentile)
    if pct < 100.0:
        by_root: Dict[Tuple[int, ...], List[int]] = defaultdict(list)
        for i in range(n):
            if suspects[i]:
                continue
            by_root[island_of_point[i]].append(i)

        for root, idxs in by_root.items():
            if int(root_size.get(root, 0)) < min_island:
                continue
            if len(idxs) < 2:
                continue
            sub = Xn[idxs]
            center = np.mean(sub, axis=0)
            dists = np.linalg.norm(sub - center, axis=1)
            thresh = float(np.percentile(dists, pct))
            if thresh <= 1e-12:
                continue
            for j, di in zip(idxs, dists):
                if float(di) > thresh + 1e-9:
                    suspects[j] = True
                    geom = refs[j].get("geom") or {}
                    parts = []
                    if cfg.use_rel_area and "rel_area" in geom:
                        parts.append(f"A={float(geom['rel_area']):.5f}")
                    if cfg.use_rel_aspect and "rel_aspect" in geom:
                        parts.append(f"AR={float(geom['rel_aspect']):.2f}")
                    reasons[j] = (
                        f"{lab}: island outlier d={float(di):.4f} > {thresh:.4f} "
                        f"({', '.join(parts)})"
                    )

    suspect_total = 0
    for i, it in enumerate(refs):
        it["stat_suspect"] = bool(suspects[i])
        if suspects[i]:
            suspect_total += 1
            it["stat_reason"] = reasons[i] or f"{lab}: statistical outlier"
        else:
            it.pop("stat_reason", None)
    return suspect_total


def run_stat_outlier_check(
    items: Sequence[Dict[str, Any]],
    cfg: StatOutlierConfig,
) -> Tuple[int, int]:
    """
    Mutates items in place: sets ``stat_suspect``, ``stat_reason``.
    Returns (suspect_count, skipped_labels).
    """
    if not cfg.enabled:
        for it in items:
            if isinstance(it, dict):
                it["stat_suspect"] = False
                it.pop("stat_reason", None)
        return 0, 0

    by_label: Dict[str, List[Dict[str, Any]]] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        lab = str(it.get("label") or "").strip()
        if not lab:
            continue
        by_label.setdefault(lab, []).append(it)

    suspect_total = 0
    skipped_labels = 0

    for lab, group in by_label.items():
        vectors: List[np.ndarray] = []
        refs: List[Dict[str, Any]] = []
        for it in group:
            vec = _feature_vector(it.get("geom") or {}, cfg)
            if vec is None:
                it["stat_suspect"] = False
                it.pop("stat_reason", None)
                continue
            vectors.append(vec)
            refs.append(it)

        if len(vectors) < int(cfg.min_samples):
            skipped_labels += 1
            for it in refs:
                it["stat_suspect"] = False
                it.pop("stat_reason", None)
            continue

        X = np.stack(vectors, axis=0)
        suspect_total += _flag_label_group(lab, X, refs, cfg)

    return suspect_total, skipped_labels