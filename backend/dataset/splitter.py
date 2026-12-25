"""
Chart-Level Dataset Splitter (backend/dataset/splitter.py)
----------------------------------------------------------
Assigns train/validation splits strictly by chart_id (never by individual rows)
with zero maximum chart/example limit.

Rules enforced:
  - All examples from one chart_id remain in the same split.
  - benchmark_500 fixed assignments are preserved and never silently mutated.
  - live_user charts remain 'unassigned' until explicitly promoted through a
    documented dataset-versioning step (allow_live_assignment=True).
  - Supports configurable train_ratio for expanded_curated and larger datasets.
"""

import hashlib
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def _deterministic_bucket(chart_id: str, seed: int = 42) -> float:
    """Maps chart_id + seed deterministically to [0.0, 1.0)."""
    digest = hashlib.sha256(f"{seed}:{chart_id}".encode("utf-8")).hexdigest()
    return int(digest[:12], 16) / float(16**12)


def assign_chart_splits(
    charts: Iterable[Dict[str, Any]],
    *,
    train_ratio: float = 0.9,
    seed: int = 42,
    preserve_benchmark: bool = True,
    allow_live_assignment: bool = False,
) -> Dict[str, str]:
    """
    Assigns 'train', 'val', or 'unassigned' per unique chart_id.
    Imposes NO maximum chart count or example cap.
    """
    if not (0.0 < train_ratio < 1.0):
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")

    assignments: Dict[str, str] = {}
    to_split: List[str] = []

    for c in charts:
        cid = c["chart_id"]
        cohort = c.get("cohort", "live_user")
        existing_split = c.get("split", "unassigned")

        if cohort == "benchmark_500" and preserve_benchmark and existing_split in ("train", "val"):
            assignments[cid] = existing_split
            continue

        if cohort == "live_user" and not allow_live_assignment:
            assignments[cid] = "unassigned"
            continue

        if existing_split in ("train", "val") and preserve_benchmark:
            assignments[cid] = existing_split
        else:
            to_split.append(cid)

    # Deterministic chart-level ordering for exact ratio split
    unique_to_split = sorted(set(to_split), key=lambda cid: _deterministic_bucket(cid, seed=seed))
    n_total = len(unique_to_split)
    if n_total > 0:
        n_train = int(round(n_total * train_ratio))
        if n_total >= 2:
            n_train = max(1, min(n_total - 1, n_train))
        for idx, cid in enumerate(unique_to_split):
            assignments[cid] = "train" if idx < n_train else "val"

    return assignments


def apply_chart_splits_to_examples(
    examples: List[Dict[str, Any]],
    chart_splits: Dict[str, str],
) -> List[Dict[str, Any]]:
    """
    Propagates chart-level split assignments onto every example row.
    Ensures all rows sharing a chart_id receive the exact same split.
    """
    updated: List[Dict[str, Any]] = []
    for ex in examples:
        row = dict(ex)
        cid = row["chart_id"]
        if cid in chart_splits:
            row["split"] = chart_splits[cid]
        updated.append(row)
    return updated


def verify_no_chart_leakage(examples: Iterable[Dict[str, Any]]) -> Tuple[bool, Set[str]]:
    """
    Verifies that zero chart_ids appear in both 'train' and 'val' splits.
    Returns (is_clean, overlapping_chart_ids).
    """
    train_charts: Set[str] = set()
    val_charts: Set[str] = set()
    for ex in examples:
        cid = ex.get("chart_id")
        sp = ex.get("split")
        if not cid:
            continue
        if sp == "train":
            train_charts.add(cid)
        elif sp == "val":
            val_charts.add(cid)
    overlap = train_charts & val_charts
    return len(overlap) == 0, overlap
