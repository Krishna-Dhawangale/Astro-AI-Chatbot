"""
OR-Tools CP-SAT Chart Distribution Optimizer (backend/dataset/distribution_optimizer.py)
---------------------------------------------------------------------------------------
Selects N unique charts from an API-calculated candidate pool using:
  - Hard constraints: total target, known/unknown birth-time split, age-group quotas,
    India/International quotas, candidate validity, and duplicate prevention.
  - Soft CP-SAT objectives (frequency-flattened weight = freq ** 0.7):
      * Level 1 marginal deficits (accounting for existing pilot counts)
      * Level 2 pairwise coverage & repetition penalties
      * Level 3 triple coverage & soft max 3 repetition penalties
      * Level 4 combination repetition penalties (soft max 2)
"""

from collections import Counter
from typing import Any, Dict, List, Optional, Set, Tuple

from ortools.sat.python import cp_model


def _pair_key(c: Dict[str, Any], fa: str, fb: str) -> Optional[Tuple[Any, Any]]:
    va, vb = c.get(fa), c.get(fb)
    if va is None or vb is None:
        return None
    return (va, vb)


def _triple_key(c: Dict[str, Any], fa: str, fb: str, fc: str) -> Optional[Tuple[Any, Any, Any]]:
    va, vb, vc = c.get(fa), c.get(fb), c.get(fc)
    if va is None or vb is None or vc is None:
        return None
    return (va, vb, vc)


def _quad_key(c: Dict[str, Any], fa: str, fb: str, fc: str, fd: str) -> Optional[Tuple[Any, Any, Any, Any]]:
    va, vb, vc, vd = c.get(fa), c.get(fb), c.get(fc), c.get(fd)
    if va is None or vb is None or vc is None or vd is None:
        return None
    return (va, vb, vc, vd)


def select_optimal_charts(
    candidates: List[Dict[str, Any]],
    *,
    total_target: int = 500,
    known_target: int = 470,
    unknown_target: int = 30,
    age_targets: Optional[Dict[str, int]] = None,
    india_target: int = 425,
    intl_target: int = 75,
    flattening_exp: float = 0.7,
    time_limit_sec: float = 30.0,
    existing_pilot_counts: Optional[Dict[str, Dict[Any, int]]] = None,
    level1_targets: Optional[Dict[str, Dict[Any, int]]] = None,
    level2_pairs: Optional[List[Tuple[str, str]]] = None,
    level3_triples: Optional[List[Tuple[str, str, str]]] = None,
    level4_combos: Optional[List[Tuple[str, str, str, str]]] = None,
    existing_chart_ids: Optional[Set[str]] = None,
) -> Dict[str, Any]:
    """
    Solves chart selection via OR-Tools CP-SAT using Level 1-4 distribution objectives.
    Returns selected candidate indices, actual vs target counts, and solver diagnostics.
    """
    # Filter valid, non-duplicate candidates
    seen_ids: Set[str] = set(existing_chart_ids or set())
    valid_map: List[int] = []
    valid_cands: List[Dict[str, Any]] = []
    for orig_i, c in enumerate(candidates):
        cid = str(c.get("chart_id") or f"cand_{orig_i}")
        if cid in seen_ids:
            continue
        if c.get("birth_time_known", True) and (not c.get("lagna") or not c.get("moon_rashi")):
            continue
        seen_ids.add(cid)
        valid_map.append(orig_i)
        valid_cands.append(c)

    if len(valid_cands) < total_target:
        raise ValueError(f"Valid candidate pool ({len(valid_cands)}) is smaller than total_target ({total_target}).")

    model = cp_model.CpModel()
    x = [model.NewBoolVar(f"c_{i}") for i in range(len(valid_cands))]

    # Hard constraints
    model.Add(sum(x) == total_target)
    model.Add(sum(x[i] for i, c in enumerate(valid_cands) if c.get("birth_time_known", True)) == known_target)
    model.Add(sum(x[i] for i, c in enumerate(valid_cands) if not c.get("birth_time_known", True)) == unknown_target)

    if age_targets:
        for age_grp, tgt in age_targets.items():
            idxs = [i for i, c in enumerate(valid_cands) if c.get("age_group") == age_grp]
            if len(idxs) < tgt:
                raise ValueError(f"Insufficient candidates for age_group={age_grp}: {len(idxs)} < {tgt}")
            model.Add(sum(x[i] for i in idxs) == tgt)

    india_idxs = [i for i, c in enumerate(valid_cands) if c.get("country_group") == "india"]
    intl_idxs = [i for i, c in enumerate(valid_cands) if c.get("country_group") == "international"]
    if (india_target > 0 or intl_target > 0) and len(india_idxs) >= india_target and len(intl_idxs) >= intl_target:
        model.Add(sum(x[i] for i in india_idxs) == india_target)
        model.Add(sum(x[i] for i in intl_idxs) == intl_target)

    penalties = []
    pilot_l1 = existing_pilot_counts or {}

    # Level 1 marginal coverage (accounting for existing pilot counts and final target deficits)
    l1_features = list(level1_targets.keys()) if level1_targets else ["lagna", "moon_rashi"]
    for feat in l1_features:
        f_counts = Counter(c.get(feat) for c in valid_cands if c.get(feat) is not None)
        if not f_counts:
            continue
        p_feat = pilot_l1.get(feat, {})
        tgt_map = (level1_targets or {}).get(feat) or {}
        default_ideal = max(1, round((known_target if feat == "lagna" else total_target) / max(1, len(f_counts))))
        for val, freq in f_counts.items():
            w = max(1, int(round(freq ** flattening_exp)))
            ideal_rem = max(0, int(tgt_map.get(val, default_ideal)) - int(p_feat.get(val, 0)))
            idxs = [i for i, c in enumerate(valid_cands) if c.get(feat) == val]
            s_var = model.NewIntVar(0, total_target, f"l1_{feat}_{val}")
            model.Add(s_var == sum(x[i] for i in idxs))
            dev = model.NewIntVar(0, total_target, f"dev_{feat}_{val}")
            model.AddAbsEquality(dev, s_var - ideal_rem)
            penalties.append(dev * w)

    # Level 2 pairwise coverage & repetition penalties
    for fa, fb in (level2_pairs or []):
        pair_idxs: Dict[Tuple[Any, Any], List[int]] = {}
        for i, c in enumerate(valid_cands):
            pk = _pair_key(c, fa, fb)
            if pk is not None:
                pair_idxs.setdefault(pk, []).append(i)
        for pk, idxs in pair_idxs.items():
            if len(idxs) > 1:
                p_var = model.NewIntVar(0, len(idxs), f"l2_{fa}_{fb}_{pk}")
                model.Add(p_var == sum(x[i] for i in idxs))
                excess = model.NewIntVar(0, len(idxs), f"ex2_{fa}_{fb}_{pk}")
                model.Add(excess >= p_var - 1)
                penalties.append(excess * 3)

    # Level 3 triple coverage & soft maximum 3 repetition penalties
    for fa, fb, fc in (level3_triples or []):
        tri_idxs: Dict[Tuple[Any, Any, Any], List[int]] = {}
        for i, c in enumerate(valid_cands):
            tk = _triple_key(c, fa, fb, fc)
            if tk is not None:
                tri_idxs.setdefault(tk, []).append(i)
        for tk, idxs in tri_idxs.items():
            if len(idxs) > 1:
                t_var = model.NewIntVar(0, len(idxs), f"l3_{fa}_{fb}_{fc}_{tk}")
                model.Add(t_var == sum(x[i] for i in idxs))
                ex1 = model.NewIntVar(0, len(idxs), f"ex3_1_{fa}_{fb}_{fc}_{tk}")
                model.Add(ex1 >= t_var - 1)
                ex3 = model.NewIntVar(0, len(idxs), f"ex3_3_{fa}_{fb}_{fc}_{tk}")
                model.Add(ex3 >= t_var - 3)
                penalties.append(ex1 * 4 + ex3 * 10)

    # Level 4 combination repetition penalties (preferred 1, soft max 2)
    for fa, fb, fc, fd in (level4_combos or []):
        q_idxs: Dict[Tuple[Any, Any, Any, Any], List[int]] = {}
        for i, c in enumerate(valid_cands):
            qk = _quad_key(c, fa, fb, fc, fd)
            if qk is not None:
                q_idxs.setdefault(qk, []).append(i)
        for qk, idxs in q_idxs.items():
            if len(idxs) > 1:
                q_var = model.NewIntVar(0, len(idxs), f"l4_{fa}_{fb}_{fc}_{fd}_{qk}")
                model.Add(q_var == sum(x[i] for i in idxs))
                ex2 = model.NewIntVar(0, len(idxs), f"ex4_{fa}_{fb}_{fc}_{fd}_{qk}")
                model.Add(ex2 >= q_var - 2)
                penalties.append(ex2 * 8)

    if penalties:
        model.Minimize(sum(penalties))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_sec
    status = solver.Solve(model)
    status_name = solver.StatusName(status)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        raise RuntimeError(f"CP-SAT could not find feasible selection: {status_name}")

    sel_valid_indices = [i for i in range(len(valid_cands)) if solver.Value(x[i]) == 1]
    selected_indices = [valid_map[i] for i in sel_valid_indices]
    selected = [valid_cands[i] for i in sel_valid_indices]
    return {
        "status": status_name,
        "selected_count": len(selected),
        "selected_indices": selected_indices,
        "selected_charts": selected,
        "objective_value": solver.ObjectiveValue() if penalties else 0.0,
        "features_used": {
            "level1_features": l1_features,
            "level2_pairs_count": len(level2_pairs or []),
            "level3_triples_count": len(level3_triples or []),
            "level4_combos_count": len(level4_combos or []),
            "flattening_exp": flattening_exp,
        },
    }
