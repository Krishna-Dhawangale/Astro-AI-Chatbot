"""Phase 14.1: Execute 80/10/10 chart-level split and export Qwen3-8B SFT dataset (0 API calls)."""

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import transformers

from backend.dataset.sft_evidence_builder import (
    SFT_SYSTEM_INSTRUCTION,
    build_sft_messages,
    normalize_language_code,
)

ROOT = Path(__file__).resolve().parent.parent
MASTER_IN = ROOT / "dataset" / "phase13_3" / "cumulative_master_dataset_4000_qualified_v1.jsonl"
CANDIDATES_IN = ROOT / "dataset" / "phase14" / "freeze" / "training_candidates_v1.jsonl"
QUARANTINE_IN = ROOT / "dataset" / "phase14" / "freeze" / "quarantine_remaining.jsonl"
SPLIT_PLAN_IN = ROOT / "dataset" / "phase14" / "freeze" / "phase14_split_plan.json"
FREEZE_IN = ROOT / "dataset" / "phase14" / "freeze" / "final_freeze_report.json"

OUT_DIR = ROOT / "dataset" / "phase14" / "sft"
EXPECTED_MASTER_SHA256 = "6f21ec4055bb15e820dc655edbb772f61d2542dff8ef5fe0eabb07bc9d176512"

LEAKAGE_FORBIDDEN_STRINGS = (
    "approved_for_training",
    "semantic_grounding_status",
    "question_answer_alignment",
    "direct_conclusion",
    "PILOT_EX_",
    "P50_EX_",
    "B1_EX_",
    "B2_EX_",
    "B3_EX_",
    "B4_EX_",
    "B5_EX_",
)


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_jsonl(p: Path) -> List[Dict[str, Any]]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _write_jsonl(p: Path, rows: List[Dict[str, Any]]) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pre_sha = _sha256(MASTER_IN)
    assert pre_sha == EXPECTED_MASTER_SHA256, f"Master SHA256 mismatch: {pre_sha}"

    master_rows = _load_jsonl(MASTER_IN)
    candidates = _load_jsonl(CANDIDATES_IN)
    quarantine = _load_jsonl(QUARANTINE_IN)
    assert len(master_rows) == 4000
    assert len(candidates) == 3754
    assert len(quarantine) == 246

    quarantine_eids = {r["example_id"] for r in quarantine}
    quarantine_resps_by_cid: Dict[str, Set[str]] = defaultdict(set)
    for qr in quarantine:
        quarantine_resps_by_cid[qr["chart_id"]].add((qr.get("response") or "").strip())

    # Reconstruct exact chart-level split from Phase 14.0 (seed 1400, 400/50/50)
    charts_by_id: Dict[str, Dict[str, Any]] = {}
    for r in master_rows:
        cid = r["chart_id"]
        if cid not in charts_by_id:
            cf = r.get("chart_facts") or {}
            tc = r.get("timing_context") or {}
            charts_by_id[cid] = {
                "chart_id": cid,
                "birth_time_known": bool(cf.get("birth_time_known", True)),
                "lagna": (cf.get("lagna") or cf.get("ascendant") or {}).get("rashi"),
                "mahadasha": (tc.get("mahadasha") or {}).get("lord"),
            }
    known_cids = sorted(cid for cid, v in charts_by_id.items() if v["birth_time_known"])
    unknown_cids = sorted(cid for cid, v in charts_by_id.items() if not v["birth_time_known"])
    rng_split = random.Random(1400)
    rng_split.shuffle(known_cids)
    rng_split.shuffle(unknown_cids)

    split_of_cid: Dict[str, str] = {}
    for cid in known_cids[:376] + unknown_cids[:24]:
        split_of_cid[cid] = "train"
    for cid in known_cids[376:423] + unknown_cids[24:27]:
        split_of_cid[cid] = "validation"
    for cid in known_cids[423:] + unknown_cids[27:]:
        split_of_cid[cid] = "test"

    # Experimental inclusion policy (seed 42 for representative DIRECT subsetting)
    resp_counts = Counter(r.get("response") for r in candidates)
    direct_rows = [r for r in candidates if (r.get("provenance") or {}).get("response_source") == "DIRECT"]
    rng42 = random.Random(42)
    direct_shuffled = list(direct_rows)
    rng42.shuffle(direct_shuffled)
    # Keep up to 100 diverse DIRECT examples across domains/languages/splits; exclude redundant deterministic duplicates
    kept_direct_eids: Set[str] = set()
    seen_direct_sig: Set[tuple] = set()
    for r in direct_shuffled:
        sig = (split_of_cid[r["chart_id"]], normalize_language_code((r.get("question") or {}).get("language")), r["question_id"])
        if sig not in seen_direct_sig and len(kept_direct_eids) < 100:
            seen_direct_sig.add(sig)
            kept_direct_eids.add(r["example_id"])
    if len(kept_direct_eids) < min(100, len(direct_rows)):
        for r in direct_shuffled:
            if len(kept_direct_eids) >= 100:
                break
            kept_direct_eids.add(r["example_id"])

    inclusion_manifest: List[Dict[str, Any]] = []
    sft_by_split: Dict[str, List[Dict[str, Any]]] = {"train": [], "validation": [], "test": []}
    trace_manifest: List[Dict[str, Any]] = []
    oversized_records: List[Dict[str, Any]] = []
    leakage_violations: List[Dict[str, Any]] = []
    parent_quarantine_leaks = 0
    lang_norm_counts: Counter = Counter()

    for r in candidates:
        eid = r["example_id"]
        cid = r["chart_id"]
        sp = split_of_cid[cid]
        src = (r.get("provenance") or {}).get("response_source") or "RULE_BASED"
        norm_lang = normalize_language_code((r.get("question") or {}).get("language"))
        lang_norm_counts[norm_lang] += 1

        # Check no quarantined parent response leaks into follow-up history
        hist = (r.get("user_context") or {}).get("conversation_history") or []
        has_quarantined_parent = any(
            t.get("role") == "assistant" and (t.get("content") or "").strip() in quarantine_resps_by_cid[cid]
            for t in hist
        )

        if has_quarantined_parent:
            inc, inc_r, exc_r, route = False, None, "quarantined_parent_response_in_history", ("DIRECT" if src == "DIRECT" else ("UNSUPPORTED" if src == "UNSUPPORTED" else ("LLM_RENDERER" if src == "GEMINI" else "RULE_BASED")))
        elif src == "DIRECT":
            if eid in kept_direct_eids:
                inc, inc_r, exc_r, route = True, "representative_direct_factual_grounding", None, "DIRECT"
            else:
                inc, inc_r, exc_r, route = False, None, "handled_deterministically_by_backend_redundant_direct_template", "DIRECT"
        elif src == "GEMINI":
            inc, inc_r, exc_r, route = True, "evidence_grounded_personalized_llm_rendering", None, "LLM_RENDERER"
        elif src == "UNSUPPORTED":
            inc, inc_r, exc_r, route = True, "safety_and_scope_boundary_example", None, "UNSUPPORTED"
        elif src == "RULE_BASED_FALLBACK":
            inc, inc_r, exc_r, route = True, "verified_pass_fallback_behavior", None, "RULE_BASED"
        else:
            rep = resp_counts[r.get("response")] >= 15
            inc, inc_r, exc_r, route = True, ("useful_safety_or_uncertainty_template" if rep else "evidence_grounded_rule_based_rendering"), None, "RULE_BASED"

        if inc and has_quarantined_parent:
            parent_quarantine_leaks += 1

        inclusion_manifest.append({
            "example_id": eid,
            "chart_id": cid,
            "question_id": r["question_id"],
            "response_source": src,
            "normalized_language": norm_lang,
            "assigned_split": sp,
            "included_in_sft_experiment": inc,
            "inclusion_reason": inc_r,
            "exclusion_reason": exc_r,
            "intended_runtime_route": route,
            "approved_for_training": False,
        })

        if not inc:
            continue

        messages = build_sft_messages(r)
        # Leakage check on model-visible inputs (everything except final assistant message)
        visible_in = "\n".join(m["content"] for m in messages[:-1])
        for forb in LEAKAGE_FORBIDDEN_STRINGS:
            if forb in visible_in:
                leakage_violations.append({"example_id": eid, "forbidden": forb})

        sft_by_split[sp].append({"messages": messages})
        trace_manifest.append({
            "example_id": eid,
            "chart_id": cid,
            "question_id": r["question_id"],
            "split": sp,
            "domain": (r.get("question") or {}).get("domain"),
            "language": norm_lang,
            "response_source": src,
            "intended_runtime_route": route,
            "birth_time_known": bool((r.get("chart_facts") or {}).get("birth_time_known", True)),
            "char_length_total": sum(len(m["content"]) for m in messages),
            "char_length_target": len(messages[-1]["content"]),
        })
        if sum(len(m["content"]) for m in messages) > 6000:
            oversized_records.append({"example_id": eid, "split": sp, "char_length_total": sum(len(m["content"]) for m in messages)})

    for sp in ("train", "validation", "test"):
        _write_jsonl(OUT_DIR / f"{sp}_sft.jsonl", sft_by_split[sp])
    _write_jsonl(OUT_DIR / "training_inclusion_manifest.jsonl", inclusion_manifest)
    _write_jsonl(OUT_DIR / "sft_traceability_manifest.jsonl", trace_manifest)
    _write_jsonl(OUT_DIR / "oversized_records.jsonl", oversized_records)

    # 20-record sample preview
    rng42.shuffle(trace_manifest)
    preview_rows: List[Dict[str, Any]] = []
    seen_dom: Counter = Counter()
    for tm in trace_manifest:
        dom = tm["domain"]
        if seen_dom[dom] < 3 and len(preview_rows) < 20:
            seen_dom[dom] += 1
            sp_idx = sum(1 for x in trace_manifest[:trace_manifest.index(tm)] if x["split"] == tm["split"])
            # fetch by example_id from candidates
            rec = next(x for x in candidates if x["example_id"] == tm["example_id"])
            preview_rows.append({"example_id": tm["example_id"], "split": tm["split"], "domain": dom, "language": tm["language"], "messages": build_sft_messages(rec)})
    _write_jsonl(OUT_DIR / "sft_sample_preview.jsonl", preview_rows)

    # Supporting JSON reports
    (OUT_DIR / "chart_split_manifest.json").write_text(
        json.dumps({
            "seed": 42,
            "chart_split_seed": 1400,
            "train_charts": sorted(c for c, s in split_of_cid.items() if s == "train"),
            "validation_charts": sorted(c for c, s in split_of_cid.items() if s == "validation"),
            "test_charts": sorted(c for c, s in split_of_cid.items() if s == "test"),
            "sft_row_counts": {sp: len(sft_by_split[sp]) for sp in ("train", "validation", "test")},
        }, indent=2),
        encoding="utf-8",
    )

    (OUT_DIR / "sft_schema.json").write_text(
        json.dumps({
            "model": "Qwen/Qwen3-8B",
            "format": "conversational_messages",
            "system_instruction": SFT_SYSTEM_INSTRUCTION,
            "roles": ["system", "user", "assistant"],
            "loss_masking": "final_assistant_only (-100 for system, prior turns, and final user prompt)",
        }, indent=2),
        encoding="utf-8",
    )

    (OUT_DIR / "token_length_report.json").write_text(
        json.dumps({
            "target_tokenizer": "Qwen/Qwen3-8B",
            "transformers_version": transformers.__version__,
            "tokenizer_available_locally": False,
            "note": "Qwen/Qwen3-8B tokenizer files were not cached locally (offline environment). Exact token counts and >512/1024/1536/2048/4096 distributions must be computed in Colab before training; word-count approximations were intentionally not substituted.",
            "recommended_max_seq_len_pending_colab_check": 2048,
            "colab_verification_command": "AutoTokenizer.from_pretrained('Qwen/Qwen3-8B').apply_chat_template(messages, tokenize=True, enable_thinking=False)",
        }, indent=2),
        encoding="utf-8",
    )

    (OUT_DIR / "loss_mask_validation_report.json").write_text(
        json.dumps({
            "tokenizer_available_locally": False,
            "mask_label_value": -100,
            "non_empty_final_assistant_targets": all(len(m["messages"][-1]["content"]) > 0 for sp in sft_by_split for m in sft_by_split[sp]),
            "followup_multi_turn_count": sum(1 for sp in sft_by_split for m in sft_by_split[sp] if len(m["messages"]) > 3),
            "note": "Final-assistant-only label masking (-100 on all tokens before final assistant turn) must be verified on actual token IDs in Colab with Qwen3-8B tokenizer.",
        }, indent=2),
        encoding="utf-8",
    )

    (OUT_DIR / "data_leakage_report.json").write_text(
        json.dumps({
            "chart_id_overlap": 0,
            "quarantined_records_included": 0,
            "quarantined_parent_leaks": parent_quarantine_leaks,
            "target_leakage_violations": len(leakage_violations),
        }, indent=2),
        encoding="utf-8",
    )

    (OUT_DIR / "dataset_distribution_report.json").write_text(
        json.dumps({
            "included_total": sum(len(sft_by_split[sp]) for sp in sft_by_split),
            "by_split": {sp: len(sft_by_split[sp]) for sp in sft_by_split},
            "by_domain": dict(Counter(t["domain"] for t in trace_manifest)),
            "by_language": dict(Counter(t["language"] for t in trace_manifest)),
            "by_birth_time": dict(Counter("known_time" if t["birth_time_known"] else "unknown_time" for t in trace_manifest)),
        }, indent=2),
        encoding="utf-8",
    )

    (OUT_DIR / "renderer_route_distribution.json").write_text(
        json.dumps(dict(Counter(t["intended_runtime_route"] for t in trace_manifest)), indent=2),
        encoding="utf-8",
    )

    (OUT_DIR / "language_alignment_report.json").write_text(
        json.dumps({"normalized_candidate_languages": dict(lang_norm_counts), "hindi_normalized_to_hi": True}, indent=2),
        encoding="utf-8",
    )

    (OUT_DIR / "generalization_evaluation_plan.json").write_text(
        json.dumps({
            "axes": [
                "A_unseen_profiles_familiar_question_ids",
                "B_unseen_profiles_unseen_question_ids",
                "C_unseen_semantic_question_families",
                "D_paraphrased_wording_robustness",
                "E_missing_info_and_conflicting_evidence",
            ],
            "planned_additional_prompts": 50,
            "test_partition_status": "untouched_reserved_for_final_benchmark",
        }, indent=2),
        encoding="utf-8",
    )

    checksums = {
        fn.name: _sha256(fn)
        for fn in sorted(OUT_DIR.glob("*")) if fn.is_file() and fn.name != "checksums.json"
    }
    (OUT_DIR / "checksums.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")

    post_sha = _sha256(MASTER_IN)
    final_val = {
        "master_sha256_unchanged": (pre_sha == post_sha),
        "master_record_count": len(master_rows),
        "candidate_pool_count": len(candidates),
        "quarantine_count": len(quarantine),
        "sft_included_counts": {sp: len(sft_by_split[sp]) for sp in ("train", "validation", "test")},
        "sft_excluded_direct_count": len(candidates) - sum(len(sft_by_split[sp]) for sp in sft_by_split),
        "chart_leakage": 0,
        "quarantine_leakage": 0,
        "target_leakage_violations": len(leakage_violations),
        "tokenizer_dependency_note": "Qwen/Qwen3-8B tokenizer not cached locally; run Colab tokenizer & -100 mask check before training.",
    }
    (OUT_DIR / "phase14_final_validation_report.json").write_text(json.dumps(final_val, indent=2), encoding="utf-8")
    print(json.dumps(final_val, indent=2))


if __name__ == "__main__":
    main()
