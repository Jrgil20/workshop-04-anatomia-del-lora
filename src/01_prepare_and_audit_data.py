#!/usr/bin/env python3
"""EXP-04 data preparation + hygiene audit (Gate 1, Gate 2, dedup, masking).

CLI (Spark plan):
  python src/01_prepare_and_audit_data.py --config configs/exp04_common.yaml
Optional:
  --workspace DIR --tokenizer PATH --rebuild --output reports/data_audit.json
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from exp04_common import (  # noqa: E402
    evaluate_json_prediction,
    load_common,
    now_iso,
    read_jsonl,
    resolve_audit_tokenizer,
    resolve_path,
    sha256_file,
    workspace_root,
    write_json,
    write_jsonl,
)
from exp04_dataset import (  # noqa: E402
    LICENSE,
    SOURCE_TAG,
    NearDupIndex,
    build_dataset,
    dataset_provenance,
    normalized_full_text,
    normalized_words,
)


def _top3(items: List[List[str]]) -> Tuple[float, Dict[str, Any]]:
    counts: Counter = Counter()
    total = 0
    for words in items:
        if not words:
            continue
        total += 1
        counts[" ".join(words[:3])] += 1
    if total == 0:
        return 0.0, {"prefix": "", "count": 0, "total": 0, "pct": 0.0}
    prefix, count = counts.most_common(1)[0]
    pct = round(100.0 * count / total, 4)
    return pct, {
        "prefix": prefix,
        "count": count,
        "total": total,
        "pct": pct,
        "distinct_prefixes": len(counts),
    }


def prefix_stats(examples: List[Dict[str, Any]]) -> Dict[str, Any]:
    full_words: List[List[str]] = []
    full_ws: List[List[str]] = []
    assistant_words: List[List[str]] = []
    first_user_words: List[List[str]] = []
    for ex in examples:
        msgs = ex["messages"]
        joined = " ".join(m["content"] for m in msgs)
        full_words.append(normalized_words(joined))
        full_ws.append(joined.lower().split()[:3])
        assistant_words.append(normalized_words(" ".join(m["content"] for m in msgs if m["role"] == "assistant")))
        first_user = next((m["content"] for m in msgs if m["role"] == "user"), "")
        first_user_words.append(normalized_words(first_user))
    p_full, d_full = _top3(full_words)
    p_ws, d_ws = _top3(full_ws)
    p_asst, d_asst = _top3(assistant_words)
    p_user, d_user = _top3(first_user_words)
    return {
        "max_prefix_pct": max(p_full, p_ws, p_asst, p_user),
        "top3_prefix_full_content_pct": p_full,
        "top3_prefix_full_content": d_full,
        "top3_prefix_first3_whitespace_pct": p_ws,
        "top3_prefix_first3_whitespace": d_ws,
        "top3_prefix_assistant_pct": p_asst,
        "top3_prefix_assistant": d_asst,
        "top3_prefix_first_user_pct": p_user,
        "top3_prefix_first_user": d_user,
    }


def _hist(values: List[int], bins: List[int]) -> Dict[str, Any]:
    labels: List[str] = []
    for a, b in zip(bins[:-1], bins[1:]):
        labels.append(f"{a}-{b-1}")
    labels.append(f">={bins[-1]}")
    counts = [0] * len(labels)
    over = 0
    for v in values:
        placed = False
        for i in range(len(bins) - 1):
            if bins[i] <= v < bins[i + 1]:
                counts[i] += 1
                placed = True
                break
        if not placed:
            counts[-1] += 1
            if v >= bins[-1]:
                over += 1
    ordered = sorted(values)
    def pct(p: float) -> int:
        if not ordered:
            return 0
        idx = min(len(ordered) - 1, max(0, int(round(p * (len(ordered) - 1)))))
        return int(ordered[idx])
    return {
        "bins": labels,
        "counts": counts,
        "count": len(values),
        "min": int(min(values)) if values else 0,
        "mean": round(statistics.fmean(values), 2) if values else 0.0,
        "median": round(statistics.median(values), 2) if values else 0.0,
        "p95": pct(0.95),
        "max": int(max(values)) if values else 0,
        "over_1024": over,
    }


def audit_dataset(
    train_path: Path,
    val_path: Path,
    common: Dict[str, Any],
    workspace: Path,
    tokenizer_override: str | None = None,
    build_stats: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    train = read_jsonl(train_path)
    val = read_jsonl(val_path)
    errors: List[str] = []

    expected_train = int(common["data"]["train_size"])
    expected_val = int(common["data"]["val_size"])
    if len(train) != expected_train:
        errors.append(f"train count {len(train)} != {expected_train}")
    if len(val) != expected_val:
        errors.append(f"val count {len(val)} != {expected_val}")

    # Schema checks.
    required_keys = {"id", "messages", "gold", "task_family", "multi_turn", "license", "source"}
    for split_name, rows in (("train", train), ("val", val)):
        for r in rows:
            missing = required_keys - set(r)
            if missing:
                errors.append(f"{split_name} {r.get('id')}: missing keys {sorted(missing)}")
                break
            roles = [m["role"] for m in r["messages"]]
            if roles[0] != "system" or roles[-1] != "assistant" or len(roles) < 3:
                errors.append(f"{split_name} {r['id']}: invalid role sequence {roles}")
                break
            for m in r["messages"]:
                if not isinstance(m.get("content"), str) or not m["content"]:
                    errors.append(f"{split_name} {r['id']}: empty message content")
                    break
            # Gold must be valid JSON and equal last assistant content.
            if r["messages"][-1]["content"] != r["gold"]:
                errors.append(f"{split_name} {r['id']}: gold mismatch")
                break
            # Ensure gold parses as JSON (our task is JSON output).
            try:
                import json as _json
                _json.loads(r["gold"])
            except Exception as e:
                errors.append(f"{split_name} {r['id']}: invalid JSON gold: {e}")
                break

    # Hashes.
    train_hash = sha256_file(train_path)
    val_hash = sha256_file(val_path)

    # Exact dedup proofs.
    train_norm = {normalized_full_text(r): r["id"] for r in train}
    val_norm = {normalized_full_text(r): r["id"] for r in val}
    exact_norm_overlap = len(set(train_norm) & set(val_norm))
    train_gold = {r["gold"] for r in train}
    val_gold = {r["gold"] for r in val}
    gold_overlap = len(train_gold & val_gold)
    train_ids = {r["id"] for r in train}
    val_ids = {r["id"] for r in val}
    id_overlap = len(train_ids & val_ids)
    train_exact_dups = len(train) - len({normalized_full_text(r) for r in train})
    val_exact_dups = len(val) - len({normalized_full_text(r) for r in val})

    # Near-dup proof using 5-word shingle Jaccard >= threshold (0.80).
    threshold = 0.8
    train_idx = NearDupIndex(threshold=threshold)
    for r in train:
        train_idx.add(r)
    near_dup_val_train = 0
    max_jaccard = 0.0
    worst_pair = None
    val_idx = NearDupIndex(threshold=threshold)
    for r in val:
        is_dup, j, _ = train_idx.check(r)
        if j > max_jaccard:
            max_jaccard = j
            worst_pair = r["id"]
        if is_dup:
            near_dup_val_train += 1
        val_idx.check_and_add(r)
    within_val_near_dups = len(val) - len(val_idx.shingle_sets)

    dedup = {
        "train_count": len(train),
        "val_count": len(val),
        "train_sha256": train_hash,
        "val_sha256": val_hash,
        "train_unique_ids": len(train_ids),
        "val_unique_ids": len(val_ids),
        "id_overlap": id_overlap,
        "exact_normalized_text_overlap": exact_norm_overlap,
        "exact_gold_overlap": gold_overlap,
        "within_train_exact_duplicates": train_exact_dups,
        "within_val_exact_duplicates": val_exact_dups,
        "near_duplicate_method": "lowercase alphanumeric word tokens; 5-gram shingle Jaccard; threshold >= 0.80",
        "near_duplicate_threshold": threshold,
        "near_duplicate_val_vs_train_pairs": near_dup_val_train,
        "max_val_train_jaccard": round(max_jaccard, 6),
        "worst_val_pair_id": worst_pair,
        "within_val_near_duplicate_count": within_val_near_dups,
        "train_val_intersection_count": exact_norm_overlap + near_dup_val_train,
        "pass": exact_norm_overlap == 0 and near_dup_val_train == 0 and id_overlap == 0 and train_exact_dups == 0 and val_exact_dups == 0,
    }
    if not dedup["pass"]:
        errors.append("dedup gate failed")

    # Gate 1: top-3-word prefix <= 10%.
    all_rows = train + val
    g1_all = prefix_stats(all_rows)
    g1_train = prefix_stats(train)
    g1_val = prefix_stats(val)
    g1_threshold = 10.0
    gate1 = {
        "threshold_pct": g1_threshold,
        "definition": "max over full-content regex words, assistant regex words, first-user words, and whitespace first-3 words",
        "all": g1_all,
        "train": g1_train,
        "val": g1_val,
        "top3_prefix_pct": g1_all["max_prefix_pct"],
        "pass": max(g1_all["max_prefix_pct"], g1_train["max_prefix_pct"], g1_val["max_prefix_pct"]) <= g1_threshold,
    }
    if not gate1["pass"]:
        errors.append(f"Gate 1 failed: top-3 prefix {gate1['top3_prefix_pct']}% > {g1_threshold}%")

    # Gate 2: multi-turn/varied pacing >= 35%.
    def gate2_stats(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
        multi = sum(1 for r in rows if len([m for m in r["messages"] if m["role"] == "assistant"]) > 1)
        # varied-length turns: assistant word counts by turn; count examples with
        # multi-turn differing turn lengths OR single-turn outside modal 20-word bucket.
        turn_lengths: List[int] = []
        per_example_lengths: List[List[int]] = []
        for r in rows:
            lens = [len(m["content"].split()) for m in r["messages"] if m["role"] == "assistant"]
            per_example_lengths.append(lens)
            turn_lengths.extend(lens)
        varied_examples = 0
        for r, lens in zip(rows, per_example_lengths):
            if len(lens) > 1 and len(set(lens)) > 1:
                varied_examples += 1
            elif len(lens) == 1 and abs(lens[0] - statistics.median(turn_lengths)) >= 25:
                varied_examples += 1
        lengths_sorted = sorted(turn_lengths)
        mode_bucket = Counter((l // 20) * 20 for l in turn_lengths).most_common(1)[0][0] if turn_lengths else 0
        return {
            "count": len(rows),
            "multi_turn_count": multi,
            "multi_turn_pct": round(100.0 * multi / len(rows), 4) if rows else 0.0,
            "varied_length_examples_pct": round(100.0 * varied_examples / len(rows), 4) if rows else 0.0,
            "assistant_turn_word_length_min": min(turn_lengths) if turn_lengths else 0,
            "assistant_turn_word_length_median": round(statistics.median(turn_lengths), 2) if turn_lengths else 0.0,
            "assistant_turn_word_length_max": max(turn_lengths) if turn_lengths else 0,
            "distinct_length_buckets": len(set((l // 20) * 20 for l in turn_lengths)),
            "modal_length_bucket": mode_bucket,
            "length_buckets_20w": dict(sorted(Counter((l // 20) * 20 for l in turn_lengths).items())),
        }
    g2_threshold = 35.0
    g2_train, g2_val = gate2_stats(train), gate2_stats(val)
    # all combined
    combined_g2 = gate2_stats(all_rows)
    gate2 = {
        "threshold_multi_turn_pct": g2_threshold,
        "all": combined_g2,
        "train": g2_train,
        "val": g2_val,
        "multi_turn_pct": combined_g2["multi_turn_pct"],
        "varied_length_examples_word_pct": combined_g2["varied_length_examples_pct"],
        "varied_length_turns_pct": combined_g2["varied_length_examples_pct"],
        "pass": (
            combined_g2["multi_turn_pct"] >= g2_threshold
            or combined_g2["varied_length_examples_pct"] >= g2_threshold
        ) and g2_train["multi_turn_pct"] >= 30.0 and g2_val["multi_turn_pct"] >= 30.0,
    }
    if not gate2["pass"]:
        errors.append(f"Gate 2 failed: multi_turn {gate2['multi_turn_pct']}% < {g2_threshold}%")

    # Task family / split distribution.
    family_counts = dict(sorted(Counter(r["task_family"] for r in all_rows).items()))
    train_family_counts = dict(sorted(Counter(r["task_family"] for r in train).items()))
    val_family_counts = dict(sorted(Counter(r["task_family"] for r in val).items()))

    # Tokenizer-based token length histogram + loss-masking verification.
    tok_info = resolve_audit_tokenizer(common, workspace=workspace, override=tokenizer_override)
    tokenizer_block: Dict[str, Any] = {"resolution": tok_info}
    token_audit: Dict[str, Any] = {}
    masking_audit: Dict[str, Any] = {}
    try:
        from exp04_common import encode_messages_with_masking, load_tokenizer, tokenizer_to_dict

        tok = load_tokenizer(tok_info["tokenizer_ref"], local_files_only=bool(tok_info.get("local_files_only", True)))
        tokenizer_block.update(tokenizer_to_dict(tok))
        max_seq = int(common["max_seq_length"])

        def token_stats(rows: List[Dict[str, Any]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
            full_lens: List[int] = []
            assistant_lens: List[int] = []
            verification_samples: List[Dict[str, Any]] = []
            all_verified = True
            over = 0
            for idx, r in enumerate(rows):
                enc = encode_messages_with_masking(r["messages"], tok, max_seq_length=max_seq)
                full_lens.append(enc["full_token_length"])
                if enc["truncated"]:
                    over += 1
                assistant_tokens = sum(
                    1 for x in enc["labels"] if x != -100
                )
                assistant_lens.append(assistant_tokens)
                if not enc["verified"] or not enc["system_user_all_masked"]:
                    all_verified = False
                if idx < 3 or (r.get("multi_turn") and len(verification_samples) < 6):
                    verification_samples.append({
                        "id": r["id"],
                        "multi_turn": bool(r.get("multi_turn")),
                        "full_token_length": enc["full_token_length"],
                        "truncated": enc["truncated"],
                        "labeled_tokens": enc["labeled_tokens"],
                        "masked_tokens": enc["masked_tokens"],
                        "system_user_all_masked": enc["system_user_all_masked"],
                        "verified": enc["verified"],
                        "masked_fraction_pct": round(
                            100.0 * enc["masked_tokens"] / max(1, enc["masked_tokens"] + enc["labeled_tokens"]), 3
                        ),
                    })
            # Token-length tiers for varied pacing (short/medium/long).
            tiers = {"short_lt40": 0, "medium_40_89": 0, "long_ge90": 0}
            for length in assistant_lens:
                if length < 40:
                    tiers["short_lt40"] += 1
                elif length < 90:
                    tiers["medium_40_89"] += 1
                else:
                    tiers["long_ge90"] += 1
            dominant_tier = max(tiers.values()) if tiers else 0
            tier_varied_pct = round(
                100.0 * (len(assistant_lens) - dominant_tier) / len(assistant_lens), 4
            ) if assistant_lens else 0.0
            # Histogram on full untruncated token length; also assistant supervised length.
            stats = {
                "full_conversation": _hist(full_lens, [0, 128, 256, 512, 768, 1024, 1536, 2048]),
                "assistant_supervised": _hist(assistant_lens, [0, 32, 64, 128, 256, 512, 1024]),
                "assistant_token_length_tiers": tiers,
                "assistant_token_length_varied_turns_pct": tier_varied_pct,
                "over_max_seq_length_count": over,
                "over_max_seq_length_pct": round(100.0 * over / len(rows), 4) if rows else 0.0,
                "all_masking_verified": all_verified,
            }
            return stats, verification_samples, tiers

        train_tok, train_samples, train_tiers = token_stats(train)
        val_tok, val_samples, val_tiers = token_stats(val)
        combined_tiers = {k: train_tiers[k] + val_tiers[k] for k in train_tiers}
        total_turns = sum(combined_tiers.values()) or 1
        dominant = max(combined_tiers.values())
        combined_tier_varied_pct = round(100.0 * (total_turns - dominant) / total_turns, 4)
        gate2["assistant_token_length_tiers"] = combined_tiers
        gate2["varied_length_tokens_pct"] = combined_tier_varied_pct
        gate2["varied_length_turns_pct"] = combined_tier_varied_pct
        gate2["pass"] = (
            gate2["multi_turn_pct"] >= g2_threshold
            or combined_tier_varied_pct >= g2_threshold
        ) and g2_train["multi_turn_pct"] >= 30.0 and g2_val["multi_turn_pct"] >= 30.0
        if not gate2["pass"]:
            errors.append(f"Gate 2 failed (post-tokenizer): multi_turn {gate2['multi_turn_pct']}%")
        token_audit = {
            "max_seq_length": max_seq,
            "tokenizer": tokenizer_block,
            "train": train_tok,
            "val": val_tok,
        }
        masking_audit = {
            "verified": bool(train_tok["all_masking_verified"] and val_tok["all_masking_verified"]),
            "method": "labels=-100 on all system/user tokens (headers, content, delimiters) and trailing assistant newline; labels=input_ids on assistant content + <|im_end|>",
            "checked_examples": len(train) + len(val),
            "all_system_user_tokens_neg100": bool(train_tok["all_masking_verified"] and val_tok["all_masking_verified"]),
            "sample_verifications": train_samples + val_samples,
        }
        if not masking_audit["verified"]:
            errors.append("loss masking verification failed")
    except Exception as e:
        token_audit = {"error": f"{type(e).__name__}: {e}"}
        masking_audit = {"verified": False, "error": str(e)}
        errors.append(f"tokenizer audit failed: {e}")

    provenance = dataset_provenance(seed=int(common.get("seed", 42)))
    provenance.update({
        "generated_at": now_iso(),
        "train_file": str(train_path),
        "val_file": str(val_path),
        "source_tag": SOURCE_TAG,
        "license": LICENSE,
        "generator_sha256": sha256_file(Path(__file__)),
        "dataset_module_sha256": sha256_file(SCRIPT_DIR / "exp04_dataset.py"),
        "seed": int(common.get("seed", 42)),
    })

    audit = {
        "schema_version": "exp04.data_audit/v1",
        "experiment": common.get("experiment"),
        "generated_at": now_iso(),
        "seed": int(common.get("seed", 42)),
        "dry_run": False,
        "provenance": provenance,
        "dataset": {
            "train_path": str(train_path),
            "val_path": str(val_path),
            "train_count": len(train),
            "val_count": len(val),
            "train_sha256": train_hash,
            "val_sha256": val_hash,
            "total_bytes": train_path.stat().st_size + val_path.stat().st_size,
            "schema_keys": sorted(required_keys),
            "task_family_counts": family_counts,
            "train_task_family_counts": train_family_counts,
            "val_task_family_counts": val_family_counts,
        },
        "dedup": dedup,
        "gate1_prefix_entropy": gate1,
        "gate2_pacing": gate2,
        "token_lengths": token_audit,
        "loss_masking": masking_audit,
        "build_stats": build_stats or {},
        "checks": {
            "counts_exact": len(train) == expected_train and len(val) == expected_val,
            "dedup_pass": dedup["pass"],
            "gate1_pass": gate1["pass"],
            "gate2_pass": gate2["pass"],
            "loss_masking_pass": masking_audit.get("verified", False),
            "overall_pass": len(errors) == 0,
        },
        "errors": errors,
    }
    return audit


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-04 prepare and audit frozen dataset splits")
    parser.add_argument("--config", default=str(workspace_root() / "configs" / "exp04_common.yaml"))
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--tokenizer", default=None, help="Tokenizer path/id override for audit")
    parser.add_argument("--rebuild", action="store_true", help="Regenerate data splits deterministically")
    parser.add_argument("--output", default=None, help="Audit JSON path (default reports/data_audit.json)")
    args = parser.parse_args()

    ws = Path(args.workspace).resolve() if args.workspace else workspace_root()
    common = load_common(args.config)
    train_path = resolve_path(ws, common["data"]["train_path"])
    val_path = resolve_path(ws, common["data"]["val_path"])

    build_stats = None
    if args.rebuild or not train_path.exists() or not val_path.exists():
        seed = int(common.get("seed", 42))
        train, val, build_stats = build_dataset(
            seed=seed,
            train_size=int(common["data"]["train_size"]),
            val_size=int(common["data"]["val_size"]),
        )
        write_jsonl(train_path, train)
        write_jsonl(val_path, val)
        write_json(ws / "data" / "manifest.json", {
            "schema_version": "exp04.data_manifest/v1",
            "generated_at": now_iso(),
            "seed": seed,
            "train_count": len(train),
            "val_count": len(val),
            "train_sha256": sha256_file(train_path),
            "val_sha256": sha256_file(val_path),
            "source": SOURCE_TAG,
            "license": LICENSE,
            "provenance": dataset_provenance(seed=seed),
            "build_stats": build_stats,
        })
    else:
        # Locks: data files exist; compute stats from loaded files.
        build_stats = {"locked_existing_splits": True}

    audit = audit_dataset(
        train_path,
        val_path,
        common,
        workspace=ws,
        tokenizer_override=args.tokenizer,
        build_stats=build_stats,
    )
    out_path = Path(args.output).resolve() if args.output else (resolve_path(ws, common.get("reports_dir", "reports")) / "data_audit.json")
    write_json(out_path, audit)

    summary = {
        "audit_path": str(out_path),
        "train_count": audit["dataset"]["train_count"],
        "val_count": audit["dataset"]["val_count"],
        "train_sha256": audit["dataset"]["train_sha256"],
        "val_sha256": audit["dataset"]["val_sha256"],
        "dedup_pass": audit["checks"]["dedup_pass"],
        "max_val_train_jaccard": audit["dedup"]["max_val_train_jaccard"],
        "gate1_top3_prefix_pct": audit["gate1_prefix_entropy"]["top3_prefix_pct"],
        "gate2_multi_turn_pct": audit["gate2_pacing"]["multi_turn_pct"],
        "gate2_varied_length_pct": audit["gate2_pacing"]["varied_length_turns_pct"],
        "loss_masking_verified": audit["checks"]["loss_masking_pass"],
        "overall_pass": audit["checks"]["overall_pass"],
        "errors": audit["errors"],
    }
    print(__import__("json").dumps(summary, ensure_ascii=False, indent=2))
    return 0 if audit["checks"]["overall_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
