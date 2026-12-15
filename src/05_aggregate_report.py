#!/usr/bin/env python3
"""EXP-04 aggregation: unified metrics.json, H1-H6 checks, run_metadata.json, summary.md.

Spark plan CLI:
  python src/05_aggregate_report.py --workspace ~/lab-ia-local/exp-04
CPU dry-run aggregation:
  python src/05_aggregate_report.py --workspace <ws> \
      --outputs-dir results/dry_run/outputs --reports-dir results/dry_run/reports --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from exp04_common import (  # noqa: E402
    EXPERIMENT_ID,
    git_commit,
    hardware_snapshot,
    load_common,
    now_iso,
    read_json,
    sha256_file,
    workspace_root,
    write_json,
)


def _load_run(outputs_dir: Path, run_id: str) -> Dict[str, Any]:
    run_dir = outputs_dir / run_id
    data: Dict[str, Any] = {"run_id": run_id, "dir": str(run_dir), "present": run_dir.exists()}
    for name, key in (
        ("train_metrics.json", "train"),
        ("eval_metrics.json", "eval"),
        ("canary_outputs.json", "canary"),
        ("merge_metrics.json", "merge"),
    ):
        p = run_dir / name
        data[key] = read_json(p) if p.exists() else None
    return data


def validate_failures(failures_path: Path) -> Dict[str, Any]:
    if not failures_path.exists():
        return {"exists": False, "line_count": 0, "schema_ok": False, "error": "missing"}
    lines = [l for l in failures_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    required = {"id", "prompt", "gold", "prediction", "error_type"}
    parsed = []
    schema_ok = True
    missing_fields = []
    for line in lines:
        try:
            obj = json.loads(line)
        except Exception:
            schema_ok = False
            continue
        parsed.append(obj)
        miss = required - set(obj)
        if miss:
            schema_ok = False
            missing_fields.extend(sorted(miss))
    return {
        "exists": True,
        "line_count": len(lines),
        "exactly_10": len(lines) == 10,
        "schema_ok": schema_ok and len(lines) == 10,
        "required_fields": sorted(required),
        "missing_fields": sorted(set(missing_fields)),
        "ids": [o.get("id") for o in parsed],
        "error_types": [o.get("error_type") for o in parsed],
        "unique_ids": len({o.get("id") for o in parsed}),
        "all_fields_nonempty": all(
            isinstance(o.get("prompt"), str) and o.get("prompt")
            and isinstance(o.get("gold"), str)
            and isinstance(o.get("prediction"), str)
            and isinstance(o.get("error_type"), str) and o.get("error_type") != "none"
            for o in parsed
        ),
    }


def validate_canary(canary: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if not canary:
        return {"exists": False, "schema_ok": False}
    prompts = canary.get("prompts", [])
    base = canary.get("base", [])
    adapted = canary.get("adapted", [])
    ok = (
        len(prompts) == 5
        and len(base) == 5
        and len(adapted) == 5
        and len({p["id"] for p in prompts}) == 5
        and all("output" in e and "prompt" in e and "loop_detected" in e for e in base + adapted)
        and canary.get("sampling", {}).get("do_sample") is False
        and canary.get("sampling", {}).get("temperature") == 0.0
    )
    return {
        "exists": True,
        "schema_ok": bool(ok),
        "prompt_count": len(prompts),
        "base_count": len(base),
        "adapted_count": len(adapted),
        "temperature": canary.get("sampling", {}).get("temperature"),
        "do_sample": canary.get("sampling", {}).get("do_sample"),
        "base_loop_detected_count": sum(1 for e in base if e.get("loop_detected")),
        "adapted_loop_detected_count": sum(1 for e in adapted if e.get("loop_detected")),
    }


def _parse_print_trainable(text: str) -> Optional[Dict[str, float]]:
    m = re.search(
        r"trainable params:\s*([\d,]+)\s*\|\|\s*all params:\s*([\d,]+)\s*\|\|\s*trainable%:\s*([\d.]+)",
        text or "",
    )
    if not m:
        return None
    return {
        "trainable": int(m.group(1).replace(",", "")),
        "all": int(m.group(2).replace(",", "")),
        "pct": float(m.group(3)),
    }


def _hf_snapshot_info(model_id: str, model_ref: str, workspace: Path, dry_run: bool) -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "model_id": model_id,
        "resolved_model_ref": model_ref,
        "snapshot_sha": None,
        "source": None,
    }
    if dry_run:
        info["snapshot_note"] = "CPU dry-run uses tiny random Qwen3Config; 4B weights never loaded/downloaded on laptop."
        staging = workspace / ".cache" / "qwen3-tokenizer"
        if (staging / "config.json").exists():
            info["staging_tokenizer_dir"] = str(staging)
            info["staging_qwen3_config_sha256"] = sha256_file(staging / "config.json")
            info["staging_qwen3_tokenizer_json_sha256"] = sha256_file(staging / "tokenizer.json")
            info["staging_tokenizer_config_sha256"] = sha256_file(staging / "tokenizer_config.json")
            info["source"] = "workspace_staging_cache_tokenizer_only"
        return info
    p = Path(model_ref)
    if p.is_dir():
        info["source"] = "local_dir"
        if (p / "config.json").exists():
            info["config_sha256"] = sha256_file(p / "config.json")
        # Detect HF snapshot-style directory or commit marker.
        for cand in (p / ".git", p / "snapshot_commit.txt", p / "REVISION"):
            if cand.exists():
                info["local_revision_marker"] = str(cand)
        # If the path is inside HF cache snapshots/<sha>, expose that SHA.
        parts = p.resolve().parts
        if "snapshots" in parts:
            idx = parts.index("snapshots")
            if idx + 1 < len(parts):
                info["snapshot_sha"] = parts[idx + 1]
        if info["snapshot_sha"] is None:
            info["snapshot_note"] = "local directory model path; no HF hub snapshot SHA in path (config hash recorded)"
    else:
        info["source"] = "hf_id_local_cache"
        info["snapshot_note"] = "HF id resolved with local_files_only=True; inspect local HF cache snapshot revision at run time"
    # Try huggingface_hub cache listing if available.
    try:
        hub_cache = Path(os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))) / "hub"
        slug = "models--" + model_id.replace("/", "--")
        snaps = hub_cache / slug / "snapshots"
        if snaps.is_dir():
            revs = [d.name for d in snaps.iterdir() if d.is_dir()]
            if revs:
                info["hf_cache_snapshot_revisions"] = revs
                if info["snapshot_sha"] is None:
                    info["snapshot_sha"] = revs[0]
                if info["source"] is None:
                    info["source"] = "hf_cache"
    except Exception:
        pass
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-04 aggregate metrics/summary report")
    parser.add_argument("--workspace", default=str(workspace_root()))
    parser.add_argument("--outputs-dir", default=None)
    parser.add_argument("--reports-dir", default=None)
    parser.add_argument("--data-audit", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    ws = Path(args.workspace).resolve()
    outputs_dir = Path(args.outputs_dir).resolve() if args.outputs_dir else ws / "outputs"
    reports_dir = Path(args.reports_dir).resolve() if args.reports_dir else ws / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    data_audit_path = Path(args.data_audit).resolve() if args.data_audit else ws / "reports" / "data_audit.json"
    data_audit = read_json(data_audit_path) if data_audit_path.exists() else None
    common_path = ws / "configs" / "exp04_common.yaml"
    common = load_common(common_path) if common_path.exists() else {}

    run_ids = ["L1", "L2", "L3", "L4"]
    loaded = {rid: _load_run(outputs_dir, rid) for rid in run_ids}
    l5 = _load_run(outputs_dir, "L5")["merge"]
    missing_runs = [rid for rid in run_ids if not loaded[rid]["present"] or loaded[rid]["train"] is None or loaded[rid]["eval"] is None]
    dry_flags = []
    for rid in run_ids:
        if loaded[rid]["train"]:
            dry_flags.append(bool(loaded[rid]["train"].get("dry_run")))
    is_dry_run = bool(args.dry_run or (dry_flags and all(dry_flags)))
    if l5 and l5.get("dry_run"):
        is_dry_run = True

    runs_out: Dict[str, Any] = {}
    artifact_checks: Dict[str, Any] = {}
    errors: List[str] = []
    for rid in run_ids:
        item = loaded[rid]
        tm = item["train"]
        em = item["eval"]
        if tm is None or em is None:
            artifact_checks[rid] = {"present": False}
            continue
        failures_val = validate_failures(Path(item["dir"]) / "failures_10.jsonl")
        canary_val = validate_canary(item["canary"])
        if not failures_val.get("schema_ok"):
            errors.append(f"{rid}: failures_10.jsonl invalid: {failures_val}")
        if not canary_val.get("schema_ok"):
            errors.append(f"{rid}: canary_outputs.json invalid: {canary_val}")
        metrics = em.get("metrics", {})
        exact_pct = float(metrics.get("val_exact_match_pct", metrics.get("val_metric_pct", 0.0)))
        f1_pct = float(metrics.get("val_field_f1_pct", metrics.get("val_exact_match_or_f1", 0.0)))
        run_summary = {
            "run_id": rid,
            "description": tm.get("description"),
            "dry_run": bool(tm.get("dry_run")),
            "target_modules": tm.get("run_config", {}).get("target_modules"),
            "r": tm.get("run_config", {}).get("r"),
            "lora_alpha": tm.get("run_config", {}).get("lora_alpha"),
            "alpha_over_r": tm.get("lora", {}).get("alpha_over_r"),
            "lora_dropout": tm.get("run_config", {}).get("lora_dropout"),
            "base_precision": tm.get("run_config", {}).get("base_precision"),
            "quant_4bit_requested": bool(tm.get("run_config", {}).get("quant_4bit")),
            "quantization_applied": bool(tm.get("quantization", {}).get("applied")),
            "optimizer_requested": tm.get("optimizer_requested"),
            "optimizer_used": tm.get("optimizer_used"),
            "optimizer_fallback_reason": tm.get("optimizer_fallback_reason"),
            "trainable_params_count": tm.get("trainable_params_count"),
            "total_params_count": tm.get("total_params_count"),
            "trainable_params_pct": tm.get("trainable_params_pct"),
            "adapter_size_mb": tm.get("adapter_size_mb"),
            "adapter_bytes": tm.get("adapter_bytes"),
            "peak_cuda_allocated_gb": tm.get("peak_cuda_allocated_gb"),
            "peak_cuda_reserved_gb": tm.get("peak_cuda_reserved_gb"),
            "peak_process_rss_gb": tm.get("peak_process_rss_gb"),
            "peak_unified_rss_gb": tm.get("peak_unified_rss_gb"),
            "peak_memory_gb": tm.get("peak_memory_gb"),
            "avg_epoch_time_sec": tm.get("avg_epoch_time_sec"),
            "train_runtime_sec": tm.get("train_runtime_sec"),
            "train_loss_curve": tm.get("train_loss_curve", []),
            "eval_loss_curve": tm.get("eval_loss_curve", []),
            "eval_steps_configured": tm.get("eval_steps_configured"),
            "min_eval_loss": tm.get("min_eval_loss"),
            "final_eval_loss": tm.get("final_eval_loss"),
            "early_stop_triggered": tm.get("early_stop_triggered"),
            "global_step": tm.get("global_step"),
            "val_metric_name": metrics.get("val_metric_name", "exact_match"),
            "val_metric_pct": exact_pct,
            "val_exact_match_or_f1": exact_pct,
            "val_exact_match_or_f1_pct": exact_pct,
            "val_exact_match_pct": exact_pct,
            "val_field_f1_pct": f1_pct,
            "json_syntax_accuracy_pct": metrics.get("json_syntax_accuracy_pct"),
            "evaluated_count": em.get("dataset", {}).get("evaluated_count"),
            "total_failures_eval": em.get("failures", {}).get("total_failures"),
            "failures_saved_count": failures_val.get("line_count"),
            "failures_ids": failures_val.get("ids"),
            "canary_summary": canary_val,
            "loss_masking_verified": tm.get("loss_masking", {}).get("verified"),
            "labels_neg100_assertion_passed": tm.get("labels_neg100_assertion_passed"),
            "gradient_checkpointing_enabled": tm.get("gradient_checkpointing_enabled"),
            "config_assertions": tm.get("config_assertions"),
            "print_trainable_parameters": tm.get("lora", {}).get("print_trainable_parameters"),
            "target_modules_matched": tm.get("lora", {}).get("target_modules_matched"),
            "lora_module_count": tm.get("lora", {}).get("lora_module_count"),
            "dry_run_note": tm.get("dry_run_note") or em.get("dry_run_note"),
        }
        runs_out[rid] = run_summary
        artifact_checks[rid] = {
            "present": True,
            "train_metrics_exists": True,
            "eval_metrics_exists": True,
            "failures_10": failures_val,
            "canary": canary_val,
            "adapter_exists": Path(item["dir"]).joinpath("adapter").exists(),
        }

    # L5 summary / table.
    l5_table = None
    if l5:
        l5_table = {
            "schema_version": l5.get("schema_version"),
            "source_run": l5.get("source_run"),
            "adapter_dir": l5.get("adapter_dir"),
            "dry_run": l5.get("dry_run"),
            "base_precision": l5.get("base_precision"),
            "evaluated_count": l5.get("evaluation", {}).get("evaluated_count"),
            "max_new_tokens": l5.get("evaluation", {}).get("max_new_tokens"),
            "nf4_merge_policy": l5.get("quantization", {}).get("nf4_merge_policy"),
            "nf4_safety_check": l5.get("quantization", {}).get("nf4_safety_check"),
            "table": l5.get("l5_table"),
            "dynamic": l5.get("dynamic"),
            "merged": l5.get("merged"),
            "merge_comparison": l5.get("merge_comparison"),
            "ms_per_tok": {
                "dynamic": l5.get("ms_per_tok_dynamic"),
                "merged": l5.get("ms_per_tok_merged"),
            },
            "tok_per_s": {
                "dynamic": l5.get("tok_per_s_dynamic"),
                "merged": l5.get("tok_per_s_merged"),
            },
            "max_logit_diff_linf": l5.get("max_logit_diff_linf"),
            "identical_tokens_pct": l5.get("identical_tokens_pct"),
            "merged_saved": l5.get("merged_saved"),
            "artifact_exists": True,
        }
    else:
        artifact_checks["L5"] = {"present": False}
        errors.append("L5 merge_metrics.json missing")

    # ---------------- Hypotheses H1-H6 ----------------
    hypotheses: Dict[str, Any] = {}
    have_all = all(rid in runs_out for rid in run_ids)
    if have_all:
        alpha_ok = all(
            abs(float(runs_out[rid].get("alpha_over_r") or 0.0) - 2.0) < 1e-9 for rid in run_ids
        )
        print_checks = {}
        for rid in run_ids:
            parsed = _parse_print_trainable(runs_out[rid].get("print_trainable_parameters") or "")
            if parsed:
                print_checks[rid] = (
                    parsed["trainable"] == runs_out[rid]["trainable_params_count"]
                    and parsed["all"] == runs_out[rid]["total_params_count"]
                    and abs(parsed["pct"] - float(runs_out[rid]["trainable_params_pct"])) < 0.01
                )
            else:
                print_checks[rid] = False
        p1, p2, p3 = (int(runs_out[rid]["trainable_params_count"]) for rid in ("L1", "L2", "L3"))
        monotonic = p1 < p2 < p3
        ratio_l3_l2 = (p3 / p2) if p2 else 0.0
        approx_4x = 3.75 <= ratio_l3_l2 <= 4.25
        h1_pass = bool(alpha_ok and all(print_checks.values()) and monotonic and approx_4x)
        hypotheses["H1"] = {
            "name": "Parametric & Scale Control",
            "comparison": "L1 vs L2 vs L3 (alpha/r, trainable params monotonic, L3 ~ 4x L2)",
            "threshold": "alpha/r == 2.0 strictly; trainable params L1 < L2 < L3 and L3 ~ 4x L2; print_trainable_parameters matches counted params",
            "observed": {
                "alpha_over_r": {rid: runs_out[rid].get("alpha_over_r") for rid in run_ids},
                "trainable_params_count": {"L1": p1, "L2": p2, "L3": p3},
                "l3_over_l2_param_ratio": round(ratio_l3_l2, 6),
                "print_trainable_matches_count": print_checks,
                "monotonic": monotonic,
                "approx_4x": approx_4x,
            },
            "pass": h1_pass,
        }
        m1 = float(runs_out["L1"]["val_metric_pct"])
        m2 = float(runs_out["L2"]["val_metric_pct"])
        m3 = float(runs_out["L3"]["val_metric_pct"])
        loss1 = float(runs_out["L1"]["min_eval_loss"])
        loss2 = float(runs_out["L2"]["min_eval_loss"])
        h2_pass = bool(m2 > m1 and loss2 < loss1)
        hypotheses["H2"] = {
            "name": "Attention vs All-Linear MLP Gain",
            "comparison": "L2 (all-linear r=16) vs L1 (q,v r=8)",
            "threshold": "val_metric(L2) > val_metric(L1) AND min_eval_loss(L2) < min_eval_loss(L1)",
            "observed": {
                "val_metric_pct": {"L1": m1, "L2": m2, "delta_L2_minus_L1": round(m2 - m1, 4)},
                "min_eval_loss": {"L1": loss1, "L2": loss2},
            },
            "pass": h2_pass,
        }
        h3_pass = bool((m3 - m2) < (m2 - m1))
        hypotheses["H3"] = {
            "name": "High-Rank Diminishing Returns / Overfit Probe",
            "comparison": "L3 (r=64) vs L2 (r=16) vs L1",
            "threshold": "(val_metric(L3) - val_metric(L2)) < (val_metric(L2) - val_metric(L1))",
            "observed": {
                "val_metric_pct": {"L1": m1, "L2": m2, "L3": m3},
                "gain_L1_to_L2": round(m2 - m1, 4),
                "gain_L2_to_L3": round(m3 - m2, 4),
                "train_eval_loss_gap_L3": round(
                    float(runs_out["L3"]["final_eval_loss"]) - (
                        runs_out["L3"]["train_loss_curve"][-1]["loss"]
                        if runs_out["L3"]["train_loss_curve"] else 0.0
                    ), 4
                ),
                "canary_loop_detected_L3": runs_out["L3"]["canary_summary"].get("adapted_loop_detected_count"),
            },
            "pass": h3_pass,
        }
        m4 = float(runs_out["L4"]["val_metric_pct"])
        peak2 = float(runs_out["L2"].get("peak_memory_gb") or 0.0)
        peak4 = float(runs_out["L4"].get("peak_memory_gb") or 0.0)
        epoch2 = float(runs_out["L2"].get("avg_epoch_time_sec") or 0.0)
        epoch4 = float(runs_out["L4"].get("avg_epoch_time_sec") or 0.0)
        memory_ratio = (peak4 / peak2) if peak2 else None
        h4_mem = bool(memory_ratio is not None and memory_ratio < 0.70)
        h4_time = bool(epoch4 > epoch2)
        h4_metric = bool(abs(m4 - m2) <= 2.0)
        h4_pass = bool(h4_mem and h4_time and h4_metric and bool(runs_out["L4"].get("quantization_applied")))
        hypotheses["H4"] = {
            "name": "QLoRA Memory Savings vs Compute Penalty",
            "comparison": "L4 (NF4) vs L2 (BF16)",
            "threshold": "peak_memory(L4) < 0.70*peak_memory(L2) AND avg_epoch_time(L4) > avg_epoch_time(L2) AND |val_metric(L4)-val_metric(L2)| <= 2.0",
            "observed": {
                "peak_memory_gb": {"L2": peak2, "L4": peak4, "ratio_L4_over_L2": round(memory_ratio, 4) if memory_ratio is not None else None},
                "avg_epoch_time_sec": {"L2": epoch2, "L4": epoch4},
                "val_metric_pct": {"L2": m2, "L4": m4, "abs_diff": round(abs(m4 - m2), 4)},
                "quantization_applied_L4": runs_out["L4"].get("quantization_applied"),
                "optimizer_L4": runs_out["L4"].get("optimizer_used"),
                "memory_gate_pass": h4_mem,
                "time_gate_pass": h4_time,
                "metric_gate_pass": h4_metric,
            },
            "pass": h4_pass,
        }
    else:
        for hid in ("H1", "H2", "H3", "H4"):
            hypotheses[hid] = {"pass": False, "observed": None, "error": f"missing runs: {missing_runs}"}

    if l5:
        mc = l5.get("merge_comparison", {})
        ident = float(mc.get("identical_tokens_pct", 0.0))
        logit = float(mc.get("max_logit_diff_linf", 999.0))
        dyn_ms = float(l5.get("ms_per_tok_dynamic", 0.0))
        merged_ms = float(l5.get("ms_per_tok_merged", 0.0))
        h5_pass = bool(ident >= 99.9 and merged_ms < dyn_ms and logit < 1e-2)
        hypotheses["H5"] = {
            "name": "Merge Mathematical Equivalence & Latency",
            "comparison": "L5 merged (merge_and_unload) vs dynamic (PeftModel) on L2",
            "threshold": "identical_tokens_pct >= 99.9%; ms_per_token(merged) < ms_per_token(dynamic); L_inf logit diff < 1e-2 (BF16)",
            "observed": {
                "identical_tokens_pct": ident,
                "max_logit_diff_linf": logit,
                "ms_per_tok_dynamic": dyn_ms,
                "ms_per_tok_merged": merged_ms,
                "merged_faster_than_dynamic": bool(merged_ms < dyn_ms),
                "evaluated_count": l5.get("evaluation", {}).get("evaluated_count"),
            },
            "pass": h5_pass,
        }
    else:
        hypotheses["H5"] = {"pass": False, "observed": None, "error": "L5 merge_metrics.json missing"}

    if have_all:
        all_peak_le_60 = all(float(runs_out[rid].get("peak_memory_gb") or 0.0) <= 60.0 for rid in run_ids)
        canary_loops = sum(int(runs_out[rid]["canary_summary"].get("adapted_loop_detected_count", 0)) for rid in run_ids)
        zero_canary_loops = canary_loops == 0
        nf4_safety_passed = bool(l5 and l5.get("quantization", {}).get("nf4_safety_check", {}).get("passed"))
        l4_never_merged = bool(l5 and l5.get("source_run") != "L4")
        h6_pass = bool(all_peak_le_60 and zero_canary_loops and nf4_safety_passed and l4_never_merged)
        hypotheses["H6"] = {
            "name": "NF4 Merge Safety & Cluster Hygiene",
            "comparison": "L4 merge policy + all runs memory ceiling <= 60 GiB + canary stability",
            "threshold": "L4 never merged in-place on NF4 (dequantize-to-BF16 documented); peak unified memory <= 60 GiB every run; zero canary mode-collapse loops",
            "observed": {
                "all_runs_peak_unified_le_60_gib": all_peak_le_60,
                "peaks_gib": {rid: runs_out[rid].get("peak_memory_gb") for rid in run_ids},
                "canary_loop_detected_total": canary_loops,
                "zero_canary_loops": zero_canary_loops,
                "nf4_safety_passed": nf4_safety_passed,
                "l4_never_merged": l4_never_merged,
                "nf4_policy_documented": True,
            },
            "pass": h6_pass,
        }
    else:
        hypotheses["H6"] = {"pass": False, "observed": None, "error": f"missing runs: {missing_runs}"}

    # Provenance / metadata.
    torch_model_ref = None
    if have_all:
        # Pull resolution from any run's train metrics isn't stored in runs_out; reload raw.
        pass
    first_train = loaded["L2"]["train"] or loaded["L1"]["train"] or {}
    model_res = (first_train.get("model") or {}).get("resolution") or {}
    chat_hashes = []
    for rid in run_ids:
        tm = loaded[rid]["train"]
        if tm:
            h = (tm.get("tokenizer") or {}).get("chat_template_sha256")
            if h:
                chat_hashes.append(h)
    chat_template_sha = chat_hashes[0] if chat_hashes and len(set(chat_hashes)) == 1 else (chat_hashes[0] if chat_hashes else None)
    model_id = (common.get("model_id") if common else None) or model_res.get("model_ref")
    hf_snapshot = _hf_snapshot_info(str(model_id), str(model_res.get("model_ref", "")), ws, is_dry_run)
    packages = {
        k: v for k, v in hardware_snapshot().items()
        if k.endswith("_version") or k in ("cuda_available", "cuda_device_name", "platform", "python_version", "machine", "cpu_count")
    }
    config_hashes = {}
    for p in [
        ws / "configs" / "exp04_common.yaml",
        *[ws / "configs" / "runs" / f"{rid}.yaml" for rid in ("L1", "L2", "L3", "L4", "L5")],
    ]:
        if p.exists():
            config_hashes[str(p.relative_to(ws))] = sha256_file(p)

    metadata = {
        "schema_version": "exp04.run_metadata/v1",
        "experiment": EXPERIMENT_ID,
        "created_at": now_iso(),
        "dry_run": is_dry_run,
        "dry_run_note": (
            "Dry-run aggregation over tiny randomly initialized Qwen3Config CPU outputs; NOT real model results."
            if is_dry_run else None
        ),
        "seed": int(common.get("seed", 42)) if common else 42,
        "git": git_commit(ws),
        "git_commit": git_commit(ws).get("commit"),
        "chat_template_sha256": chat_template_sha,
        "chat_template_sha256_consistent_across_runs": len(set(chat_hashes)) <= 1 and bool(chat_hashes),
        "hf_model_snapshot": hf_snapshot,
        "model_resolution": model_res,
        "config_files_sha256": config_hashes,
        "data_splits": {
            "train_sha256": (data_audit or {}).get("dataset", {}).get("train_sha256"),
            "val_sha256": (data_audit or {}).get("dataset", {}).get("val_sha256"),
            "train_count": (data_audit or {}).get("dataset", {}).get("train_count"),
            "val_count": (data_audit or {}).get("dataset", {}).get("val_count"),
            "license": (data_audit or {}).get("provenance", {}).get("license"),
            "source": (data_audit or {}).get("provenance", {}).get("source"),
        },
        "packages": packages,
        "optimizers": {
            rid: {
                "requested": runs_out[rid].get("optimizer_requested"),
                "used": runs_out[rid].get("optimizer_used"),
                "fallback_reason": runs_out[rid].get("optimizer_fallback_reason"),
            } for rid in runs_out
        },
        "nf4_merge_policy": (
            "L4 is never merged in-place on NF4 weights. NF4 packed tensors must be dequantized to BF16/FP32 "
            "before adding Delta W = (alpha/r) * B * A; L5 merges only BF16 L2 adapter via merge_and_unload()."
        ),
        "artifact_checks": artifact_checks,
    }

    metrics_doc = {
        "schema_version": "exp04.metrics/v1",
        "experiment": EXPERIMENT_ID,
        "generated_at": now_iso(),
        "timestamp": now_iso(),
        "dry_run": is_dry_run,
        "dry_run_note": (
            "Dry-run over tiny randomly initialized Qwen3Config CPU pipeline outputs; hypotheses H2-H6 are not scientifically meaningful here."
            if is_dry_run else None
        ),
        "git": git_commit(ws),
        "git_commit": git_commit(ws).get("commit"),
        "seed": int(common.get("seed", 42)) if common else 42,
        "hardware_snapshot": hardware_snapshot(),
        "run_metadata_path": str(reports_dir / "run_metadata.json"),
        "data_audit_summary": {
            "path": str(data_audit_path),
            "train_count": (data_audit or {}).get("dataset", {}).get("train_count"),
            "val_count": (data_audit or {}).get("dataset", {}).get("val_count"),
            "train_sha256": (data_audit or {}).get("dataset", {}).get("train_sha256"),
            "val_sha256": (data_audit or {}).get("dataset", {}).get("val_sha256"),
            "dedup_pass": (data_audit or {}).get("checks", {}).get("dedup_pass"),
            "gate1_top3_prefix_pct": (data_audit or {}).get("gate1_prefix_entropy", {}).get("top3_prefix_pct"),
            "gate2_multi_turn_pct": (data_audit or {}).get("gate2_pacing", {}).get("multi_turn_pct"),
            "gate2_varied_length_turns_pct": (data_audit or {}).get("gate2_pacing", {}).get("varied_length_turns_pct"),
            "loss_masking_verified": (data_audit or {}).get("checks", {}).get("loss_masking_pass"),
            "overall_pass": (data_audit or {}).get("checks", {}).get("overall_pass"),
            "pacing": {
                "multi_turn_pct": (data_audit or {}).get("gate2_pacing", {}).get("multi_turn_pct"),
                "varied_length_turns_pct": (data_audit or {}).get("gate2_pacing", {}).get("varied_length_turns_pct"),
                "varied_length_tokens_pct": (data_audit or {}).get("gate2_pacing", {}).get("varied_length_tokens_pct"),
                "assistant_token_length_tiers": (data_audit or {}).get("gate2_pacing", {}).get("assistant_token_length_tiers"),
                "threshold_multi_turn_pct": (data_audit or {}).get("gate2_pacing", {}).get("threshold_multi_turn_pct"),
            },
            "provenance": (data_audit or {}).get("provenance"),
        },
        "runs": runs_out,
        "l5_merge": l5_table,
        "l5_table_flat": {
            "dynamic": {
                "ms_per_tok": l5.get("ms_per_tok_dynamic") if l5 else None,
                "tok_per_s": l5.get("tok_per_s_dynamic") if l5 else None,
                "vram_inference_gb": ((l5 or {}).get("l5_table", {}).get("dynamic", {}) or {}).get("vram_inference_gb"),
                "max_logit_diff_linf": "reference",
                "identical_tokens_pct": 100.0,
            },
            "merged": {
                "ms_per_tok": l5.get("ms_per_tok_merged") if l5 else None,
                "tok_per_s": l5.get("tok_per_s_merged") if l5 else None,
                "vram_inference_gb": ((l5 or {}).get("l5_table", {}).get("merged", {}) or {}).get("vram_inference_gb"),
                "max_logit_diff_linf": l5.get("max_logit_diff_linf") if l5 else None,
                "identical_tokens_pct": l5.get("identical_tokens_pct") if l5 else None,
            },
        },
        "hypotheses": hypotheses,
        "artifact_checks": artifact_checks,
        "missing_runs": missing_runs,
        "validation_errors": errors,
    }

    # ---------------- Markdown summary ----------------
    def fmt_run_row(rid: str) -> str:
        r = runs_out[rid]
        layers = "q, v" if rid == "L1" else "q, k, v, o, gate, up, down"
        prec = r.get("base_precision") or "?"
        if rid == "L4":
            prec = "NF4 (4-bit)" if r.get("quantization_applied") else f"NF4 requested (not applied in dry-run; base {prec})"
        peak_mem = r.get("peak_unified_rss_gb")
        peak_cuda = r.get("peak_cuda_allocated_gb")
        vram = f"{peak_cuda} (unified {peak_mem})" if peak_cuda and float(peak_cuda) > 0 else f"{peak_mem} (unified RSS; CUDA 0)"
        return (
            f"| {rid} | {layers} | {r.get('r')} / {r.get('lora_alpha')} | {prec} | "
            f"{r.get('trainable_params_count'):,} | {float(r.get('trainable_params_pct') or 0):.4f}% | "
            f"{float(r.get('adapter_size_mb') or 0):.3f} | {vram} | "
            f"{float(r.get('avg_epoch_time_sec') or 0):.3f} s | "
            f"{float(r.get('min_eval_loss') or 0):.4f} | "
            f"EM {float(r.get('val_exact_match_pct') or 0):.2f}% / F1 {float(r.get('val_field_f1_pct') or 0):.2f}% |"
        )

    lines: List[str] = []
    lines.append("# EXP-04 — Anatomía del LoRA: Informe Agregado")
    lines.append("")
    if is_dry_run:
        lines.append("> **DRY-RUN (CPU, tiny random Qwen3Config):** This report was generated from tiny randomly initialized model pipeline tests. Numbers validate schemas/plumbing only and are **NOT** real Qwen3-4B experimental results. Real Spark burst will overwrite these reports.")
        lines.append("")
    lines.append(f"- Generated: `{metrics_doc['generated_at']}`")
    lines.append(f"- Experiment: `{EXPERIMENT_ID}`")
    lines.append(f"- Seed: `{metrics_doc['seed']}`")
    lines.append(f"- Git commit: `{(metrics_doc['git'] or {}).get('commit')}`")
    lines.append(f"- Dry run: `{is_dry_run}`")
    lines.append("")
    lines.append("## Main Training Table")
    lines.append("")
    lines.append("| Corrida | Capas Objetivo | r / alpha | Precisión Base | Parámetros Entrenables (#) | Parámetros Entrenables (%) | Peso Adaptador (MB) | VRAM Pico (GB) | Tiempo / Época | eval_loss Mínimo | Métrica val_set (%) |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for rid in run_ids:
        if rid in runs_out:
            lines.append(fmt_run_row(rid))
        else:
            lines.append(f"| {rid} | — | — | — | — | — | — | — | — | — | missing |")
    lines.append("")
    lines.append("Metric: JSON Exact Match (primary) plus field-level F1; deterministic temp=0 (greedy).")
    lines.append("")
    lines.append("## L5 Merge Validation Sub-table (L2 checkpoint)")
    lines.append("")
    lines.append("| Configuración | VRAM Inferencia (GB) | Latencia (ms / token) | Throughput (tokens / seg) | Diferencia Máx. Logits | Respuestas Idénticas (%) |")
    lines.append("|---|---|---|---|---|---|")
    if l5_table:
        dyn = l5_table["dynamic"]
        mer = l5_table["merged"]
        mc = l5_table.get("merge_comparison") or {}
        lines.append(
            f"| L2 Dinámico (PeftModel) | {dyn.get('peak_cuda_allocated_gb')} | {dyn.get('ms_per_tok')} | "
            f"{dyn.get('tok_per_s')} | Base de referencia | 100.0% (Ref) |"
        )
        lines.append(
            f"| L2 Fusionado (merge_and_unload) | {mer.get('peak_cuda_allocated_gb')} | {mer.get('ms_per_tok')} | "
            f"{mer.get('tok_per_s')} | {mc.get('max_logit_diff_linf')} | {l5_table.get('identical_tokens_pct')}% |"
        )
        lines.append("")
        lines.append(f"Evaluated samples: `{l5_table.get('evaluated_count')}`, max_new_tokens=`{l5_table.get('max_new_tokens')}`, base precision: `{l5_table.get('base_precision')}`.")
        lines.append(f"NF4 safety: `{l5_table.get('nf4_merge_policy')}` — safety check passed: `{(l5_table.get('nf4_safety_check') or {}).get('passed')}`.")
    else:
        lines.append("| L5 | — | — | — | — | missing L5 merge_metrics.json |")
    lines.append("")
    lines.append("## Hypotheses H1–H6")
    lines.append("")
    lines.append("| Hypothesis | Threshold | Observed summary | Pass |")
    lines.append("|---|---|---|---|")
    for hid in ("H1", "H2", "H3", "H4", "H5", "H6"):
        h = hypotheses.get(hid, {})
        obs = json.dumps(h.get("observed"), ensure_ascii=False)
        if len(obs) > 420:
            obs = obs[:417] + "..."
        obs = obs.replace("|", "\\|")
        threshold_s = str(h.get("threshold", "")).replace("|", "\\|")
        pass_s = str(h.get("pass"))
        if is_dry_run:
            pass_s += " (dry-run non-scientific)"
        lines.append(f"| **{hid}** {h.get('name','')} | {threshold_s} | `{obs}` | {pass_s} |")
    lines.append("")
    lines.append("## Data Audit Highlights")
    lines.append("")
    if data_audit:
        ds = data_audit.get("dataset", {})
        dd = data_audit.get("dedup", {})
        g1 = data_audit.get("gate1_prefix_entropy", {})
        g2 = data_audit.get("gate2_pacing", {})
        lm = data_audit.get("loss_masking", {})
        prov = data_audit.get("provenance", {})
        lines.append(f"- Train/val counts: **{ds.get('train_count')} / {ds.get('val_count')}**")
        lines.append(f"- Hashes: train=`{ds.get('train_sha256')}` val=`{ds.get('val_sha256')}`")
        lines.append(f"- Dedup: exact text overlap=`{dd.get('exact_normalized_text_overlap')}`, gold overlap=`{dd.get('exact_gold_overlap')}`, near-dup pairs=`{dd.get('near_duplicate_val_vs_train_pairs')}`, max Jaccard=`{dd.get('max_val_train_jaccard')}`")
        lines.append(f"- Gate 1 top-3-word prefix: **{g1.get('top3_prefix_pct')}%** (threshold <= {g1.get('threshold_pct')}%)")
        lines.append(f"- Gate 2 multi-turn: **{g2.get('multi_turn_pct')}%**; varied-length turns: **{g2.get('varied_length_turns_pct')}%** (threshold >= {g2.get('threshold_multi_turn_pct')}%)")
        lines.append(f"- Loss masking verified: **{lm.get('verified')}** on {lm.get('checked_examples')} examples (labels=-100 on system+user)")
        lines.append(f"- Provenance: `{prov.get('source')}`; license: **{prov.get('license')}**")
    else:
        lines.append("- Data audit missing.")
    lines.append("")
    lines.append("## Provenance & Reproducibility")
    lines.append("")
    lines.append(f"- Chat template SHA-256: `{metadata['chat_template_sha256']}` (consistent across runs: `{metadata['chat_template_sha256_consistent_across_runs']}`)")
    lines.append(f"- HF snapshot: `{json.dumps(metadata['hf_model_snapshot'], ensure_ascii=False)}`")
    lines.append(f"- Model resolution: `{json.dumps(metadata['model_resolution'], ensure_ascii=False)}`")
    lines.append(f"- Optimizers: `{json.dumps(metadata['optimizers'], ensure_ascii=False)}`")
    lines.append(f"- NF4 merge policy: {metadata['nf4_merge_policy']}")
    lines.append(f"- Artifact checks: `{json.dumps({k: {'present': v.get('present'), 'failures_10_schema_ok': (v.get('failures_10') or {}).get('schema_ok'), 'failures_10_lines': (v.get('failures_10') or {}).get('line_count'), 'canary_schema_ok': (v.get('canary') or {}).get('schema_ok')} for k, v in artifact_checks.items()}, ensure_ascii=False)}`")
    if errors:
        lines.append(f"- **Validation errors:** `{json.dumps(errors, ensure_ascii=False)}`")
    if missing_runs:
        lines.append(f"- **Missing runs:** `{missing_runs}`")
    lines.append("")
    lines.append("## Re-run Commands (Spark Phase 2)")
    lines.append("")
    lines.append("```bash")
    lines.append("python src/00_preflight_env.py --config configs/exp04_common.yaml")
    lines.append("python src/01_prepare_and_audit_data.py --config configs/exp04_common.yaml")
    lines.append("for RUN in L1 L2 L3 L4; do")
    lines.append("  python src/02_train_lora.py --common configs/exp04_common.yaml --run configs/runs/${RUN}.yaml")
    lines.append("  python src/03_eval_and_canary.py --common configs/exp04_common.yaml --run_id ${RUN}")
    lines.append("done")
    lines.append("python src/04_merge_benchmark.py --common configs/exp04_common.yaml --adapter_dir outputs/L2/adapter --output_dir outputs/L5")
    lines.append("python src/05_aggregate_report.py --workspace .")
    lines.append("```")
    lines.append("")

    write_json(reports_dir / "run_metadata.json", metadata)
    write_json(reports_dir / "metrics.json", metrics_doc)
    (reports_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = {
        "reports_dir": str(reports_dir),
        "metrics_path": str(reports_dir / "metrics.json"),
        "run_metadata_path": str(reports_dir / "run_metadata.json"),
        "summary_path": str(reports_dir / "summary.md"),
        "dry_run": is_dry_run,
        "runs_present": sorted(runs_out.keys()),
        "missing_runs": missing_runs,
        "l5_present": l5_table is not None,
        "hypotheses": {hid: hypotheses[hid].get("pass") for hid in ("H1", "H2", "H3", "H4", "H5", "H6")},
        "artifact_checks_ok": all(
            (v.get("failures_10") or {}).get("schema_ok", False)
            and (v.get("canary") or {}).get("schema_ok", False)
            for v in artifact_checks.values()
            if v.get("present")
        ),
        "validation_errors": errors,
    }
    if not args.quiet:
        print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0 if (not errors and not missing_runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
