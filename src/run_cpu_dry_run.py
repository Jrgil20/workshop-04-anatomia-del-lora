#!/usr/bin/env python3
"""Reproducible CPU cold-staging dry-run orchestrator for EXP-04.

Runs audit (real locked 2500/300 data), CPU-safe preflight on tiny model, unit
tests, 2-step tiny-model train+eval for L1-L4, tiny L5 merge logic, and dry-run
aggregation. Writes results/dry_run_report.json with exact commands, exit codes
and observed numbers, clearly marked dry_run.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

SRC_DIR = Path(__file__).resolve().parent
WS = SRC_DIR.parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from exp04_common import now_iso, read_json, workspace_root, write_json  # noqa: E402


def run(cmd: List[str], desc: str, timeout: int = 600) -> Dict[str, Any]:
    cwd = WS
    display = " ".join(shlex.quote(c) for c in cmd)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)
    dur = time.perf_counter() - t0
    rec: Dict[str, Any] = {
        "description": desc,
        "command": display,
        "exit_code": proc.returncode,
        "duration_sec": round(dur, 3),
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
    }
    print(f"[{proc.returncode}] ({dur:.1f}s) {desc}: {display}", flush=True)
    if proc.returncode != 0:
        print(proc.stdout[-2000:], flush=True)
        print(proc.stderr[-2000:], flush=True)
    return rec


def main() -> int:
    py = sys.executable
    steps: List[Dict[str, Any]] = []
    dry_root = WS / "results" / "dry_run"
    outputs = dry_root / "outputs"
    dry_reports = dry_root / "reports"
    tiny_model = dry_root / "tiny_model"
    outputs.mkdir(parents=True, exist_ok=True)
    dry_reports.mkdir(parents=True, exist_ok=True)

    # 1) Real data audit on locked 2,500/300 splits.
    steps.append(run([
        py, "src/01_prepare_and_audit_data.py",
        "--config", "configs/exp04_common.yaml",
        "--tokenizer", ".cache/qwen3-tokenizer",
    ], "Real data permission/hygiene audit on locked data/train.jsonl + data/val.jsonl"))
    audit = read_json(WS / "reports" / "data_audit.json")
    steps[-1]["observed"] = {
        "train_count": audit["dataset"]["train_count"],
        "val_count": audit["dataset"]["val_count"],
        "train_sha256": audit["dataset"]["train_sha256"],
        "val_sha256": audit["dataset"]["val_sha256"],
        "train_val_intersection_count": audit["dedup"]["train_val_intersection_count"],
        "exact_normalized_text_overlap": audit["dedup"]["exact_normalized_text_overlap"],
        "exact_gold_overlap": audit["dedup"]["exact_gold_overlap"],
        "near_duplicate_val_vs_train_pairs": audit["dedup"]["near_duplicate_val_vs_train_pairs"],
        "max_val_train_jaccard": audit["dedup"]["max_val_train_jaccard"],
        "gate1_top3_prefix_pct": audit["gate1_prefix_entropy"]["top3_prefix_pct"],
        "gate2_multi_turn_pct": audit["gate2_pacing"]["multi_turn_pct"],
        "gate2_varied_length_turns_pct": audit["gate2_pacing"]["varied_length_turns_pct"],
        "over_max_seq_length_count": audit["token_lengths"]["train"]["over_max_seq_length_count"] + audit["token_lengths"]["val"]["over_max_seq_length_count"],
        "loss_masking_verified": audit["loss_masking"]["verified"],
        "checks_overall_pass": audit["checks"]["overall_pass"],
    }

    # 2) CPU-safe preflight with tiny randomly initialized Qwen3Config model.
    steps.append(run([
        py, "src/00_preflight_env.py",
        "--config", "configs/exp04_common.yaml",
        "--cpu-safe",
        "--tiny-model-dir", str(tiny_model.relative_to(WS)),
    ], "CPU-safe preflight with tiny random Qwen3Config (no CUDA, no 4B weights)"))
    preflight = read_json(dry_root / "preflight.json")
    steps[-1]["observed"] = {
        "status": preflight["status"],
        "live_mem_available_gb": preflight["live_mem_available_gb"],
        "ram_gate_pass": preflight["ram_gate_pass"],
        "cuda_available": preflight["hardware"].get("cuda_available"),
        "cuda_unavailable_expected": preflight.get("cuda_unavailable_expected"),
        "tiny_model_forward_ok": preflight["gates"].get("tiny_model_forward_ok"),
        "tiny_model_params": preflight["tiny_model_marker"]["params"],
        "bitsandbytes_available": preflight["bitsandbytes"]["available"],
    }

    # 3) Unit tests: loss masking labels=-100, metric parser, invariants, canary, NF4 guard.
    steps.append(run([
        py, "-m", "unittest", "src/test_exp04_common.py", "-v",
    ], "Unit tests (loss masking, metric parser, invariants, canary, NF4 merge guard)"))
    stderr = steps[-1]["stderr_tail"]
    steps[-1]["observed"] = {
        "tests_ok": ("OK" in stderr),
        "ran_line": next((l.strip() for l in stderr.splitlines() if l.strip().startswith("Ran ")), None),
    }

    # 4) Tiny 2-step train + eval + canary for L1-L4.
    for rid in ("L1", "L2", "L3", "L4"):
        train_cmd = [
            py, "src/02_train_lora.py",
            "--common", "configs/exp04_common.yaml",
            "--run", f"configs/runs/{rid}.yaml",
            "--dry-run",
            "--model-path", str(tiny_model.relative_to(WS)),
            "--output-dir", str((outputs / rid).relative_to(WS)),
            "--max-steps", "2",
            "--max-train-samples", "64",
            "--max-val-samples", "12",
        ]
        steps.append(run(train_cmd, f"Tiny CPU 2-step LoRA dry-run training {rid}"))
        tm = read_json(outputs / rid / "train_metrics.json")
        steps[-1]["observed"] = {
            "trainable_params_count": tm["trainable_params_count"],
            "total_params_count": tm["total_params_count"],
            "trainable_params_pct": tm["trainable_params_pct"],
            "adapter_size_mb": tm["adapter_size_mb"],
            "global_step": tm["global_step"],
            "final_eval_loss": tm["final_eval_loss"],
            "min_eval_loss": tm["min_eval_loss"],
            "optimizer_requested": tm["optimizer_requested"],
            "optimizer_used": tm["optimizer_used"],
            "optimizer_fallback_reason": tm["optimizer_fallback_reason"],
            "quantization_requested": tm["quantization"]["requested_4bit"],
            "quantization_applied": tm["quantization"]["applied"],
            "quantization_skipped_reason": tm["quantization"]["skipped_reason"],
            "labels_neg100_assertion_passed": tm["labels_neg100_assertion_passed"],
            "loss_masking_verified": tm["loss_masking"]["verified"],
            "peak_unified_rss_gb": tm["peak_unified_rss_gb"],
            "peak_cuda_allocated_gb": tm["peak_cuda_allocated_gb"],
            "alpha_over_r": tm["lora"]["alpha_over_r"],
            "target_modules_matched": tm["lora"]["target_modules_matched"],
        }
        eval_cmd = [
            py, "src/03_eval_and_canary.py",
            "--common", "configs/exp04_common.yaml",
            "--run_id", rid,
            "--dry-run",
            "--model-path", str(tiny_model.relative_to(WS)),
            "--adapter-dir", str((outputs / rid / "adapter").relative_to(WS)),
            "--output-dir", str((outputs / rid).relative_to(WS)),
            "--limit", "12",
        ]
        steps.append(run(eval_cmd, f"Tiny CPU deterministic eval + 5-prompt canary {rid}"))
        em = read_json(outputs / rid / "eval_metrics.json")
        failures_lines = (outputs / rid / "failures_10.jsonl").read_text(encoding="utf-8").splitlines()
        canary = read_json(outputs / rid / "canary_outputs.json")
        steps[-1]["observed"] = {
            "evaluated_count": em["dataset"]["evaluated_count"],
            "val_exact_match_pct": em["metrics"]["val_exact_match_pct"],
            "val_field_f1_pct": em["metrics"]["val_field_f1_pct"],
            "json_syntax_accuracy_pct": em["metrics"]["json_syntax_accuracy_pct"],
            "total_failures": em["failures"]["total_failures"],
            "failures_10_line_count": len(failures_lines),
            "failures_10_error_types": em["failures"]["error_types_saved"],
            "canary_prompt_count": len(canary["prompts"]),
            "canary_base_count": len(canary["base"]),
            "canary_adapted_count": len(canary["adapted"]),
            "canary_sampling": canary["sampling"],
            "canary_summary": canary["summary"],
            "peak_unified_rss_gb": em["memory"]["peak_unified_rss_gb"],
            "dry_run": em["dry_run"],
        }

    # 5) Tiny L5 merge logic dry-run on L2 adapter.
    steps.append(run([
        py, "src/04_merge_benchmark.py",
        "--common", "configs/exp04_common.yaml",
        "--dry-run",
        "--model-path", str(tiny_model.relative_to(WS)),
        "--adapter_dir", str((outputs / "L2" / "adapter").relative_to(WS)),
        "--output_dir", str((outputs / "L5").relative_to(WS)),
        "--limit", "4",
        "--max-new-tokens", "8",
        "--logit-samples", "2",
    ], "Tiny CPU L5 merge logic test (PeftModel dynamic vs merge_and_unload)"))
    mm = read_json(outputs / "L5" / "merge_metrics.json")
    steps[-1]["observed"] = {
        "dry_run": mm["dry_run"],
        "base_precision": mm["base_precision"],
        "evaluated_count": mm["evaluation"]["evaluated_count"],
        "max_logit_diff_linf": mm["max_logit_diff_linf"],
        "identical_tokens_pct": mm["identical_tokens_pct"],
        "ms_per_tok_dynamic": mm["ms_per_tok_dynamic"],
        "ms_per_tok_merged": mm["ms_per_tok_merged"],
        "tok_per_s_dynamic": mm["tok_per_s_dynamic"],
        "tok_per_s_merged": mm["tok_per_s_merged"],
        "h5_pass": mm["merge_comparison"]["h5_pass"],
        "nf4_safety_passed": mm["quantization"]["nf4_safety_check"]["passed"],
        "nf4_policy": mm["quantization"]["nf4_merge_policy"],
    }

    # 6) Aggregation to results/dry_run/reports (main dry-run report bundle).
    steps.append(run([
        py, "src/05_aggregate_report.py",
        "--workspace", ".",
        "--outputs-dir", "results/dry_run/outputs",
        "--reports-dir", "results/dry_run/reports",
        "--dry-run",
        "--data-audit", "reports/data_audit.json",
    ], "Dry-run aggregation -> results/dry_run/reports/{metrics.json,run_metadata.json,summary.md}"))
    dm = read_json(dry_reports / "metrics.json")
    steps[-1]["observed"] = {
        "dry_run": dm["dry_run"],
        "runs_present": sorted(dm["runs"].keys()),
        "l5_present": dm["l5_merge"] is not None,
        "hypotheses_pass": {hid: dm["hypotheses"][hid].get("pass") for hid in ("H1", "H2", "H3", "H4", "H5", "H6")},
        "missing_runs": dm["missing_runs"],
        "validation_errors": dm["validation_errors"],
        "artifact_checks_ok": all(
            (v.get("failures_10") or {}).get("schema_ok", False)
            and (v.get("canary") or {}).get("schema_ok", False)
            for v in dm["artifact_checks"].values() if v.get("present")
        ),
    }

    # 7) Write dry-run-marked deliverable reports into root reports/ (Spark overwrites in Phase 2).
    steps.append(run([
        py, "src/05_aggregate_report.py",
        "--workspace", ".",
        "--outputs-dir", "results/dry_run/outputs",
        "--reports-dir", "reports",
        "--dry-run",
        "--data-audit", "reports/data_audit.json",
        "--quiet",
    ], "Dry-run aggregation -> root reports/{metrics.json,run_metadata.json,summary.md} (marked dry_run)"))
    steps[-1]["observed"] = {
        "reports_written": [
            "reports/metrics.json", "reports/run_metadata.json", "reports/summary.md",
        ],
        "data_audit_preserved": (WS / "reports" / "data_audit.json").exists(),
        "dry_run_flag_in_reports": read_json(WS / "reports" / "metrics.json").get("dry_run"),
    }

    all_ok = all(s["exit_code"] == 0 for s in steps)
    report = {
        "schema_version": "exp04.dry_run_report/v1",
        "experiment": "exp-04-anatomia-del-lora-rango-capas-y-qlora",
        "dry_run": True,
        "dry_run_note": (
            "CPU cold-staging pipeline validation with a tiny randomly initialized Qwen3Config model "
            "(237,952 params) on 64 train / 12 val subset for 2 optimizer steps. "
            "Validation accuracy/F1 and hypothesis outcomes are NOT real Qwen3-4B results. "
            "The data audit (2500/300 splits, gates, masking) is real for the locked staged dataset."
        ),
        "created_at": now_iso(),
        "python_executable": py,
        "cwd": str(WS),
        "all_commands_exit_zero": all_ok,
        "num_workload_steps": len([s for s in steps if "unittest" not in s["command"]]),
        "steps": steps,
        "summary": {
            "data_audit": steps[0]["observed"],
            "preflight": steps[1]["observed"],
            "unit_tests": steps[2]["observed"],
            "runs": {
                rid: {
                    "train": steps[3 + 2 * i]["observed"],
                    "eval": steps[4 + 2 * i]["observed"],
                } for i, rid in enumerate(("L1", "L2", "L3", "L4"))
            },
            "l5_merge": steps[11]["observed"],
            "aggregation": steps[12]["observed"],
            "root_reports": steps[13]["observed"],
        },
        "artifacts": {
            "data": ["data/train.jsonl", "data/val.jsonl", "data/manifest.json"],
            "reports_real_data_audit": "reports/data_audit.json",
            "reports_dry_run_marked": ["reports/metrics.json", "reports/run_metadata.json", "reports/summary.md"],
            "dry_run_root": "results/dry_run/",
            "dry_run_reports": "results/dry_run/reports/",
            "dry_run_outputs": "results/dry_run/outputs/L1..L4,L5",
            "tiny_model_dir": "results/dry_run/tiny_model/ (gitignored; random-init tiny Qwen3Config)",
        },
    }
    write_json(WS / "results" / "dry_run_report.json", report)
    print(json.dumps({
        "dry_run_report": str(WS / "results" / "dry_run_report.json"),
        "all_commands_exit_zero": all_ok,
        "steps": len(steps),
    }, ensure_ascii=False, indent=2))
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
