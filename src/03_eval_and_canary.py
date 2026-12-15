#!/usr/bin/env python3
"""EXP-04 deterministic evaluation on val.jsonl + fixed 5-prompt canary suite.

Spark plan CLI:
  python src/03_eval_and_canary.py --common configs/exp04_common.yaml --run_id L1
CPU tiny dry-run:
  python src/03_eval_and_canary.py --common configs/exp04_common.yaml --run_id L2 \
      --dry-run --model-path results/dry_run/tiny_model \
      --adapter-dir results/dry_run/outputs/L2/adapter \
      --output-dir results/dry_run/outputs/L2 --limit 12

Outputs (in --output-dir):
  failures_10.jsonl  (exactly 10 real validation failures)
  canary_outputs.json (5 fixed prompts, base + adapted, temp=0)
  eval_metrics.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from exp04_common import (  # noqa: E402
    MemoryMonitor,
    analyze_repetition,
    assert_is_tiny_model_dir,
    cleanup_cuda,
    disable_sampling_generation_config,
    evaluate_json_prediction,
    git_commit,
    hardware_snapshot,
    load_common,
    load_run_config,
    load_tokenizer,
    make_generation_prompt_ids,
    now_iso,
    read_jsonl,
    render_prompt,
    resolve_model_path,
    resolve_path,
    set_all_seeds,
    tokenizer_to_dict,
    workspace_root,
    write_json,
    write_jsonl,
)


def _resolve_run_cfg(ws: Path, common: Dict[str, Any], run_id: str) -> Dict[str, Any]:
    cand = ws / "configs" / "runs" / f"{run_id}.yaml"
    if cand.exists():
        return load_run_config(cand)
    return {"run_id": run_id}


def _prepare_batch_prompts(prompt_ids_list: List[List[int]], pad_token_id: int):
    import torch

    max_len = max(len(x) for x in prompt_ids_list)
    input_ids = []
    attention_mask = []
    for ids in prompt_ids_list:
        pad = max_len - len(ids)
        # Left padding for decoder-only batched generation.
        input_ids.append([pad_token_id] * pad + ids)
        attention_mask.append([0] * pad + [1] * len(ids))
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def _generate_batch(
    model,
    tokenizer,
    prompt_ids_list: List[List[int]],
    max_new_tokens: int,
    batch_size: int,
    device: str,
) -> Tuple[List[str], List[List[int]], float]:
    """Greedy deterministic generation (temperature=0 / do_sample=False)."""
    import torch

    model.eval()
    outputs_text: List[str] = []
    outputs_ids: List[List[int]] = []
    total_time = 0.0
    total_gen_tokens = 0
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    for start in range(0, len(prompt_ids_list), max(1, batch_size)):
        chunk = prompt_ids_list[start:start + batch_size]
        batch = _prepare_batch_prompts(chunk, pad_id)
        input_len = batch["input_ids"].shape[1]
        batch = {k: v.to(device) for k, v in batch.items()}
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            gen = model.generate(
                **batch,
                do_sample=False,
                num_beams=1,
                max_new_tokens=max_new_tokens,
                pad_token_id=pad_id,
                eos_token_id=eos_id,
            )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        total_time += (t1 - t0)
        new_tokens = gen[:, input_len:]
        for i in range(new_tokens.shape[0]):
            ids = [int(x) for x in new_tokens[i].tolist()]
            # Trim at first EOS (keep tokens before EOS) for analysis.
            trimmed = []
            for tok_id in ids:
                if eos_id is not None and tok_id == eos_id:
                    break
                if pad_id is not None and tok_id == pad_id:
                    continue
                trimmed.append(tok_id)
            total_gen_tokens += len(trimmed)
            text = tokenizer.decode(trimmed, skip_special_tokens=True).strip()
            text = text.replace("<|im_end|>", "").strip()
            outputs_text.append(text)
            outputs_ids.append(trimmed)
    return outputs_text, outputs_ids, total_time


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-04 eval + 5-prompt canary")
    parser.add_argument("--common", default=str(workspace_root() / "configs" / "exp04_common.yaml"))
    parser.add_argument("--run_id", required=True)
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--adapter-dir", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--tiny-model-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--canary-max-new-tokens", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    ws = Path(args.workspace).resolve() if args.workspace else workspace_root()
    common = load_common(args.common)
    run_cfg = _resolve_run_cfg(ws, common, args.run_id)
    seed = int(args.seed if args.seed is not None else common.get("seed", 42))
    set_all_seeds(seed)
    dry_run = bool(args.dry_run)

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else resolve_path(ws, common.get("outputs_dir", "outputs")) / args.run_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir = (
        Path(args.adapter_dir).resolve()
        if args.adapter_dir
        else output_dir / "adapter"
    )
    if not adapter_dir.exists():
        raise SystemExit(f"Adapter directory not found: {adapter_dir}")

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    cuda_available = bool(torch.cuda.is_available())
    model_override = args.tiny_model_dir or args.model_path
    if dry_run and not model_override:
        model_override = str(ws / "results" / "dry_run" / "tiny_model")
    resolution = resolve_model_path(common, override=model_override, workspace=ws)
    if dry_run:
        tiny_marker = assert_is_tiny_model_dir(resolution["model_ref"])
        device = "cpu"
        dtype = torch.float32
    else:
        tiny_marker = None
        if not cuda_available:
            raise SystemExit("Real evaluation requires CUDA on Spark; use --dry-run on laptop.")
        device = "cuda"
        dtype = torch.bfloat16

    monitor = MemoryMonitor(interval_sec=0.25)
    monitor.start()
    try:
        tokenizer = load_tokenizer(resolution["model_ref"], local_files_only=bool(resolution["local_files_only"]))
        if dry_run:
            base_model = AutoModelForCausalLM.from_pretrained(
                resolution["model_ref"], local_files_only=True, torch_dtype=dtype
            )
            base_model.to(device)
            quantization_applied = False
            quant_skipped = "cpu_dry_run" if bool(run_cfg.get("quant_4bit", False)) else None
        else:
            quant = bool(run_cfg.get("quant_4bit", False))
            if quant:
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=str(run_cfg.get("bnb_4bit_quant_type", "nf4")),
                    bnb_4bit_use_double_quant=bool(run_cfg.get("bnb_4bit_use_double_quant", True)),
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                base_model = AutoModelForCausalLM.from_pretrained(
                    resolution["model_ref"],
                    quantization_config=bnb_config,
                    device_map={"": 0},
                    torch_dtype=dtype,
                    local_files_only=bool(resolution["local_files_only"]),
                )
                quantization_applied = True
                quant_skipped = None
            else:
                base_model = AutoModelForCausalLM.from_pretrained(
                    resolution["model_ref"],
                    device_map={"": 0},
                    torch_dtype=dtype,
                    local_files_only=bool(resolution["local_files_only"]),
                )
                quantization_applied = False
                quant_skipped = None
        base_model.config.use_cache = True
        model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        model.eval()
        try:
            model.config.use_cache = True
        except Exception:
            pass
        disable_sampling_generation_config(base_model)
        disable_sampling_generation_config(model)

        data_dir = Path(args.data_dir).resolve() if args.data_dir else None
        if data_dir is not None:
            val_path = data_dir / "val.jsonl"
        else:
            val_path = resolve_path(ws, common["data"]["val_path"])
        val_rows = read_jsonl(val_path)
        limit = int(args.limit if args.limit is not None else common.get("eval_limit", 300))
        limit = min(limit, len(val_rows))
        eval_rows = val_rows[:limit]
        if len(eval_rows) < 10:
            raise RuntimeError("Need at least 10 validation rows to extract 10 real failures")
        max_new_tokens = int(
            args.max_new_tokens
            if args.max_new_tokens is not None
            else common.get("eval_max_new_tokens", 160)
        )
        batch_size = int(
            args.batch_size
            if args.batch_size is not None
            else common.get("eval_batch_size", 4)
        )
        max_seq_length = int(common["max_seq_length"])
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        tokenizer.padding_side = "left"

        prompt_ids_list: List[List[int]] = []
        prompts_text: List[str] = []
        for row in eval_rows:
            messages = row["messages"]
            if messages[-1]["role"] != "assistant":
                raise ValueError(f"Row {row['id']} does not end with assistant message")
            prompt_messages = messages[:-1]
            p_text = render_prompt(prompt_messages)
            prompts_text.append(p_text)
            ids = make_generation_prompt_ids(prompt_messages, tokenizer)
            # Guard context length: keep prompt within model/generation budget.
            max_prompt_tokens = max(16, max_seq_length - max_new_tokens)
            if len(ids) > max_prompt_tokens:
                ids = ids[-max_prompt_tokens:]
            prompt_ids_list.append(ids)

        t_eval_start = time.perf_counter()
        predictions, pred_token_ids, gen_time = _generate_batch(
            model,
            tokenizer,
            prompt_ids_list,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            device=device,
        )
        eval_wall_sec = time.perf_counter() - t_eval_start

        # Score every prediction using JSON task metric parser.
        per_sample: List[Dict[str, Any]] = []
        failures: List[Dict[str, Any]] = []
        error_counts: Counter = Counter()
        family_stats: Dict[str, Dict[str, Any]] = {}
        for row, prompt_text, pred, pred_ids in zip(eval_rows, prompts_text, predictions, pred_token_ids):
            gold = row["messages"][-1]["content"]
            res = evaluate_json_prediction(gold, pred)
            error_counts[res["error_type"]] += 1
            fam = row.get("task_family", "unknown")
            fs = family_stats.setdefault(fam, {"count": 0, "exact_match": 0, "f1_sum": 0.0})
            fs["count"] += 1
            fs["exact_match"] += int(res["exact_match"])
            fs["f1_sum"] += float(res["field_f1"])
            rec = {
                "id": row["id"],
                "task_family": fam,
                "multi_turn": bool(row.get("multi_turn")),
                "gold": gold,
                "prediction": pred,
                "exact_match": res["exact_match"],
                "json_syntax_valid": res["json_syntax_valid"],
                "field_f1": res["field_f1"],
                "error_type": res["error_type"],
                "generated_tokens": len(pred_ids),
            }
            per_sample.append(rec)
            if not res["exact_match"]:
                failures.append({
                    "id": row["id"],
                    "prompt": prompt_text,
                    "gold": gold,
                    "prediction": pred,
                    "error_type": res["error_type"],
                    "task_family": fam,
                    "multi_turn": bool(row.get("multi_turn")),
                    "field_f1": res["field_f1"],
                    "json_syntax_valid": res["json_syntax_valid"],
                })

        if len(failures) < 10:
            raise RuntimeError(
                f"Only {len(failures)} real validation failures found on {len(eval_rows)} samples; "
                "requirement is exactly 10 real failures per run (refusing to fabricate)."
            )
        failures_10 = failures[:10]
        failures_path = output_dir / "failures_10.jsonl"
        write_jsonl(failures_path, failures_10)
        # Verify exactly 10 lines written.
        line_count = sum(1 for _ in open(failures_path, "r", encoding="utf-8"))
        if line_count != 10:
            raise AssertionError(f"failures_10.jsonl has {line_count} lines, expected 10")

        n_eval = len(eval_rows)
        exact_count = sum(1 for r in per_sample if r["exact_match"])
        syntax_count = sum(1 for r in per_sample if r["json_syntax_valid"])
        mean_f1 = sum(r["field_f1"] for r in per_sample) / n_eval
        exact_pct = round(100.0 * exact_count / n_eval, 4)
        f1_pct = round(100.0 * mean_f1, 4)
        syntax_pct = round(100.0 * syntax_count / n_eval, 4)

        # ---- Fixed 5-prompt canary suite at temp=0 on Base + Adapted ----
        canary_prompts = common.get("canary_prompts", [])
        if len(canary_prompts) != 5:
            raise ValueError(f"Expected exactly 5 canary prompts, got {len(canary_prompts)}")
        canary_max_new = int(
            args.canary_max_new_tokens
            if args.canary_max_new_tokens is not None
            else common.get("canary_max_new_tokens", 64)
        )
        canary_prompt_ids: List[List[int]] = []
        for cp in canary_prompts:
            msgs = [{"role": "user", "content": cp["prompt"]}]
            canary_prompt_ids.append(make_generation_prompt_ids(msgs, tokenizer))

        # Base outputs via disabled adapter.
        try:
            with model.disable_adapter():
                base_outputs_text, base_ids, base_time = _generate_batch(
                    model, tokenizer, canary_prompt_ids,
                    max_new_tokens=canary_max_new, batch_size=batch_size, device=device,
                )
        except Exception:
            # Fallback (should not occur for PeftModel): temporarily detach adapter.
            base_outputs_text, base_ids, base_time = _generate_batch(
                base_model, tokenizer, canary_prompt_ids,
                max_new_tokens=canary_max_new, batch_size=batch_size, device=device,
            )
        adapted_outputs_text, adapted_ids, adapted_time = _generate_batch(
            model, tokenizer, canary_prompt_ids,
            max_new_tokens=canary_max_new, batch_size=batch_size, device=device,
        )

        def make_canary_entries(outputs_text, outputs_ids):
            entries = []
            for cp, text, ids in zip(canary_prompts, outputs_text, outputs_ids):
                rep = analyze_repetition(ids, text)
                entries.append({
                    "id": cp["id"],
                    "prompt": cp["prompt"],
                    "output": text,
                    **rep,
                })
            return entries

        canary_base = make_canary_entries(base_outputs_text, base_ids)
        canary_adapted = make_canary_entries(adapted_outputs_text, adapted_ids)
        canary_doc = {
            "schema_version": "exp04.canary_outputs/v1",
            "experiment": common.get("experiment"),
            "run_id": args.run_id,
            "dry_run": dry_run,
            "created_at": now_iso(),
            "model": {
                "resolution": resolution,
                "adapter_dir": str(adapter_dir),
                "tiny_model_marker": tiny_marker,
                "quantization_applied": quantization_applied,
            },
            "sampling": {
                "do_sample": False,
                "temperature": 0.0,
                "top_p": None,
                "top_k": None,
                "num_beams": 1,
                "max_new_tokens": canary_max_new,
                "note": "temperature=0 means greedy decoding (do_sample=False; top_p/top_k disabled)",
            },
            "prompts": canary_prompts,
            "base": canary_base,
            "adapted": canary_adapted,
            "summary": {
                "base_loop_detected_count": sum(1 for e in canary_base if e["loop_detected"]),
                "adapted_loop_detected_count": sum(1 for e in canary_adapted if e["loop_detected"]),
                "base_generated_tokens": sum(e["generated_tokens"] for e in canary_base),
                "adapted_generated_tokens": sum(e["generated_tokens"] for e in canary_adapted),
                "base_generation_sec": round(base_time, 4),
                "adapted_generation_sec": round(adapted_time, 4),
            },
        }
        canary_path = output_dir / "canary_outputs.json"
        write_json(canary_path, canary_doc)

        monitor.stop()
        mem_summary = monitor.summary()
        family_summary = {}
        for fam, fs in sorted(family_stats.items()):
            family_summary[fam] = {
                "count": fs["count"],
                "exact_match_pct": round(100.0 * fs["exact_match"] / fs["count"], 4),
                "field_f1_pct": round(100.0 * fs["f1_sum"] / fs["count"], 4),
            }
        total_gen_tokens = sum(len(x) for x in pred_token_ids)
        eval_metrics = {
            "schema_version": "exp04.eval_metrics/v1",
            "experiment": common.get("experiment"),
            "run_id": args.run_id,
            "dry_run": dry_run,
            "created_at": now_iso(),
            "seed": seed,
            "git": git_commit(ws),
            "model": {
                "resolution": resolution,
                "adapter_dir": str(adapter_dir),
                "tiny_model_marker": tiny_marker,
                "quantization_applied": quantization_applied,
                "quantization_skipped_reason": quant_skipped,
            },
            "tokenizer": tokenizer_to_dict(tokenizer),
            "dataset": {
                "val_path": str(val_path),
                "available_val_rows": len(val_rows),
                "evaluated_count": n_eval,
                "limit_requested": limit,
            },
            "generation": {
                "do_sample": False,
                "temperature": 0.0,
                "top_p": None,
                "top_k": None,
                "num_beams": 1,
                "max_new_tokens": max_new_tokens,
                "batch_size": batch_size,
                "greedy_note": "temperature=0 implemented as deterministic greedy decoding",
            },
            "metrics": {
                "val_metric_name": "exact_match",
                "val_metric_pct": exact_pct,
                "val_exact_match_pct": exact_pct,
                "val_exact_match_or_f1": f1_pct,
                "val_field_f1_pct": f1_pct,
                "json_syntax_accuracy_pct": syntax_pct,
                "exact_match_count": exact_count,
                "json_syntax_valid_count": syntax_count,
                "evaluated_count": n_eval,
                "error_type_counts": dict(sorted(error_counts.items())),
                "by_task_family": family_summary,
            },
            "failures": {
                "total_failures": len(failures),
                "saved_count": 10,
                "failures_path": str(failures_path),
                "failures_10_ids": [f["id"] for f in failures_10],
                "error_types_saved": dict(Counter(f["error_type"] for f in failures_10)),
            },
            "canary": {
                "path": str(canary_path),
                "prompt_count": 5,
                "summary": canary_doc["summary"],
            },
            "timing": {
                "eval_wall_sec": round(eval_wall_sec, 4),
                "generated_tokens": total_gen_tokens,
                "tokens_per_sec": round(total_gen_tokens / eval_wall_sec, 4) if eval_wall_sec > 0 else 0.0,
                "ms_per_sample": round(1000.0 * eval_wall_sec / n_eval, 4),
            },
            "memory": mem_summary,
            "dry_run_note": (
                "Tiny randomly initialized Qwen3Config CPU pipeline test; NOT real model quality results."
                if dry_run else None
            ),
        }
        eval_metrics_path = output_dir / "eval_metrics.json"
        write_json(eval_metrics_path, eval_metrics)
        print(json.dumps({
            "run_id": args.run_id,
            "dry_run": dry_run,
            "eval_metrics_path": str(eval_metrics_path),
            "failures_path": str(failures_path),
            "failures_saved": 10,
            "canary_path": str(canary_path),
            "evaluated_count": n_eval,
            "val_exact_match_pct": exact_pct,
            "val_field_f1_pct": f1_pct,
            "json_syntax_accuracy_pct": syntax_pct,
            "total_failures": len(failures),
            "peak_unified_rss_gb": mem_summary["peak_unified_rss_gb"],
        }, ensure_ascii=False, indent=2))
        return 0
    finally:
        try:
            monitor.stop()
        except Exception:
            pass
        cleanup_cuda()


if __name__ == "__main__":
    raise SystemExit(main())
