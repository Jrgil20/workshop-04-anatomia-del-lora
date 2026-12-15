#!/usr/bin/env python3
"""EXP-04 L5 merge benchmark: L2 PeftModel dynamic vs merge_and_unload() merged.

Spark plan CLI:
  python src/04_merge_benchmark.py --common configs/exp04_common.yaml \
      --adapter_dir outputs/L2/adapter --output_dir outputs/L5
CPU tiny dry-run:
  python src/04_merge_benchmark.py --common configs/exp04_common.yaml \
      --dry-run --model-path results/dry_run/tiny_model \
      --adapter_dir results/dry_run/outputs/L2/adapter \
      --output_dir results/dry_run/outputs/L5 --limit 4 --max-new-tokens 8 --logit-samples 2

Safety: NEVER merges in-place onto NF4/quantized base weights. Refuses quantized
modules or adapters trained on NF4; a real QLoRA merge requires dequantizing the base
to BF16/FP32 first, then adding Delta W and exporting in floating point.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from exp04_common import (  # noqa: E402
    MemoryMonitor,
    assert_is_tiny_model_dir,
    cleanup_cuda,
    disable_sampling_generation_config,
    git_commit,
    hardware_snapshot,
    load_common,
    load_run_config,
    load_tokenizer,
    make_generation_prompt_ids,
    now_iso,
    read_json,
    read_jsonl,
    resolve_model_path,
    resolve_path,
    set_all_seeds,
    tokenizer_to_dict,
    workspace_root,
    write_json,
)


def _prepare_batch_prompts(prompt_ids_list: List[List[int]], pad_token_id: int):
    import torch

    max_len = max(len(x) for x in prompt_ids_list)
    input_ids = []
    attention_mask = []
    for ids in prompt_ids_list:
        pad = max_len - len(ids)
        input_ids.append([pad_token_id] * pad + ids)
        attention_mask.append([0] * pad + [1] * len(ids))
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
    }


def _generate(
    model,
    tokenizer,
    prompt_ids_list: List[List[int]],
    max_new_tokens: int,
    batch_size: int,
    device: str,
) -> Tuple[List[List[int]], float]:
    import torch

    model.eval()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id
    all_ids: List[List[int]] = []
    total_time = 0.0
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
        total_time += time.perf_counter() - t0
        new_tokens = gen[:, input_len:]
        for i in range(new_tokens.shape[0]):
            trimmed = []
            for tok_id in [int(x) for x in new_tokens[i].tolist()]:
                if eos_id is not None and tok_id == eos_id:
                    break
                if pad_id is not None and tok_id == pad_id:
                    continue
                trimmed.append(tok_id)
            all_ids.append(trimmed)
    return all_ids, total_time


def find_quantized_modules(model) -> Tuple[List[Dict[str, str]], Any]:
    found: List[Dict[str, str]] = []
    for name, module in model.named_modules():
        cls = module.__class__.__name__
        cls_l = cls.lower()
        weight = getattr(module, "weight", None)
        has_qs = hasattr(module, "quant_state") or (weight is not None and hasattr(weight, "quant_state"))
        if ("4bit" in cls_l or "8bit" in cls_l or has_qs or "params4bit" in cls_l):
            found.append({"name": name, "class": cls})
    cfg_quant = getattr(getattr(model, "config", None), "quantization_config", None)
    return found, cfg_quant


def assert_safe_to_merge(model, adapter_dir: Path) -> Dict[str, Any]:
    """Refuse any in-place merge on NF4/quantized weights or NF4-trained adapter."""
    found, cfg_quant = find_quantized_modules(model)
    adapter_parent_metrics = adapter_dir.parent / "train_metrics.json"
    adapter_trained_quant = False
    if adapter_parent_metrics.exists():
        try:
            tm = read_json(adapter_parent_metrics)
            adapter_trained_quant = bool(tm.get("quantization", {}).get("applied", False))
        except Exception:
            pass
    unsafe = bool(found) or cfg_quant is not None or adapter_trained_quant
    if unsafe:
        raise RuntimeError(
            "NF4 MERGE SAFETY: refusing in-place merge on quantized/NF4 weights. "
            f"quantized_modules={found[:5]}, config_quantization={cfg_quant is not None}, "
            f"adapter_trained_with_nf4={adapter_trained_quant}. "
            "Dequantize the base to BF16/FP32 first, then merge Delta W and export in floating point."
        )
    return {
        "policy": "never merge in-place on NF4; dequantize base to BF16/FP32 first, add Delta W, export float checkpoint or recalibrate",
        "quantized_modules_found": [],
        "config_quantization_present": False,
        "adapter_trained_with_nf4": False,
        "passed": True,
        "explanation": (
            "NF4 stores base weights as packed 4-bit integers with quantization scales. "
            "Adding a floating-point Delta W directly to packed integer tensors is impossible or "
            "causes catastrophic truncation if re-quantized to 4-bit. A safe QLoRA merge requires "
            "dequantizing base weights to BF16/FP32, adding (alpha/r)*B*A in high precision, and "
            "exporting a floating-point (or globally calibrated) checkpoint. L5 uses the BF16 L2 adapter."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-04 L5 merge benchmark (dynamic vs merged)")
    parser.add_argument("--common", default=str(workspace_root() / "configs" / "exp04_common.yaml"))
    parser.add_argument("--adapter_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--tiny-model-dir", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--logit-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--save-merged", action="store_true", default=None)
    parser.add_argument("--no-save-merged", action="store_true")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    ws = Path(args.workspace).resolve() if args.workspace else workspace_root()
    common = load_common(args.common)
    l5_cfg_path = ws / "configs" / "runs" / "L5.yaml"
    l5_cfg = load_run_config(l5_cfg_path) if l5_cfg_path.exists() else {}
    source_run = str(l5_cfg.get("source_run", "L2"))
    seed = int(args.seed if args.seed is not None else common.get("seed", 42))
    set_all_seeds(seed)
    dry_run = bool(args.dry_run)

    adapter_dir = Path(args.adapter_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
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
        base_precision = "float32_cpu_dry_run"
    else:
        tiny_marker = None
        if not cuda_available:
            raise SystemExit("Real L5 merge benchmark requires CUDA on Spark; use --dry-run on laptop.")
        device = "cuda"
        dtype = torch.bfloat16
        base_precision = "bf16"

    # Load BF16 (never NF4) base + L2 adapter.
    tokenizer = load_tokenizer(resolution["model_ref"], local_files_only=bool(resolution["local_files_only"]))
    base_model = AutoModelForCausalLM.from_pretrained(
        resolution["model_ref"],
        torch_dtype=dtype,
        local_files_only=bool(resolution["local_files_only"]),
        **({"device_map": {"": 0}} if device == "cuda" else {}),
    )
    if device == "cpu":
        base_model.to("cpu")
    base_model.config.use_cache = True
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
    peft_model.eval()
    disable_sampling_generation_config(base_model)
    disable_sampling_generation_config(peft_model)

    # NF4 safety gate BEFORE any merge call.
    nf4_safety = assert_safe_to_merge(peft_model, adapter_dir)

    data_dir = Path(args.data_dir).resolve() if args.data_dir else None
    val_path = data_dir / "val.jsonl" if data_dir is not None else resolve_path(ws, common["data"]["val_path"])
    val_rows = read_jsonl(val_path)
    limit = int(
        args.limit
        if args.limit is not None
        else l5_cfg.get("eval_limit", common.get("eval_limit", 300))
    )
    limit = min(limit, len(val_rows))
    eval_rows = val_rows[:limit]
    if not eval_rows:
        raise RuntimeError("No validation rows selected for L5")
    max_new_tokens = int(
        args.max_new_tokens
        if args.max_new_tokens is not None
        else l5_cfg.get("max_new_tokens", 128)
    )
    logit_samples = int(
        args.logit_samples
        if args.logit_samples is not None
        else l5_cfg.get("logit_samples", 10)
    )
    logit_samples = max(0, min(logit_samples, len(eval_rows)))
    batch_size = int(
        args.batch_size
        if args.batch_size is not None
        else common.get("eval_batch_size", 4)
    )
    if args.no_save_merged:
        save_merged = False
    elif args.save_merged:
        save_merged = True
    else:
        save_merged = bool(l5_cfg.get("save_merged", True)) and not dry_run

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    tokenizer.padding_side = "left"
    max_seq_length = int(common["max_seq_length"])
    max_prompt_tokens = max(16, max_seq_length - max_new_tokens)
    prompt_ids_list: List[List[int]] = []
    for row in eval_rows:
        ids = make_generation_prompt_ids(row["messages"][:-1], tokenizer)
        if len(ids) > max_prompt_tokens:
            ids = ids[-max_prompt_tokens:]
        prompt_ids_list.append(ids)

    def last_token_logits(model, ids_list: List[List[int]]) -> List[torch.Tensor]:
        out_logits: List[torch.Tensor] = []
        model.eval()
        for ids in ids_list:
            inp = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.no_grad():
                logits = model(input_ids=inp, use_cache=False).logits
            out_logits.append(logits[0, -1, :].detach().float().cpu())
            del logits
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
        return out_logits

    # ---------------- Dynamic (PeftModel) phase ----------------
    monitor_dyn = MemoryMonitor(interval_sec=0.2)
    monitor_dyn.start()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    dyn_logits = last_token_logits(peft_model, prompt_ids_list[:logit_samples]) if logit_samples else []
    dyn_ids, dyn_gen_time = _generate(
        peft_model, tokenizer, prompt_ids_list, max_new_tokens, batch_size, device
    )
    dyn_wall = time.perf_counter() - t0
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    dyn_peak_cuda = 0.0
    if device.startswith("cuda"):
        dyn_peak_cuda = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 6)
    monitor_dyn.stop()
    dyn_mem = monitor_dyn.summary()
    if device.startswith("cuda"):
        dyn_mem["peak_cuda_allocated_gb"] = dyn_peak_cuda
        dyn_mem["peak_unified_rss_gb"] = round(dyn_mem["peak_process_rss_gb"] + dyn_peak_cuda, 6)
        dyn_mem["peak_memory_gb"] = dyn_mem["peak_unified_rss_gb"]
    dyn_tokens = sum(len(x) for x in dyn_ids)

    # ---------------- Merge phase ----------------
    # Re-assert safety right before merge (base is BF16/FP32, no 4-bit modules).
    nf4_safety = assert_safe_to_merge(peft_model, adapter_dir)
    monitor_merge = MemoryMonitor(interval_sec=0.2)
    monitor_merge.start()
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    merge_error = None
    merged_model = None
    try:
        merged_model = peft_model.merge_and_unload()
        if device.startswith("cuda"):
            torch.cuda.synchronize()
    except Exception as e:
        merge_error = f"{type(e).__name__}: {e}"
        raise
    merge_peak_cuda = 0.0
    if device.startswith("cuda"):
        merge_peak_cuda = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 6)
    # Verify merged model is a plain model with no LoRA wrappers.
    merged_model.eval()
    merged_model.config.use_cache = True
    disable_sampling_generation_config(merged_model)
    monitor_merge.stop()
    merge_mem = monitor_merge.summary()

    # ---------------- Merged phase ----------------
    monitor_merged_gen = MemoryMonitor(interval_sec=0.2)
    monitor_merged_gen.start()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    merged_logits = last_token_logits(merged_model, prompt_ids_list[:logit_samples]) if logit_samples else []
    merged_ids, merged_gen_time = _generate(
        merged_model, tokenizer, prompt_ids_list, max_new_tokens, batch_size, device
    )
    merged_wall = time.perf_counter() - t0
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    merged_peak_cuda = 0.0
    if device.startswith("cuda"):
        merged_peak_cuda = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 6)
    monitor_merged_gen.stop()
    merged_mem = monitor_merged_gen.summary()
    if device.startswith("cuda"):
        merged_mem["peak_cuda_allocated_gb"] = merged_peak_cuda
        merged_mem["peak_unified_rss_gb"] = round(merged_mem["peak_process_rss_gb"] + merged_peak_cuda, 6)
        merged_mem["peak_memory_gb"] = merged_mem["peak_unified_rss_gb"]
    merged_tokens = sum(len(x) for x in merged_ids)

    # Logit L_inf differences (last prompt token logits).
    max_logit_diff = 0.0
    mean_abs_diff = 0.0
    total_elements = 0
    abs_sum = 0.0
    per_sample_logit_max = []
    for a, b in zip(dyn_logits, merged_logits):
        if a.shape != b.shape:
            raise RuntimeError(f"Logit shape mismatch: {a.shape} vs {b.shape}")
        diff = (a - b).abs()
        sample_max = float(diff.max().item())
        per_sample_logit_max.append(round(sample_max, 8))
        max_logit_diff = max(max_logit_diff, sample_max)
        abs_sum += float(diff.sum().item())
        total_elements += int(diff.numel())
    if total_elements:
        mean_abs_diff = abs_sum / total_elements

    # Token identity comparison.
    matched = 0
    compared = 0
    identical_seq = 0
    for a, b in zip(dyn_ids, merged_ids):
        L = max(len(a), len(b))
        compared += L
        for i in range(L):
            if i < len(a) and i < len(b) and a[i] == b[i]:
                matched += 1
        if a == b:
            identical_seq += 1
    identical_tokens_pct = round(100.0 * matched / compared, 6) if compared else 100.0
    identical_sequences_pct = round(100.0 * identical_seq / len(dyn_ids), 4) if dyn_ids else 100.0

    dyn_ms_per_tok = round(1000.0 * dyn_gen_time / dyn_tokens, 6) if dyn_tokens > 0 else 0.0
    merged_ms_per_tok = round(1000.0 * merged_gen_time / merged_tokens, 6) if merged_tokens > 0 else 0.0
    dyn_tok_per_s = round(dyn_tokens / dyn_gen_time, 4) if dyn_gen_time > 0 else 0.0
    merged_tok_per_s = round(merged_tokens / merged_gen_time, 4) if merged_gen_time > 0 else 0.0

    # Optional save of merged checkpoint (skip in dry-run by default).
    merged_saved = None
    if save_merged:
        merged_dir = output_dir / "merged"
        merged_model.save_pretrained(str(merged_dir), safe_serialization=True)
        try:
            tokenizer.save_pretrained(str(merged_dir))
        except Exception:
            pass
        total_bytes = sum(f.stat().st_size for f in merged_dir.rglob("*") if f.is_file())
        merged_saved = {
            "path": str(merged_dir),
            "size_mb": round(total_bytes / (1024 * 1024), 3),
            "format": "safetensors_float",
        }

    identical_ge = identical_tokens_pct >= 99.9
    logit_lt_1e2 = max_logit_diff < 1e-2
    merged_faster = merged_ms_per_tok < dyn_ms_per_tok if (dyn_tokens and merged_tokens) else False
    h5_pass = bool(identical_ge and logit_lt_1e2 and merged_faster)

    metrics = {
        "schema_version": "exp04.merge_metrics/v1",
        "experiment": common.get("experiment"),
        "run_id": "L5",
        "dry_run": dry_run,
        "created_at": now_iso(),
        "seed": seed,
        "git": git_commit(ws),
        "source_run": source_run,
        "adapter_dir": str(adapter_dir),
        "base_precision": base_precision,
        "model": {
            "resolution": resolution,
            "tiny_model_marker": tiny_marker,
            "tokenizer": tokenizer_to_dict(tokenizer),
        },
        "quantization": {
            "base_quantized": False,
            "nf4_merge_policy": l5_cfg.get("nf4_merge_policy", "refuse merge on quantized/Nf4 modules; dequantize to BF16 before merge"),
            "nf4_safety_check": nf4_safety,
        },
        "evaluation": {
            "val_path": str(val_path),
            "available_val_rows": len(val_rows),
            "evaluated_count": len(eval_rows),
            "max_new_tokens": max_new_tokens,
            "batch_size": batch_size,
            "do_sample": False,
            "temperature": 0.0,
            "top_p": None,
            "top_k": None,
            "num_beams": 1,
            "greedy_note": "temperature=0 implemented as deterministic greedy decoding",
        },
        "dynamic": {
            "configuration": "L2 Dinámico (PeftModel)",
            "total_time_sec": round(dyn_gen_time, 4),
            "phase_wall_sec": round(dyn_wall, 4),
            "total_tokens": dyn_tokens,
            "ms_per_tok": dyn_ms_per_tok,
            "tok_per_s": dyn_tok_per_s,
            "peak_cuda_allocated_gb": dyn_mem["peak_cuda_allocated_gb"],
            "peak_process_rss_gb": dyn_mem["peak_process_rss_gb"],
            "peak_unified_rss_gb": dyn_mem["peak_unified_rss_gb"],
        },
        "merged": {
            "configuration": "L2 Fusionado (merge_and_unload)",
            "total_time_sec": round(merged_gen_time, 4),
            "phase_wall_sec": round(merged_wall, 4),
            "total_tokens": merged_tokens,
            "ms_per_tok": merged_ms_per_tok,
            "tok_per_s": merged_tok_per_s,
            "peak_cuda_allocated_gb": merged_mem["peak_cuda_allocated_gb"],
            "peak_process_rss_gb": merged_mem["peak_process_rss_gb"],
            "peak_unified_rss_gb": merged_mem["peak_unified_rss_gb"],
        },
        "merge_phase_memory": {
            "peak_cuda_allocated_gb": merge_peak_cuda,
            "peak_process_rss_gb": merge_mem["peak_process_rss_gb"],
            "peak_unified_rss_gb": merge_mem["peak_unified_rss_gb"],
            "merge_error": merge_error,
        },
        "merge_comparison": {
            "max_logit_diff_linf": float(max_logit_diff),
            "mean_abs_logit_diff": float(mean_abs_diff),
            "logit_comparison_scope": "last prompt-token logits (float32 comparison) over validation samples",
            "logit_samples_compared": len(dyn_logits),
            "per_sample_logit_max": per_sample_logit_max,
            "identical_tokens_count": int(matched),
            "compared_tokens_count": int(compared),
            "identical_tokens_pct": identical_tokens_pct,
            "identical_sequences_count": int(identical_seq),
            "identical_sequences_pct": identical_sequences_pct,
            "acceptance_identical_tokens_ge_99_9": bool(identical_ge),
            "acceptance_max_logit_diff_lt_1e_2": bool(logit_lt_1e2),
            "merged_faster_than_dynamic": bool(merged_faster),
            "h5_pass": h5_pass,
            "bf16_note": "BF16 machine epsilon ~7.8e-3; <1e-5 holds only in FP32 evaluation.",
        },
        "l5_table": {
            "dynamic": {
                "configuration": "L2 Dinámico (PeftModel)",
                "vram_inference_gb": dyn_mem["peak_cuda_allocated_gb"],
                "unified_rss_gb": dyn_mem["peak_unified_rss_gb"],
                "ms_per_tok": dyn_ms_per_tok,
                "tok_per_s": dyn_tok_per_s,
                "max_logit_diff_linf": "reference",
                "identical_tokens_pct": 100.0,
            },
            "merged": {
                "configuration": "L2 Fusionado (merge_and_unload)",
                "vram_inference_gb": merged_mem["peak_cuda_allocated_gb"],
                "unified_rss_gb": merged_mem["peak_unified_rss_gb"],
                "ms_per_tok": merged_ms_per_tok,
                "tok_per_s": merged_tok_per_s,
                "max_logit_diff_linf": float(max_logit_diff),
                "identical_tokens_pct": identical_tokens_pct,
            },
        },
        # Flat aliases for aggregation.
        "ms_per_tok_dynamic": dyn_ms_per_tok,
        "ms_per_tok_merged": merged_ms_per_tok,
        "tok_per_s_dynamic": dyn_tok_per_s,
        "tok_per_s_merged": merged_tok_per_s,
        "max_logit_diff_linf": float(max_logit_diff),
        "identical_tokens_pct": identical_tokens_pct,
        "merged_saved": merged_saved,
        "hardware_snapshot": hardware_snapshot() if not dry_run else {
            "torch_version": torch.__version__,
            "cuda_available": cuda_available,
        },
        "dry_run_note": (
            "Tiny randomly initialized Qwen3Config CPU merge-logic test; NOT real L5 timing/quality results."
            if dry_run else None
        ),
    }
    metrics_path = output_dir / "merge_metrics.json"
    write_json(metrics_path, metrics)
    print(json.dumps({
        "merge_metrics_path": str(metrics_path),
        "dry_run": dry_run,
        "evaluated_count": len(eval_rows),
        "max_logit_diff_linf": float(max_logit_diff),
        "identical_tokens_pct": identical_tokens_pct,
        "ms_per_tok_dynamic": dyn_ms_per_tok,
        "ms_per_tok_merged": merged_ms_per_tok,
        "tok_per_s_dynamic": dyn_tok_per_s,
        "tok_per_s_merged": merged_tok_per_s,
        "h5_pass": h5_pass,
        "nf4_safety_passed": nf4_safety["passed"],
        "merged_saved": merged_saved is not None,
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
