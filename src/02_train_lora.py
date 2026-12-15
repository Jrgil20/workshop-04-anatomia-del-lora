#!/usr/bin/env python3
"""EXP-04 unified LoRA/QLoRA trainer for L1-L4.

Spark plan CLI:
  python src/02_train_lora.py --common configs/exp04_common.yaml --run configs/runs/L2.yaml
CPU tiny dry-run:
  python src/02_train_lora.py --common configs/exp04_common.yaml --run configs/runs/L2.yaml \
      --dry-run --model-path results/dry_run/tiny_model --output-dir results/dry_run/outputs/L2 \
      --max-steps 2 --max-train-samples 64 --max-val-samples 12

Features: frozen invariants asserted, prompt loss masking (labels=-100 on system+user),
eval_loss every 20 steps, peak CUDA allocated + psutil unified RSS telemetry, L4 QLoRA
NF4 with paged_adamw_8bit default and adamw_torch fallback recorded.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from exp04_common import (  # noqa: E402
    MemoryMonitor,
    adapter_size_mb,
    assert_is_tiny_model_dir,
    assert_training_invariants,
    cleanup_cuda,
    count_parameters,
    encode_messages_with_masking,
    git_commit,
    hardware_snapshot,
    load_common,
    load_run_config,
    load_tokenizer,
    now_iso,
    read_jsonl,
    resolve_model_path,
    resolve_path,
    set_all_seeds,
    tokenizer_to_dict,
    workspace_root,
    write_json,
)


class ChatMLDataset:
    """Torch dataset producing masked causal-LM token sequences."""

    def __init__(self, rows: List[Dict[str, Any]], tokenizer, max_seq_length: int):
        import torch

        self.items: List[Dict[str, List[int]]] = []
        self.masking_checks: List[Dict[str, Any]] = []
        self.all_verified = True
        self.all_system_user_masked = True
        for row in rows:
            enc = encode_messages_with_masking(row["messages"], tokenizer, max_seq_length=max_seq_length)
            if not enc["verified"] or not enc["system_user_all_masked"]:
                self.all_verified = False
                self.all_system_user_masked = False
            self.items.append({
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": enc["labels"],
            })
            if len(self.masking_checks) < 5:
                self.masking_checks.append({
                    "id": row["id"],
                    "multi_turn": bool(row.get("multi_turn")),
                    "full_token_length": enc["full_token_length"],
                    "truncated": enc["truncated"],
                    "labeled_tokens": enc["labeled_tokens"],
                    "masked_tokens": enc["masked_tokens"],
                    "system_user_all_masked": enc["system_user_all_masked"],
                    "verified": enc["verified"],
                })
        # Hard assertion: loss masking labels=-100 on every system/user token.
        if not self.all_verified or not self.all_system_user_masked:
            raise AssertionError("Loss masking assertion failed: system/user labels not all -100")

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return self.items[idx]


class CausalLMCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = int(pad_token_id)

    def __call__(self, features: List[Dict[str, List[int]]]) -> Dict[str, Any]:
        import torch

        max_len = max(len(f["input_ids"]) for f in features)
        batch_input_ids = []
        batch_attention = []
        batch_labels = []
        for f in features:
            pad = max_len - len(f["input_ids"])
            batch_input_ids.append(f["input_ids"] + [self.pad_token_id] * pad)
            batch_attention.append(f["attention_mask"] + [0] * pad)
            batch_labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


def _disable_quantized_modules_check_for_merge(model) -> None:  # pragma: no cover
    # Placeholder kept for symmetry with 04_merge_benchmark. Training never merges.
    pass


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-04 unified LoRA/QLoRA trainer (L1-L4)")
    parser.add_argument("--common", default=str(workspace_root() / "configs" / "exp04_common.yaml"))
    parser.add_argument("--run", required=True, help="Run YAML path (L1-L4)")
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--model-path", default=None, help="Explicit model dir/HF id override")
    parser.add_argument("--tiny-model-dir", default=None, help="Alias for tiny model dir (dry-run)")
    parser.add_argument("--dry-run", action="store_true", help="CPU tiny-model 2-step pipeline test")
    parser.add_argument("--max-steps", type=int, default=None, help="Dry-run/test early stop after N optimizer steps")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--optimizer", default=None, help="Optimizer override (e.g. adamw_torch fallback for L4)")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    ws = Path(args.workspace).resolve() if args.workspace else workspace_root()
    common = load_common(args.common)
    run_cfg = load_run_config(args.run)
    run_id = str(run_cfg["run_id"])
    seed = int(args.seed if args.seed is not None else common.get("seed", 42))
    set_all_seeds(seed)

    # Assert all frozen invariants BEFORE touching the model or optimizer.
    invariants = assert_training_invariants(common, run_cfg)

    output_dir = (
        Path(args.output_dir).resolve()
        if args.output_dir
        else resolve_path(ws, common.get("outputs_dir", "outputs")) / run_id
    )
    adapter_dir = output_dir / "adapter"
    output_dir.mkdir(parents=True, exist_ok=True)
    adapter_dir.mkdir(parents=True, exist_ok=True)

    import torch
    from peft import LoraConfig, TaskType, get_peft_model

    cuda_available = bool(torch.cuda.is_available())
    dry_run = bool(args.dry_run)
    model_override = args.tiny_model_dir or args.model_path
    resolution = resolve_model_path(common, override=model_override, workspace=ws)
    if dry_run:
        tiny_marker = assert_is_tiny_model_dir(resolution["model_ref"])
        if cuda_available:
            # Still force CPU for tiny dry-run determinism/safety.
            device = "cpu"
        else:
            device = "cpu"
    else:
        tiny_marker = None
        if not cuda_available:
            raise SystemExit(
                "Real training requires CUDA. On the laptop use --dry-run with a tiny model; "
                "on Spark CUDA must be available."
            )
        device = "cuda"

    # Optimizer selection + recorded fallback (L4 paged_adamw_8bit default -> adamw_torch).
    optimizer_requested = (
        args.optimizer
        or run_cfg.get("optimizer")
        or common.get("optimizer_bf16", "adamw_torch")
    )
    optimizer_used = optimizer_requested
    optimizer_fallback_reason = None
    has_bnb = False
    try:
        import bitsandbytes as bnb  # noqa: F401
        has_bnb = True
    except Exception:
        has_bnb = False
    if optimizer_requested == "paged_adamw_8bit":
        if dry_run or not cuda_available or not has_bnb:
            optimizer_used = (
                run_cfg.get("optimizer_fallback")
                or common.get("optimizer_qlora_fallback", "adamw_torch")
            )
            optimizer_fallback_reason = (
                "paged_adamw_8bit requires CUDA + bitsandbytes; "
                f"dry_run={dry_run}, cuda={cuda_available}, bitsandbytes={has_bnb}"
            )

    monitor = MemoryMonitor(interval_sec=0.2)
    monitor.start()
    t_load_start = time.perf_counter()
    quantization_requested = bool(run_cfg.get("quant_4bit", False))
    quantization_applied = False
    quantization_skipped_reason = None
    model = None
    lora_model = None
    try:
        tokenizer = load_tokenizer(resolution["model_ref"], local_files_only=bool(resolution["local_files_only"]))
        if dry_run:
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                resolution["model_ref"],
                local_files_only=True,
                torch_dtype=torch.float32,
            )
            model.to("cpu")
            if quantization_requested:
                quantization_skipped_reason = "cpu_dry_run: tiny model loaded in float32; NF4 bitsandbytes unavailable/skipped"
        else:
            from transformers import AutoModelForCausalLM
            dtype = torch.bfloat16
            if quantization_requested:
                if not has_bnb:
                    raise RuntimeError(
                        "L4 requires bitsandbytes NF4 kernels; run 00_preflight_env.py / install bitsandbytes."
                    )
                from transformers import BitsAndBytesConfig
                from peft import prepare_model_for_kbit_training

                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type=str(run_cfg.get("bnb_4bit_quant_type", "nf4")),
                    bnb_4bit_use_double_quant=bool(run_cfg.get("bnb_4bit_use_double_quant", True)),
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                model = AutoModelForCausalLM.from_pretrained(
                    resolution["model_ref"],
                    quantization_config=bnb_config,
                    device_map={"": 0},
                    torch_dtype=dtype,
                    local_files_only=bool(resolution["local_files_only"]),
                )
                model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
                quantization_applied = True
            else:
                model = AutoModelForCausalLM.from_pretrained(
                    resolution["model_ref"],
                    torch_dtype=dtype,
                    device_map={"": 0},
                    local_files_only=bool(resolution["local_files_only"]),
                )
                if bool(common.get("gradient_checkpointing", True)):
                    model.gradient_checkpointing_enable()
                if hasattr(model, "enable_input_require_grads"):
                    model.enable_input_require_grads()
            if hasattr(model, "config"):
                model.config.use_cache = False

        # LoRA adapter (alpha/r already asserted == 2.0).
        lora_config = LoraConfig(
            r=int(run_cfg["r"]),
            lora_alpha=int(run_cfg["lora_alpha"]),
            target_modules=list(run_cfg["target_modules"]),
            lora_dropout=float(run_cfg["lora_dropout"]),
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        lora_model = get_peft_model(model, lora_config)
        if dry_run:
            lora_model.to("cpu")
        if bool(common.get("gradient_checkpointing", True)):
            try:
                lora_model.gradient_checkpointing_enable()
            except Exception:
                pass
            if hasattr(lora_model, "enable_input_require_grads"):
                lora_model.enable_input_require_grads()
        if hasattr(lora_model, "config"):
            lora_model.config.use_cache = False
        try:
            base = lora_model.get_base_model()
            if hasattr(base, "config"):
                base.config.use_cache = False
        except Exception:
            pass
        # Capture print_trainable_parameters output in logs.
        print_trainable = ""
        try:
            import io
            from contextlib import redirect_stdout
            buf = io.StringIO()
            with redirect_stdout(buf):
                lora_model.print_trainable_parameters()
            print_trainable = buf.getvalue().strip()
        except Exception:
            pass
        param_info = count_parameters(lora_model)
        lora_module_names = [
            name for name, module in lora_model.named_modules()
            if "lora_A" in name or "lora_B" in name
        ]
        load_seconds = time.perf_counter() - t_load_start

        # Data loading.
        data_cfg = common["data"]
        train_path = resolve_path(ws, data_cfg["train_path"])
        val_path = resolve_path(ws, data_cfg["val_path"])
        train_rows = read_jsonl(train_path)
        val_rows = read_jsonl(val_path)
        if args.max_train_samples is not None:
            train_rows = train_rows[: int(args.max_train_samples)]
        if args.max_val_samples is not None:
            val_rows = val_rows[: int(args.max_val_samples)]
        max_seq_length = int(common["max_seq_length"])
        train_ds = ChatMLDataset(train_rows, tokenizer, max_seq_length=max_seq_length)
        eval_ds = ChatMLDataset(val_rows, tokenizer, max_seq_length=max_seq_length)
        collator = CausalLMCollator(tokenizer.pad_token_id)

        # Optional RNG shuffle determinism handled by Trainer seed/data_seed.
        from transformers import Trainer, TrainingArguments, set_seed as hf_set_seed
        hf_set_seed(seed)

        sig_params = set(inspect.signature(TrainingArguments.__init__).parameters.keys())
        eval_strategy_key = "eval_strategy" if "eval_strategy" in sig_params else "evaluation_strategy"
        use_cpu = bool(dry_run and "use_cpu" in sig_params)
        logging_steps = 1 if (dry_run and args.max_steps) else int(common.get("logging_steps", 5))
        ta_kwargs: Dict[str, Any] = {
            "output_dir": str(output_dir / "trainer_tmp"),
            "overwrite_output_dir": True,
            "learning_rate": float(common["learning_rate"]),
            "num_train_epochs": float(common["num_train_epochs"]),
            "per_device_train_batch_size": int(common["per_device_train_batch_size"]),
            "per_device_eval_batch_size": int(common["per_device_eval_batch_size"]),
            "gradient_accumulation_steps": int(common["gradient_accumulation_steps"]),
            "warmup_ratio": float(common["warmup_ratio"]),
            "lr_scheduler_type": str(common.get("lr_scheduler_type", "cosine")),
            "weight_decay": float(common.get("weight_decay", 0.0)),
            "max_grad_norm": float(common.get("max_grad_norm", 1.0)),
            "logging_steps": logging_steps,
            "logging_first_step": True,
            eval_strategy_key: "steps",
            "eval_steps": int(common["eval_steps"]),
            "save_strategy": "no",
            "report_to": [],
            "seed": seed,
            "data_seed": seed,
            "bf16": bool((not dry_run) and cuda_available),
            "fp16": False,
            "gradient_checkpointing": bool(common.get("gradient_checkpointing", True)),
            "optim": optimizer_used,
            "remove_unused_columns": False,
            "dataloader_pin_memory": bool((not dry_run) and cuda_available),
            "max_steps": int(args.max_steps) if args.max_steps is not None else -1,
        }
        if use_cpu:
            ta_kwargs["use_cpu"] = True
        # Filter unexpected kwargs defensively for older/newer transformers.
        ta_kwargs = {k: v for k, v in ta_kwargs.items() if k in sig_params or k in ("eval_strategy", "evaluation_strategy", "max_steps")}
        training_args = TrainingArguments(**ta_kwargs)

        trainer_kwargs: Dict[str, Any] = {
            "model": lora_model,
            "args": training_args,
            "train_dataset": train_ds,
            "eval_dataset": eval_ds,
            "data_collator": collator,
        }
        trainer_sig = set(inspect.signature(Trainer.__init__).parameters.keys())
        if "processing_class" in trainer_sig:
            trainer_kwargs["processing_class"] = tokenizer
        else:
            trainer_kwargs["tokenizer"] = tokenizer
        trainer = Trainer(**trainer_kwargs)

        # Reset CUDA peak baseline right before training (model already resident).
        if cuda_available and not dry_run:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()

        t_train_start = time.perf_counter()
        train_result = trainer.train()
        t_train_end = time.perf_counter()
        train_wall_sec = t_train_end - t_train_start

        # Explicit final evaluation on validation slice (ensures eval_loss even when
        # max_steps < eval_steps in dry-run).
        final_eval = trainer.evaluate(eval_dataset=eval_ds)
        final_eval_loss = float(final_eval.get("eval_loss", float("nan")))

        # Collect loss curves from trainer state.
        train_curve: List[Dict[str, Any]] = []
        eval_curve: List[Dict[str, Any]] = []
        for entry in trainer.state.log_history:
            if "loss" in entry and "eval_loss" not in entry:
                train_curve.append({
                    "step": int(entry.get("step", 0)),
                    "epoch": round(float(entry.get("epoch", 0.0)), 4),
                    "loss": float(entry["loss"]),
                })
            if "eval_loss" in entry:
                eval_curve.append({
                    "step": int(entry.get("step", 0)),
                    "epoch": round(float(entry.get("epoch", 0.0)), 4),
                    "eval_loss": float(entry["eval_loss"]),
                })
        # Ensure final eval appears exactly once at global step.
        global_step = int(trainer.state.global_step)
        if not eval_curve or eval_curve[-1]["step"] != global_step or not math.isclose(eval_curve[-1]["eval_loss"], final_eval_loss, rel_tol=0, abs_tol=1e-9):
            if not any(
                e["step"] == global_step and math.isclose(e["eval_loss"], final_eval_loss, rel_tol=0, abs_tol=1e-6)
                for e in eval_curve
            ):
                eval_curve.append({
                    "step": global_step,
                    "epoch": round(float(trainer.state.epoch or 0.0), 4),
                    "eval_loss": final_eval_loss,
                    "source": "final_evaluate",
                })
        # Deduplicate eval entries by step keeping last, sorted.
        dedup_eval: Dict[int, Dict[str, Any]] = {}
        for e in eval_curve:
            dedup_eval[e["step"]] = e
        eval_curve = [dedup_eval[s] for s in sorted(dedup_eval)]
        min_eval_loss = min((e["eval_loss"] for e in eval_curve), default=final_eval_loss)

        # Early-stop monitor: two consecutive eval_loss increases.
        rises = 0
        max_rises = 0
        for a, b in zip(eval_curve[:-1], eval_curve[1:]):
            if b["eval_loss"] > a["eval_loss"]:
                rises += 1
                max_rises = max(max_rises, rises)
            else:
                rises = 0
        early_stop_triggered = max_rises >= 2

        # Save adapter artifacts only (adapter weights + config; tokenizer stays with base model).
        lora_model.save_pretrained(str(adapter_dir), safe_serialization=True)
        # Remove any stale tokenizer files copied by earlier versions so adapter size reflects weights only.
        for stale in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"):
            stale_path = adapter_dir / stale
            if stale_path.exists():
                stale_path.unlink()
        size_info = adapter_size_mb(adapter_dir)

        # Timing per epoch.
        epochs_completed = float(trainer.state.epoch or 0.0)
        avg_epoch_time_sec = (
            train_wall_sec / epochs_completed if epochs_completed > 1e-9 else train_wall_sec
        )
        # steps_per_epoch estimate
        eff_batch = int(common["per_device_train_batch_size"]) * int(common["gradient_accumulation_steps"])
        steps_per_epoch = max(1, math.ceil(len(train_ds) / eff_batch))

        monitor.stop()
        mem_summary = monitor.summary()
        if cuda_available and not dry_run:
            try:
                peak_alloc = torch.cuda.max_memory_allocated()
                mem_summary["peak_cuda_allocated_gb"] = round(peak_alloc / (1024 ** 3), 6)
                mem_summary["peak_unified_rss_gb"] = round(
                    mem_summary["peak_process_rss_gb"] + mem_summary["peak_cuda_allocated_gb"], 6
                )
                mem_summary["peak_memory_gb"] = mem_summary["peak_unified_rss_gb"]
                mem_summary["peak_cuda_allocated_bytes"] = int(peak_alloc)
            except Exception:
                pass

        import re as _re
        target_match = sorted({
            m.group(1)
            for n in lora_module_names
            for m in [_re.search(r"\.([^.]+)\.lora_[AB]\.", n)]
            if m
        })
        metrics = {
            "schema_version": "exp04.train_metrics/v1",
            "experiment": common.get("experiment"),
            "run_id": run_id,
            "description": run_cfg.get("description"),
            "dry_run": dry_run,
            "created_at": now_iso(),
            "seed": seed,
            "git": git_commit(ws),
            "hardware_snapshot": hardware_snapshot() if not dry_run else {
                "memory": hardware_snapshot().get("memory"),
                "torch_version": torch.__version__,
                "cuda_available": cuda_available,
                "platform": hardware_snapshot().get("platform"),
                "machine": hardware_snapshot().get("machine"),
            },
            "device": device,
            "bf16_used": bool((not dry_run) and cuda_available),
            "model": {
                "resolution": resolution,
                "tiny_model_marker": tiny_marker,
                "load_seconds": round(load_seconds, 4),
                "torch_dtype": "float32_dry_run" if dry_run else "bfloat16",
            },
            "tokenizer": tokenizer_to_dict(tokenizer),
            "run_config": {
                "target_modules": list(run_cfg["target_modules"]),
                "r": int(run_cfg["r"]),
                "lora_alpha": int(run_cfg["lora_alpha"]),
                "lora_dropout": float(run_cfg["lora_dropout"]),
                "quant_4bit": quantization_requested,
                "base_precision": run_cfg.get("base_precision"),
                "bnb_4bit_quant_type": run_cfg.get("bnb_4bit_quant_type"),
                "bnb_4bit_use_double_quant": run_cfg.get("bnb_4bit_use_double_quant"),
                "bnb_4bit_compute_dtype": run_cfg.get("bnb_4bit_compute_dtype"),
            },
            "config_assertions": invariants,
            "optimizer_requested": optimizer_requested,
            "optimizer_used": optimizer_used,
            "optimizer_fallback_reason": optimizer_fallback_reason,
            "quantization": {
                "requested_4bit": quantization_requested,
                "applied": quantization_applied,
                "skipped_reason": quantization_skipped_reason,
                "nf4_merge_safety": "NEVER merge in-place on NF4 weights; dequantize to BF16 first (L4 never merged).",
            },
            "lora": {
                "r": int(run_cfg["r"]),
                "lora_alpha": int(run_cfg["lora_alpha"]),
                "alpha_over_r": invariants["alpha_over_r"],
                "target_modules_requested": list(run_cfg["target_modules"]),
                "target_modules_matched": target_match,
                "lora_module_count": len(lora_module_names),
                "print_trainable_parameters": print_trainable,
            },
            "trainable_params_count": param_info["trainable_params_count"],
            "total_params_count": param_info["total_params_count"],
            "trainable_params_pct": param_info["trainable_params_pct"],
            **size_info,
            "peak_cuda_allocated_gb": mem_summary["peak_cuda_allocated_gb"],
            "peak_cuda_reserved_gb": mem_summary["peak_cuda_reserved_gb"],
            "peak_process_rss_gb": mem_summary["peak_process_rss_gb"],
            "peak_unified_rss_gb": mem_summary["peak_unified_rss_gb"],
            "peak_memory_gb": mem_summary["peak_memory_gb"],
            "memory_telemetry": mem_summary,
            "train_runtime_sec": round(train_wall_sec, 4),
            "trainer_reported_train_runtime": float(train_result.metrics.get("train_runtime", 0.0)),
            "avg_epoch_time_sec": round(avg_epoch_time_sec, 4),
            "epochs_completed": round(epochs_completed, 4),
            "global_step": global_step,
            "steps_per_epoch": steps_per_epoch,
            "effective_batch_size": eff_batch,
            "max_steps_override": args.max_steps,
            "logging_steps_effective": logging_steps,
            "train_loss_curve": train_curve,
            "eval_loss_curve": eval_curve,
            "eval_steps_configured": int(common["eval_steps"]),
            "min_eval_loss": float(min_eval_loss),
            "final_eval_loss": float(final_eval_loss),
            "final_eval_metrics": {k: float(v) if isinstance(v, (int, float)) else v for k, v in final_eval.items()},
            "early_stop_triggered": bool(early_stop_triggered),
            "early_stop_monitor": {
                "rule": "flag if eval_loss increases for 2 consecutive evaluations",
                "triggered": bool(early_stop_triggered),
                "halting_enabled": False,
            },
            "data": {
                "train_path": str(train_path),
                "val_path": str(val_path),
                "train_samples_used": len(train_ds),
                "val_samples_used": len(eval_ds),
                "max_seq_length": max_seq_length,
            },
            "loss_masking": {
                "verified": bool(train_ds.all_verified and eval_ds.all_verified),
                "all_system_user_tokens_neg100": bool(train_ds.all_system_user_masked and eval_ds.all_system_user_masked),
                "train_rows_checked": len(train_ds),
                "val_rows_checked": len(eval_ds),
                "sample_checks": train_ds.masking_checks[:3] + eval_ds.masking_checks[:2],
                "assertion": "labels == -100 on system+user tokens; unit-tested in test_exp04_common.py",
            },
            "labels_neg100_assertion_passed": bool(train_ds.all_verified and eval_ds.all_verified),
            "gradient_checkpointing_enabled": bool(common.get("gradient_checkpointing", True)),
            "dry_run_note": (
                "Tiny randomly initialized Qwen3Config CPU pipeline test; NOT real model quality results."
                if dry_run else None
            ),
        }
        metrics_path = output_dir / "train_metrics.json"
        write_json(metrics_path, metrics)
        print(json.dumps({
            "run_id": run_id,
            "dry_run": dry_run,
            "train_metrics_path": str(metrics_path),
            "adapter_dir": str(adapter_dir),
            "optimizer_used": optimizer_used,
            "quantization_applied": quantization_applied,
            "trainable_params_count": metrics["trainable_params_count"],
            "trainable_params_pct": metrics["trainable_params_pct"],
            "adapter_size_mb": metrics["adapter_size_mb"],
            "global_step": metrics["global_step"],
            "final_eval_loss": metrics["final_eval_loss"],
            "min_eval_loss": metrics["min_eval_loss"],
            "train_loss_points": len(train_curve),
            "eval_loss_points": len(eval_curve),
            "peak_unified_rss_gb": metrics["peak_unified_rss_gb"],
            "labels_neg100_assertion_passed": metrics["labels_neg100_assertion_passed"],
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
