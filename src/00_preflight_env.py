#!/usr/bin/env python3
"""EXP-04 pre-flight environment gate.

Spark plan CLI:
  python src/00_preflight_env.py --config configs/exp04_common.yaml
CPU-safe staging dry-run:
  python src/00_preflight_env.py --config configs/exp04_common.yaml --cpu-safe \
      --tiny-model-dir results/dry_run/tiny_model

Checks:
  - live MemAvailable >= min_available_ram_gb (default 60 GiB per plan; reported live)
  - CUDA + BF16 availability (non-fatal only in --cpu-safe mode)
  - model path resolution (explicit -> /home/ucab-spark1/models/qwen3-4b-instruct -> HF id local)
  - tiny randomly initialized Qwen3Config forward on CPU in --cpu-safe mode
  - bitsandbytes NF4 forward/backward smoke test on CUDA (L4 gate)
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, Dict

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from exp04_common import (  # noqa: E402
    assert_training_invariants,
    cleanup_cuda,
    create_tiny_qwen3_model_and_tokenizer,
    encode_messages_with_masking,
    git_commit,
    hardware_snapshot,
    load_common,
    load_run_config,
    load_tokenizer,
    memory_snapshot_gb,
    now_iso,
    read_json,
    resolve_model_path,
    resolve_path,
    set_all_seeds,
    tokenizer_to_dict,
    workspace_root,
    write_json,
)


def validate_run_configs(common: Dict[str, Any], ws: Path) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for run_id in ("L1", "L2", "L3", "L4"):
        cfg_path = ws / "configs" / "runs" / f"{run_id}.yaml"
        if not cfg_path.exists():
            results[run_id] = {"exists": False}
            continue
        try:
            cfg = load_run_config(cfg_path)
            inv = assert_training_invariants(common, cfg)
            results[run_id] = {"exists": True, "invariants_ok": True, "alpha_over_r": inv["alpha_over_r"], "r": inv["r"], "lora_alpha": inv["lora_alpha"]}
        except Exception as e:
            results[run_id] = {"exists": True, "invariants_ok": False, "error": f"{type(e).__name__}: {e}"}
    return results


def tiny_forward_check(tiny_dir: Path, common: Dict[str, Any]) -> Dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM

    marker = read_json(tiny_dir / "exp04_tiny_model.json")
    tokenizer = load_tokenizer(str(tiny_dir), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(tiny_dir), local_files_only=True)
    model.eval()
    sample = [
        {"role": "system", "content": "You are a strict JSON assistant."},
        {"role": "user", "content": "Return a JSON object with status ok."},
        {"role": "assistant", "content": '{"status":"ok"}'},
    ]
    enc = encode_messages_with_masking(sample, tokenizer, max_seq_length=int(common["max_seq_length"]))
    input_ids = torch.tensor([enc["input_ids"]], dtype=torch.long)
    with torch.no_grad():
        logits = model(input_ids=input_ids).logits
    return {
        "tiny_model_dir": str(tiny_dir),
        "marker": marker,
        "forward_ok": bool(logits.shape[-1] == len(tokenizer)),
        "logits_shape": list(logits.shape),
        "sample_full_tokens": enc["full_token_length"],
        "sample_labeled_tokens": enc["labeled_tokens"],
        "sample_masked_tokens": enc["masked_tokens"],
        "loss_masking_verified": bool(enc["verified"] and enc["system_user_all_masked"]),
    }


def bnb_smoke_test() -> Dict[str, Any]:
    """1-layer NF4 Linear4bit forward+backward smoke test on CUDA."""
    try:
        import torch
        import bitsandbytes as bnb
    except Exception as e:
        return {"status": "skipped_or_unavailable", "error": f"{type(e).__name__}: {e}", "version": None}
    if not torch.cuda.is_available():
        return {"status": "skipped_cuda_unavailable", "version": getattr(bnb, "__version__", "unknown")}
    try:
        torch.cuda.empty_cache()
        torch.manual_seed(42)
        # Initialize finite BF16 weights in a plain nn.Linear, copy into Linear4bit,
        # then move to CUDA (quantization happens on .to("cuda")).
        src = torch.nn.Linear(64, 64, bias=False).to(torch.bfloat16)
        with torch.no_grad():
            src.weight.normal_(mean=0.0, std=0.02)
        layer = bnb.nn.Linear4bit(
            64, 64,
            bias=False,
            quant_type="nf4",
            compress_statistics=True,
            compute_dtype=torch.bfloat16,
        )
        layer.load_state_dict(src.state_dict())
        layer = layer.to("cuda")
        layer.eval()
        x = torch.randn(2, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        out = layer(x)
        loss = out.float().pow(2).mean()
        loss.backward()
        grad_ok = x.grad is not None and bool(torch.isfinite(x.grad).all())
        # Optional optimizer smoke: L4 default paged_adamw_8bit.
        paged_ok = None
        paged_error = None
        try:
            p = torch.nn.Parameter(torch.randn(16, device="cuda", dtype=torch.bfloat16))
            opt = bnb.optim.PagedAdamW8bit([p], lr=1e-3)
            (p.float().pow(2).sum()).backward()
            opt.step()
            paged_ok = bool(torch.isfinite(p).all())
        except Exception as oe:
            paged_ok = False
            paged_error = f"{type(oe).__name__}: {oe}"
        return {
            "status": "pass" if grad_ok else "fail",
            "version": getattr(bnb, "__version__", "unknown"),
            "forward_shape": list(out.shape),
            "loss": float(loss.detach().float().item()),
            "input_grad_ok": bool(grad_ok),
            "compute_dtype": "bfloat16",
            "quant_type": "nf4",
            "double_quant": True,
            "paged_adamw_8bit_ok": paged_ok,
            "paged_adamw_8bit_error": paged_error,
            "init_method": "plain nn.Linear BF16 state_dict -> Linear4bit -> .to('cuda')",
        }
    except Exception as e:
        return {
            "status": "fail",
            "version": getattr(bnb, "__version__", "unknown"),
            "error": f"{type(e).__name__}: {e}",
            "traceback": traceback.format_exc()[-2000:],
        }
    finally:
        cleanup_cuda()


def main() -> int:
    parser = argparse.ArgumentParser(description="EXP-04 pre-flight environment gate")
    parser.add_argument("--config", default=str(workspace_root() / "configs" / "exp04_common.yaml"))
    parser.add_argument("--workspace", default=None)
    parser.add_argument("--cpu-safe", "--dry-run", dest="cpu_safe", action="store_true")
    parser.add_argument("--tiny-model-dir", default=None)
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--skip-model-load", action="store_true")
    parser.add_argument("--min-available-gb", type=float, default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    ws = Path(args.workspace).resolve() if args.workspace else workspace_root()
    common = load_common(args.config)
    seed = int(common.get("seed", 42))
    set_all_seeds(seed)
    min_ram_gb = (
        float(args.min_available_gb)
        if args.min_available_gb is not None
        else float(common.get("preflight", {}).get("min_available_ram_gb", 60.0))
    )
    report: Dict[str, Any] = {
        "schema_version": "exp04.preflight/v1",
        "experiment": common.get("experiment"),
        "checked_at": now_iso(),
        "cpu_safe": bool(args.cpu_safe),
        "dry_run": bool(args.cpu_safe),
        "seed": seed,
        "min_available_ram_gb_threshold": min_ram_gb,
        "git": git_commit(ws),
    }
    hardware = hardware_snapshot()
    report["hardware"] = hardware
    mem = hardware["memory"]
    ram_gate_pass = float(mem["available_ram_gb"]) >= min_ram_gb
    report["live_mem_available_gb"] = mem["available_ram_gb"]
    report["ram_gate_pass"] = ram_gate_pass
    report["ram_gate_note"] = (
        f"Live MemAvailable={mem['available_ram_gb']} GiB vs plan threshold >= {min_ram_gb} GiB "
        f"(read at run time, not a cached 67 GiB snapshot)."
    )

    # Run config invariants.
    report["run_config_validation"] = validate_run_configs(common, ws)

    cuda_available = bool(hardware.get("cuda_available", False))
    bf16_supported = bool(hardware.get("cuda_bf16_supported", False))
    gates: Dict[str, Any] = {
        "ram_gate_pass": ram_gate_pass,
        "cuda_available": cuda_available,
        "bf16_supported": bf16_supported,
    }

    if args.cpu_safe:
        # CPU-safe staging dry-run: tiny random Qwen3Config model only, never 4B weights.
        cuda_expected_unavailable = not cuda_available
        report["cuda_unavailable_expected"] = cuda_expected_unavailable
        report["cpu_safe_note"] = (
            "CPU-safe dry-run mode: CUDA unavailability and RAM<"
            f"{min_ram_gb} GiB are recorded as expected non-fatal conditions; tiny model only."
        )
        tiny_dir_arg = args.tiny_model_dir or str(ws / "results" / "dry_run" / "tiny_model")
        tiny_dir = resolve_path(ws, tiny_dir_arg)
        if not (tiny_dir / "exp04_tiny_model.json").exists():
            marker = create_tiny_qwen3_model_and_tokenizer(
                tiny_dir,
                data_path=ws / common["data"]["train_path"],
                seed=seed,
            )
            report["tiny_model_created"] = True
            report["tiny_model_marker"] = marker
        else:
            report["tiny_model_created"] = False
            report["tiny_model_marker"] = read_json(tiny_dir / "exp04_tiny_model.json")
        try:
            report["tiny_model_forward"] = tiny_forward_check(tiny_dir, common)
            gates["tiny_model_forward_ok"] = bool(
                report["tiny_model_forward"]["forward_ok"]
                and report["tiny_model_forward"]["loss_masking_verified"]
            )
        except Exception as e:
            report["tiny_model_forward"] = {
                "forward_ok": False,
                "error": f"{type(e).__name__}: {e}",
                "traceback": traceback.format_exc()[-2000:],
            }
            gates["tiny_model_forward_ok"] = False
        # bitsandbytes check in CPU-safe mode is informational only.
        try:
            import bitsandbytes as bnb  # noqa: F401
            report["bitsandbytes"] = {"available": True, "version": getattr(bnb, "__version__", "unknown"), "smoke": "skipped_cpu_safe"}
        except Exception as e:
            report["bitsandbytes"] = {"available": False, "version": None, "smoke": "skipped_cpu_safe", "error": f"{type(e).__name__}: {e}"}
        gates["l4_bitsandbytes_nf4_ok"] = False
        gates["l4_bitsandbytes_note"] = "NF4 kernel smoke test requires Spark CUDA; validated in Phase 2 pre-flight"
        model_resolution = resolve_model_path(common, override=args.model_path, workspace=ws)
        report["model_resolution"] = {
            **model_resolution,
            "note": "Dry-run uses tiny random Qwen3Config model; resolved target model for reference only.",
            "resolved_target_model": model_resolution["model_ref"],
            "tiny_model_used": str(tiny_dir),
        }
        package_versions = {
            k: hardware.get(k)
            for k in (
                "torch_version", "cuda_available", "cuda_device_name",
                "transformers_version", "peft_version", "datasets_version",
                "accelerate_version", "tokenizers_version", "safetensors_version",
                "sklearn_version", "numpy_version", "psutil_version",
                "bitsandbytes_version", "yaml_version",
            )
        }
        report["packages"] = package_versions
        overall_pass = bool(gates.get("tiny_model_forward_ok", False))
        gates["overall_pass"] = overall_pass
        report["gates"] = gates
        report["status"] = "cpu_safe_dry_run_pass" if overall_pass else "cpu_safe_dry_run_fail"
        out_path = (
            Path(args.output_json).resolve()
            if args.output_json
            else ws / "results" / "dry_run" / "preflight.json"
        )
        write_json(out_path, report)
        print(json.dumps({
            "status": report["status"],
            "output": str(out_path),
            "live_mem_available_gb": mem["available_ram_gb"],
            "ram_gate_pass": ram_gate_pass,
            "cuda_available": cuda_available,
            "cuda_unavailable_expected": cuda_expected_unavailable,
            "tiny_model_forward_ok": gates.get("tiny_model_forward_ok"),
            "tiny_model_dir": str(tiny_dir),
            "bitsandbytes_available": report["bitsandbytes"]["available"],
        }, ensure_ascii=False, indent=2))
        return 0 if overall_pass else 1

    # Real Spark pre-flight mode.
    gates["tokenizer_ok"] = False
    gates["model_files_ok"] = False
    gates["model_load_ok"] = None
    gates["l4_bitsandbytes_nf4_ok"] = False
    model_resolution = resolve_model_path(common, override=args.model_path, workspace=ws)
    report["model_resolution"] = model_resolution
    model_ref = model_resolution["model_ref"]
    local_only = bool(model_resolution["local_files_only"])
    try:
        tok = load_tokenizer(model_ref, local_files_only=local_only)
        report["tokenizer"] = tokenizer_to_dict(tok)
        gates["tokenizer_ok"] = True
    except Exception as e:
        report["tokenizer_error"] = f"{type(e).__name__}: {e}"
        tok = None
    # Model files check: local path must contain safetensors/bin or HF cache snapshot;
    # if HF id and local_only, try config resolution.
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(model_ref, local_files_only=local_only)
        report["model_config"] = {
            "model_type": getattr(cfg, "model_type", None),
            "hidden_size": getattr(cfg, "hidden_size", None),
            "num_hidden_layers": getattr(cfg, "num_hidden_layers", None),
            "vocab_size": getattr(cfg, "vocab_size", None),
        }
        if model_resolution["source"] == "spark_local_dir" or model_resolution["exists_locally"]:
            p = Path(model_ref)
            weight_files = list(p.glob("*.safetensors")) + list(p.glob("*.bin")) + list(p.glob("*.pt"))
            report["local_weight_files"] = [f.name for f in weight_files]
            gates["model_files_ok"] = len(weight_files) > 0 or (p / "model.safetensors.index.json").exists()
        else:
            gates["model_files_ok"] = True  # resolved from HF cache; load test will validate
    except Exception as e:
        report["model_config_error"] = f"{type(e).__name__}: {e}"
        gates["model_files_ok"] = False

    if cuda_available and not args.skip_model_load and gates["tokenizer_ok"] and gates["model_files_ok"]:
        try:
            import torch
            from transformers import AutoModelForCausalLM
            model = AutoModelForCausalLM.from_pretrained(
                model_ref,
                torch_dtype=torch.bfloat16,
                device_map={"": 0},
                local_files_only=local_only,
            )
            n_params = sum(p.numel() for p in model.parameters())
            report["model_load"] = {
                "ok": True,
                "params": int(n_params),
                "first_param_dtype": str(next(model.parameters()).dtype),
            }
            gates["model_load_ok"] = True
            del model
            cleanup_cuda()
        except Exception as e:
            report["model_load"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            gates["model_load_ok"] = False
    else:
        report["model_load"] = {
            "ok": None,
            "skipped": True,
            "reason": "cuda unavailable / --skip-model-load / prerequisite gate failed",
        }

    report["bitsandbytes"] = bnb_smoke_test()
    gates["l4_bitsandbytes_nf4_ok"] = report["bitsandbytes"].get("status") == "pass"

    gates["ram_gate_pass"] = ram_gate_pass
    gates["cuda_gate_pass"] = cuda_available
    gates["bf16_gate_pass"] = bf16_supported
    gates["tokenizer_gate_pass"] = gates["tokenizer_ok"]
    gates["model_files_gate_pass"] = gates["model_files_ok"]
    gates["model_load_gate_pass"] = gates["model_load_ok"] is True
    gates["l4_bnb_gate_pass"] = gates["l4_bitsandbytes_nf4_ok"]
    overall_pass = bool(
        ram_gate_pass
        and cuda_available
        and bf16_supported
        and gates["tokenizer_ok"]
        and gates["model_files_ok"]
        and gates["model_load_ok"] is True
        and gates["l4_bitsandbytes_nf4_ok"]
    )
    gates["overall_pass"] = overall_pass
    report["gates"] = gates
    report["status"] = "preflight_pass" if overall_pass else "preflight_fail"
    report["packages"] = {
        k: hardware.get(k)
        for k in (
            "torch_version", "cuda_available", "cuda_device_name", "cuda_bf16_supported",
            "transformers_version", "peft_version", "datasets_version",
            "accelerate_version", "tokenizers_version", "safetensors_version",
            "sklearn_version", "numpy_version", "psutil_version",
            "bitsandbytes_version", "yaml_version",
        )
    }
    out_path = (
        Path(args.output_json).resolve()
        if args.output_json
        else ws / "reports" / "preflight.json"
    )
    write_json(out_path, report)
    print(json.dumps({
        "status": report["status"],
        "output": str(out_path),
        "live_mem_available_gb": mem["available_ram_gb"],
        "ram_gate_pass": ram_gate_pass,
        "gates": gates,
    }, ensure_ascii=False, indent=2))
    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
