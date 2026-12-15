# EXP-04 — Anatomía del LoRA: Informe Agregado

> **DRY-RUN (CPU, tiny random Qwen3Config):** This report was generated from tiny randomly initialized model pipeline tests. Numbers validate schemas/plumbing only and are **NOT** real Qwen3-4B experimental results. Real Spark burst will overwrite these reports.

- Generated: `2026-12-15T15:12:35+00:00`
- Experiment: `exp-04-anatomia-del-lora-rango-capas-y-qlora`
- Seed: `42`
- Git commit: `a5432c291d458f0944f7a4cf9941ef72c78728f1`
- Dry run: `True`

## Main Training Table

| Corrida | Capas Objetivo | r / alpha | Precisión Base | Parámetros Entrenables (#) | Parámetros Entrenables (%) | Peso Adaptador (MB) | VRAM Pico (GB) | Tiempo / Época | eval_loss Mínimo | Métrica val_set (%) |
|---|---|---|---|---|---|---|---|---|---|---|
| L1 | q, v | 8 / 16 | bf16 | 3,584 | 1.7167% | 0.021 | 0.659958 (unified RSS; CUDA 0) | 1.562 s | 7.6384 | EM 0.00% / F1 0.00% |
| L2 | q, k, v, o, gate, up, down | 16 / 32 | bf16 | 32,768 | 13.7708% | 0.135 | 0.672394 (unified RSS; CUDA 0) | 2.345 s | 7.6367 | EM 0.00% / F1 0.00% |
| L3 | q, k, v, o, gate, up, down | 64 / 128 | bf16 | 131,072 | 38.9798% | 0.510 | 0.672516 (unified RSS; CUDA 0) | 2.282 s | 7.6318 | EM 0.00% / F1 0.00% |
| L4 | q, k, v, o, gate, up, down | 16 / 32 | NF4 requested (not applied in dry-run; base nf4_4bit) | 32,768 | 13.7708% | 0.135 | 0.666355 (unified RSS; CUDA 0) | 2.551 s | 7.6367 | EM 0.00% / F1 0.00% |

Metric: JSON Exact Match (primary) plus field-level F1; deterministic temp=0 (greedy).

## L5 Merge Validation Sub-table (L2 checkpoint)

| Configuración | VRAM Inferencia (GB) | Latencia (ms / token) | Throughput (tokens / seg) | Diferencia Máx. Logits | Respuestas Idénticas (%) |
|---|---|---|---|---|---|
| L2 Dinámico (PeftModel) | 0.0 | 3.658564 | 273.3313 | Base de referencia | 100.0% (Ref) |
| L2 Fusionado (merge_and_unload) | 0.0 | 2.5468 | 392.6497 | 2.086162567138672e-07 | 100.0% |

Evaluated samples: `4`, max_new_tokens=`8`, base precision: `float32_cpu_dry_run`.
NF4 safety: `refuse merge on quantized/Nf4 modules; dequantize to BF16 before merge` — safety check passed: `True`.

## Hypotheses H1–H6

| Hypothesis | Threshold | Observed summary | Pass |
|---|---|---|---|
| **H1** Parametric & Scale Control | alpha/r == 2.0 strictly; trainable params L1 < L2 < L3 and L3 ~ 4x L2; print_trainable_parameters matches counted params | `{"alpha_over_r": {"L1": 2.0, "L2": 2.0, "L3": 2.0, "L4": 2.0}, "trainable_params_count": {"L1": 3584, "L2": 32768, "L3": 131072}, "l3_over_l2_param_ratio": 4.0, "print_trainable_matches_count": {"L1": true, "L2": true, "L3": true, "L4": true}, "monotonic": true, "approx_4x": true}` | True (dry-run non-scientific) |
| **H2** Attention vs All-Linear MLP Gain | val_metric(L2) > val_metric(L1) AND min_eval_loss(L2) < min_eval_loss(L1) | `{"val_metric_pct": {"L1": 0.0, "L2": 0.0, "delta_L2_minus_L1": 0.0}, "min_eval_loss": {"L1": 7.638376712799072, "L2": 7.636733531951904}}` | False (dry-run non-scientific) |
| **H3** High-Rank Diminishing Returns / Overfit Probe | (val_metric(L3) - val_metric(L2)) < (val_metric(L2) - val_metric(L1)) | `{"val_metric_pct": {"L1": 0.0, "L2": 0.0, "L3": 0.0}, "gain_L1_to_L2": 0.0, "gain_L2_to_L3": 0.0, "train_eval_loss_gap_L3": 0.001, "canary_loop_detected_L3": 5}` | False (dry-run non-scientific) |
| **H4** QLoRA Memory Savings vs Compute Penalty | peak_memory(L4) < 0.70*peak_memory(L2) AND avg_epoch_time(L4) > avg_epoch_time(L2) AND \|val_metric(L4)-val_metric(L2)\| <= 2.0 | `{"peak_memory_gb": {"L2": 0.672394, "L4": 0.666355, "ratio_L4_over_L2": 0.991}, "avg_epoch_time_sec": {"L2": 2.3447, "L4": 2.5512}, "val_metric_pct": {"L2": 0.0, "L4": 0.0, "abs_diff": 0.0}, "quantization_applied_L4": false, "optimizer_L4": "adamw_torch", "memory_gate_pass": false, "time_gate_pass": true, "metric_gate_pass": true}` | False (dry-run non-scientific) |
| **H5** Merge Mathematical Equivalence & Latency | identical_tokens_pct >= 99.9%; ms_per_token(merged) < ms_per_token(dynamic); L_inf logit diff < 1e-2 (BF16) | `{"identical_tokens_pct": 100.0, "max_logit_diff_linf": 2.086162567138672e-07, "ms_per_tok_dynamic": 3.658564, "ms_per_tok_merged": 2.5468, "merged_faster_than_dynamic": true, "evaluated_count": 4}` | True (dry-run non-scientific) |
| **H6** NF4 Merge Safety & Cluster Hygiene | L4 never merged in-place on NF4 (dequantize-to-BF16 documented); peak unified memory <= 60 GiB every run; zero canary mode-collapse loops | `{"all_runs_peak_unified_le_60_gib": true, "peaks_gib": {"L1": 0.659958, "L2": 0.672394, "L3": 0.672516, "L4": 0.666355}, "canary_loop_detected_total": 20, "zero_canary_loops": false, "nf4_safety_passed": true, "l4_never_merged": true, "nf4_policy_documented": true}` | False (dry-run non-scientific) |

## Data Audit Highlights

- Train/val counts: **2500 / 300**
- Hashes: train=`6c4968e867c719f9e3eb08794e4b8dd3773fc8a504db5cc596b39e9726a79990` val=`9abc0602beecdc16fce61c21b0fe8fe9bd843260bfe50e6af81543f59e44431a`
- Dedup: exact text overlap=`0`, gold overlap=`0`, near-dup pairs=`0`, max Jaccard=`0.55`
- Gate 1 top-3-word prefix: **4.4643%** (threshold <= 10.0%)
- Gate 2 multi-turn: **40.0%**; varied-length turns: **45.5357%** (threshold >= 35.0%)
- Loss masking verified: **True** on 2800 examples (labels=-100 on system+user)
- Provenance: `deterministic_synthetic_exp04_structural_json_v1`; license: **CC-BY-4.0**

## Provenance & Reproducibility

- Chat template SHA-256: `7049f5a123dc00ff1cc82d0b34741cf0bfebbe4fd6d58f2bf1222ad843593ab7` (consistent across runs: `True`)
- HF snapshot: `{"model_id": "Qwen/Qwen3-4B-Instruct-2507", "resolved_model_ref": "/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-04-anatomia-del-lora-rango-capas-y-qlora/results/dry_run/tiny_model", "snapshot_sha": null, "source": "workspace_staging_cache_tokenizer_only", "snapshot_note": "CPU dry-run uses tiny random Qwen3Config; 4B weights never loaded/downloaded on laptop.", "staging_tokenizer_dir": "/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-04-anatomia-del-lora-rango-capas-y-qlora/.cache/qwen3-tokenizer", "staging_qwen3_config_sha256": "5beea1a4a34c62782bfb2f911c606741a3bab8f92d80a118fa053c28af12e8ba", "staging_qwen3_tokenizer_json_sha256": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4", "staging_tokenizer_config_sha256": "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3"}`
- Model resolution: `{"model_ref": "/home/jr_g/Develop/IA_Aplicada/experiments/lab-ia-local-slms-spark/exp-04-anatomia-del-lora-rango-capas-y-qlora/results/dry_run/tiny_model", "source": "explicit_local_dir", "local_files_only": true, "exists_locally": true}`
- Optimizers: `{"L1": {"requested": "adamw_torch", "used": "adamw_torch", "fallback_reason": null}, "L2": {"requested": "adamw_torch", "used": "adamw_torch", "fallback_reason": null}, "L3": {"requested": "adamw_torch", "used": "adamw_torch", "fallback_reason": null}, "L4": {"requested": "paged_adamw_8bit", "used": "adamw_torch", "fallback_reason": "paged_adamw_8bit requires CUDA + bitsandbytes; dry_run=True, cuda=False, bitsandbytes=False"}}`
- NF4 merge policy: L4 is never merged in-place on NF4 weights. NF4 packed tensors must be dequantized to BF16/FP32 before adding Delta W = (alpha/r) * B * A; L5 merges only BF16 L2 adapter via merge_and_unload().
- Artifact checks: `{"L1": {"present": true, "failures_10_schema_ok": true, "failures_10_lines": 10, "canary_schema_ok": true}, "L2": {"present": true, "failures_10_schema_ok": true, "failures_10_lines": 10, "canary_schema_ok": true}, "L3": {"present": true, "failures_10_schema_ok": true, "failures_10_lines": 10, "canary_schema_ok": true}, "L4": {"present": true, "failures_10_schema_ok": true, "failures_10_lines": 10, "canary_schema_ok": true}}`

## Re-run Commands (Spark Phase 2)

```bash
python src/00_preflight_env.py --config configs/exp04_common.yaml
python src/01_prepare_and_audit_data.py --config configs/exp04_common.yaml
for RUN in L1 L2 L3 L4; do
  python src/02_train_lora.py --common configs/exp04_common.yaml --run configs/runs/${RUN}.yaml
  python src/03_eval_and_canary.py --common configs/exp04_common.yaml --run_id ${RUN}
done
python src/04_merge_benchmark.py --common configs/exp04_common.yaml --adapter_dir outputs/L2/adapter --output_dir outputs/L5
python src/05_aggregate_report.py --workspace .
```

