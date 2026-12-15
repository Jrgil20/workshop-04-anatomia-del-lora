# STATUS — EXP-04 (`workshop-04-anatomia-del-lora`)

Fecha: 2026-12-15. Estado: **pausado en Cold Staging parcial; NO ejecutado en DGX Spark; dry-run en progreso.**

## Objetivo
Anatomía del LoRA: barrido L1 (`q,v` r=8), L2 (all-linear r=16), L3 (all-linear r=64), L4 (QLoRA NF4 r=16) y L5 (merge L2 dinámico vs `merge_and_unload()`), con dataset técnico/JSON congelado 2,500 train / 300 val.

## Contenido preservado en este repo
- `README.md`, `spark-implementation-plan.md`
- `configs/` (config común y runs), `src/00_preflight_env.py`, `src/01_prepare_and_audit_data.py`, `src/02_train_lora.py`, `src/exp04_common.py`, `src/exp04_dataset.py` (y módulos auxiliares presentes)
- `data/train.jsonl` (~2.92 MB, 2,500 filas), `data/val.jsonl` (~0.35 MB, 300 filas), `reports/data_audit.json`
- `results/dry_run/`: preflight y salida parcial de tiny model L2 (`train_metrics.json`, adapter; pesos ignorados por `.gitignore`)
- Pendientes: completar scripts 03–05 (eval/canary, merge, agregación), dry-run final CPU, `requirements.lock` (no existe aún).

## Decisiones pre-aprobadas
- Dataset técnico/JSON congelado 2,500 train / 300 val.
- L4 con `paged_adamw_8bit` (fallback `adamw_torch` si falla el optimizador 8-bit).
- `alpha/r == 2.0` en L1–L4; nunca merge in-place sobre NF4; L5 espera ≥99.9% tokens idénticos.

## Hallazgos del entorno (Spark)
- Pesos BF16 de Qwen3-4B en `/home/ucab-spark1/models/qwen3-4b-instruct`; Qwen2.5-Coder-1.5B cacheado.
- Wheelhouse offline en `~/lab-ia-local/wheelhouse` incluye torch 2.14.1+CUDA 13.0 aarch64, bitsandbytes 0.51.0, scikit-learn 1.10.0, transformers 4.57.6.
- Venv `~/lab-ia-local/smoke-bnb/.venv` creado; smoke test `bitsandbytes` falló por inicialización incorrecta de `Linear4bit` (reintentar construyendo la capa y luego `.cuda()`), no concluye incompatibilidad de kernel.
- Puerto opcional: `127.0.0.1:8104`.

## Próximos pasos
1. Reintentar smoke `bitsandbytes` (NF4 + `AdamW8bit` + `PagedAdamW8bit`) con `.cuda()`.
2. Completar scripts 03–05 y cerrar dry-run CPU (`results/dry_run_report.json`).
3. Fijar `requirements.lock` y correr L1–L5 en Spark (separar procesos para liberar memoria).

## Actualización (cierre Cold Staging)

Cold Staging completado: scripts, datasets auditados, `requirements.lock` y `results/dry_run_report.json` presentes. Dry-run CPU/mock ejecutado; NO hubo ejecución real en Spark. Próximo paso: Hot Burst en `dgx-spark` cuando se retome.
