# Roadmap de Ejecución — EXP-04 — Anatomía del LoRA (Rango, Capas, QLoRA y Merge)

> **Prioridad sugerida en la serie:** Alta (excelente candidato para entrevistas técnicas)  
> **Estado actual:** Cold Staging completado (`results/dry_run_report.json` presente). Pendiente de ejecución real en GPU (DGX Spark) y cierre de portafolio.  
> **Referencias:** [`STATUS.md`](STATUS.md) · [`spark-implementation-plan.md`](spark-implementation-plan.md)

## Checklist para salir de Cold Staging

- [ ] Reintentar smoke test de `bitsandbytes` (NF4 + `AdamW8bit` + `PagedAdamW8bit`) con `.cuda()` en DGX Spark.
- [ ] Ejecutar barrido L1–L5 (`q,v` r=8, all-linear r=16/64, QLoRA NF4, merge dinámico vs `merge_and_unload()`) en procesos separados para liberar VRAM.
- [ ] Exportar tabla comparativa de VRAM, latencia y calidad en `reports/` y `results/`.
- [ ] Actualizar `STATUS.md` y `README.md` con las gráficas finales.
- [ ] Añadir archivo `LICENSE` en la raíz.
