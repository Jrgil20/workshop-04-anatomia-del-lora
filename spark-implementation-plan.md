# EXP-04 Implementation Plan — LoRA Anatomy (Rank, Target Layers, QLoRA & Merge) on NVIDIA DGX Spark

Technical execution specification for **EXP-04** (`exp-04-anatomia-del-lora-rango-capas-y-qlora`), calibrated to the live shared `dgx-spark` environment (`spark-0fbc`, GB10 unified memory, `2026-12-15` survey).

---

## 1. Summary & Feasibility Verdict

| Field | Value |
| :--- | :--- |
| **Experiment** | EXP-04 — Anatomy of LoRA: Rank (`r`), Target Modules (Attention vs. All-Linear), QLoRA (NF4), and Weight Merge |
| **Feasibility Verdict** | **FEASIBLE (with 1 conditional dependency)** — All 5 runs (L1–L5) fit comfortably inside the **`<= 60 GiB`** shared-cluster memory ceiling (`<= 21 GiB` peak unified memory using cached `Qwen/Qwen3-4B-Instruct-2507`). **Conditional risk:** `bitsandbytes` NF4 kernel compatibility on `aarch64` + CUDA 13.0 (`sm_121`) must pass the pre-flight smoke test before L4. |
| **Target Hardware** | `dgx-spark` (`spark-0fbc`): NVIDIA GB10, 20-core Arm `aarch64`, 121 GiB total unified RAM, **`67 GiB` available** (`~47.2 GiB` held by active tenant), CUDA `13.0`, Driver `580.173.02`, 3.3 TB free NVMe. |
| **Safe Memory Ceiling** | **`<= 60 GiB`** peak unified memory (leaves `>= 7 GiB` OS/tenant headroom; swap is `0 GiB`). |
| **Primary Base Model** | `Qwen/Qwen3-4B-Instruct-2507` (already cached in `~/.cache/huggingface/hub/` — zero download, fits Environment B 4B–8B spec). |
| **Assigned Local Port** | `127.0.0.1:8104` (only if optional post-merge `llama-server` GGUF check is run; off-limits ports `8080`, `8084`, `8085`, `8086`, `8090` are never touched). |
| **Estimated Spark Burst** | **~95–130 min** total (fits in a single ~2 h session; cleanly splittable into Session A: L1–L3 and Session B: L4–L5). |

---

## 2. Scale Adjustments vs. Spec

| Dimension | Original Spec (`README.md`) | Spark Plan Adjustment | Technical Justification |
| :--- | :--- | :--- | :--- |
| **Base Model** | 7B–14B (Env A) or 4B–8B (Env B) | **`Qwen/Qwen3-4B-Instruct-2507`** (dense ~4B, cached locally) | Zero network transfer; BF16 base is ~8.0 GiB (vs. ~16 GiB for 8B), keeping peak memory `<= 21 GiB` across L1–L5 while preserving all architectural layers (`q/k/v/o_proj`, `gate/up/down_proj`). |
| **Dataset Size** | 2,000–5,000 train / 300 fixed val | **2,500 train / 300 fixed val** (structured technical JSON/tool-extraction or code-classification task, ChatML template) | Satisfies spec floor (`2,000–5,000`) and Master Guide SLM volume law; keeps 2-epoch runs under ~18–25 min each so all 5 runs fit in one ~2 h burst. |
| **Dataset Hygiene & Guardrails** | Clean unified dataset, split hygiene | **Loss masking (`labels=-100` on prompt)**, exact+near-dedup (`train ∩ val = ∅`), `qlora-fine-tuning-guardrails` G1 (`top-3-word prefix <= 10%`) & G2 (`>= 35%` multi-turn or varied-length turns) | Prevents synthetic mode collapse ("disco rayado") and guarantees valid comparison across L1–L4. |
| **Context & Batch** | Constant `max_seq_length` & effective batch | `max_seq_length = 1024`, `per_device_train_batch_size = 4`, `gradient_accumulation_steps = 4` (**effective batch = 16**), `gradient_checkpointing = True`, `epochs = 2`, `lr = 2e-4`, `warmup_ratio = 0.05` | Identical across L1–L4; fits NF4 and BF16 with identical optimization dynamics; 2 epochs respects `qlora-fine-tuning-guardrails` Gate 3 (`2–3 epochs`). |
| **LoRA Rank / Alpha / Targets** | L1: `q,v` `r=8, α=16`; L2: all-linear `r=16, α=32`; L3: all-linear `r=64, α=128`; L4: QLoRA NF4 `r=16, α=32` | **Preserved verbatim** (`alpha/r = 2.0`, `dropout = 0.05` across all 4 runs) | Preserves exact scientific hypotheses. Note: L3 (`r=64` on 4B) intentionally probes the `qlora-fine-tuning-guardrails` Gate 3 warning (`r>=64` overfitting/forgetting risk on `<7B` SLMs), audited via `eval_loss` and canary prompt. |
| **QLoRA `bitsandbytes` (L4)** | NF4 + double quant + BF16 compute | **Pre-flight wheel/kernel gate required** on `aarch64` + CUDA 13.0 (`sm_121`). Use `paged_adamw_8bit` (or `adamw_torch` matched to L2 if isolating NF4-only overhead). | `bitsandbytes` PyPI wheels for Linux `aarch64` + CUDA 13.0 may need `>=0.45.0` or local CMake compile against `/usr/local/cuda-13.0`. See Section 3 & Section 9. |
| **Merge & GGUF Check (L5)** | PyTorch dynamic (`PeftModel`) vs. `merge_and_unload()` on L2 | **Primary:** PyTorch L2 Dynamic vs. L2 Merged on 300 val samples (`temp=0`). **Secondary check:** Document NF4 merge hazard + optional dequantize-then-merge L4->BF16 and `llama.cpp` GGUF (`Q8_0`/`Q4_K_M`) conversion via `~/llama.cpp/build/bin/llama-quantize`. | Validates exact mathematical equivalence in BF16 and demonstrates safe GGUF export path without mutating NF4 tensors in-place. |

---

## 3. Environment Setup

- **Isolation:** Native `python3 -m venv` under `~/lab-ia-local/exp-04/.venv` (Python `3.12.3`). **No Docker** (`/var/run/docker.sock` is permission-denied). Never touch `~/lora_venv`.
- **CUDA 13.0 Environment:** Export `CUDA_HOME=/usr/local/cuda-13.0`, `PATH="/usr/local/cuda-13.0/bin:$PATH"`, `LD_LIBRARY_PATH="/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"`.
- **Hugging Face Offline/Cache Reuse:** Set `HF_HOME=~/.cache/huggingface` (and `HF_HUB_OFFLINE=1` during burst runs once cached model/tokenizer are confirmed).
- **Deterministic Seeds:** Enforce `seed = 42` across `random`, `numpy`, `torch.manual_seed`, `torch.cuda.manual_seed_all`, and `transformers.set_seed(42)`.
- **Package Stack & Verification Gate:**

| Component | Target Version / Source | Verification Check |
| :--- | :--- | :--- |
| **PyTorch** | CUDA 12.8/13.0 `aarch64` wheel (`cu128`/`cu130` index compatible with GB10) | `torch.cuda.is_available() == True`, `torch.cuda.is_bf16_supported() == True` |
| **HF Stack** | `transformers`, `peft`, `trl`, `datasets`, `accelerate`, `safetensors`, `sentencepiece` | Load `Qwen/Qwen3-4B-Instruct-2507` from local cache in BF16 |
| **QLoRA Backend** | `bitsandbytes` (`aarch64` wheel or source build with `/usr/local/cuda-13.0`) | Smoke test: 1-layer `Linear4bit(quant_type="nf4", compress_statistics=True)` forward + backward in BF16 on GB10 |
| **Audit & Metrics** | `scikit-learn`, `psutil`, `numpy` | Compute Exact Match / Macro-F1 and unified RSS/CUDA peak telemetry |
| **Dependency Lock** | `pip freeze > ~/lab-ia-local/exp-04/requirements.lock` | Committed with run artifacts before L1 starts |

```bash
# Minimal venv bootstrap snippet (no sudo, no Docker)
mkdir -p ~/lab-ia-local/exp-04
python3 -m venv ~/lab-ia-local/exp-04/.venv
source ~/lab-ia-local/exp-04/.venv/bin/activate
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
pip install --upgrade pip
# Install aarch64 CUDA PyTorch wheel + PEFT stack, then freeze:
pip freeze > ~/lab-ia-local/exp-04/requirements.lock
```

---

## 4. Directory Layout & Scripts

Root workspace on `dgx-spark`: `~/lab-ia-local/exp-04/`

| Path | Single Responsibility |
| :--- | :--- |
| `.venv/` | Isolated Python 3.12 virtual environment for EXP-04. |
| `requirements.lock` | Exact pinned `pip freeze` snapshot captured before L1. |
| `configs/exp04_common.yaml` | Shared constants: `model_id`, `seed=42`, `max_seq_length=1024`, `eff_batch=16`, `lr=2e-4`, `epochs=2`, `canary_prompts`. |
| `configs/runs/{L1,L2,L3,L4}.yaml` | Per-run overrides (`target_modules`, `r`, `lora_alpha`, `quant_4bit`). |
| `data/train.jsonl` & `data/val.jsonl` | Frozen, deduplicated 2,500-train / 300-val ChatML splits. |
| `scripts/00_preflight_env.py` | Verifies GB10 CUDA, BF16, cached model load, `bitsandbytes` NF4 forward/backward, and free RAM `>= 60 GiB`. |
| `scripts/01_prepare_and_audit_data.py` | Builds/validates splits, checks `train ∩ val = ∅`, enforces `qlora-fine-tuning-guardrails` Gate 1 (`<= 10%` top-3 prefix) and Gate 2 pacing/length distribution, outputs `data_audit.json`. |
| `scripts/02_train_lora.py` | Unified trainer for L1–L4 with prompt loss masking (`labels=-100`), step-level `eval_loss` every 20 steps (early-stop monitor), peak CUDA + unified RSS memory tracker, saves adapter + `train_metrics.json`. |
| `scripts/03_eval_and_canary.py` | Deterministic (`temp=0`, `do_sample=False`) evaluator on the 300-sample `val.jsonl` + fixed canary prompt suite; extracts task metric (Exact Match / F1) and exactly 10 uncensored real failures per run. |
| `scripts/04_merge_benchmark.py` | Executes L5 on L2 checkpoint: measures VRAM, ms/token, tok/s, max logit diff (`L_inf`), and `% identical tokens` for Dynamic (`PeftModel`) vs. Merged (`merge_and_unload()`). |
| `scripts/05_aggregate_report.py` | Populates the two required EXP-04 result tables, writes unified `metrics.json`, and checks acceptance hypotheses H1–H6. |
| `outputs/{L1,L2,L3,L4,L5}/` | Adapter weights (`adapter_model.safetensors`), merged checkpoint (L5), logs, `failures_10.jsonl`, `canary_outputs.json`. |
| `reports/metrics.json` & `reports/summary.md` | Final delegation-contract bundle synced back to local repo. |

---

## 5. Run Matrix

All runs use `Qwen/Qwen3-4B-Instruct-2507`, `seed=42`, `max_seq_length=1024`, `eff_batch=16` (`bs=4, grad_acc=4`), `epochs=2` (~312 optimizer steps), `lr=2e-4`, `warmup=5%`, `dropout=0.05`, `alpha/r=2.0`.

| Run ID | Target Modules | `r` / `alpha` | Base Precision | Est. Trainable Params | Est. Adapter Size | Est. Peak Unified Memory | Ceiling Check (`<= 60 GiB`) | Est. Wall Time (GB10) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **L1** (Minimal) | `q_proj, v_proj` | `8 / 16` | BF16 | ~2.9M (~0.07%) | ~6 MB | **~13–15 GiB** | PASS (`<= 60 GiB`) | ~14–18 min |
| **L2** (Standard) | `q,k,v,o,gate,up,down` | `16 / 32` | BF16 | ~33.0M (~0.82%) | ~66 MB | **~15–18 GiB** | PASS (`<= 60 GiB`) | ~18–22 min |
| **L3** (High-Rank) | `q,k,v,o,gate,up,down` | `64 / 128` | BF16 | ~132.0M (~3.20%) | ~264 MB | **~18–21 GiB** | PASS (`<= 60 GiB`) | ~20–26 min |
| **L4** (QLoRA 4-bit) | `q,k,v,o,gate,up,down` | `16 / 32` | NF4 (4-bit, DQ, BF16 compute) | ~33.0M (~0.82%) | ~66 MB | **~8–11 GiB** | PASS (`<= 60 GiB`) | ~24–32 min (+25–50% vs. L2) |
| **L5a** (Dynamic Eval) | L2 `PeftModel` | `16 / 32` | BF16 | 0 (inference) | — | **~10–12 GiB** | PASS (`<= 60 GiB`) | ~8–12 min (300 val samples) |
| **L5b** (Merged Eval) | L2 `merge_and_unload()` | Merged | BF16 | 0 (inference) | ~8.0 GB (full BF16) | **~10–12 GiB** (~17 GiB peak during merge) | PASS (`<= 60 GiB`) | ~6–10 min (300 val samples) |
| **L5c** *(Optional)* | L2 Merged -> GGUF `Q8_0`/`Q4_K_M` | Merged | GGUF via `llama.cpp` | 0 (inference) | ~4.3 / ~2.5 GB | **~4–6 GiB** | PASS (`<= 60 GiB`) | ~5–8 min |

*Note: Memory estimates include PyTorch CUDA caching allocator and unified-memory host/device overhead. Call `torch.cuda.empty_cache()` and exit each Python process cleanly between runs so memory never accumulates across L1–L5.*

---

## 6. Execution Order (Cold Staging, Hot Burst)

### Phase 1 — Offline Cold Staging (Local Laptop, CPU, ~30 min)
1. Author `configs/*.yaml` and `scripts/00..05*.py` locally under git version control; record commit hash.
2. Prepare and audit `train.jsonl` (2,500) and `val.jsonl` (300) offline via `01_prepare_and_audit_data.py`; confirm `train ∩ val = ∅`, Gate 1 prefix `<= 10%`, and prompt loss-masking unit test (`labels == -100` on system+user tokens).
3. Run a 2-step CPU dry-run on a tiny dummy config/tokenizer to verify JSONL schema, ChatML formatting, and metric parser before syncing.

### Phase 2 — Hot Burst on `dgx-spark` (~95–130 min total; fits 1 session or 2 splits)

| Step | Action | Est. Time | Gate / Exit Condition |
| :--- | :--- | :--- | :--- |
| **1. Pre-flight** | Create `.venv`, install stack, run `00_preflight_env.py`, freeze `requirements.lock` | 10 min | `available_ram >= 60 GiB`, BF16 OK, `bitsandbytes` NF4 smoke test PASS |
| **2. Run L1** | Train + eval + canary (`02_train_lora.py` + `03_eval_and_canary.py`) | 18 min | Peak `< 20 GiB`, `eval_loss` & val metric logged, 10 failures saved |
| **3. Run L2** | Train + eval + canary | 22 min | Peak `< 22 GiB`, checkpoint preserved for L5 |
| **4. Run L3** | Train + eval + canary | 25 min | Peak `< 25 GiB`, monitor `eval_loss` divergence & canary stability |
| *(Optional Split Point)* | *Session A ends here (~75 min) if shared cluster load spikes* | — | *All BF16 LoRA sweeps safely persisted on NVMe* |
| **5. Run L4** | Train QLoRA NF4 + eval + canary | 30 min | Peak `< 15 GiB`, verify `epoch_time(L4) > epoch_time(L2)` |
| **6. Run L5** | `04_merge_benchmark.py` (L2 Dynamic vs. Merged; optional GGUF check) | 18 min | Identical tokens `>= 99.9%`, `L_inf` logit diff logged |
| **7. Aggregate** | `05_aggregate_report.py` -> `reports/metrics.json` + `reports/summary.md` | 2 min | All tables populated, H1–H6 verdict computed |

### Phase 3 — Post-Lab Offline Evaluation (Local Laptop, ~20 min)
1. Sync only `reports/`, `requirements.lock`, `data_audit.json`, and `outputs/*/failures_10.jsonl` (never sync multi-GB merged weights to git).
2. Complete the 6-point Human Audit Checklist from the Master Guide and answer the 4 personal conclusion questions in `exp-04/README.md`.

---

## 7. Telemetry & Artifacts (Delegation Contract)

Every artifact required by the Master Guide Execution Contract and EXP-04 spec:

| Artifact | Location | Required Contents |
| :--- | :--- | :--- |
| **Unified Telemetry** | `reports/metrics.json` | Git commit hash, timestamp, hardware snapshot (`free -h`, driver/CUDA), per-run `trainable_params_count`, `trainable_params_pct`, `adapter_size_mb`, `peak_cuda_allocated_gb`, `peak_unified_rss_gb`, `avg_epoch_time_sec`, `train_loss_curve`, `eval_loss_curve` (every 20 steps), `min_eval_loss`, `val_exact_match_or_f1`, and L5 merge table (`ms_per_tok`, `tok_per_s`, `max_logit_diff_linf`, `identical_tokens_pct`). |
| **Real Failures (Uncensored)** | `outputs/{L1..L4}/failures_10.jsonl` | **Exactly 10 real validation failures** per run (`id`, `prompt`, `gold`, `prediction`, `error_type`). |
| **Canary Prompt Audit** | `outputs/{L1..L4}/canary_outputs.json` | Fixed 5-prompt general reasoning & instruction-following canary suite run at `temp=0` on Base + L1–L4 to detect catastrophic forgetting or repetition loops. |
| **Data Audit** | `reports/data_audit.json` | Train/val counts, `train ∩ val == 0` proof, top-3-word prefix `%` (`<= 10%`), token-length histogram, loss-masking verification sample. |
| **Environment Pin** | `requirements.lock` | Full `pip freeze` from `~/lab-ia-local/exp-04/.venv`. |
| **Provenance** | `reports/run_metadata.json` | `git rev-parse HEAD`, `seed=42`, exact `chat_template` hash, `Qwen/Qwen3-4B-Instruct-2507` HF snapshot SHA. |

---

## 8. Acceptance Checks Mapped to Hypotheses

| Hypothesis | Experimental Comparison | Exact Pass / Fail Threshold |
| :--- | :--- | :--- |
| **H1 (Parametric & Scale Control)** | L1 vs. L2 vs. L3 | `alpha / r == 2.0` strictly across L1–L4; trainable params scale monotonically (`L1 < L2 < L3`, with `L3 ≈ 4 × L2`); `print_trainable_parameters()` matches theoretical layer dimensions. |
| **H2 (Attention vs. All-Linear MLP Gain)** | L2 (`all-linear, r=16`) vs. L1 (`q,v, r=8`) | `val_metric(L2) > val_metric(L1)` (expected `+3` to `+10` percentage points) and `min_eval_loss(L2) < min_eval_loss(L1)`. |
| **H3 (High-Rank Diminishing Returns / Overfit Probe)** | L3 (`r=64`) vs. L2 (`r=16`) | Marginal gain `(val_metric(L3) - val_metric(L2)) < (val_metric(L2) - val_metric(L1))`; audit `train_loss - eval_loss` gap and canary degradation to confirm whether `4x` params saturates or overfits. |
| **H4 (QLoRA Memory Savings vs. Compute Penalty)** | L4 (`NF4`) vs. L2 (`BF16`) | `peak_memory(L4) < 0.70 × peak_memory(L2)` **AND** `epoch_time(L4) > epoch_time(L2)` (expected `+25%` to `+50%` dequantization overhead) **AND** `|val_metric(L4) - val_metric(L2)| <= 2.0%`. *(Fail/Invalid if L4 is faster than L2 — indicates broken batch/config parity.)* |
| **H5 (Merge Mathematical Equivalence & Latency)** | L5b (`merge_and_unload`) vs. L5a (`PeftModel`) | At `temp=0`: `identical_tokens_pct >= 99.9%`; `ms_per_token(L5b) < ms_per_token(L5a)`; `L_inf` logit diff `< 1e-2` in BF16 (note: BF16 machine epsilon is `~7.8e-3`; `< 1e-5` holds only when evaluated in FP32). |
| **H6 (NF4 Merge Safety & Cluster Hygiene)** | L4 merge policy + all runs | Explicit documentation & check that L4 is **never** merged in-place onto NF4 weights (dequantize-to-BF16 first); peak unified memory `<= 60 GiB` on every run; zero canary mode-collapse loops. |

---

## 9. Risks & Mitigations

| Risk | Severity | Mitigation |
| :--- | :--- | :--- |
| **Shared-tenant memory contention** (`~47.2 GiB` active tenant; `0 GiB` swap) | High | Check `free -h` before every run (abort if `< 30 GiB` free); keep every run `<= 21 GiB` peak via 4B model + `gradient_checkpointing=True`; run each L1–L5 in a separate Python process so unified memory is fully released between runs. |
| **`bitsandbytes` `aarch64` / CUDA 13.0 (`sm_121`) wheel incompatibility** | High | Gate L4 behind `00_preflight_env.py` NF4 forward/backward test. If PyPI wheel lacks `sm_121`/CUDA 13.0 kernels: (1) build `bitsandbytes` from source in `.venv` with `CUDA_HOME=/usr/local/cuda-13.0`, or (2) if blocked, complete L1/L2/L3/L5 cleanly and log L4 as an environment-blocked finding with exact CUDA/wheel traceback. |
| **LoRA `alpha / r` distortion & `r=64` overfitting** (`qlora-fine-tuning-guardrails` Gate 3) | Medium | Hard-assert `lora_alpha / r == 2.0` in `02_train_lora.py` before training starts. For L3 (`r=64`), monitor `eval_loss` every 20 steps (log early-stop trigger if `eval_loss` rises for 2 consecutive evals) and run the 5-prompt canary suite to quantify any base-fluency erosion. |
| **Merge numerical drift (BF16 rounding vs. NF4 truncation)** | Medium | Never merge an adapter directly into a 4-bit NF4 module. For L5, merge L2 strictly in BF16 (`merge_and_unload()`), verify `>= 99.9%` token identity at `temp=0`, and report both BF16 `L_inf` logit diff and optional FP32 spot-check on 10 samples to separate BF16 rounding from implementation bugs. |
| **Synthetic dataset mode collapse ("disco rayado")** | Medium | Enforce `qlora-fine-tuning-guardrails` Gate 1 (`top-3-word prefix <= 10%`) and prompt loss masking (`labels = -100`) in `01_prepare_and_audit_data.py` before touching the GPU. |
| **Accidental interference with shared services/ports** | High | Never use `sudo`, `kill`, `pkill`, or `fuser -k`. Never bind to `8080`, `8084`, `8085`, `8086`, or `8090`. If running optional `llama-server` GGUF verification, bind strictly to `127.0.0.1:8104` with `-np 1 -c 16384` (Gate 4) and stop with clean `SIGINT` (Ctrl+C) on your own foreground process. |

---

## 10. Commands Cheat-Sheet

> **Safety Constraints:** No `sudo`, `kill`, `pkill`, or `fuser -k`. Do not modify `~/lora_venv`. Off-limits ports (`8080`, `8084`, `8085`, `8086`, `8090`) are never used. Any optional server binds strictly to `127.0.0.1:8104`.

```bash
# 1. Check live unified memory & GPU state before starting (read-only)
free -h && nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv

# 2. Activate isolated EXP-04 venv & CUDA 13.0 toolchain
source ~/lab-ia-local/exp-04/.venv/bin/activate
export CUDA_HOME=/usr/local/cuda-13.0
export PATH="$CUDA_HOME/bin:$PATH"
export HF_HOME=~/.cache/huggingface
export TOKENIZERS_PARALLELISM=false

# 3. Pre-flight check (GB10 BF16, cached Qwen3-4B, bitsandbytes NF4 smoke test)
python ~/lab-ia-local/exp-04/scripts/00_preflight_env.py
pip freeze > ~/lab-ia-local/exp-04/requirements.lock

# 4. Data split hygiene & guardrail audit (G1 prefix <= 10%, train ∩ val = ∅)
python ~/lab-ia-local/exp-04/scripts/01_prepare_and_audit_data.py \
  --config ~/lab-ia-local/exp-04/configs/exp04_common.yaml

# 5. Execute controlled LoRA sweep (separate processes to guarantee clean memory release)
for RUN in L1 L2 L3 L4; do
  python ~/lab-ia-local/exp-04/scripts/02_train_lora.py \
    --common ~/lab-ia-local/exp-04/configs/exp04_common.yaml \
    --run ~/lab-ia-local/exp-04/configs/runs/${RUN}.yaml
  python ~/lab-ia-local/exp-04/scripts/03_eval_and_canary.py \
    --common ~/lab-ia-local/exp-04/configs/exp04_common.yaml \
    --run_id ${RUN}
done

# 6. L5 Merge benchmark (L2 Dynamic PeftModel vs. L2 Merged merge_and_unload)
python ~/lab-ia-local/exp-04/scripts/04_merge_benchmark.py \
  --common ~/lab-ia-local/exp-04/configs/exp04_common.yaml \
  --adapter_dir ~/lab-ia-local/exp-04/outputs/L2/adapter \
  --output_dir ~/lab-ia-local/exp-04/outputs/L5

# 7. Aggregate tables, metrics.json, and H1-H6 checks
python ~/lab-ia-local/exp-04/scripts/05_aggregate_report.py \
  --workspace ~/lab-ia-local/exp-04

# 8. Optional L5c: Quantize merged L2 GGUF & serve locally on approved port 8104 (Gate 4: -np 1 -c 16384)
~/llama.cpp/build/bin/llama-quantize \
  ~/lab-ia-local/exp-04/outputs/L5/l2-merged-bf16.gguf \
  ~/lab-ia-local/exp-04/outputs/L5/l2-merged-q8_0.gguf Q8_0

~/llama.cpp/build/bin/llama-server \
  -m ~/lab-ia-local/exp-04/outputs/L5/l2-merged-q8_0.gguf \
  --host 127.0.0.1 --port 8104 -ngl 99 -c 16384 -np 1 --temp 0.0
```
