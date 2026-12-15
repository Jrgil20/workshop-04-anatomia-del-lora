#!/usr/bin/env python3
"""Shared helpers for EXP-04 (LoRA anatomy: rank, layers, QLoRA, merge).

Kept dependency-light at import time: torch/transformers/peft are imported lazily
inside functions so data generation/audit can run with minimal stack pieces.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import yaml
except Exception:  # pragma: no cover
    yaml = None


EXPERIMENT_ID = "exp-04-anatomia-del-lora-rango-capas-y-qlora"
CHATML_TEMPLATE = (
    "{%- if messages[0]['role'] == 'system' %}"
    "{{- '<|im_start|>system\\n' + messages[0]['content'] + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- for message in messages %}"
    "{%- if (message.role == 'user') or (message.role == 'system' and not loop.first) %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- elif message.role == 'assistant' %}"
    "{{- '<|im_start|>' + message.role + '\\n' + message.content + '<|im_end|>\\n' }}"
    "{%- endif %}"
    "{%- endfor %}"
    "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- endif %}"
)


# --------------------------------------------------------------------------- #
# Paths / config / IO
# --------------------------------------------------------------------------- #

def workspace_root() -> Path:
    return Path(__file__).resolve().parent.parent


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def load_yaml(path: str | Path) -> Dict[str, Any]:
    if yaml is None:
        raise RuntimeError("PyYAML is required to load configs")
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config is not a mapping: {path}")
    return data


def load_common(path: str | Path) -> Dict[str, Any]:
    return load_yaml(path)


def load_run_config(path: str | Path) -> Dict[str, Any]:
    return load_yaml(path)


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[Dict[str, Any]]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_json(path: str | Path, data: Any, indent: int = 2) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=indent, sort_keys=False)
        f.write("\n")


def read_json(path: str | Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def resolve_path(base: str | Path, value: str | Path) -> Path:
    p = Path(value)
    if p.is_absolute():
        return p
    return (Path(base) / p).resolve()


# --------------------------------------------------------------------------- #
# Seeds
# --------------------------------------------------------------------------- #

def set_all_seeds(seed: int = 42) -> None:
    import random
    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        pass
    try:
        import transformers
        transformers.set_seed(seed)
    except Exception:
        pass


# --------------------------------------------------------------------------- #
# Model resolution
# --------------------------------------------------------------------------- #

def _looks_like_local_path(value: str) -> bool:
    return value.startswith(("/", ".", "~")) or os.path.exists(os.path.expanduser(value))


def resolve_model_path(
    common: Dict[str, Any],
    override: Optional[str] = None,
    workspace: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Resolve model ref: explicit config/flag -> Spark local dir -> HF id local_files_only.

    Never downloads weights implicitly. The HF-id fallback is always paired with
    local_files_only=True (unless common explicitly sets local_files_only: false).
    """
    local_only = bool(common.get("local_files_only", True))
    explicit = override if override is not None else common.get("model_path")
    if explicit:
        expanded = os.path.expanduser(str(explicit))
        p = Path(expanded)
        if not p.is_absolute():
            # Relative path is resolved against workspace if it exists there,
            # otherwise against cwd.
            base = Path(workspace) if workspace is not None else workspace_root()
            cand = (base / p).resolve()
            if cand.exists():
                p = cand
        if p.exists():
            if not p.is_dir():
                raise FileNotFoundError(f"Model path is not a directory: {p}")
            return {
                "model_ref": str(p.resolve()),
                "source": "explicit_local_dir",
                "local_files_only": True,
                "exists_locally": True,
            }
        if _looks_like_local_path(str(explicit)):
            raise FileNotFoundError(f"Explicit local model path does not exist: {explicit}")
        return {
            "model_ref": str(explicit),
            "source": "explicit_hf_id_local_cache",
            "local_files_only": local_only,
            "exists_locally": False,
        }

    spark_local = common.get("spark_local_model_path")
    if spark_local:
        sp = Path(os.path.expanduser(str(spark_local)))
        if sp.is_dir() and (sp / "config.json").exists():
            return {
                "model_ref": str(sp),
                "source": "spark_local_dir",
                "local_files_only": True,
                "exists_locally": True,
            }

    model_id = common.get("model_id")
    if not model_id:
        raise ValueError("No model_id/model_path configured")
    return {
        "model_ref": str(model_id),
        "source": "hf_id_local_files_only",
        "local_files_only": local_only,
        "exists_locally": False,
    }


def resolve_audit_tokenizer(
    common: Dict[str, Any],
    workspace: Optional[str | Path] = None,
    override: Optional[str] = None,
) -> Dict[str, Any]:
    """Tokenizer resolution for offline data audit (staging cache allowed)."""
    ws = Path(workspace) if workspace is not None else workspace_root()
    if override:
        p = Path(os.path.expanduser(str(override)))
        if not p.is_absolute():
            p = (ws / p).resolve()
        return {
            "tokenizer_ref": str(p) if p.exists() else str(override),
            "source": "explicit",
            "local_files_only": True,
            "exists_locally": p.exists(),
        }
    staging_cache = ws / ".cache" / "qwen3-tokenizer"
    if (staging_cache / "tokenizer.json").exists():
        return {
            "tokenizer_ref": str(staging_cache),
            "source": "workspace_staging_cache",
            "local_files_only": True,
            "exists_locally": True,
        }
    resolved = resolve_model_path(common, workspace=ws)
    return {
        "tokenizer_ref": resolved["model_ref"],
        "source": resolved["source"],
        "local_files_only": resolved["local_files_only"],
        "exists_locally": resolved["exists_locally"],
    }


def load_tokenizer(tokenizer_ref: str, local_files_only: bool = True):
    from transformers import AutoTokenizer

    kwargs: Dict[str, Any] = {"local_files_only": local_files_only}
    tok = AutoTokenizer.from_pretrained(tokenizer_ref, **kwargs)
    # Qwen instruct models normally ship pad_token=<|endoftext|>; add a safe fallback.
    if tok.pad_token is None:
        if tok.eos_token is not None:
            tok.pad_token = tok.eos_token
        else:
            tok.add_special_tokens({"pad_token": "<|pad|>"})
    return tok


def tokenizer_to_dict(tokenizer) -> Dict[str, Any]:
    return {
        "name_or_path": getattr(tokenizer, "name_or_path", None),
        "class": tokenizer.__class__.__name__,
        "vocab_size": len(tokenizer),
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "chat_template_sha256": sha256_text(tokenizer.chat_template or ""),
    }


# --------------------------------------------------------------------------- #
# ChatML formatting + loss masking
# --------------------------------------------------------------------------- #

def build_chatml_with_spans(messages: Sequence[Dict[str, str]]) -> Tuple[str, List[Dict[str, Any]]]:
    """Construct canonical Qwen ChatML text and character spans per message.

    Matches Qwen3-4B-Instruct-2507 chat_template for system-first conversations:
      <|im_start|>role\\ncontent<|im_end|>\\n
    """
    if not messages:
        raise ValueError("messages is empty")
    parts: List[str] = []
    spans: List[Dict[str, Any]] = []
    cursor = 0
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role not in ("system", "user", "assistant"):
            raise ValueError(f"Unsupported role: {role}")
        header = f"<|im_start|>{role}\n"
        parts.append(header)
        cursor += len(header)
        content_start = cursor
        parts.append(content)
        cursor += len(content)
        content_end = cursor
        end_tok = "<|im_end|>"
        parts.append(end_tok)
        cursor += len(end_tok)
        end_end = cursor
        parts.append("\n")
        cursor += 1
        spans.append({
            "role": role,
            "header_start": content_start - len(header),
            "content_start": content_start,
            "content_end": content_end,
            "end_start": content_end,
            "end_end": end_end,
            "full_start": content_start - len(header),
            "full_end": end_end + 1,
        })
    return "".join(parts), spans


def render_chatml(messages: Sequence[Dict[str, str]]) -> str:
    text, _ = build_chatml_with_spans(messages)
    return text


def render_prompt(messages: Sequence[Dict[str, str]]) -> str:
    """Prompt for generation up to (not including) the final assistant message."""
    return render_chatml(messages) + "<|im_start|>assistant\n"


def verify_chat_template_matches(tokenizer, messages: Sequence[Dict[str, str]]) -> bool:
    """True if manual ChatML equals tokenizer.apply_chat_template output."""
    if not getattr(tokenizer, "chat_template", None):
        return True
    try:
        rendered = tokenizer.apply_chat_template(
            list(messages), tokenize=False, add_generation_prompt=False
        )
    except Exception:
        return False
    return rendered == render_chatml(messages)


def encode_messages_with_masking(
    messages: Sequence[Dict[str, str]],
    tokenizer,
    max_seq_length: int = 1024,
) -> Dict[str, Any]:
    """Tokenize a ChatML conversation with prompt loss masking.

    labels = -100 on every system and user token (headers, content, delimiters)
    and on the trailing newline after assistant <|im_end|>.
    labels = input_ids on assistant content tokens and the assistant <|im_end|>.
    """
    text, spans = build_chatml_with_spans(messages)
    enc = tokenizer(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
        truncation=False,
    )
    ids = list(enc["input_ids"])
    offsets = list(enc["offset_mapping"])
    if len(ids) != len(offsets):
        raise RuntimeError("Tokenizer offset mapping length mismatch")

    assistant_spans = [
        (s["content_start"], s["end_end"]) for s in spans if s["role"] == "assistant"
    ]
    masked_spans = [
        (s["full_start"], s["content_start"]) for s in spans if s["role"] != "assistant"
    ] + [
        (s["end_end"], s["full_end"]) for s in spans if s["role"] != "assistant"
    ]

    labels: List[int] = [-100] * len(ids)
    token_roles: List[str] = []
    for i, (s, e) in enumerate(offsets):
        role = "other"
        for r in spans:
            if r["role"] == "assistant":
                # Supervise assistant content + <|im_end|>.
                if s < r["end_end"] and e > r["content_start"]:
                    role = "assistant_labeled"
                    break
            if s < r["full_end"] and e > r["full_start"] and not (
                s >= r["content_start"] and e <= r["end_end"]
            ):
                role = "prompt_masked"
        if role == "other":
            # Tokens that fall strictly inside a non-assistant span are prompt tokens.
            for r in spans:
                if r["role"] != "assistant" and s < r["end_end"] and e > r["content_start"]:
                    role = "prompt_masked"
                    break
        token_roles.append(role)
        if role == "assistant_labeled":
            labels[i] = ids[i]

    # Explicit invariant checks on non-assistant spans: every token overlapping
    # system/user content or headers must be masked (-100).
    for r in spans:
        if r["role"] == "assistant":
            continue
        for i, (s, e) in enumerate(offsets):
            token_touches = (s < r["full_end"] and e > r["full_start"])
            token_only_inside = (s >= r["content_start"] and e <= r["end_end"])
            if token_touches and not token_only_inside:
                if labels[i] != -100:
                    raise AssertionError(
                        f"Prompt token {i} ({tokenizer.decode([ids[i]])!r}) in role "
                        f"{r['role']} was not masked"
                    )

    truncated = len(ids) > max_seq_length
    if truncated:
        ids = ids[:max_seq_length]
        labels = labels[:max_seq_length]

    input_ids = ids
    attention_mask = [1] * len(input_ids)
    labeled_count = sum(1 for x in labels if x != -100)
    prompt_masked_count = len(labels) - labeled_count
    if labeled_count == 0:
        raise ValueError("No supervised assistant tokens after truncation/masking")

    # Verify masked coverage on message spans before truncation.
    system_user_all_masked = True
    for r in spans:
        if r["role"] == "assistant":
            continue
        for i, (s, e) in enumerate(offsets[: len(labels)]):
            token_only_inside = (s >= r["content_start"] and e <= r["end_end"])
            token_touches = (s < r["full_end"] and e > r["full_start"])
            if token_touches and not token_only_inside and labels[i] != -100:
                system_user_all_masked = False

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "text": text,
        "full_token_length": len(enc["input_ids"]),
        "truncated": truncated,
        "labeled_tokens": labeled_count,
        "masked_tokens": prompt_masked_count,
        "system_user_all_masked": system_user_all_masked,
        "verified": system_user_all_masked and labeled_count > 0,
    }


def make_generation_prompt_ids(
    prompt_messages: Sequence[Dict[str, str]], tokenizer
) -> List[int]:
    text = render_prompt(prompt_messages)
    enc = tokenizer(text, add_special_tokens=False, truncation=False)
    return list(enc["input_ids"])


# --------------------------------------------------------------------------- #
# JSON task metric parsing
# --------------------------------------------------------------------------- #

def strip_code_fences(text: str) -> str:
    t = (text or "").strip()
    if t.startswith("```"):
        t = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", t)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _extract_json_object(text: str) -> Tuple[Optional[Any], str]:
    t = strip_code_fences(text)
    if not t:
        return None, "empty_output"
    try:
        return json.loads(t), ""
    except Exception:
        pass
    # Try first balanced JSON object/array substring.
    start = min([i for i in (t.find("{"), t.find("[")) if i != -1], default=-1)
    if start != -1:
        for end in range(len(t), start, -1):
            if t[end - 1] in "}]":
                candidate = t[start:end]
                try:
                    return json.loads(candidate), ""
                except Exception:
                    continue
    if t.count("{") > t.count("}") or t.count("[") > t.count("]"):
        return None, "truncated_json"
    return None, "invalid_json"


def canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def flatten_json(obj: Any, prefix: str = "") -> Dict[str, str]:
    """Flatten JSON into path -> canonical scalar/container-leaf map for F1."""
    out: Dict[str, str] = {}
    if isinstance(obj, dict):
        if not obj:
            out[prefix or "$"] = "{}"
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_json(v, key))
    elif isinstance(obj, list):
        if not obj:
            out[prefix or "$"] = "[]"
        for i, v in enumerate(obj):
            out.update(flatten_json(v, f"{prefix}[{i}]"))
    else:
        if isinstance(obj, bool):
            out[prefix or "$"] = "true" if obj else "false"
        elif obj is None:
            out[prefix or "$"] = "null"
        elif isinstance(obj, float) and obj.is_integer():
            out[prefix or "$"] = str(int(obj))
        else:
            out[prefix or "$"] = str(obj)
    return out


def json_field_f1(gold_obj: Any, pred_obj: Any) -> Dict[str, float]:
    g = flatten_json(gold_obj)
    p = flatten_json(pred_obj)
    if not g and not p:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 0, "gold_fields": 0, "pred_fields": 0}
    tp = sum(1 for k, v in g.items() if p.get(k) == v)
    precision = tp / len(p) if p else 0.0
    recall = tp / len(g) if g else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "gold_fields": len(g),
        "pred_fields": len(p),
    }


def classify_json_error(gold_obj: Any, pred_obj: Any) -> str:
    if isinstance(gold_obj, dict) and isinstance(pred_obj, dict):
        gk = set(gold_obj)
        pk = set(pred_obj)
        if gk != pk:
            if gk - pk and not (pk - gk):
                return "missing_fields"
            if pk - gk and not (gk - pk):
                return "extra_fields"
            return "key_mismatch"
        for k in sorted(gk):
            if canonical_json(gold_obj[k]) != canonical_json(pred_obj[k]):
                return "wrong_field_value"
        return "none"
    if type(gold_obj) is not type(pred_obj):
        return "wrong_type"
    return "wrong_value"


def evaluate_json_prediction(gold_text: str, pred_text: str) -> Dict[str, Any]:
    gold_obj, gold_err = _extract_json_object(gold_text)
    if gold_obj is None:
        raise ValueError(f"Gold is not valid JSON ({gold_err}): {gold_text[:200]!r}")
    pred_obj, pred_err = _extract_json_object(pred_text)
    if pred_obj is None:
        return {
            "exact_match": False,
            "json_syntax_valid": False,
            "field_f1": 0.0,
            "field_precision": 0.0,
            "field_recall": 0.0,
            "error_type": pred_err,
            "gold_fields": len(flatten_json(gold_obj)),
            "pred_fields": 0,
        }
    exact = canonical_json(gold_obj) == canonical_json(pred_obj)
    f1_info = json_field_f1(gold_obj, pred_obj)
    error_type = "none" if exact else classify_json_error(gold_obj, pred_obj)
    return {
        "exact_match": bool(exact),
        "json_syntax_valid": True,
        "field_f1": float(f1_info["f1"]),
        "field_precision": float(f1_info["precision"]),
        "field_recall": float(f1_info["recall"]),
        "error_type": error_type,
        "gold_fields": int(f1_info["gold_fields"]),
        "pred_fields": int(f1_info["pred_fields"]),
    }


# --------------------------------------------------------------------------- #
# Canary analysis
# --------------------------------------------------------------------------- #

def analyze_repetition(token_ids: Sequence[int], text: str = "") -> Dict[str, Any]:
    ids = list(token_ids)
    n = len(ids)
    if n == 0:
        return {
            "generated_tokens": 0,
            "unique_token_ratio": 0.0,
            "repeated_4gram_fraction": 0.0,
            "loop_detected": True,
            "max_token_repeat": 0,
        }
    unique_ratio = len(set(ids)) / n
    if n >= 4:
        grams = [tuple(ids[i:i + 4]) for i in range(n - 3)]
        counts = Counter(grams)
        repeated = sum(c - 1 for c in counts.values() if c > 1)
        repeated_frac = repeated / len(grams)
    else:
        repeated_frac = 0.0
    token_counts = Counter(ids)
    max_repeat = max(token_counts.values()) if token_counts else 0
    # A degenerate loop repeats a token very heavily or repeats 4-grams constantly.
    loop_detected = bool(
        (n >= 16 and repeated_frac > 0.5)
        or (n >= 16 and unique_ratio < 0.25)
        or (n >= 24 and max_repeat / n > 0.5)
    )
    return {
        "generated_tokens": n,
        "unique_token_ratio": round(unique_ratio, 6),
        "repeated_4gram_fraction": round(repeated_frac, 6),
        "max_token_repeat": int(max_repeat),
        "loop_detected": loop_detected,
    }


# --------------------------------------------------------------------------- #
# Tiny random Qwen3 model + tiny tokenizer (CPU dry-run only)
# --------------------------------------------------------------------------- #

def _tiny_corpus_texts(data_path: Optional[str | Path], max_rows: int = 800) -> List[str]:
    texts: List[str] = []
    if data_path and Path(data_path).exists():
        with open(data_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if i >= max_rows:
                    break
                row = json.loads(line)
                for m in row.get("messages", []):
                    texts.append(str(m.get("content", "")))
    if not texts:
        texts = [
            "You are a helpful technical assistant. Return compact JSON only.",
            "Extract fields from the request and reply with valid JSON.",
            '{"status":"ok","category":"network_timeout","severity":"high"}',
        ]
    return texts


def create_tiny_qwen3_model_and_tokenizer(
    dest_dir: str | Path,
    data_path: Optional[str | Path] = None,
    seed: int = 42,
    vocab_size: int = 2048,
) -> Dict[str, Any]:
    """Create and save a tiny randomly initialized Qwen3Config model + tokenizer.

    This is only for CPU dry-runs. It is intentionally tiny (<1M params) and must
    never be mistaken for real model results.
    """
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    texts = _tiny_corpus_texts(data_path)
    tok_backend = Tokenizer(models.BPE())
    tok_backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok_backend.decoder = decoders.ByteLevel()
    specials = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=specials,
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok_backend.train_from_iterator(texts, trainer=trainer)
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        eos_token="<|im_end|>",
        pad_token="<|endoftext|>",
        unk_token="<|endoftext|>",
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
        chat_template=CHATML_TEMPLATE,
    )
    # Ensure added special tokens resolve to single IDs.
    assert tokenizer.convert_tokens_to_ids("<|im_start|>") != tokenizer.unk_token_id
    assert tokenizer.convert_tokens_to_ids("<|im_end|>") != tokenizer.unk_token_id
    tokenizer.save_pretrained(dest)

    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=len(tokenizer),
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=2048,
        rms_norm_eps=1e-6,
        rope_theta=1000000.0,
        attention_bias=False,
        tie_word_embeddings=True,
        use_cache=True,
        hidden_act="silu",
        initializer_range=0.02,
        bos_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    model = Qwen3ForCausalLM(config)
    total_params = sum(p.numel() for p in model.parameters())
    model.save_pretrained(dest, safe_serialization=True)
    marker = {
        "kind": "tiny_random_qwen3config_cpu_dry_run_only",
        "random_init": True,
        "seed": seed,
        "created_at": now_iso(),
        "params": int(total_params),
        "config": {
            "vocab_size": config.vocab_size,
            "hidden_size": config.hidden_size,
            "intermediate_size": config.intermediate_size,
            "num_hidden_layers": config.num_hidden_layers,
            "num_attention_heads": config.num_attention_heads,
            "num_key_value_heads": config.num_key_value_heads,
            "head_dim": config.head_dim,
        },
        "note": "Randomly initialized tiny Qwen3Config for CPU pipeline dry-runs; NOT real model weights.",
    }
    write_json(dest / "exp04_tiny_model.json", marker)
    return marker


def assert_is_tiny_model_dir(model_path: str | Path) -> Dict[str, Any]:
    marker = Path(model_path) / "exp04_tiny_model.json"
    if not marker.exists():
        raise RuntimeError(
            f"Dry-run requires a tiny model directory with exp04_tiny_model.json: {model_path}"
        )
    data = read_json(marker)
    if data.get("params", 0) > 20_000_000:
        raise RuntimeError(f"Tiny model too large for dry-run: {data.get('params')} params")
    return data


# --------------------------------------------------------------------------- #
# Config invariants
# --------------------------------------------------------------------------- #

REQUIRED_TARGETS_ALL = [
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
]
REQUIRED_TARGETS_L1 = ["q_proj", "v_proj"]


def assert_training_invariants(common: Dict[str, Any], run_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Hard-assert EXP-04 frozen invariants before any training step."""
    errors: List[str] = []

    def check_eq(name: str, got: Any, expected: Any, tol: float = 0.0) -> None:
        if isinstance(expected, float):
            if got is None or not math.isclose(float(got), float(expected), rel_tol=0, abs_tol=tol or 1e-12):
                errors.append(f"{name}: got {got!r}, expected {expected!r}")
        elif got != expected:
            errors.append(f"{name}: got {got!r}, expected {expected!r}")

    r = int(run_cfg.get("r", 0))
    alpha = int(run_cfg.get("lora_alpha", 0))
    required_ratio = float(common.get("alpha_over_r_required", 2.0))
    ratio_actual = alpha / r if r else float("nan")
    if r <= 0 or not math.isclose(ratio_actual, required_ratio, rel_tol=0, abs_tol=1e-9):
        errors.append(
            f"alpha/r must equal {required_ratio}: got lora_alpha={alpha}, r={r}, ratio={ratio_actual}"
        )
    dropout = float(run_cfg.get("lora_dropout", common.get("lora_dropout")))
    check_eq("lora_dropout", dropout, float(common.get("lora_dropout", 0.05)), 1e-12)
    check_eq("lora_dropout_expected_0.05", dropout, 0.05, 1e-12)
    check_eq("max_seq_length", int(common["max_seq_length"]), 1024)
    bs = int(common["per_device_train_batch_size"])
    ga = int(common["gradient_accumulation_steps"])
    eff = bs * ga
    check_eq("effective_batch_size_calc", eff, 16)
    check_eq("effective_batch_size_cfg", int(common["effective_batch_size"]), eff)
    check_eq("num_train_epochs", float(common["num_train_epochs"]), 2.0, 1e-12)
    check_eq("learning_rate", float(common["learning_rate"]), 2e-4, 1e-15)
    check_eq("warmup_ratio", float(common["warmup_ratio"]), 0.05, 1e-12)
    check_eq("eval_steps", int(common["eval_steps"]), 20)
    if not bool(common.get("gradient_checkpointing", False)):
        errors.append("gradient_checkpointing must be true")

    run_id = run_cfg.get("run_id")
    targets = list(run_cfg.get("target_modules", []))
    if run_id == "L1":
        check_eq("L1_target_modules", targets, REQUIRED_TARGETS_L1)
    elif run_id in ("L2", "L3", "L4"):
        check_eq(f"{run_id}_target_modules", targets, REQUIRED_TARGETS_ALL)
    if run_id in ("L1", "L2", "L3") and bool(run_cfg.get("quant_4bit", False)):
        errors.append(f"{run_id} must not be quantized")
    if run_id == "L4":
        if not bool(run_cfg.get("quant_4bit", False)):
            errors.append("L4 must set quant_4bit: true")
        check_eq("L4_bnb_quant_type", run_cfg.get("bnb_4bit_quant_type"), "nf4")
        if not bool(run_cfg.get("bnb_4bit_use_double_quant", False)):
            errors.append("L4 must enable bnb_4bit_use_double_quant")
        check_eq("L4_compute_dtype", str(run_cfg.get("bnb_4bit_compute_dtype")), "bfloat16")
    if run_id == "L1":
        check_eq("L1_r", r, 8)
        check_eq("L1_alpha", alpha, 16)
    elif run_id in ("L2", "L4"):
        check_eq(f"{run_id}_r", r, 16)
        check_eq(f"{run_id}_alpha", alpha, 32)
    elif run_id == "L3":
        check_eq("L3_r", r, 64)
        check_eq("L3_alpha", alpha, 128)

    if errors:
        raise AssertionError("EXP-04 invariant check failed:\n - " + "\n - ".join(errors))
    return {
        "alpha_over_r": ratio_actual,
        "effective_batch_size": eff,
        "max_seq_length": int(common["max_seq_length"]),
        "num_train_epochs": float(common["num_train_epochs"]),
        "learning_rate": float(common["learning_rate"]),
        "warmup_ratio": float(common["warmup_ratio"]),
        "lora_dropout": dropout,
        "eval_steps": int(common["eval_steps"]),
        "target_modules": targets,
        "r": r,
        "lora_alpha": alpha,
    }


def count_parameters(model) -> Dict[str, Any]:
    total = 0
    trainable = 0
    for p in model.parameters():
        n = p.numel()
        total += n
        if p.requires_grad:
            trainable += n
    return {
        "trainable_params_count": int(trainable),
        "total_params_count": int(total),
        "trainable_params_pct": round(100.0 * trainable / total, 6) if total else 0.0,
    }


def adapter_size_mb(adapter_dir: str | Path) -> Dict[str, Any]:
    p = Path(adapter_dir)
    if not p.exists():
        return {"adapter_size_mb": 0.0, "adapter_bytes": 0, "adapter_files": {}}
    files: Dict[str, int] = {}
    total = 0
    for f in sorted(p.rglob("*")):
        if f.is_file():
            size = f.stat().st_size
            files[str(f.relative_to(p))] = size
            total += size
    return {
        "adapter_size_mb": round(total / (1024.0 * 1024.0), 6),
        "adapter_bytes": int(total),
        "adapter_files": files,
    }


# --------------------------------------------------------------------------- #
# Hardware / telemetry helpers
# --------------------------------------------------------------------------- #

def _read_meminfo() -> Dict[str, int]:
    info: Dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 2 and parts[0].endswith(":"):
                    try:
                        info[parts[0][:-1]] = int(parts[1])
                    except ValueError:
                        pass
    except OSError:
        pass
    return info


def memory_snapshot_gb() -> Dict[str, Any]:
    mem = _read_meminfo()
    try:
        import psutil

        vm = psutil.virtual_memory()
        total = vm.total
        available = vm.available
        used = vm.used
        psutil_available = vm.available
    except Exception:
        total = mem.get("MemTotal", 0) * 1024
        available = mem.get("MemAvailable", 0) * 1024
        used = (mem.get("MemTotal", 0) - mem.get("MemAvailable", 0)) * 1024
        psutil_available = available
    gib = float(1024 ** 3)
    # MemAvailable from /proc/meminfo is authoritative for the plan's live gate.
    mem_available_kb = mem.get("MemAvailable")
    live_available_bytes = mem_available_kb * 1024 if mem_available_kb is not None else psutil_available
    return {
        "total_ram_gb": round(total / gib, 3),
        "used_ram_gb": round(used / gib, 3),
        "available_ram_gb": round(live_available_bytes / gib, 3),
        "psutil_available_gb": round(psutil_available / gib, 3),
        "swap_total_gb": round(mem.get("SwapTotal", 0) * 1024 / gib, 3),
        "swap_free_gb": round(mem.get("SwapFree", 0) * 1024 / gib, 3),
        "source": "/proc/meminfo MemAvailable + psutil.virtual_memory",
    }


def hardware_snapshot() -> Dict[str, Any]:
    snap: Dict[str, Any] = {
        "captured_at": now_iso(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "python_version": sys.version,
        "cpu_count": os.cpu_count(),
        "memory": memory_snapshot_gb(),
    }
    try:
        free_out = subprocess.run(
            ["free", "-h"], capture_output=True, text=True, timeout=5
        ).stdout.strip()
        snap["free_h"] = free_out
    except Exception as e:
        snap["free_h_error"] = str(e)
    try:
        import torch

        snap["torch_version"] = torch.__version__
        snap["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            snap["cuda_device_count"] = torch.cuda.device_count()
            snap["cuda_device_name"] = torch.cuda.get_device_name(0)
            snap["cuda_version"] = getattr(torch.version, "cuda", None)
            snap["cuda_bf16_supported"] = bool(torch.cuda.is_bf16_supported())
            try:
                snap["cuda_capability"] = list(torch.cuda.get_device_capability(0))
            except Exception:
                pass
    except Exception as e:
        snap["torch_error"] = str(e)
    try:
        import psutil

        snap["psutil_version"] = psutil.__version__
    except Exception:
        pass
    for pkg in ("transformers", "peft", "datasets", "accelerate", "tokenizers", "safetensors", "sklearn", "numpy", "yaml"):
        try:
            mod = __import__(pkg)
            snap[f"{pkg}_version"] = getattr(mod, "__version__", "unknown")
        except Exception:
            snap[f"{pkg}_version"] = None
    try:
        bnb = __import__("bitsandbytes")
        snap["bitsandbytes_version"] = getattr(bnb, "__version__", "unknown")
    except Exception:
        snap["bitsandbytes_version"] = None
    try:
        nv = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv"],
            capture_output=True, text=True, timeout=8,
        )
        snap["nvidia_smi"] = nv.stdout.strip() if nv.returncode == 0 else None
    except Exception:
        snap["nvidia_smi"] = None
    return snap


def git_commit(workspace: str | Path) -> Dict[str, Any]:
    ws = str(workspace)
    for cwd in (ws, str(Path(ws).parent), str(Path(__file__).resolve().parents[4])):
        try:
            out = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, timeout=5
            )
            if out.returncode == 0 and out.stdout.strip():
                return {"commit": out.stdout.strip(), "cwd": cwd}
        except Exception:
            continue
    return {"commit": "unavailable", "detail": "git rev-parse HEAD failed or no commits yet"}


class MemoryMonitor:
    """Background sampler for psutil process RSS + torch CUDA peak."""

    def __init__(self, interval_sec: float = 0.25):
        self.interval_sec = interval_sec
        self.peak_rss_bytes = 0
        self.baseline_rss_bytes = 0
        self.peak_cuda_allocated_bytes = 0
        self.peak_cuda_reserved_bytes = 0
        self.samples = 0
        self._stop = False
        self._thread = None
        self._proc = None

    def _sample(self) -> None:
        try:
            import psutil

            if self._proc is None:
                self._proc = psutil.Process()
            rss = self._proc.memory_info().rss
            if rss > self.peak_rss_bytes:
                self.peak_rss_bytes = rss
            self.samples += 1
            try:
                import torch

                if torch.cuda.is_available():
                    alloc = int(torch.cuda.max_memory_allocated())
                    res = int(torch.cuda.max_memory_reserved())
                    if alloc > self.peak_cuda_allocated_bytes:
                        self.peak_cuda_allocated_bytes = alloc
                    if res > self.peak_cuda_reserved_bytes:
                        self.peak_cuda_reserved_bytes = res
            except Exception:
                pass
        except Exception:
            pass

    def start(self) -> None:
        import threading
        import time as _time

        try:
            import psutil

            self._proc = psutil.Process()
            self.baseline_rss_bytes = self._proc.memory_info().rss
            self.peak_rss_bytes = self.baseline_rss_bytes
        except Exception:
            pass
        self._stop = False

        def loop() -> None:
            while not self._stop:
                self._sample()
                _time.sleep(self.interval_sec)
            self._sample()

        self._thread = threading.Thread(target=loop, daemon=True)
        self._thread.start()

    def stop(self) -> "MemoryMonitor":
        self._stop = True
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._sample()
        return self

    @staticmethod
    def _gb(n: int) -> float:
        return round(n / (1024 ** 3), 6)

    def summary(self) -> Dict[str, Any]:
        peak_rss_gb = self._gb(self.peak_rss_bytes)
        peak_cuda_gb = self._gb(self.peak_cuda_allocated_bytes)
        peak_cuda_res_gb = self._gb(self.peak_cuda_reserved_bytes)
        # On DGX Spark unified memory, host RSS + CUDA allocator reflect distinct
        # accounting buckets; sum is a conservative upper bound for the ceiling gate.
        peak_unified = round(peak_rss_gb + peak_cuda_gb, 6)
        return {
            "baseline_rss_gb": self._gb(self.baseline_rss_bytes),
            "peak_process_rss_gb": peak_rss_gb,
            "peak_cuda_allocated_gb": peak_cuda_gb,
            "peak_cuda_reserved_gb": peak_cuda_res_gb,
            "peak_unified_rss_gb": peak_unified,
            "peak_memory_gb": peak_unified,
            "unified_formula": "peak_process_rss_gb + peak_cuda_allocated_gb (conservative upper bound)",
            "samples": self.samples,
        }


def disable_sampling_generation_config(model) -> None:
    """Force deterministic greedy generation (temperature=0; top_p/top_k disabled)."""
    candidates = [model]
    try:
        if hasattr(model, "get_base_model"):
            base = model.get_base_model()
            candidates.append(base)
            candidates.append(getattr(base, "model", None))
        else:
            candidates.append(getattr(model, "base_model", None))
            candidates.append(getattr(getattr(model, "base_model", None), "model", None))
    except Exception:
        pass
    for obj in candidates:
        if obj is None:
            continue
        gc = getattr(obj, "generation_config", None)
        if gc is None:
            continue
        try:
            gc.do_sample = False
            gc.temperature = None
            gc.top_p = None
            gc.top_k = None
            gc.num_beams = 1
            gc.repetition_penalty = 1.0
        except Exception:
            pass


def cleanup_cuda() -> None:
    try:
        import gc
        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
