#!/usr/bin/env python3
"""Unit tests for EXP-04 shared logic (stdlib unittest, no GPU)."""

from __future__ import annotations

import copy
import importlib.util
import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from exp04_common import (  # noqa: E402
    analyze_repetition,
    assert_training_invariants,
    encode_messages_with_masking,
    evaluate_json_prediction,
    load_common,
    load_run_config,
    load_tokenizer,
    verify_chat_template_matches,
    workspace_root,
)


def _tokenizer_path() -> Path:
    ws = workspace_root()
    staging = ws / ".cache" / "qwen3-tokenizer"
    if (staging / "tokenizer.json").exists():
        return staging
    tiny = ws / "results" / "dry_run" / "tiny_model"
    if (tiny / "tokenizer.json").exists():
        return tiny
    raise unittest.SkipTest("No local tokenizer available for masking tests")


class TestLossMasking(unittest.TestCase):
    def test_qwen_chatml_template_and_masking(self):
        tok = load_tokenizer(str(_tokenizer_path()), local_files_only=True)
        messages = [
            {"role": "system", "content": "System instruction: return JSON only."},
            {"role": "user", "content": "Extract fields from the request."},
            {"role": "assistant", "content": '{"status":"ok","count":2}'},
            {"role": "user", "content": "Now add reviewed true."},
            {"role": "assistant", "content": '{"status":"ok","count":2,"reviewed":true}'},
        ]
        self.assertTrue(verify_chat_template_matches(tok, messages))
        enc = encode_messages_with_masking(messages, tok, max_seq_length=1024)
        self.assertTrue(enc["verified"])
        self.assertTrue(enc["system_user_all_masked"])
        self.assertGreater(enc["labeled_tokens"], 0)
        self.assertGreater(enc["masked_tokens"], 0)
        # Every system/user token must be -100; reconstruct char spans to verify.
        from exp04_common import build_chatml_with_spans

        text, spans = build_chatml_with_spans(messages)
        raw = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = raw["input_ids"]
        offsets = raw["offset_mapping"]
        labels = enc["labels"]
        for span in spans:
            if span["role"] == "assistant":
                continue
            for i, (s, e) in enumerate(offsets[: len(labels)]):
                # Tokens whose span overlaps prompt content/header/delimiter region.
                in_system_user = s < span["end_end"] and e > span["content_start"]
                in_assistant = False
                for a in spans:
                    if a["role"] == "assistant":
                        if s < a["end_end"] and e > a["content_start"]:
                            in_assistant = True
                if in_system_user and not in_assistant:
                    self.assertEqual(labels[i], -100, msg=f"token {i} role {span['role']} not masked")
        labeled_text = tok.decode([x for x in labels if x != -100], skip_special_tokens=False)
        self.assertIn('{"status":"ok","count":2}', labeled_text)
        self.assertIn('"reviewed":true', labeled_text)
        self.assertNotIn("System instruction", labeled_text)
        self.assertNotIn("Now add reviewed true", labeled_text)
        masked_text = tok.decode([x for x, l in zip(enc["input_ids"], labels) if l == -100], skip_special_tokens=False)
        self.assertIn("System instruction", masked_text)
        self.assertIn("Now add reviewed true", masked_text)
        self.assertNotIn('{"status":"ok"', masked_text)

    def test_tiny_tokenizer_masking(self):
        tiny = workspace_root() / "results" / "dry_run" / "tiny_model"
        if not (tiny / "exp04_tiny_model.json").exists():
            self.skipTest("tiny model dir not created yet")
        tok = load_tokenizer(str(tiny), local_files_only=True)
        messages = [
            {"role": "system", "content": "Strict JSON only."},
            {"role": "user", "content": "Return status ok."},
            {"role": "assistant", "content": '{"status":"ok"}'},
        ]
        enc = encode_messages_with_masking(messages, tok, max_seq_length=1024)
        self.assertTrue(enc["verified"])
        self.assertTrue(enc["system_user_all_masked"])
        self.assertGreater(enc["labeled_tokens"], 0)
        self.assertGreater(enc["masked_tokens"], 0)


class TestJsonMetricParser(unittest.TestCase):
    def test_exact_match_ignores_key_order_and_whitespace(self):
        gold = '{"a":1,"b":[1,2],"ok":true}'
        pred = '```json\n{ "ok": true, "b": [1, 2], "a": 1 }\n```'
        r = evaluate_json_prediction(gold, pred)
        self.assertTrue(r["exact_match"])
        self.assertTrue(r["json_syntax_valid"])
        self.assertEqual(r["field_f1"], 1.0)
        self.assertEqual(r["error_type"], "none")

    def test_invalid_and_empty(self):
        r = evaluate_json_prediction('{"a":1}', "not json at all")
        self.assertFalse(r["exact_match"])
        self.assertFalse(r["json_syntax_valid"])
        self.assertEqual(r["error_type"], "invalid_json")
        r2 = evaluate_json_prediction('{"a":1}', "   ")
        self.assertEqual(r2["error_type"], "empty_output")
        r3 = evaluate_json_prediction('{"a":1}', '{"a":1')
        self.assertEqual(r3["error_type"], "truncated_json")

    def test_partial_fields_f1_and_error_types(self):
        gold = '{"a":1,"b":[1,2]}'
        pred = '{"a":1,"b":[1,3]}'
        r = evaluate_json_prediction(gold, pred)
        self.assertFalse(r["exact_match"])
        self.assertTrue(r["json_syntax_valid"])
        self.assertAlmostEqual(r["field_f1"], 2.0 / 3.0, places=6)
        self.assertEqual(r["error_type"], "wrong_field_value")
        r_missing = evaluate_json_prediction(gold, '{"a":1}')
        self.assertEqual(r_missing["error_type"], "missing_fields")
        r_extra = evaluate_json_prediction(gold, '{"a":1,"b":[1,2],"c":3}')
        self.assertEqual(r_extra["error_type"], "extra_fields")
        r_key = evaluate_json_prediction(gold, '{"a":1,"c":3}')
        self.assertEqual(r_key["error_type"], "key_mismatch")


class TestInvariantsAndCanary(unittest.TestCase):
    def test_all_run_configs_pass_invariants(self):
        ws = workspace_root()
        common = load_common(ws / "configs" / "exp04_common.yaml")
        for rid in ("L1", "L2", "L3", "L4"):
            run = load_run_config(ws / "configs" / "runs" / f"{rid}.yaml")
            inv = assert_training_invariants(common, run)
            self.assertEqual(inv["alpha_over_r"], 2.0)
            self.assertEqual(inv["effective_batch_size"], 16)

    def test_bad_alpha_ratio_rejected(self):
        ws = workspace_root()
        common = load_common(ws / "configs" / "exp04_common.yaml")
        run = load_run_config(ws / "configs" / "runs" / "L2.yaml")
        bad = copy.deepcopy(run)
        bad["lora_alpha"] = 24  # ratio 1.5
        with self.assertRaises(AssertionError):
            assert_training_invariants(common, bad)

    def test_canary_repetition_detector(self):
        loop = analyze_repetition([5] * 32)
        self.assertTrue(loop["loop_detected"])
        self.assertGreater(loop["repeated_4gram_fraction"], 0.5)
        diverse = analyze_repetition(list(range(40)))
        self.assertFalse(diverse["loop_detected"])
        self.assertGreater(diverse["unique_token_ratio"], 0.9)

    def test_nf4_merge_safety_refuses_quantized_module(self):
        path = SCRIPT_DIR / "04_merge_benchmark.py"
        spec = importlib.util.spec_from_file_location("exp04_merge_benchmark", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)  # type: ignore[union-attr]
        import torch
        from types import SimpleNamespace

        class Linear4bit(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(2, 2))

        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.proj = Linear4bit()
                self.config = SimpleNamespace(quantization_config=None)

        fake = FakeModel()
        adapter_dir = workspace_root() / "results" / "dry_run" / "_nonexistent_adapter"
        with self.assertRaises(RuntimeError) as ctx:
            mod.assert_safe_to_merge(fake, adapter_dir)
        self.assertIn("NF4 MERGE SAFETY", str(ctx.exception))


if __name__ == "__main__":
    unittest.main(verbosity=2)
