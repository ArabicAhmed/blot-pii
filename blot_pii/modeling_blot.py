"""Self-contained Hugging Face PyTorch implementation of Blot-PII.

Compatible with:
  - `transformers.AutoModelForTokenClassification.from_pretrained(..., trust_remote_code=True)`
  - `transformers.pipeline("token-classification", ..., trust_remote_code=True)`
  - High-level calibrated inference via `model.predict(...)` and `model.redact(...)`
"""

from __future__ import annotations

import inspect
import json
import math
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import PreTrainedModel, Qwen3Config, Qwen3Model
from transformers.modeling_outputs import TokenClassifierOutput

try:
    from transformers.pipelines.base import Pipeline as _HFPipelineBase
except Exception:  # pragma: no cover
    _HFPipelineBase = object  # type: ignore[misc,assignment]

from .configuration_blot import (
    BROAD_ENTITY_TYPES,
    STRICT_ENTITY_TYPES,
    BlotPIIConfig,
    build_bioes_label_maps,
)

LENGTH_DAMPED_EXACT_ALPHA: float = 0.35

DEFAULT_OPERATING_POINTS: Dict[str, Dict[str, Any]] = {
    "default": {
        "transition_bias_background_stay": 0.0,
        "transition_bias_background_to_start": 0.0,
        "transition_bias_end_to_background": 0.0,
        "transition_bias_end_to_start": 0.0,
        "transition_bias_inside_to_continue": 0.0,
        "transition_bias_inside_to_end": 0.0,
        "tau_prob": 3.066535,
        "platt_scale": 0.629543,
        "platt_bias": 0.67899,
        "o_bias": 0.0,
        "class_biases": {},
    },
    "high_precision": {
        "transition_bias_background_stay": 0.85,
        "transition_bias_background_to_start": -0.7,
        "transition_bias_end_to_background": 0.35,
        "transition_bias_end_to_start": 0.0,
        "transition_bias_inside_to_continue": 0.0,
        "transition_bias_inside_to_end": 0.0,
        "tau_prob": 3.066535,
        "platt_scale": 0.629543,
        "platt_bias": 0.67899,
        "o_bias": 0.7,
        "class_biases": {},
    },
    "high_recall": {
        "transition_bias_background_stay": -0.6,
        "transition_bias_background_to_start": 0.5,
        "transition_bias_end_to_background": 0.0,
        "transition_bias_end_to_start": 0.0,
        "transition_bias_inside_to_continue": 0.3,
        "transition_bias_inside_to_end": 0.0,
        "tau_prob": 3.066535,
        "platt_scale": 0.629543,
        "platt_bias": 0.67899,
        "o_bias": 0.0,
        "class_biases": {},
    },
    "broad_default": {
        "transition_bias_background_stay": 0.0,
        "transition_bias_background_to_start": 0.0,
        "transition_bias_end_to_background": 0.0,
        "transition_bias_end_to_start": 0.0,
        "transition_bias_inside_to_continue": 0.0,
        "transition_bias_inside_to_end": 0.0,
        "tau_prob": 2.713196,
        "platt_scale": 0.601832,
        "platt_bias": 0.473872,
        "o_bias": 0.0,
        "class_biases": {},
    },
    "broad_high_recall": {
        "transition_bias_background_stay": 0.0,
        "transition_bias_background_to_start": 0.0,
        "transition_bias_end_to_background": 0.0,
        "transition_bias_end_to_start": 0.0,
        "transition_bias_inside_to_continue": 0.0,
        "transition_bias_inside_to_end": 0.0,
        "tau_prob": 2.713196,
        "platt_scale": 0.601832,
        "platt_bias": 0.473872,
        "o_bias": -1.3,
        "class_biases": {
            "organization": 0.36,
            "location": 0.06,
            "quasi_id": 0.27,
            "role_title": 0.18,
            "public_person": 0.24,
        },
    },
}


# ---------------------------------------------------------------------------
# Lossless Unicode NFC Normalization & Coordinate Remapping
# ---------------------------------------------------------------------------

_NFC_NON_BOUNDARY_STARTERS: frozenset[int] = frozenset(
    {
        0x09BE, 0x09D7, 0x0B3E, 0x0B56, 0x0B57, 0x0BBE, 0x0BD7, 0x0CC2,
        0x0CD5, 0x0CD6, 0x0D3E, 0x0D57, 0x0DCF, 0x0DDF, 0x0F73, 0x0F75,
        0x0F81, 0x0FB5, 0x0FB7, 0x102E, 0x1B35, 0x11127, 0x1133E, 0x11357,
        0x114B0, 0x114BA, 0x114BD, 0x115AF, 0x11930,
    }
)


def _is_nfc_cluster_boundary(ch: str, prev_cp: int) -> bool:
    cp = ord(ch)
    if cp < 0x0300:
        return True
    if unicodedata.combining(ch) != 0:
        return False
    if 0x1161 <= cp <= 0x1175 and 0x1100 <= prev_cp <= 0x1112:
        return False
    if 0x11A8 <= cp <= 0x11C2:
        if 0x1161 <= prev_cp <= 0x1175:
            return False
        if 0xAC00 <= prev_cp <= 0xD7A3 and (prev_cp - 0xAC00) % 28 == 0:
            return False
    return cp not in _NFC_NON_BOUNDARY_STARTERS


def _normalize_text_nfc_with_map(text: str) -> Tuple[str, List[int], List[int]]:
    n = len(text)
    if n == 0:
        return "", [], []
    if unicodedata.is_normalized("NFC", text):
        return text, list(range(n)), list(range(1, n + 1))

    normalize = unicodedata.normalize
    clusters: List[List[Any]] = []
    cluster_start = 0
    prev_cp = ord(text[0])
    for i in range(1, n):
        ch = text[i]
        if _is_nfc_cluster_boundary(ch, prev_cp):
            clusters.append([cluster_start, i, normalize("NFC", text[cluster_start:i])])
            cluster_start = i
        prev_cp = ord(ch)
    clusters.append([cluster_start, n, normalize("NFC", text[cluster_start:n])])

    full_nfc = normalize("NFC", text)
    joined_nfc = "".join(c[2] for c in clusters)
    if joined_nfc != full_nfc:
        while len(clusters) > 1 and joined_nfc != full_nfc:
            merged: List[List[Any]] = []
            did_merge = False
            idx = 0
            while idx < len(clusters):
                if idx + 1 < len(clusters):
                    s_a, _, norm_a = clusters[idx]
                    _, e_b, norm_b = clusters[idx + 1]
                    comb = normalize("NFC", text[s_a:e_b])
                    if comb != norm_a + norm_b:
                        merged.append([s_a, e_b, comb])
                        did_merge = True
                        idx += 2
                        continue
                merged.append(clusters[idx])
                idx += 1
            clusters = merged
            joined_nfc = "".join(c[2] for c in clusters)
            if not did_merge:
                break
        if joined_nfc != full_nfc:
            clusters = [[0, n, full_nfc]]
            joined_nfc = full_nfc

    nfc_to_raw_start: List[int] = []
    nfc_to_raw_end: List[int] = []
    for raw_s, raw_e, norm_chunk in clusters:
        norm_len = len(norm_chunk)
        if norm_len == 0:
            continue
        if norm_len == raw_e - raw_s and norm_chunk == text[raw_s:raw_e]:
            for k in range(norm_len):
                nfc_to_raw_start.append(raw_s + k)
                nfc_to_raw_end.append(raw_s + k + 1)
        else:
            nfc_to_raw_start.extend([raw_s] * norm_len)
            nfc_to_raw_end.extend([raw_e] * norm_len)
    return joined_nfc, nfc_to_raw_start, nfc_to_raw_end


def _remap_spans_from_nfc(
    spans: Sequence[Dict[str, Any]],
    nfc_to_raw_start: Sequence[int],
    nfc_to_raw_end: Sequence[int],
    raw_text: str,
) -> List[Dict[str, Any]]:
    nfc_len = len(nfc_to_raw_start)
    raw_len = len(raw_text)
    if nfc_len == 0 or raw_len == 0:
        return []
    out: List[Dict[str, Any]] = []
    for sp in spans:
        s = max(0, min(int(sp["start"]), nfc_len))
        e = max(0, min(int(sp["end"]), nfc_len))
        if e <= s:
            continue
        raw_s = max(0, min(int(nfc_to_raw_start[s]), raw_len))
        raw_e = max(raw_s, min(int(nfc_to_raw_end[e - 1]), raw_len))
        if raw_e <= raw_s:
            continue
        item = dict(sp)
        item["start"] = raw_s
        item["end"] = raw_e
        item["text"] = raw_text[raw_s:raw_e]
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# Sliding Window Splitting & Cosine Stitching
# ---------------------------------------------------------------------------

def _split_token_sliding_windows(
    all_ids: Sequence[int],
    max_length: int,
    overlap: Optional[int] = None,
) -> List[Dict[str, Any]]:
    total_tokens = len(all_ids)
    if total_tokens == 0:
        return []
    eff_max = max(1, int(max_length))
    if total_tokens <= eff_max:
        return [
            {
                "input_ids": [int(x) for x in all_ids],
                "win_start": 0,
                "win_end": total_tokens,
                "keep_l": 0,
                "keep_r": total_tokens,
            }
        ]
    if overlap is None:
        stride = max(1, eff_max // 2)
    else:
        eff_overlap = min(max(0, int(overlap)), max(0, eff_max - 1))
        stride = max(1, eff_max - eff_overlap)

    windows: List[Dict[str, Any]] = []
    pos = 0
    owned_start = 0
    while True:
        end = min(pos + eff_max, total_tokens)
        is_last = end >= total_tokens
        if is_last:
            owned_end = total_tokens
        else:
            next_pos = min(pos + stride, max(0, total_tokens - eff_max))
            if next_pos <= pos:
                owned_end = total_tokens
                is_last = True
            else:
                owned_end = max(owned_start + 1, min(end, (next_pos + end) // 2))
        windows.append(
            {
                "input_ids": [int(x) for x in all_ids[pos:end]],
                "win_start": pos,
                "win_end": end,
                "keep_l": owned_start - pos,
                "keep_r": owned_end - pos,
            }
        )
        if is_last:
            break
        pos = next_pos
        owned_start = owned_end
    return windows


def _stitch_window_tensors(
    windows: Sequence[Dict[str, Any]],
    win_tensors: Sequence[torch.Tensor],
    total_tokens: int,
    blend: str = "cosine",
) -> torch.Tensor:
    if len(windows) == 1:
        return win_tensors[0][:total_tokens].float()
    if blend == "center":
        parts = [
            t[int(w["keep_l"]) : int(w["keep_r"])].float()
            for w, t in zip(windows, win_tensors)
        ]
        return torch.cat(parts, dim=0)[:total_tokens]

    trailing = tuple(win_tensors[0].shape[1:])
    acc = np.zeros((total_tokens,) + trailing, dtype=np.float32)
    w_sum = np.zeros((total_tokens,), dtype=np.float32)
    n_win = len(windows)
    for k, (w, tensor_raw) in enumerate(zip(windows, win_tensors)):
        ws = int(w["win_start"])
        we = min(int(w["win_end"]), total_tokens)
        w_len = we - ws
        if w_len <= 0:
            continue
        arr = tensor_raw[:w_len].detach().cpu().float().numpy()
        weights = np.ones((w_len,), dtype=np.float32)
        if k > 0:
            prev_we = int(windows[k - 1]["win_end"])
            ov_l = max(0, min(w_len, prev_we - ws))
            if ov_l > 0:
                j = np.arange(ov_l, dtype=np.float32)
                weights[:ov_l] *= 0.5 * (1.0 - np.cos(np.pi * (j + 0.5) / float(ov_l)))
        if k < n_win - 1:
            next_ws = int(windows[k + 1]["win_start"])
            ov_r = max(0, min(w_len, we - next_ws))
            if ov_r > 0:
                j = np.arange(ov_r, dtype=np.float32)
                weights[w_len - ov_r :] *= 0.5 * (1.0 + np.cos(np.pi * (j + 0.5) / float(ov_r)))
        if arr.ndim == 1:
            acc[ws:we] += weights * arr
        else:
            acc[ws:we] += weights.reshape((w_len,) + (1,) * (arr.ndim - 1)) * arr
        w_sum[ws:we] += weights

    denom = np.maximum(w_sum, np.float32(1e-8))
    if acc.ndim > 1:
        denom = denom.reshape((total_tokens,) + (1,) * (acc.ndim - 1))
    return torch.from_numpy(acc / denom)


# ---------------------------------------------------------------------------
# Head-B Delimiter Cleanup & Dual-Head Span Merging
# ---------------------------------------------------------------------------

def _is_word_internal_apostrophe(text: str, idx: int) -> bool:
    return (
        0 < idx < (len(text) - 1)
        and text[idx] == "'"
        and text[idx - 1].isalnum()
        and text[idx + 1].isalnum()
    )


def _count_delimiter_single_quotes(text: str, s: int, e: int) -> int:
    return sum(
        1 for k in range(s, e) if text[k] == "'" and not _is_word_internal_apostrophe(text, k)
    )


def _is_matching_outer_pair(sub: str, open_ch: str, close_ch: str) -> bool:
    if len(sub) < 2 or sub[0] != open_ch or sub[-1] != close_ch:
        return False
    depth = 0
    for ch in sub[1:-1]:
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _strip_narrow_markup_delimiters_span(text: str, s: int, e: int) -> Tuple[int, int]:
    n_txt = len(text)
    s = max(0, min(int(s), n_txt))
    e = max(s, min(int(e), n_txt))
    changed = True
    while changed and s < e:
        changed = False
        while s < e:
            sub = text[s:e]
            ch = sub[0]
            if sub.startswith(("</", "/>")):
                s += 2
                changed = True
            elif ch in "<>,;|\t\r\n ":
                s += 1
                changed = True
            elif ch == "\u00ab" and sub.count("\u00ab") > sub.count("\u00bb"):
                s += 1
                changed = True
            elif ch == "\u00bb" and sub.count("\u00bb") > sub.count("\u00ab"):
                s += 1
                changed = True
            elif ch == "\u201e" and sub.count("\u201e") > (sub.count("\u201c") + sub.count("\u201d")):
                s += 1
                changed = True
            elif ch == "\u201c" and sub.count("\u201c") > (sub.count("\u201e") + sub.count("\u201d")):
                s += 1
                changed = True
            elif ch == "\u201d" and sub.count("\u201d") > (sub.count("\u201c") + sub.count("\u201e")):
                s += 1
                changed = True
            else:
                break
        while e > s:
            sub = text[s:e]
            ch = sub[-1]
            if sub.endswith(("</", "/>")):
                e -= 2
                changed = True
            elif ch in "<>,;|\t\r\n ":
                e -= 1
                changed = True
            elif ch == "\u00bb" and sub.count("\u00bb") > sub.count("\u00ab"):
                e -= 1
                changed = True
            elif ch == "\u00ab" and sub.count("\u00ab") > sub.count("\u00bb"):
                e -= 1
                changed = True
            elif ch == "\u201d" and sub.count("\u201d") > (sub.count("\u201c") + sub.count("\u201e")):
                e -= 1
                changed = True
            elif ch == "\u201c" and sub.count("\u201c") > (sub.count("\u201e") + sub.count("\u201d")):
                e -= 1
                changed = True
            elif ch == "\u201e" and sub.count("\u201e") > (sub.count("\u201c") + sub.count("\u201d")):
                e -= 1
                changed = True
            else:
                break
        if s >= e:
            break
        sub = text[s:e]
        if (e - s) >= 2 and sub[0] == "'" and sub[-1] == "'":
            delim_q = _count_delimiter_single_quotes(text, s, e)
            if delim_q == 2 or (sub.count("'") % 2 == 1):
                s += 1
                e -= 1
                changed = True
                continue
        if (e - s) >= 2 and sub[0] == '"' and sub[-1] == '"' and (sub[1:-1].count('"') % 2 == 0):
            s += 1
            e -= 1
            changed = True
            continue
        if (e - s) >= 2 and (
            _is_matching_outer_pair(sub, "\u00ab", "\u00bb")
            or _is_matching_outer_pair(sub, "\u201c", "\u201d")
            or _is_matching_outer_pair(sub, "\u201e", "\u201c")
        ):
            s += 1
            e -= 1
            changed = True
            continue
        if sub[0] == "'" and (_count_delimiter_single_quotes(text, s, e) % 2 == 1):
            s += 1
            changed = True
            continue
        if sub[0] == '"' and (sub.count('"') % 2 == 1):
            s += 1
            changed = True
            continue
        if sub[-1] == "'" and (_count_delimiter_single_quotes(text, s, e) % 2 == 1):
            e -= 1
            changed = True
            continue
        if sub[-1] == '"' and (sub.count('"') % 2 == 1):
            e -= 1
            changed = True
            continue
    return s, e


def _merge_dual_head_spans(
    spans_a: Sequence[Dict[str, Any]],
    spans_b: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge Head-A (strict private) and Head-B (broad GDPR) spans with Head-A precedence."""
    best_a: Dict[Tuple[int, int, str], Dict[str, Any]] = {}
    for sp in spans_a:
        s, e, lbl = int(sp["start"]), int(sp["end"]), str(sp["label"])
        if e <= s:
            continue
        key = (s, e, lbl)
        if key not in best_a or float(sp.get("score", 1.0)) > float(best_a[key].get("score", 1.0)):
            best_a[key] = dict(sp)

    a_intervals = [(k[0], k[1]) for k in best_a.keys()]
    merged: Dict[Tuple[int, int, str], Dict[str, Any]] = dict(best_a)
    for sp in spans_b:
        s, e, lbl = int(sp["start"]), int(sp["end"]), str(sp["label"])
        if e <= s:
            continue
        if any(s < ae and a_s < e for a_s, ae in a_intervals):
            continue
        key = (s, e, lbl)
        if key not in merged or float(sp.get("score", 1.0)) > float(merged[key].get("score", 1.0)):
            merged[key] = dict(sp)

    return [merged[k] for k in sorted(merged.keys(), key=lambda x: (x[0], x[1], x[2]))]


# ---------------------------------------------------------------------------
# Backbone Helpers & Submodules
# ---------------------------------------------------------------------------

def _preserve_norm_input_dtype_hook(
    _module: nn.Module,
    inputs: Tuple[Any, ...],
    output: Any,
) -> Any:
    if (
        inputs
        and isinstance(inputs[0], torch.Tensor)
        and isinstance(output, torch.Tensor)
        and output.dtype != inputs[0].dtype
    ):
        return output.to(dtype=inputs[0].dtype)
    return output


def _resolve_autocast_compute_dtype(tensor: torch.Tensor) -> torch.dtype:
    dev_type = tensor.device.type
    if dev_type == "meta":
        return tensor.dtype
    try:
        if torch.is_autocast_enabled(dev_type):
            return torch.get_autocast_dtype(dev_type)
        return tensor.dtype
    except (TypeError, RuntimeError):
        return tensor.dtype


def _enforce_bidirectional_qwen3(backbone: nn.Module) -> None:
    def _attach(norm_mod: Any) -> None:
        if isinstance(norm_mod, nn.Module) and not getattr(norm_mod, "_blot_preserve_dtype", False):
            norm_mod.register_forward_hook(_preserve_norm_input_dtype_hook)
            norm_mod._blot_preserve_dtype = True

    cfg = getattr(backbone, "config", None)
    if cfg is not None:
        cfg.is_causal = False
        cfg.use_cache = False
        if hasattr(cfg, "use_sliding_window"):
            cfg.use_sliding_window = False
        if hasattr(cfg, "sliding_window"):
            cfg.sliding_window = None
        if hasattr(cfg, "layer_types") and isinstance(cfg.layer_types, list):
            cfg.layer_types = ["full_attention"] * len(cfg.layer_types)
    if hasattr(backbone, "has_sliding_layers"):
        backbone.has_sliding_layers = False
    _attach(getattr(backbone, "norm", None))

    layers = getattr(backbone, "layers", None)
    if layers is None:
        return
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is not None:
            attn.is_causal = False
            if hasattr(attn, "sliding_window"):
                attn.sliding_window = None
            for attr in ("q_norm", "k_norm"):
                _attach(getattr(attn, attr, None))
        for attr in ("input_layernorm", "post_attention_layernorm"):
            _attach(getattr(layer, attr, None))
        if hasattr(layer, "attention_type"):
            layer.attention_type = "full_attention"


def _build_bidirectional_attention_mask(
    attention_mask: Optional[torch.Tensor],
    seq_len: int,
    dtype: torch.dtype,
    device: torch.device,
    batch_size: int,
) -> torch.Tensor:
    if attention_mask is None:
        return torch.zeros((batch_size, 1, 1, seq_len), dtype=dtype, device=device)
    if attention_mask.ndim == 4:
        mask_dev = attention_mask.to(device=device)
        if mask_dev.is_floating_point() and dtype.is_floating_point:
            mask_dev = mask_dev.clamp(min=torch.finfo(dtype).min)
        return mask_dev.to(dtype=dtype)
    valid_keys = attention_mask.to(device=device) > 0
    has_any = valid_keys.any(dim=1, keepdim=True)
    if seq_len > 0:
        first_tok = (torch.arange(seq_len, device=device) == 0).unsqueeze(0)
        safe_valid = valid_keys | ((~has_any) & first_tok)
    else:
        safe_valid = valid_keys
    zeros = torch.zeros((), dtype=dtype, device=device)
    neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.where(safe_valid, zeros, neg_inf)[:, None, None, :]


def _build_qwen3_config(config: BlotPIIConfig, attn_implementation: Optional[str] = None) -> Qwen3Config:
    num_layers = int(config.num_hidden_layers)
    rope_theta = float(config.rope_theta)
    cfg_kwargs: Dict[str, Any] = {
        "vocab_size": int(config.vocab_size),
        "hidden_size": int(config.hidden_size),
        "intermediate_size": int(config.intermediate_size),
        "num_hidden_layers": num_layers,
        "num_attention_heads": int(config.num_attention_heads),
        "num_key_value_heads": int(config.num_key_value_heads),
        "head_dim": int(config.head_dim),
        "max_position_embeddings": int(config.max_position_embeddings),
        "rms_norm_eps": float(config.rms_norm_eps),
        "attention_bias": bool(config.attention_bias),
        "attention_dropout": float(config.attention_dropout),
        "pad_token_id": int(config.pad_token_id),
        "eos_token_id": int(config.eos_token_id),
        "use_cache": False,
        "use_sliding_window": False,
        "sliding_window": None,
        "layer_types": ["full_attention"] * num_layers,
        "tie_word_embeddings": False,
    }
    try:
        init_params = inspect.signature(Qwen3Config.__init__).parameters
    except (TypeError, ValueError):
        init_params = {}
    if "rope_parameters" in init_params:
        cfg_kwargs["rope_parameters"] = {"rope_type": "default", "rope_theta": rope_theta}
    else:
        cfg_kwargs["rope_theta"] = rope_theta
    q_cfg = Qwen3Config(**cfg_kwargs)
    q_cfg._attn_implementation = attn_implementation or "sdpa"
    return q_cfg


class BlotRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.float()
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight.float() * x).to(input_dtype)


class BlotCharMorphAdapter(nn.Module):
    """Deterministic uint8 vocabulary morphology lookup + multi-scale depthwise Conv1d + skip MLP."""

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int = 151936,
        morph_dim: int = 32,
        morph_hidden: int = 128,
        kernel_size: int = 5,
        kernel_sizes: Optional[Sequence[int]] = None,
        post_norm_skip: bool = True,
        dropout: float = 0.1,
        init_gate: float = 0.0,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.morph_dim = int(morph_dim)
        self.morph_hidden = int(morph_hidden)
        self.kernel_size = int(kernel_size)
        self.kernel_sizes = tuple(int(k) for k in kernel_sizes) if kernel_sizes else ()
        self.multi_scale = len(self.kernel_sizes) > 0
        self.post_norm_skip = bool(post_norm_skip)
        self.dropout = float(dropout)

        self.register_buffer(
            "vocab_morph_table",
            torch.zeros(self.vocab_size, self.morph_dim, dtype=torch.uint8),
            persistent=True,
        )
        self.register_buffer(
            "table_initialized",
            torch.tensor(False, dtype=torch.bool),
            persistent=True,
        )

        if self.multi_scale:
            self.dw_convs = nn.ModuleList(
                [
                    nn.Conv1d(
                        self.morph_dim,
                        self.morph_dim,
                        kernel_size=k,
                        padding=k // 2,
                        groups=self.morph_dim,
                        bias=True,
                    )
                    for k in self.kernel_sizes
                ]
            )
            self.conv_proj = nn.Linear(
                self.morph_dim * (1 + len(self.kernel_sizes)), self.morph_dim, bias=False
            )
            self.dw_conv = None
        else:
            self.dw_conv = nn.Conv1d(
                self.morph_dim,
                self.morph_dim,
                kernel_size=self.kernel_size,
                padding=self.kernel_size // 2,
                groups=self.morph_dim,
                bias=True,
            )
            self.dw_convs = None
            self.conv_proj = None

        self.morph_norm = BlotRMSNorm(self.morph_dim, eps=rms_norm_eps)
        self.fc1 = nn.Linear(self.morph_dim, self.morph_hidden, bias=True)
        self.fc2 = nn.Linear(self.morph_hidden, self.hidden_size, bias=True)

        gate_val = 1.0 if float(init_gate) == 0.0 else float(init_gate)
        self.residual_gate = nn.Parameter(torch.full((self.hidden_size,), gate_val, dtype=torch.float32))

        if self.post_norm_skip:
            self.fc2_out: Optional[nn.Linear] = nn.Linear(self.morph_hidden, self.hidden_size, bias=True)
            self.residual_gate_out: Optional[nn.Parameter] = nn.Parameter(
                torch.ones(self.hidden_size, dtype=torch.float32)
            )
        else:
            self.fc2_out = None
            self.register_parameter("residual_gate_out", None)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        dtype: torch.dtype = torch.float32,
        return_conv_feat: bool = True,
        return_post_norm_delta: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        bsz, seq_len = input_ids.shape[:2]
        if bsz == 0 or seq_len == 0:
            zero_h = input_ids.new_zeros((bsz, seq_len, self.hidden_size), dtype=dtype)
            zero_out = zero_h if (return_post_norm_delta and self.post_norm_skip) else None
            zero_feat = input_ids.new_zeros((bsz, seq_len, self.morph_dim), dtype=dtype)
            return zero_h, zero_out, zero_feat

        ids = input_ids.long().clamp(0, self.vocab_size - 1)
        raw_feat = F.embedding(ids, self.vocab_morph_table).to(torch.float32) * (1.0 / 255.0)

        mask_f: Optional[torch.Tensor] = None
        if attention_mask is not None:
            mask_f = (attention_mask > 0).to(torch.float32).unsqueeze(-1)
            raw_feat = raw_feat * mask_f

        if self.multi_scale and self.dw_convs is not None and self.conv_proj is not None:
            conv_dtype = self.dw_convs[0].weight.dtype
            conv_in = raw_feat.to(conv_dtype)
            conv_in_t = conv_in.transpose(1, 2)
            branches = [conv_in] + [conv(conv_in_t).transpose(1, 2) for conv in self.dw_convs]
            conv_feat = conv_in + self.conv_proj(
                torch.cat(branches, dim=-1).to(self.conv_proj.weight.dtype)
            ).to(conv_dtype)
        else:
            assert self.dw_conv is not None
            conv_in = raw_feat.to(self.dw_conv.weight.dtype)
            conv_feat = conv_in + self.dw_conv(conv_in.transpose(1, 2)).transpose(1, 2)

        if mask_f is not None:
            conv_feat = conv_feat * mask_f.to(conv_feat.dtype)

        h = F.silu(self.fc1(self.morph_norm(conv_feat).to(self.fc1.weight.dtype)))
        if self.training and self.dropout > 0.0:
            h = F.dropout(h, p=self.dropout, training=True)

        delta = self.fc2(h.to(self.fc2.weight.dtype)) * self.residual_gate.to(self.fc2.weight.dtype)
        if mask_f is not None:
            delta = delta * mask_f.to(delta.dtype)

        delta_out: Optional[torch.Tensor] = None
        if (
            return_post_norm_delta
            and self.post_norm_skip
            and self.fc2_out is not None
            and self.residual_gate_out is not None
        ):
            delta_out = self.fc2_out(h.to(self.fc2_out.weight.dtype)) * self.residual_gate_out.to(
                self.fc2_out.weight.dtype
            )
            if mask_f is not None:
                delta_out = delta_out * mask_f.to(delta_out.dtype)
            delta_out = delta_out.to(dtype)

        feat_for_boundary = conv_feat.to(dtype) if return_conv_feat else raw_feat.to(dtype)
        return delta.to(dtype), delta_out, feat_for_boundary


class BidirectionalDocAttentionPool(nn.Module):
    """Multi-query bidirectional document attention pooling with prefix, suffix, and global biases."""

    def __init__(
        self,
        hidden_size: int,
        num_queries: int = 4,
        rms_norm_eps: float = 1e-6,
        init_boundary_gain: float = 2.0,
        init_boundary_tau: float = 64.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_queries = int(num_queries)
        self.scale = 1.0 / math.sqrt(self.hidden_size)

        self.reg_tokens = nn.Parameter(torch.randn(self.num_queries, self.hidden_size) * 0.02)
        self.k_norm = BlotRMSNorm(self.hidden_size, eps=rms_norm_eps)
        self.k_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.reg_prefix_gain = nn.Parameter(torch.tensor(float(init_boundary_gain), dtype=torch.float32))
        self.reg_suffix_gain = nn.Parameter(torch.tensor(float(init_boundary_gain), dtype=torch.float32))
        self.prefix_log_tau = nn.Parameter(
            torch.tensor(math.log(max(float(init_boundary_tau), 1.0)), dtype=torch.float32)
        )
        self.suffix_log_tau = nn.Parameter(
            torch.tensor(math.log(max(float(init_boundary_tau), 1.0)), dtype=torch.float32)
        )
        self.global_bias = nn.Parameter(torch.zeros(self.num_queries, dtype=torch.float32))
        self.query_weights = nn.Parameter(torch.zeros(self.num_queries, dtype=torch.float32))
        self.reg_final_norm = BlotRMSNorm(self.hidden_size, eps=rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        all_valid: bool = False,
    ) -> torch.Tensor:
        bsz, seq_len, hidden_dim = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype
        if bsz == 0 or seq_len == 0:
            return hidden_states.new_zeros((bsz, hidden_dim))

        if attention_mask is not None and not all_valid:
            valid = attention_mask.to(device=device) > 0
        else:
            valid = torch.ones_like(hidden_states[..., 0], dtype=torch.bool)

        has_valid = valid.any(dim=1)
        pos_i = torch.arange(seq_len, device=device)
        first_tok = (pos_i == 0).unsqueeze(0)
        safe_valid = valid | ((~has_valid.unsqueeze(1)) & first_tok)

        keys = self.k_proj(self.k_norm(hidden_states))
        ac_device = device.type if device.type != "meta" else "cpu"
        with torch.amp.autocast(device_type=ac_device, enabled=False):
            scores = torch.einsum("qd,btd->bqt", self.reg_tokens.float(), keys.float()) * self.scale
            pos = pos_i.to(dtype=torch.float32).unsqueeze(0)
            last_pos = pos[:, -1:]
            if attention_mask is not None and not all_valid:
                pos_exp = pos.expand_as(valid)
                last_valid = torch.where(valid, pos_exp, torch.zeros_like(pos_exp)).max(dim=1, keepdim=True).values
                first_valid = torch.where(valid, pos_exp, last_pos.expand_as(pos_exp)).min(dim=1, keepdim=True).values
                dist_start = (pos - first_valid).clamp(min=0.0)
                dist_end = (last_valid - pos).clamp(min=0.0)
            else:
                dist_start = pos.expand_as(valid)
                dist_end = (last_pos - pos).clamp(min=0.0).expand_as(valid)

            prefix_tau = self.prefix_log_tau.float().clamp(-2.0, 12.0).exp()
            suffix_tau = self.suffix_log_tau.float().clamp(-2.0, 12.0).exp()
            prefix_bias = self.reg_prefix_gain.float() * torch.exp(-dist_start / prefix_tau)
            if self.num_queries == 1:
                pos_bias = prefix_bias.unsqueeze(1)
            else:
                suffix_bias = self.reg_suffix_gain.float() * torch.exp(-dist_end / suffix_tau)
                if self.num_queries == 2:
                    pos_bias = torch.stack([prefix_bias, suffix_bias], dim=1)
                else:
                    zero_tail = torch.zeros_like(prefix_bias).unsqueeze(1).expand(-1, self.num_queries - 2, -1)
                    pos_bias = torch.cat([prefix_bias.unsqueeze(1), suffix_bias.unsqueeze(1), zero_tail], dim=1)

            scores = (scores + pos_bias).masked_fill(~safe_valid.unsqueeze(1), -1e9)
            sink_logits = self.global_bias.float().view(1, self.num_queries, 1).expand(bsz, -1, 1)
            combined = torch.cat([scores, sink_logits], dim=-1)
            combined = combined - combined.max(dim=-1, keepdim=True).values
            attn_all = F.softmax(combined, dim=-1, dtype=torch.float32)
            attn = attn_all[..., :-1]
            keep_mass = (1.0 - attn_all[..., -1:]).clamp(min=0.0, max=1.0)
            pooled_f32 = torch.einsum("bqt,btd->bqd", attn, hidden_states.float())

        pooled = self.reg_final_norm(pooled_f32.to(dtype))
        with torch.amp.autocast(device_type=ac_device, enabled=False):
            q_w = F.softmax(self.query_weights.float(), dim=0).view(1, self.num_queries, 1)
            doc_vec = (pooled.float() * keep_mass * q_w).sum(dim=1).to(dtype)
        return doc_vec * has_valid.unsqueeze(-1).to(dtype)


class BoundedDocFiLM(nn.Module):
    def __init__(self, hidden_size: int, film_hidden: int = 128, max_scale: float = 0.35) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.film_hidden = int(film_hidden)
        self.max_scale = float(max_scale)
        self.fc1 = nn.Linear(self.hidden_size, self.film_hidden, bias=True)
        self.fc2 = nn.Linear(self.film_hidden, 2 * self.hidden_size, bias=True)

    def forward(self, hidden_states: torch.Tensor, doc_vec: torch.Tensor) -> torch.Tensor:
        params = self.fc2(F.silu(self.fc1(doc_vec.to(self.fc1.weight.dtype))))
        d_gamma, d_beta = params.chunk(2, dim=-1)
        scale = 1.0 + (self.max_scale * torch.tanh(d_gamma)).unsqueeze(1)
        return hidden_states * scale.to(hidden_states.dtype) + d_beta.unsqueeze(1).to(hidden_states.dtype)


class DocPresenceHead(nn.Module):
    def __init__(self, hidden_size: int, num_targets: int, mlp_hidden: int = 128) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, mlp_hidden, bias=True)
        self.fc2 = nn.Linear(mlp_hidden, num_targets, bias=True)

    def forward(self, doc_vec: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.silu(self.fc1(doc_vec.to(self.fc1.weight.dtype))))


class BroadEntityHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        head_hidden: int = 256,
        num_labels: int = 25,
        rms_norm_eps: float = 1e-6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(hidden_size, head_hidden, bias=True)
        self.norm = BlotRMSNorm(head_hidden, eps=rms_norm_eps)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()
        self.fc2 = nn.Linear(head_hidden, num_labels, bias=True)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm(self.fc1(hidden_states)))
        return self.fc2(self.dropout(h))


class ContextConditionedTokenPrivacyHead(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        mlp_hidden: int = 128,
        doc_dim: int = 0,
        broad_num_labels: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.doc_dim = int(doc_dim)
        self.broad_num_labels = int(broad_num_labels)
        in_dim = self.hidden_size + self.doc_dim + self.broad_num_labels
        self.fc1 = nn.Linear(in_dim, int(mlp_hidden), bias=True)
        self.fc2 = nn.Linear(int(mlp_hidden), 1, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        doc_vec: Optional[torch.Tensor] = None,
        broad_logits: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, seq_len, _ = hidden_states.shape
        parts: List[torch.Tensor] = [hidden_states]
        if self.doc_dim > 0:
            if doc_vec is not None:
                parts.append(
                    doc_vec.to(device=hidden_states.device, dtype=hidden_states.dtype)
                    .unsqueeze(1)
                    .expand(bsz, seq_len, self.doc_dim)
                )
            else:
                parts.append(hidden_states.new_zeros((bsz, seq_len, self.doc_dim)))
        if self.broad_num_labels > 0:
            if broad_logits is not None:
                b_probs = F.softmax(broad_logits.detach().float(), dim=-1).to(hidden_states.dtype)
                if b_probs.shape[-1] > self.broad_num_labels:
                    b_probs = b_probs[..., : self.broad_num_labels]
                elif b_probs.shape[-1] < self.broad_num_labels:
                    pad = hidden_states.new_zeros((bsz, seq_len, self.broad_num_labels - b_probs.shape[-1]))
                    b_probs = torch.cat([b_probs, pad], dim=-1)
                parts.append(b_probs)
            else:
                parts.append(hidden_states.new_zeros((bsz, seq_len, self.broad_num_labels)))
        x = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        return self.fc2(F.silu(self.fc1(x))).squeeze(-1)


class SubtokenBoundaryHead(nn.Module):
    """Predicts leading and trailing character trim offsets (0..15) per boundary token."""

    def __init__(
        self,
        hidden_size: int,
        max_trim_bins: int = 16,
        morph_dim: int = 0,
        mlp_hidden: int = 128,
        num_label_probs: int = 0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.max_trim_bins = int(max_trim_bins)
        self.morph_dim = int(morph_dim)
        self.mlp_hidden = int(mlp_hidden)
        self.num_label_probs = int(num_label_probs)
        in_dim = self.hidden_size + self.morph_dim + self.num_label_probs
        self.fc1 = nn.Linear(in_dim, self.mlp_hidden)
        self.proj = nn.Linear(self.mlp_hidden, 2 * self.max_trim_bins)

    def forward(
        self,
        hidden_states: torch.Tensor,
        morph_features: Optional[torch.Tensor] = None,
        label_probs: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        parts: List[torch.Tensor] = [hidden_states]
        if self.morph_dim > 0:
            if morph_features is None:
                parts.append(
                    torch.zeros_like(hidden_states[..., :1]).expand(
                        *((-1,) * (hidden_states.ndim - 1)), self.morph_dim
                    )
                )
            else:
                parts.append(morph_features.to(dtype=hidden_states.dtype, device=hidden_states.device))
        if self.num_label_probs > 0:
            if label_probs is None:
                parts.append(
                    torch.zeros_like(hidden_states[..., :1]).expand(
                        *((-1,) * (hidden_states.ndim - 1)), self.num_label_probs
                    )
                )
            else:
                parts.append(label_probs.to(dtype=hidden_states.dtype, device=hidden_states.device))
        x = parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)
        lead_logits, trail_logits = self.proj(F.silu(self.fc1(x))).chunk(2, dim=-1)
        return lead_logits, trail_logits


# ---------------------------------------------------------------------------
# Constrained BIOES CRF & Span Decoding
# ---------------------------------------------------------------------------

def _parse_bioes_tag(tag: str) -> Tuple[str, str]:
    if tag == "O":
        return "O", ""
    prefix, ent = tag.split("-", 1)
    return prefix, ent


def _build_bioes_masks_np(entity_types: List[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    id2label, _ = build_bioes_label_maps(entity_types)
    c = len(id2label)
    start_ok = np.zeros(c, dtype=np.bool_)
    end_ok = np.zeros(c, dtype=np.bool_)
    trans_ok = np.zeros((c, c), dtype=np.bool_)
    for i in range(c):
        pi, ei = _parse_bioes_tag(id2label[i])
        if pi in ("O", "B", "S"):
            start_ok[i] = True
        if pi in ("O", "E", "S"):
            end_ok[i] = True
        for j in range(c):
            pj, ej = _parse_bioes_tag(id2label[j])
            if pi in ("O", "E", "S") and pj in ("O", "B", "S"):
                trans_ok[i, j] = True
            elif pi in ("B", "I") and pj in ("I", "E") and ei == ej:
                trans_ok[i, j] = True
    return start_ok, end_ok, trans_ok


def _build_calibration_masks_np(
    entity_types: List[str],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    id2label, _ = build_bioes_label_maps(entity_types)
    c = len(id2label)
    bg_stay = np.zeros((c, c), dtype=np.float32)
    bg_to_start = np.zeros((c, c), dtype=np.float32)
    end_to_bg = np.zeros((c, c), dtype=np.float32)
    end_to_start = np.zeros((c, c), dtype=np.float32)
    in_to_cont = np.zeros((c, c), dtype=np.float32)
    in_to_end = np.zeros((c, c), dtype=np.float32)
    for i in range(c):
        pi, ei = _parse_bioes_tag(id2label[i])
        for j in range(c):
            pj, ej = _parse_bioes_tag(id2label[j])
            legal = (pi in ("O", "E", "S") and pj in ("O", "B", "S")) or (
                pi in ("B", "I") and pj in ("I", "E") and ei == ej
            )
            if not legal:
                continue
            if pi == "O" and pj == "O":
                bg_stay[i, j] = 1.0
            elif pi == "O" and pj in ("B", "S"):
                bg_to_start[i, j] = 1.0
            elif pi in ("E", "S") and pj == "O":
                end_to_bg[i, j] = 1.0
            elif pi in ("E", "S") and pj in ("B", "S"):
                end_to_start[i, j] = 1.0
            elif pi in ("B", "I") and pj == "I":
                in_to_cont[i, j] = 1.0
            elif pi in ("B", "I") and pj == "E":
                in_to_end[i, j] = 1.0
    return bg_stay, bg_to_start, end_to_bg, end_to_start, in_to_cont, in_to_end


def _adaptive_impossible_penalty(
    em_abs_max: float,
    seq_len: int,
    pot_abs_max: float = 0.0,
    *,
    fp64: bool = True,
) -> float:
    em_s = float(em_abs_max) if (math.isfinite(em_abs_max) and em_abs_max > 0.0) else 0.0
    pot_s = float(pot_abs_max) if (math.isfinite(pot_abs_max) and pot_abs_max > 0.0) else 0.0
    scale = (em_s + pot_s) * float(max(int(seq_len), 1)) * 4.0 + 1e6
    cap = 1e100 if fp64 else 1e30
    return -min(max(1e6, scale), cap)


def _emission_bias_vector_np(
    entity_types: List[str],
    calibration: Optional[Dict[str, Any]],
) -> Optional[np.ndarray]:
    if not calibration:
        return None
    o_b = float(calibration.get("o_bias", 0.0))
    cb_raw = calibration.get("class_biases", {})
    cb_dict = {str(k): float(v) for k, v in cb_raw.items()} if isinstance(cb_raw, dict) else {}
    if o_b == 0.0 and not any(v != 0.0 for v in cb_dict.values()):
        return None
    id2label, _ = build_bioes_label_maps(entity_types)
    bias = np.zeros((len(id2label),), dtype=np.float32)
    bias[0] = np.float32(o_b)
    for idx, tag in id2label.items():
        if tag == "O":
            continue
        _, ent = tag.split("-", 1)
        if ent in cb_dict:
            bias[idx] = np.float32(cb_dict[ent])
    return bias


def _extract_token_spans_from_tags(tag_ids: List[int], id2label: Dict[int, str]) -> List[Tuple[int, int, str]]:
    out: List[Tuple[int, int, str]] = []
    cur_label: Optional[str] = None
    cur_start: int = -1
    for i, tid in enumerate(tag_ids):
        tag = id2label[int(tid)]
        if tag == "O":
            cur_label = None
            cur_start = -1
        elif tag.startswith("S-"):
            out.append((i, i, tag[2:]))
            cur_label = None
            cur_start = -1
        elif tag.startswith("B-"):
            cur_label = tag[2:]
            cur_start = i
        elif tag.startswith("E-") and cur_label == tag[2:] and cur_start >= 0:
            out.append((cur_start, i, cur_label))
            cur_label = None
            cur_start = -1
        elif tag.startswith("I-") and cur_label == tag[2:]:
            continue
        else:
            cur_label = None
            cur_start = -1
    return out


def _apply_platt(confs_list: List[List[float]], calibration: Optional[Dict[str, Any]]) -> List[List[float]]:
    if not calibration or not confs_list:
        return confs_list
    ps = float(calibration.get("platt_scale", 1.0))
    pb = float(calibration.get("platt_bias", 0.0))
    if abs(ps - 1.0) <= 1e-12 and abs(pb) <= 1e-12:
        return confs_list
    ps = max(1e-3, ps)
    out: List[List[float]] = []
    for row in confs_list:
        mapped: List[float] = []
        for c in row:
            p = min(max(float(c), 1e-6), 1.0 - 1e-6)
            z = max(-30.0, min(30.0, ps * math.log(p / (1.0 - p)) + pb))
            mapped.append(1.0 / (1.0 + math.exp(-z)))
        out.append(mapped)
    return out


def _bioes_tags_to_spans(
    tag_ids: List[int],
    offsets: List[Tuple[int, int]],
    id2label: Dict[int, str],
    lead_trims: Optional[List[int]] = None,
    trail_trims: Optional[List[int]] = None,
    text: Optional[str] = None,
    strip_whitespace: bool = True,
    span_confidences: Optional[List[float]] = None,
    strip_markup_delimiters: bool = False,
) -> List[Dict[str, Any]]:
    spans: List[Dict[str, Any]] = []
    cur_label: Optional[str] = None
    cur_start: Optional[int] = None
    cur_fallback_start: int = -1
    cur_last_end: int = -1
    span_seq_idx: int = 0
    auto_strip_ws = bool(strip_whitespace and text is not None)
    text_len = len(text) if text is not None else 0

    def _emit(label: str, s: int, e: int, conf: Optional[float]) -> None:
        if auto_strip_ws and text is not None:
            s = max(0, s)
            e = min(text_len, e)
            while s < e and text[s].isspace():
                s += 1
            while e > s and text[e - 1].isspace():
                e -= 1
        if strip_markup_delimiters and text is not None and e > s:
            s, e = _strip_narrow_markup_delimiters_span(text, s, e)
        if e > s:
            item: Dict[str, Any] = {
                "label": label,
                "start": s,
                "end": e,
                "text": text[s:e] if text is not None else "",
            }
            if conf is not None:
                item["score"] = round(float(conf), 6)
            spans.append(item)

    def _next_conf() -> Optional[float]:
        nonlocal span_seq_idx
        val = (
            span_confidences[span_seq_idx]
            if (span_confidences is not None and span_seq_idx < len(span_confidences))
            else None
        )
        span_seq_idx += 1
        return val

    def _reset() -> None:
        nonlocal cur_label, cur_start, cur_fallback_start, cur_last_end
        cur_label = None
        cur_start = None
        cur_fallback_start = -1
        cur_last_end = -1

    for idx, tid in enumerate(tag_ids):
        tag = id2label[int(tid)]
        tok_s, tok_e = offsets[idx]
        tok_len = tok_e - tok_s
        lt = max(0, int(lead_trims[idx])) if lead_trims is not None else 0
        rt = max(0, int(trail_trims[idx])) if trail_trims is not None else 0

        if tag == "O":
            _reset()
        elif tag.startswith("S-"):
            conf_val = _next_conf()
            if tok_len > 0:
                if lt + rt >= tok_len:
                    lt = min(lt, tok_len - 1)
                    rt = min(rt, max(0, tok_len - 1 - lt))
                s, e = tok_s + lt, tok_e - rt
                if auto_strip_ws and text is not None and not text[s:e].strip():
                    s, e = tok_s, tok_e
                _emit(tag[2:], s, e, conf_val)
            _reset()
        elif tag.startswith("B-"):
            cur_label = tag[2:]
            cur_fallback_start = tok_s
            cur_last_end = tok_e
            if tok_len > 0:
                cur_start = tok_s + min(lt, tok_len - 1)
            else:
                cur_start = None
        elif tag.startswith("E-") and cur_label == tag[2:]:
            conf_val = _next_conf()
            if tok_len > 0:
                s = tok_s if cur_start is None else cur_start
                e = max(s + 1, tok_e - min(rt, tok_len - 1))
                _emit(cur_label, s, e, conf_val)
            else:
                s = cur_start if cur_start is not None else cur_fallback_start
                e = max(tok_e, cur_last_end)
                if s >= 0 and e > s:
                    _emit(cur_label, s, e, conf_val)
            _reset()
        elif tag.startswith("I-") and cur_label == tag[2:]:
            if tok_len > 0:
                if cur_start is None:
                    cur_start = tok_s
                cur_last_end = tok_e
        else:
            _reset()
    return spans


class ConstrainedBIOESCRF(nn.Module):
    """Exact BIOES-constrained linear-chain CRF with Viterbi decoding and span confidence calibration."""

    IMPOSSIBLE = -1e4

    def __init__(
        self,
        entity_types: List[str],
        block_size: int = 64,
        center_transitions: bool = True,
    ) -> None:
        super().__init__()
        self.entity_types = list(entity_types)
        self.id2label, self.label2id = build_bioes_label_maps(self.entity_types)
        self.num_labels = len(self.id2label)
        self.block_size = int(block_size)
        self.center_transitions = bool(center_transitions)

        start_np, end_np, trans_np = _build_bioes_masks_np(self.entity_types)
        self.register_buffer("start_ok", torch.tensor(start_np, dtype=torch.bool), persistent=False)
        self.register_buffer("end_ok", torch.tensor(end_np, dtype=torch.bool), persistent=False)
        self.register_buffer("trans_ok", torch.tensor(trans_np, dtype=torch.bool), persistent=False)

        bg_stay, bg_to_start, end_to_bg, end_to_start, in_to_cont, in_to_end = _build_calibration_masks_np(
            self.entity_types
        )
        self.register_buffer("m_bg_stay", torch.tensor(bg_stay, dtype=torch.float32), persistent=False)
        self.register_buffer("m_bg_to_start", torch.tensor(bg_to_start, dtype=torch.float32), persistent=False)
        self.register_buffer("m_end_to_bg", torch.tensor(end_to_bg, dtype=torch.float32), persistent=False)
        self.register_buffer("m_end_to_start", torch.tensor(end_to_start, dtype=torch.float32), persistent=False)
        self.register_buffer("m_in_to_cont", torch.tensor(in_to_cont, dtype=torch.float32), persistent=False)
        self.register_buffer("m_in_to_end", torch.tensor(in_to_end, dtype=torch.float32), persistent=False)

        self.start_transitions = nn.Parameter(torch.zeros(self.num_labels, dtype=torch.float32))
        self.end_transitions = nn.Parameter(torch.zeros(self.num_labels, dtype=torch.float32))
        self.transitions = nn.Parameter(torch.zeros(self.num_labels, self.num_labels, dtype=torch.float32))
        self._masks_initialized: bool = (
            self.start_ok.device.type != "meta" and self.start_transitions.device.type != "meta"
        )

    def _apply(self, fn, recurse: bool = True):
        was_meta = self.start_ok.device.type == "meta"
        res = super()._apply(fn, recurse=recurse)
        if self.start_ok.device.type == "meta" or was_meta:
            self._masks_initialized = False
        return res

    def reset_mask_buffers(self) -> None:
        """Populate non-persistent BIOES and calibration mask buffers on their current device.

        Required under `transformers>=5` (and meta-device initialization), where
        `from_pretrained()` instantiates modules on `meta` and materializes
        `persistent=False` buffers via `to_empty()` without running `__init__` again.
        """
        dev = self.start_ok.device
        if dev.type == "meta":
            self._masks_initialized = False
            return
        start_np, end_np, trans_np = _build_bioes_masks_np(self.entity_types)
        cal_masks = _build_calibration_masks_np(self.entity_types)
        with torch.no_grad():
            self.start_ok.copy_(torch.from_numpy(start_np.copy()).to(device=dev, dtype=self.start_ok.dtype))
            self.end_ok.copy_(torch.from_numpy(end_np.copy()).to(device=dev, dtype=self.end_ok.dtype))
            self.trans_ok.copy_(torch.from_numpy(trans_np.copy()).to(device=dev, dtype=self.trans_ok.dtype))
            self.start_ok._is_hf_initialized = True
            self.end_ok._is_hf_initialized = True
            self.trans_ok._is_hf_initialized = True
            for name, arr in zip(
                (
                    "m_bg_stay",
                    "m_bg_to_start",
                    "m_end_to_bg",
                    "m_end_to_start",
                    "m_in_to_cont",
                    "m_in_to_end",
                ),
                cal_masks,
            ):
                buf = getattr(self, name)
                buf.copy_(torch.from_numpy(arr.copy()).to(device=dev, dtype=buf.dtype))
                buf._is_hf_initialized = True
        self._masks_initialized = True

    def _effective_potentials(
        self,
        calibration: Optional[Dict[str, Any]] = None,
        temperature: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if not getattr(self, "_masks_initialized", False) and self.start_ok.device.type != "meta":
            self.reset_mask_buffers()
        inv_t = 1.0 / max(float(temperature), 1e-6)
        start = self.start_transitions.float() * inv_t
        end = self.end_transitions.float() * inv_t
        trans = self.transitions.float()

        if self.center_transitions:
            legal_f = self.trans_ok.float()
            col_counts = legal_f.sum(dim=0, keepdim=True).clamp(min=1.0)
            col_means = (trans * legal_f).sum(dim=0, keepdim=True) / col_counts
            trans = trans - col_means

        if calibration:
            trans = (
                trans
                + float(calibration.get("transition_bias_background_stay", 0.0)) * self.m_bg_stay.float()
                + float(calibration.get("transition_bias_background_to_start", 0.0)) * self.m_bg_to_start.float()
                + float(calibration.get("transition_bias_end_to_background", 0.0)) * self.m_end_to_bg.float()
                + float(calibration.get("transition_bias_end_to_start", 0.0)) * self.m_end_to_start.float()
                + float(calibration.get("transition_bias_inside_to_continue", 0.0)) * self.m_in_to_cont.float()
                + float(calibration.get("transition_bias_inside_to_end", 0.0)) * self.m_in_to_end.float()
            )
        trans = trans * inv_t
        start = start.masked_fill(~self.start_ok, self.IMPOSSIBLE)
        end = end.masked_fill(~self.end_ok, self.IMPOSSIBLE)
        trans = trans.masked_fill(~self.trans_ok, self.IMPOSSIBLE)
        return start, end, trans

    @torch.no_grad()
    def _inference_potentials(
        self,
        em_range_max: float,
        seq_len: int,
        calibration: Optional[Dict[str, Any]] = None,
        temperature: float = 1.0,
        dtype: torch.dtype = torch.float64,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start, end, trans = self._effective_potentials(calibration=calibration, temperature=temperature)
        pot_abs_max = max(
            float(start[self.start_ok].abs().max().item()) if bool(self.start_ok.any().item()) else 0.0,
            float(end[self.end_ok].abs().max().item()) if bool(self.end_ok.any().item()) else 0.0,
            float(trans[self.trans_ok].abs().max().item()) if bool(self.trans_ok.any().item()) else 0.0,
        )
        imp_val = _adaptive_impossible_penalty(
            em_range_max, seq_len, pot_abs_max, fp64=(dtype == torch.float64)
        )
        return (
            start.to(dtype=dtype).masked_fill(~self.start_ok, imp_val),
            end.to(dtype=dtype).masked_fill(~self.end_ok, imp_val),
            trans.to(dtype=dtype).masked_fill(~self.trans_ok, imp_val),
        )

    def forward(
        self,
        emissions: torch.Tensor,
        tags: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Exact negative log-likelihood loss over valid BIOES sequences (for fine-tuning)."""
        em = emissions.float()
        bsz, seq_len, _ = em.shape
        if bsz == 0 or seq_len == 0:
            return em.sum() * 0.0
        valid = torch.ones((bsz, seq_len), dtype=torch.bool, device=em.device) if mask is None else (mask > 0)
        em_shift = em - em.detach().max(dim=-1, keepdim=True).values
        start, end, trans = self._effective_potentials(calibration=None, temperature=1.0)

        alpha = start.unsqueeze(0) + em_shift[:, 0]
        for t in range(1, seq_len):
            nxt = torch.logsumexp(alpha.unsqueeze(2) + trans.unsqueeze(0) + em_shift[:, t].unsqueeze(1), dim=1)
            alpha = torch.where(valid[:, t].unsqueeze(1), nxt, alpha)
        log_z = torch.logsumexp(alpha + end.unsqueeze(0), dim=-1)

        safe_tags = tags.clamp(min=0)
        has_ignore = (valid & (tags < 0)).any()
        if has_ignore:
            one_hot = F.one_hot(safe_tags, num_classes=self.num_labels).bool()
            clamp_mask = (tags >= 0).unsqueeze(-1) & (~one_hot)
            em_c = torch.where(clamp_mask, torch.full_like(em_shift, -1e5), em_shift)
            alpha_g = start.unsqueeze(0) + em_c[:, 0]
            for t in range(1, seq_len):
                nxt = torch.logsumexp(alpha_g.unsqueeze(2) + trans.unsqueeze(0) + em_c[:, t].unsqueeze(1), dim=1)
                alpha_g = torch.where(valid[:, t].unsqueeze(1), nxt, alpha_g)
            gold = torch.logsumexp(alpha_g + end.unsqueeze(0), dim=-1)
            denom = (valid & (tags >= 0)).float().sum().clamp(min=1.0)
        else:
            v_f = valid.float()
            gold = (torch.gather(em_shift, -1, safe_tags.unsqueeze(-1)).squeeze(-1) * v_f).sum(dim=1)
            gold = gold + start[safe_tags[:, 0]] * v_f[:, 0]
            if seq_len > 1:
                gold = gold + (trans[safe_tags[:, :-1], safe_tags[:, 1:]] * (valid[:, :-1] & valid[:, 1:]).float()).sum(dim=1)
            pos = torch.arange(seq_len, device=em.device).unsqueeze(0).expand(bsz, -1)
            last_idx = (pos * valid.long()).max(dim=1).values
            gold = gold + end[safe_tags[torch.arange(bsz, device=em.device), last_idx]] * valid.any(dim=1).float()
            denom = v_f.sum().clamp(min=1.0)
        return (log_z - gold).sum() / denom

    @torch.no_grad()
    def decode(
        self,
        emissions: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        calibration: Optional[Dict[str, Any]] = None,
    ) -> List[List[int]]:
        bsz, seq_len, _ = emissions.shape
        if bsz == 0 or seq_len == 0:
            return [[] for _ in range(bsz)]
        em = emissions.float()
        eb_np = _emission_bias_vector_np(self.entity_types, calibration)
        if eb_np is not None:
            em = em + torch.from_numpy(eb_np).to(device=em.device, dtype=torch.float32)
        valid = torch.ones((bsz, seq_len), dtype=torch.bool, device=em.device) if mask is None else (mask > 0)
        em_range_max = float(
            (em.max(dim=-1, keepdim=True).values - em).masked_fill(~valid.unsqueeze(-1), 0.0).max().item()
        )
        start, end, trans = self._inference_potentials(
            em_range_max, seq_len, calibration=calibration, temperature=1.0, dtype=torch.float32
        )

        scores = start.unsqueeze(0) + em[:, 0]
        backpointers: List[torch.Tensor] = []
        for t in range(1, seq_len):
            cand = scores.unsqueeze(2) + trans.unsqueeze(0)
            best_prev, best_tag = cand.max(dim=1)
            scores = torch.where(valid[:, t].unsqueeze(1), best_prev + em[:, t], scores)
            backpointers.append(best_tag)

        scores = scores + end.unsqueeze(0)
        best_last = scores.argmax(dim=-1).cpu().tolist()
        lengths = valid.long().sum(dim=1).cpu().tolist()
        bp_cpu = torch.stack(backpointers, dim=0).cpu().tolist() if backpointers else []

        decoded: List[List[int]] = []
        for b in range(bsz):
            seq_l = int(lengths[b])
            if seq_l == 0:
                decoded.append([])
                continue
            path = [int(best_last[b])]
            for t in range(seq_l - 2, -1, -1):
                path.append(int(bp_cpu[t][b][path[-1]]))
            path.reverse()
            decoded.append(path)
        return decoded

    @torch.no_grad()
    def compute_span_confidences(
        self,
        emissions: torch.Tensor,
        tag_paths: List[List[int]],
        mask: Optional[torch.Tensor] = None,
        calibration: Optional[Dict[str, Any]] = None,
        confidence_mode: str = "length_damped_exact",
    ) -> List[List[float]]:
        bsz, seq_len, _ = emissions.shape
        if bsz == 0 or seq_len == 0:
            return [[] for _ in range(bsz)]
        parsed_spans = [_extract_token_spans_from_tags(tag_paths[b], self.id2label) for b in range(bsz)]
        if not any(parsed_spans):
            return [[] for _ in range(bsz)]

        tau = max(1e-3, float(calibration.get("tau_prob", 1.0))) if calibration else 1.0
        em = emissions.float()
        eb_np = _emission_bias_vector_np(self.entity_types, calibration)
        if eb_np is not None:
            em = em + torch.from_numpy(eb_np).to(device=em.device, dtype=torch.float32)
        if tau != 1.0:
            em = em / tau

        valid = torch.ones((bsz, seq_len), dtype=torch.bool, device=em.device) if mask is None else (mask > 0)
        em_shift = em - em.max(dim=-1, keepdim=True).values
        em_range_max = float((-em_shift).masked_fill(~valid.unsqueeze(-1), 0.0).max().item())
        st64, en64, tr64 = self._inference_potentials(
            em_range_max, seq_len, calibration=calibration, temperature=tau, dtype=torch.float64
        )
        em64 = em_shift.double()

        alphas = [st64.unsqueeze(0) + em64[:, 0]]
        for t in range(1, seq_len):
            nxt = torch.logsumexp(alphas[-1].unsqueeze(2) + tr64.unsqueeze(0) + em64[:, t].unsqueeze(1), dim=1)
            alphas.append(torch.where(valid[:, t].unsqueeze(1), nxt, alphas[-1]))
        alpha = torch.stack(alphas, dim=1)
        log_z = torch.logsumexp(alpha[:, -1] + en64.unsqueeze(0), dim=-1)

        betas: List[torch.Tensor] = [torch.zeros((bsz, self.num_labels), dtype=torch.float64, device=em.device)] * seq_len
        pos = torch.arange(seq_len, device=em.device).unsqueeze(0).expand(bsz, -1)
        last_idx = (pos * valid.long()).max(dim=1).values
        beta_cur = en64.unsqueeze(0).expand(bsz, -1).clone()
        betas[seq_len - 1] = beta_cur
        for t in range(seq_len - 2, -1, -1):
            nxt_b = torch.logsumexp(tr64.unsqueeze(0) + em64[:, t + 1].unsqueeze(1) + beta_cur.unsqueeze(1), dim=2)
            beta_cur = torch.where(valid[:, t + 1].unsqueeze(1), nxt_b, beta_cur)
            beta_cur = torch.where((last_idx == t).unsqueeze(1), en64.unsqueeze(0), beta_cur)
            betas[t] = beta_cur
        beta = torch.stack(betas, dim=1)

        a_np = alpha.cpu().numpy()
        b_np = beta.cpu().numpy()
        em_np = em64.cpu().numpy()
        tr_np = tr64.cpu().numpy()
        lz_np = log_z.cpu().numpy()

        out: List[List[float]] = []
        mode = str(confidence_mode or "length_damped_exact").strip().lower()
        for b in range(bsz):
            path = tag_paths[b]
            confs_b: List[float] = []
            for s, e, _ in parsed_spans[b]:
                log_p = float(a_np[b, s, path[s]] + b_np[b, e, path[e]] - lz_np[b])
                for t in range(s, e):
                    log_p += float(tr_np[path[t], path[t + 1]] + em_np[b, t + 1, path[t + 1]])
                lp = min(0.0, log_p)
                if mode == "length_damped_exact":
                    lp = lp / (float(max(1, e - s + 1)) ** LENGTH_DAMPED_EXACT_ALPHA)
                confs_b.append(float(np.clip(math.exp(lp), 0.0, 1.0)))
            out.append(confs_b)
        return _apply_platt(out, calibration)


# ---------------------------------------------------------------------------
# Sparse Span Cross-Attention Verifier (Preserves full checkpoint weights)
# ---------------------------------------------------------------------------

class _SpanDecoderLayer(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_model // self.num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.dropout_p = float(dropout)

        self.self_norm = BlotRMSNorm(self.d_model, eps=rms_norm_eps)
        self.self_qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.self_o = nn.Linear(self.d_model, self.d_model, bias=False)

        self.cross_norm = BlotRMSNorm(self.d_model, eps=rms_norm_eps)
        self.cross_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.cross_kv = nn.Linear(self.d_model, 2 * self.d_model, bias=False)
        self.cross_o = nn.Linear(self.d_model, self.d_model, bias=False)

        self.ffn_norm = BlotRMSNorm(self.d_model, eps=rms_norm_eps)
        self.ffn_fc1 = nn.Linear(self.d_model, ffn_dim, bias=True)
        self.ffn_fc2 = nn.Linear(ffn_dim, self.d_model, bias=True)
        self.resid_dropout = nn.Dropout(self.dropout_p) if self.dropout_p > 0.0 else nn.Identity()

    def _attend(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        ac_device = q.device.type if q.device.type != "meta" else "cpu"
        with torch.amp.autocast(device_type=ac_device, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
            probs = F.softmax(scores.masked_fill(~valid_mask, -1e9), dim=-1, dtype=torch.float32)
            if self.training and self.dropout_p > 0.0:
                probs = F.dropout(probs, p=self.dropout_p, training=True)
            return torch.matmul(probs, v.float()).to(q.dtype)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        span_mask: torch.Tensor,
        self_attn_valid: torch.Tensor,
        cross_attn_valid: torch.Tensor,
        has_doc_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, num_spans, _ = x.shape
        mem_len = memory.shape[1]
        span_mask_f = span_mask.unsqueeze(-1).to(x.dtype)

        qkv = self.self_qkv(self.self_norm(x)).view(bsz, num_spans, 3, self.num_heads, self.head_dim)
        sa = self._attend(
            qkv[:, :, 0].transpose(1, 2),
            qkv[:, :, 1].transpose(1, 2),
            qkv[:, :, 2].transpose(1, 2),
            self_attn_valid,
        ).transpose(1, 2).contiguous().view(bsz, num_spans, self.d_model)
        x = (x + self.resid_dropout(self.self_o(sa))) * span_mask_f

        q_c = self.cross_q(self.cross_norm(x)).view(bsz, num_spans, self.num_heads, self.head_dim).transpose(1, 2)
        kv_c = self.cross_kv(memory).view(bsz, mem_len, 2, self.num_heads, self.head_dim)
        ca = self._attend(
            q_c, kv_c[:, :, 0].transpose(1, 2), kv_c[:, :, 1].transpose(1, 2), cross_attn_valid
        ).transpose(1, 2).contiguous().view(bsz, num_spans, self.d_model)
        x = (x + self.resid_dropout(self.cross_o(ca)) * has_doc_mask.to(x.dtype)) * span_mask_f

        ffn = self.ffn_fc2(F.gelu(self.ffn_fc1(self.ffn_norm(x))))
        return (x + self.resid_dropout(ffn)) * span_mask_f


class SparseSpanCrossAttentionVerifier(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_head_a_tags: int,
        num_head_b_tags: int = 0,
        num_span_classes: int = 15,
        d_model: int = 512,
        num_layers: int = 2,
        num_heads: int = 8,
        max_k: int = 32,
        det_dim: int = 16,
        dropout: float = 0.1,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_head_a_tags = int(num_head_a_tags)
        self.num_head_b_tags = int(num_head_b_tags)
        self.num_span_classes = int(num_span_classes)
        self.d_model = int(d_model)
        self.max_k = int(max_k)
        self.det_dim = int(det_dim)

        self.span_in_dim = 3 * self.hidden_size + self.num_head_a_tags + self.num_head_b_tags + 2 + self.det_dim
        self.span_norm = nn.LayerNorm(self.span_in_dim)
        self.span_fc1 = nn.Linear(self.span_in_dim, self.d_model, bias=True)
        self.span_fc2 = nn.Linear(self.d_model, self.d_model, bias=True)
        self.span_drop = nn.Dropout(float(dropout)) if float(dropout) > 0.0 else nn.Identity()

        self.mem_proj = nn.Linear(self.hidden_size, self.d_model, bias=False)
        self.mem_norm = BlotRMSNorm(self.d_model, eps=rms_norm_eps)
        self.layers = nn.ModuleList(
            [
                _SpanDecoderLayer(
                    d_model=self.d_model,
                    num_heads=int(num_heads),
                    ffn_dim=2 * self.d_model,
                    dropout=float(dropout),
                    rms_norm_eps=rms_norm_eps,
                )
                for _ in range(int(num_layers))
            ]
        )
        self.final_norm = BlotRMSNorm(self.d_model, eps=rms_norm_eps)
        self.class_head = nn.Linear(self.d_model, self.num_span_classes, bias=True)
        self.keep_head = nn.Linear(self.d_model, 1, bias=True)
        self.private_head = nn.Linear(self.d_model, 1, bias=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        span_starts: torch.Tensor,
        span_ends: torch.Tensor,
        span_mask: torch.Tensor,
        head_a_probs: Optional[torch.Tensor] = None,
        head_b_probs: Optional[torch.Tensor] = None,
        privacy_probs: Optional[torch.Tensor] = None,
        det_bits: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        bsz, seq_len, hidden_dim = hidden_states.shape
        num_spans = span_starts.shape[1]
        device = hidden_states.device
        dtype = hidden_states.dtype
        if bsz == 0 or seq_len == 0 or num_spans == 0:
            return {
                "span_class_logits": hidden_states.new_zeros((bsz, num_spans, self.num_span_classes)),
                "span_keep_logits": hidden_states.new_zeros((bsz, num_spans)),
                "span_private_logits": hidden_states.new_zeros((bsz, num_spans)),
            }

        span_mask_b = span_mask.to(device=device, dtype=torch.bool)
        s = span_starts.to(device=device, dtype=torch.long).clamp(0, seq_len - 1)
        e = torch.maximum(span_ends.to(device=device, dtype=torch.long).clamp(0, seq_len - 1), s)
        doc_valid = (
            attention_mask.to(device=device) > 0
            if attention_mask is not None
            else torch.ones((bsz, seq_len), dtype=torch.bool, device=device)
        )

        h_start = torch.gather(hidden_states, 1, s.unsqueeze(-1).expand(bsz, num_spans, hidden_dim))
        h_end = torch.gather(hidden_states, 1, e.unsqueeze(-1).expand(bsz, num_spans, hidden_dim))

        ac_device = device.type if device.type != "meta" else "cpu"
        with torch.amp.autocast(device_type=ac_device, enabled=False):
            pos = torch.arange(seq_len, device=device, dtype=torch.long).view(1, 1, seq_len)
            in_span = (pos >= s.unsqueeze(-1)) & (pos <= e.unsqueeze(-1)) & doc_valid.unsqueeze(1)
            in_span_f = in_span.float()
            pool_w = in_span_f / in_span_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
            h_mean = torch.bmm(pool_w, hidden_states.float()).to(dtype)

            ha_mean = (
                torch.bmm(pool_w, head_a_probs.to(device=device).float()).to(dtype)
                if head_a_probs is not None
                else hidden_states.new_zeros((bsz, num_spans, self.num_head_a_tags))
            )
            parts = [h_start, h_end, h_mean, ha_mean]
            if self.num_head_b_tags > 0:
                hb_mean = (
                    torch.bmm(pool_w, head_b_probs.to(device=device).float()).to(dtype)
                    if head_b_probs is not None
                    else hidden_states.new_zeros((bsz, num_spans, self.num_head_b_tags))
                )
                parts.append(hb_mean)
            if privacy_probs is not None:
                pp = privacy_probs.to(device=device).float()
                if pp.ndim == 2:
                    pp = pp.unsqueeze(-1)
                parts.append(torch.bmm(pool_w, pp[..., :1]).to(dtype))
            else:
                parts.append(hidden_states.new_zeros((bsz, num_spans, 1)))
            parts.append(torch.log1p((e - s + 1).clamp(min=1).float().unsqueeze(-1)).to(dtype))
            if self.det_dim > 0:
                parts.append(
                    det_bits.to(device=device, dtype=dtype)
                    if det_bits is not None
                    else hidden_states.new_zeros((bsz, num_spans, self.det_dim))
                )

        span_feats = torch.cat(parts, dim=-1) * span_mask_b.unsqueeze(-1).to(dtype)
        x = self.span_fc2(self.span_drop(F.gelu(self.span_fc1(self.span_norm(span_feats)))))
        x = x * span_mask_b.unsqueeze(-1).to(x.dtype)

        memory = self.mem_norm(self.mem_proj(hidden_states)) * doc_valid.unsqueeze(-1).to(dtype)

        k_idx = torch.arange(num_spans, device=device)
        diag_k = (k_idx.unsqueeze(0) == k_idx.unsqueeze(1)).unsqueeze(0)
        valid_keys = span_mask_b.unsqueeze(1).expand(bsz, num_spans, num_spans)
        self_attn_valid = torch.where(
            span_mask_b.unsqueeze(-1), valid_keys, diag_k.expand(bsz, num_spans, num_spans)
        ).unsqueeze(1)
        has_doc = doc_valid.any(dim=-1, keepdim=True)
        first_tok = (torch.arange(seq_len, device=device) == 0).unsqueeze(0)
        cross_attn_valid = (doc_valid | ((~has_doc) & first_tok)).unsqueeze(1).unsqueeze(2)
        has_doc_mask = has_doc.unsqueeze(-1)

        for layer in self.layers:
            x = layer(x, memory, span_mask_b, self_attn_valid, cross_attn_valid, has_doc_mask)
        x = self.final_norm(x) * span_mask_b.unsqueeze(-1).to(x.dtype)
        return {
            "span_class_logits": self.class_head(x),
            "span_keep_logits": self.keep_head(x).squeeze(-1),
            "span_private_logits": self.private_head(x).squeeze(-1),
        }


# ---------------------------------------------------------------------------
# Hugging Face Output Dataclass & PreTrainedModel
# ---------------------------------------------------------------------------

@dataclass
class BlotPIITokenClassificationOutput(TokenClassifierOutput):
    """Token classification output extending `TokenClassifierOutput` with dual-head & trim outputs."""

    loss: Optional[torch.FloatTensor] = None
    logits: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    lead_trim_logits: Optional[torch.FloatTensor] = None
    trail_trim_logits: Optional[torch.FloatTensor] = None
    broad_logits: Optional[torch.FloatTensor] = None
    broad_lead_trim_logits: Optional[torch.FloatTensor] = None
    broad_trail_trim_logits: Optional[torch.FloatTensor] = None
    privacy_logits: Optional[torch.FloatTensor] = None
    doc_presence_logits: Optional[torch.FloatTensor] = None


class BlotPIIForTokenClassification(PreTrainedModel):
    """Blot-PII bidirectional Qwen3 PII & secret detection model for Hugging Face Transformers."""

    config_class = BlotPIIConfig
    base_model_prefix = "backbone"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3DecoderLayer"]
    _supports_sdpa = True
    _supports_flash_attn_2 = True
    _supports_flash_attn = True

    def __init__(self, config: BlotPIIConfig) -> None:
        super().__init__(config)
        self.config = config
        self._calibration_cache: Optional[Dict[str, Any]] = None
        self._tokenizer_cache: Optional[Any] = None

        attn_impl = getattr(config, "_attn_implementation", None) or "sdpa"
        q_cfg = _build_qwen3_config(config, attn_implementation=attn_impl)
        self.backbone = Qwen3Model(q_cfg)
        _enforce_bidirectional_qwen3(self.backbone)

        hidden_size = int(config.hidden_size)
        vocab_size = int(config.vocab_size)
        rms_norm_eps = float(config.rms_norm_eps)
        self.hidden_size = hidden_size
        self.vocab_size = vocab_size

        self.char_morph: Optional[BlotCharMorphAdapter] = (
            BlotCharMorphAdapter(
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                morph_dim=int(config.char_morph_dim),
                morph_hidden=int(config.char_morph_hidden),
                kernel_size=int(config.char_morph_kernel_size),
                kernel_sizes=config.char_morph_kernels or None,
                post_norm_skip=bool(config.char_morph_post_norm_skip),
                dropout=float(config.char_morph_dropout),
                init_gate=float(config.char_morph_init_gate),
                rms_norm_eps=rms_norm_eps,
            )
            if bool(config.use_char_morph)
            else None
        )

        need_doc_pool = bool(
            config.use_doc_film
            or config.use_doc_presence_head
            or (config.use_token_privacy_head and config.token_privacy_use_doc_and_broad)
        )
        self.doc_pool: Optional[BidirectionalDocAttentionPool] = (
            BidirectionalDocAttentionPool(
                hidden_size=hidden_size,
                num_queries=max(1, int(config.num_reg_tokens or 4)),
                rms_norm_eps=rms_norm_eps,
            )
            if need_doc_pool
            else None
        )
        self.doc_film: Optional[BoundedDocFiLM] = (
            BoundedDocFiLM(
                hidden_size=hidden_size,
                film_hidden=int(config.doc_film_hidden),
                max_scale=float(config.doc_film_max_scale),
            )
            if bool(config.use_doc_film)
            else None
        )
        self.doc_presence_head: Optional[DocPresenceHead] = (
            DocPresenceHead(
                hidden_size=hidden_size,
                num_targets=1 + len(config.entity_types),
                mlp_hidden=int(config.doc_film_hidden),
            )
            if bool(config.use_doc_presence_head)
            else None
        )

        cls_drop = float(config.classifier_dropout)
        self.dropout = nn.Dropout(cls_drop) if cls_drop > 0.0 else nn.Identity()
        self.score = nn.Linear(hidden_size, config.num_labels, bias=True)
        self.crf: Optional[ConstrainedBIOESCRF] = (
            ConstrainedBIOESCRF(
                list(config.entity_types),
                block_size=int(config.crf_block_size),
                center_transitions=bool(config.crf_center_transitions),
            )
            if bool(config.use_crf)
            else None
        )

        morph_skip_dim = (
            int(config.char_morph_dim)
            if (self.char_morph is not None and bool(config.char_trim_use_morph_skip))
            else 0
        )
        trim_prob_dim = int(config.num_labels) if bool(config.char_trim_use_logits_prob) else 0
        self.boundary_head: Optional[SubtokenBoundaryHead] = (
            SubtokenBoundaryHead(
                hidden_size=hidden_size,
                max_trim_bins=int(config.max_char_trim_bins),
                morph_dim=morph_skip_dim,
                num_label_probs=trim_prob_dim,
            )
            if bool(config.use_char_trim_head)
            else None
        )

        broad_types = list(config.broad_entity_types)
        broad_num = 1 + 4 * len(broad_types)
        if bool(config.use_broad_head):
            self.broad_head: Optional[BroadEntityHead] = BroadEntityHead(
                hidden_size=hidden_size,
                head_hidden=int(config.broad_head_hidden),
                num_labels=broad_num,
                rms_norm_eps=rms_norm_eps,
                dropout=cls_drop,
            )
            self.broad_crf: Optional[ConstrainedBIOESCRF] = (
                ConstrainedBIOESCRF(
                    broad_types,
                    block_size=int(config.crf_block_size),
                    center_transitions=bool(config.crf_center_transitions),
                )
                if bool(config.use_crf)
                else None
            )
            b_trim_prob_dim = broad_num if bool(config.char_trim_use_logits_prob) else 0
            self.broad_boundary_head: Optional[SubtokenBoundaryHead] = (
                SubtokenBoundaryHead(
                    hidden_size=hidden_size,
                    max_trim_bins=int(config.max_char_trim_bins),
                    morph_dim=morph_skip_dim,
                    num_label_probs=b_trim_prob_dim,
                )
                if bool(config.use_broad_boundary_head)
                else None
            )
        else:
            self.broad_head = None
            self.broad_crf = None
            self.broad_boundary_head = None

        if bool(config.use_token_privacy_head):
            self.token_privacy_head: Optional[ContextConditionedTokenPrivacyHead] = (
                ContextConditionedTokenPrivacyHead(
                    hidden_size=hidden_size,
                    mlp_hidden=int(config.token_privacy_hidden),
                    doc_dim=hidden_size if (self.doc_pool is not None and config.token_privacy_use_doc_and_broad) else 0,
                    broad_num_labels=broad_num if (self.broad_head is not None and config.token_privacy_use_doc_and_broad) else 0,
                )
            )
        else:
            self.token_privacy_head = None

        if bool(config.use_span_verifier):
            num_span_classes = 1 + len(config.entity_types) + (len(broad_types) if self.broad_head is not None else 0)
            self.span_verifier: Optional[SparseSpanCrossAttentionVerifier] = SparseSpanCrossAttentionVerifier(
                hidden_size=hidden_size,
                num_head_a_tags=int(config.num_labels),
                num_head_b_tags=broad_num if self.broad_head is not None else 0,
                num_span_classes=num_span_classes,
                d_model=int(config.span_verifier_dim),
                num_layers=int(config.span_verifier_layers),
                num_heads=int(config.span_verifier_heads),
                max_k=int(config.span_verifier_max_k),
                det_dim=int(config.span_verifier_det_dim),
                dropout=cls_drop,
                rms_norm_eps=rms_norm_eps,
            )
        else:
            self.span_verifier = None

        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        std = float(self.config.initializer_range)
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, ConstrainedBIOESCRF):
            module.reset_mask_buffers()

    def post_init(self) -> None:
        super().post_init()
        _enforce_bidirectional_qwen3(self.backbone)

    def _forward_backbone(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        all_valid: bool = False,
        output_hidden_states: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor], Optional[Tuple[torch.Tensor, ...]]]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device
        if bsz == 0 or seq_len == 0:
            emb_w = self.backbone.embed_tokens.weight
            empty_h = emb_w.new_zeros((bsz, seq_len, self.hidden_size), device=device)
            empty_morph = (
                empty_h.new_zeros((bsz, seq_len, self.char_morph.morph_dim))
                if self.char_morph is not None
                else None
            )
            empty_doc = empty_h.new_zeros((bsz, self.hidden_size)) if self.doc_pool is not None else None
            empty_all = (empty_h,) if output_hidden_states else None
            return empty_h, empty_morph, empty_doc, empty_all
        if position_ids is None:
            position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)

        hidden_states = self.backbone.embed_tokens(input_ids)
        morph_features: Optional[torch.Tensor] = None
        morph_delta_out: Optional[torch.Tensor] = None
        if self.char_morph is not None:
            morph_delta, morph_delta_out, morph_features = self.char_morph(
                input_ids,
                attention_mask=None if all_valid else attention_mask,
                dtype=hidden_states.dtype,
                return_conv_feat=bool(self.config.char_trim_use_conv_feat),
                return_post_norm_delta=bool(self.char_morph.post_norm_skip),
            )
            hidden_states = hidden_states + morph_delta

        collected: Optional[List[torch.Tensor]] = [hidden_states] if output_hidden_states else None
        bb_cfg = getattr(self.backbone, "config", None)
        orig_attn_impl = getattr(bb_cfg, "_attn_implementation", None) if bb_cfg is not None else None
        attn_impl = str(orig_attn_impl or "sdpa")
        compute_dtype = _resolve_autocast_compute_dtype(hidden_states)
        cuda_amp_lowp = hidden_states.is_cuda and compute_dtype in (torch.float16, torch.bfloat16)
        needs_sdpa_fallback = (
            (not hidden_states.is_cuda)
            or (hidden_states.dtype not in (torch.float16, torch.bfloat16) and not cuda_amp_lowp)
            or (attention_mask is not None and attention_mask.dim() == 4)
        )
        temp_sdpa_override = False
        if attn_impl.startswith("flash_attention") and needs_sdpa_fallback:
            attn_impl = "sdpa"
            if bb_cfg is not None:
                bb_cfg._attn_implementation = "sdpa"
                temp_sdpa_override = True

        try:
            eff_all_valid = bool(all_valid or attention_mask is None)
            pad_extra = 0
            layer_hidden = hidden_states
            layer_pos_ids = position_ids
            layer_attn_mask_2d = attention_mask

            if attn_impl.startswith("flash_attention"):
                layer_mask: Optional[torch.Tensor] = None if eff_all_valid else attention_mask.to(device=device)
            elif eff_all_valid and attn_impl == "sdpa":
                layer_mask = None
            else:
                if (
                    attn_impl == "sdpa"
                    and (not eff_all_valid)
                    and layer_attn_mask_2d is not None
                    and layer_attn_mask_2d.ndim == 2
                    and seq_len > 0
                    and (seq_len % 8 != 0)
                ):
                    pad_extra = 8 - (seq_len % 8)
                    padded_len = seq_len + pad_extra
                    layer_hidden = F.pad(layer_hidden, (0, 0, 0, pad_extra))
                    layer_pos_ids = F.pad(layer_pos_ids, (0, pad_extra), value=0)
                    am_dev = layer_attn_mask_2d.to(device=device)
                    pad_val = False if am_dev.dtype == torch.bool else 0
                    layer_attn_mask_2d = F.pad(am_dev, (0, pad_extra), value=pad_val)
                    layer_mask = _build_bidirectional_attention_mask(
                        layer_attn_mask_2d, padded_len, compute_dtype, device, bsz
                    )
                else:
                    layer_mask = _build_bidirectional_attention_mask(
                        None if eff_all_valid else layer_attn_mask_2d, seq_len, compute_dtype, device, bsz
                    )

            rope_ref = (
                layer_hidden
                if layer_hidden.dtype == compute_dtype
                else layer_hidden.detach().new_empty((), dtype=compute_dtype)
            )
            position_embeddings = self.backbone.rotary_emb(rope_ref, layer_pos_ids)

            for layer in self.backbone.layers:
                if hasattr(layer, "self_attn"):
                    layer.self_attn.is_causal = False
                layer_out = layer(
                    layer_hidden,
                    attention_mask=layer_mask,
                    position_ids=layer_pos_ids,
                    position_embeddings=position_embeddings,
                    use_cache=False,
                    is_causal=False,
                )
                layer_hidden = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                if collected is not None:
                    collected.append(layer_hidden[:, :seq_len, :] if pad_extra > 0 else layer_hidden)

            hidden_states = layer_hidden[:, :seq_len, :] if pad_extra > 0 else layer_hidden
            hidden_states = self.backbone.norm(hidden_states)
        finally:
            if temp_sdpa_override and bb_cfg is not None:
                bb_cfg._attn_implementation = orig_attn_impl

        if morph_delta_out is not None:
            hidden_states = hidden_states + morph_delta_out.to(hidden_states.dtype)

        doc_vec: Optional[torch.Tensor] = None
        if self.doc_pool is not None:
            doc_vec = self.doc_pool(hidden_states, attention_mask=attention_mask, all_valid=all_valid)
        if self.doc_film is not None and doc_vec is not None:
            hidden_states = self.doc_film(hidden_states, doc_vec)

        return hidden_states, morph_features, doc_vec, (tuple(collected) if collected is not None else None)

    def forward(
        self,
        input_ids: torch.LongTensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        token_type_ids: Optional[torch.LongTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        all_valid: bool = False,
        **kwargs,
    ) -> Union[Tuple[torch.Tensor, ...], BlotPIITokenClassificationOutput]:
        del token_type_ids, output_attentions, kwargs
        use_return_dict = (
            return_dict if return_dict is not None else getattr(self.config, "return_dict", True)
        )
        want_hidden = bool(output_hidden_states)

        hidden_states, morph_features, doc_vec, all_hidden = self._forward_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            all_valid=all_valid,
            output_hidden_states=want_hidden,
        )

        logits = self.score(self.dropout(hidden_states))
        broad_logits = self.broad_head(hidden_states) if self.broad_head is not None else None
        privacy_logits = (
            self.token_privacy_head(hidden_states, doc_vec=doc_vec, broad_logits=broad_logits)
            if self.token_privacy_head is not None
            else None
        )
        doc_presence_logits = (
            self.doc_presence_head(doc_vec)
            if (self.doc_presence_head is not None and doc_vec is not None)
            else None
        )

        lead_trim_logits: Optional[torch.Tensor] = None
        trail_trim_logits: Optional[torch.Tensor] = None
        if self.boundary_head is not None:
            h_trim = hidden_states.detach()
            lbl_probs = (
                F.softmax(logits.detach().float(), dim=-1).to(hidden_states.dtype)
                if self.boundary_head.num_label_probs > 0
                else None
            )
            lead_trim_logits, trail_trim_logits = self.boundary_head(
                h_trim, morph_features=morph_features, label_probs=lbl_probs
            )

        broad_lead_trim_logits: Optional[torch.Tensor] = None
        broad_trail_trim_logits: Optional[torch.Tensor] = None
        if self.broad_boundary_head is not None and broad_logits is not None:
            b_probs = (
                F.softmax(broad_logits.detach().float(), dim=-1).to(hidden_states.dtype)
                if self.broad_boundary_head.num_label_probs > 0
                else None
            )
            broad_lead_trim_logits, broad_trail_trim_logits = self.broad_boundary_head(
                hidden_states.detach(),
                morph_features=morph_features.detach() if morph_features is not None else None,
                label_probs=b_probs,
            )

        loss: Optional[torch.Tensor] = None
        if labels is not None:
            if self.crf is not None:
                crf_nll = self.crf(logits, labels, mask=None if all_valid else attention_mask)
                ce_loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)
                loss = 0.35 * crf_nll + 0.65 * ce_loss
            else:
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), labels.reshape(-1), ignore_index=-100)

        if not use_return_dict:
            out_tuple = (logits,)
            if want_hidden and all_hidden is not None:
                out_tuple = out_tuple + (all_hidden,)
            return ((loss,) + out_tuple) if loss is not None else out_tuple

        return BlotPIITokenClassificationOutput(
            loss=loss,
            logits=logits,
            hidden_states=all_hidden if want_hidden else None,
            attentions=None,
            lead_trim_logits=lead_trim_logits,
            trail_trim_logits=trail_trim_logits,
            broad_logits=broad_logits,
            broad_lead_trim_logits=broad_lead_trim_logits,
            broad_trail_trim_logits=broad_trail_trim_logits,
            privacy_logits=privacy_logits,
            doc_presence_logits=doc_presence_logits,
        )

    # -----------------------------------------------------------------------
    # Calibration Loading & High-Level Calibrated Inference API
    # -----------------------------------------------------------------------

    def _load_calibration_table(self) -> Dict[str, Any]:
        if self._calibration_cache is not None:
            return self._calibration_cache
        cal_data: Optional[Dict[str, Any]] = None
        name_or_path = getattr(self.config, "_name_or_path", None)
        if name_or_path:
            local_p = Path(str(name_or_path)) / "viterbi_calibration.json"
            if local_p.is_file():
                try:
                    cal_data = json.loads(local_p.read_text(encoding="utf-8"))
                except Exception:
                    cal_data = None
            elif not Path(str(name_or_path)).exists():
                try:
                    from huggingface_hub import hf_hub_download

                    dl = hf_hub_download(str(name_or_path), "viterbi_calibration.json")
                    cal_data = json.loads(Path(dl).read_text(encoding="utf-8"))
                except Exception:
                    cal_data = None
        if not isinstance(cal_data, dict):
            cal_data = {
                "confidence_mode": "length_damped_exact",
                "operating_points": DEFAULT_OPERATING_POINTS,
            }
        self._calibration_cache = cal_data
        return cal_data

    def _resolve_operating_point(self, name: str) -> Dict[str, Any]:
        cal_table = self._load_calibration_table()
        op_map = cal_table.get("operating_points", {})
        if isinstance(op_map, dict) and name in op_map and isinstance(op_map[name], dict):
            return dict(op_map[name])
        if name in DEFAULT_OPERATING_POINTS:
            return dict(DEFAULT_OPERATING_POINTS[name])
        raise ValueError(
            f"Unknown operating_point={name!r}. Available: {sorted(set(DEFAULT_OPERATING_POINTS) | set(op_map.keys()))}"
        )

    def _resolve_tokenizer(self, tokenizer: Optional[Any] = None) -> Any:
        if tokenizer is not None:
            return tokenizer
        if self._tokenizer_cache is not None:
            return self._tokenizer_cache
        name_or_path = getattr(self.config, "_name_or_path", None)
        if not name_or_path:
            raise ValueError(
                "tokenizer was not provided and model.config._name_or_path is empty; "
                "pass `tokenizer=AutoTokenizer.from_pretrained(...)` explicitly."
            )
        from transformers import AutoTokenizer

        self._tokenizer_cache = AutoTokenizer.from_pretrained(str(name_or_path), trust_remote_code=True)
        return self._tokenizer_cache

    @torch.no_grad()
    def predict(
        self,
        texts: Union[str, Sequence[str]],
        tokenizer: Any = None,
        *,
        policy: str = "strict_private",
        operating_point: Optional[str] = None,
        broad_operating_point: Optional[str] = None,
        confidence_threshold: float = 0.0,
        max_window_tokens: int = 16384,
        window_overlap: Optional[int] = None,
        window_blend: str = "cosine",
        normalize_nfc: bool = True,
        confidence_mode: str = "length_damped_exact",
    ) -> Union[List[Dict[str, Any]], List[List[Dict[str, Any]]]]:
        """Run full calibrated CRF + subtoken boundary-trimming PII detection.

        Args:
            texts: A single string or sequence of strings.
            tokenizer: Optional Hugging Face tokenizer matching this model. If omitted,
                auto-loads and caches `AutoTokenizer.from_pretrained(self.config._name_or_path)`.
            policy: `"strict_private"` (8 core private PII & secret classes) or `"broad_gdpr"`
                (14 classes: 8 strict private + 6 broad GDPR/contextual classes merged with Head-A precedence).
            operating_point: Head-A operating point (`"default"`, `"high_precision"`, or `"high_recall"`).
            broad_operating_point: Head-B operating point when `policy="broad_gdpr"` (`"broad_default"` or `"broad_high_recall"`).
            confidence_threshold: Optional minimum calibrated span score in `[0.0, 1.0]`.
            max_window_tokens: Maximum tokens per sliding window (up to 32768).
            window_overlap: Overlap tokens between adjacent sliding windows (default: 50%).
            window_blend: Window stitching strategy (`"cosine"` or `"center"`).
            normalize_nfc: Losslessly normalize NFD/combining marks to NFC before tokenization and remap coordinates back.
            confidence_mode: `"length_damped_exact"` (default) or `"exact"`.
        """
        if policy not in ("strict_private", "broad_gdpr"):
            raise ValueError(f"policy must be 'strict_private' or 'broad_gdpr', got {policy!r}")
        single_input = isinstance(texts, str)
        raw_texts: List[str] = [texts] if single_input else list(texts)
        if not raw_texts:
            return [] if single_input else []
        tokenizer = self._resolve_tokenizer(tokenizer)

        head_a_op = self._resolve_operating_point(operating_point or "default")
        head_b_op = (
            self._resolve_operating_point(
                broad_operating_point
                or ("broad_high_recall" if operating_point == "high_recall" else "broad_default")
            )
            if (policy == "broad_gdpr" and self.broad_head is not None)
            else None
        )

        was_training = self.training
        self.eval()
        device = next(self.parameters()).device
        max_win = min(int(max_window_tokens), int(self.config.max_position_embeddings))
        results: List[List[Dict[str, Any]]] = []

        try:
            for raw_text in raw_texts:
                if not raw_text:
                    results.append([])
                    continue
                if normalize_nfc:
                    proc_text, nfc_s, nfc_e = _normalize_text_nfc_with_map(raw_text)
                else:
                    proc_text, nfc_s, nfc_e = raw_text, [], []

                enc = tokenizer(proc_text, add_special_tokens=False, return_offsets_mapping=True)
                input_ids_list: List[int] = [int(x) for x in enc["input_ids"]]
                offsets: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
                n_tok = len(input_ids_list)
                if n_tok == 0:
                    results.append([])
                    continue

                windows = _split_token_sliding_windows(input_ids_list, max_length=max_win, overlap=window_overlap)
                w_logits: List[torch.Tensor] = []
                w_lead: List[torch.Tensor] = []
                w_trail: List[torch.Tensor] = []
                w_broad: List[torch.Tensor] = []
                w_b_lead: List[torch.Tensor] = []
                w_b_trail: List[torch.Tensor] = []

                for win in windows:
                    w_ids = torch.tensor([win["input_ids"]], dtype=torch.long, device=device)
                    w_mask = torch.ones_like(w_ids)
                    out = self.forward(input_ids=w_ids, attention_mask=w_mask, all_valid=True, return_dict=True)
                    w_logits.append(out.logits[0].float().cpu())
                    if out.lead_trim_logits is not None and out.trail_trim_logits is not None:
                        w_lead.append(out.lead_trim_logits[0].float().cpu())
                        w_trail.append(out.trail_trim_logits[0].float().cpu())
                    if policy == "broad_gdpr" and out.broad_logits is not None:
                        w_broad.append(out.broad_logits[0].float().cpu())
                        if out.broad_lead_trim_logits is not None and out.broad_trail_trim_logits is not None:
                            w_b_lead.append(out.broad_lead_trim_logits[0].float().cpu())
                            w_b_trail.append(out.broad_trail_trim_logits[0].float().cpu())

                full_logits = _stitch_window_tensors(windows, w_logits, total_tokens=n_tok, blend=window_blend)
                lead_trims = (
                    _stitch_window_tensors(windows, w_lead, total_tokens=n_tok, blend=window_blend)
                    .argmax(dim=-1)
                    .tolist()
                    if len(w_lead) == len(windows)
                    else None
                )
                trail_trims = (
                    _stitch_window_tensors(windows, w_trail, total_tokens=n_tok, blend=window_blend)
                    .argmax(dim=-1)
                    .tolist()
                    if len(w_trail) == len(windows)
                    else None
                )

                em_a = full_logits.unsqueeze(0).to(device)
                if self.crf is not None:
                    tag_seq_a = self.crf.decode(em_a, calibration=head_a_op)[0]
                    confs_a = (
                        self.crf.compute_span_confidences(
                            em_a, [tag_seq_a], calibration=head_a_op, confidence_mode=confidence_mode
                        )[0]
                        if any(t != 0 for t in tag_seq_a)
                        else []
                    )
                else:
                    tag_seq_a = em_a[0].argmax(dim=-1).cpu().tolist()
                    confs_a = None

                spans_a = _bioes_tags_to_spans(
                    tag_ids=tag_seq_a,
                    offsets=offsets,
                    id2label=self.config.id2label,
                    lead_trims=lead_trims,
                    trail_trims=trail_trims,
                    text=proc_text,
                    strip_whitespace=True,
                    span_confidences=confs_a,
                    strip_markup_delimiters=False,
                )
                if normalize_nfc:
                    spans_a = _remap_spans_from_nfc(spans_a, nfc_s, nfc_e, raw_text)

                if policy == "broad_gdpr" and len(w_broad) == len(windows):
                    full_broad = _stitch_window_tensors(windows, w_broad, total_tokens=n_tok, blend=window_blend)
                    b_lead = (
                        _stitch_window_tensors(windows, w_b_lead, total_tokens=n_tok, blend=window_blend)
                        .argmax(dim=-1)
                        .tolist()
                        if len(w_b_lead) == len(windows)
                        else None
                    )
                    b_trail = (
                        _stitch_window_tensors(windows, w_b_trail, total_tokens=n_tok, blend=window_blend)
                        .argmax(dim=-1)
                        .tolist()
                        if len(w_b_trail) == len(windows)
                        else None
                    )
                    em_b = full_broad.unsqueeze(0).to(device)
                    if self.broad_crf is not None:
                        tag_seq_b = self.broad_crf.decode(em_b, calibration=head_b_op)[0]
                        confs_b = (
                            self.broad_crf.compute_span_confidences(
                                em_b, [tag_seq_b], calibration=head_b_op, confidence_mode=confidence_mode
                            )[0]
                            if any(t != 0 for t in tag_seq_b)
                            else []
                        )
                    else:
                        tag_seq_b = em_b[0].argmax(dim=-1).cpu().tolist()
                        confs_b = None

                    spans_b = _bioes_tags_to_spans(
                        tag_ids=tag_seq_b,
                        offsets=offsets,
                        id2label=self.config.broad_id2label,
                        lead_trims=b_lead,
                        trail_trims=b_trail,
                        text=proc_text,
                        strip_whitespace=True,
                        span_confidences=confs_b,
                        strip_markup_delimiters=True,
                    )
                    if normalize_nfc:
                        spans_b = _remap_spans_from_nfc(spans_b, nfc_s, nfc_e, raw_text)
                    final_spans = _merge_dual_head_spans(spans_a, spans_b)
                else:
                    final_spans = spans_a

                if confidence_threshold > 0.0:
                    final_spans = [
                        sp for sp in final_spans if float(sp.get("score", 1.0)) >= float(confidence_threshold)
                    ]
                results.append(final_spans)
        finally:
            if was_training:
                self.train()

        return results[0] if single_input else results

    @torch.no_grad()
    def redact(
        self,
        text: str,
        tokenizer: Any = None,
        *,
        policy: str = "strict_private",
        operating_point: Optional[str] = None,
        broad_operating_point: Optional[str] = None,
        confidence_threshold: float = 0.0,
        placeholder: str = "[{label}]",
        **kwargs,
    ) -> Dict[str, Any]:
        """Detect PII spans and return `{"text": redacted_text, "spans": spans}`."""
        spans = self.predict(
            text,
            tokenizer,
            policy=policy,
            operating_point=operating_point,
            broad_operating_point=broad_operating_point,
            confidence_threshold=confidence_threshold,
            **kwargs,
        )
        assert isinstance(spans, list)
        out_parts: List[str] = []
        cursor = 0
        for sp in sorted(spans, key=lambda x: (int(x["start"]), int(x["end"]))):
            s, e = int(sp["start"]), int(sp["end"])
            if s < cursor:
                continue
            out_parts.append(text[cursor:s])
            out_parts.append(placeholder.format(label=str(sp["label"]).upper()))
            cursor = e
        out_parts.append(text[cursor:])
        return {"text": "".join(out_parts), "spans": spans}


class BlotPIITokenClassificationPipeline(_HFPipelineBase):
    """Calibrated Hugging Face `token-classification` pipeline for Blot-PII.

    Runs full BIOES CRF Viterbi decoding, neural character-boundary trimming, lossless NFC
    offset remapping, and runtime `strict_private` / `broad_gdpr` policy selection so standard
    `transformers.pipeline("token-classification", model=..., trust_remote_code=True)` calls
    never split multi-token BIOES spans on `E-` / `S-` tags.
    """

    default_input_names = "sequences"
    _load_processor = False
    _load_image_processor = False
    _load_feature_extractor = False
    _load_tokenizer = True

    def _sanitize_parameters(
        self,
        policy: Optional[str] = None,
        operating_point: Optional[str] = None,
        broad_operating_point: Optional[str] = None,
        confidence_threshold: Optional[float] = None,
        aggregation_strategy: Any = None,
        ignore_labels: Optional[Sequence[str]] = None,
        grouped_entities: Optional[bool] = None,
        ignore_subwords: Optional[bool] = None,
        stride: Optional[int] = None,
        max_window_tokens: Optional[int] = None,
        normalize_nfc: Optional[bool] = None,
        **kwargs: Any,
    ) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
        del ignore_subwords, stride, kwargs
        postprocess_params: Dict[str, Any] = {}
        if policy is not None:
            postprocess_params["policy"] = policy
        if operating_point is not None:
            postprocess_params["operating_point"] = operating_point
        if broad_operating_point is not None:
            postprocess_params["broad_operating_point"] = broad_operating_point
        if confidence_threshold is not None:
            postprocess_params["confidence_threshold"] = float(confidence_threshold)
        if aggregation_strategy is not None:
            postprocess_params["aggregation_strategy"] = aggregation_strategy
        elif grouped_entities is False:
            postprocess_params["aggregation_strategy"] = "none"
        if ignore_labels is not None:
            postprocess_params["ignore_labels"] = list(ignore_labels)
        if max_window_tokens is not None:
            postprocess_params["max_window_tokens"] = int(max_window_tokens)
        if normalize_nfc is not None:
            postprocess_params["normalize_nfc"] = bool(normalize_nfc)
        return {}, {}, postprocess_params

    @staticmethod
    def _extract_text(item: Any) -> str:
        if isinstance(item, str):
            return item
        if isinstance(item, dict) and "text" in item:
            return str(item["text"])
        return str(item)

    @staticmethod
    def _format_spans(spans: List[Dict[str, Any]], params: Dict[str, Any]) -> List[Dict[str, Any]]:
        raw_ignore = params.get("ignore_labels")
        ignore_set = set(raw_ignore) if raw_ignore is not None else {"O"}
        agg = params.get("aggregation_strategy", "simple")
        agg_name = str(getattr(agg, "value", getattr(agg, "name", agg if agg is not None else "simple"))).lower()
        out: List[Dict[str, Any]] = []
        for idx, sp in enumerate(spans):
            lbl = str(sp["label"])
            if lbl in ignore_set:
                continue
            if agg_name == "none":
                out.append(
                    {
                        "entity": f"S-{lbl}",
                        "score": float(sp["score"]),
                        "index": idx,
                        "word": str(sp["text"]),
                        "start": int(sp["start"]),
                        "end": int(sp["end"]),
                    }
                )
            else:
                out.append(
                    {
                        "entity_group": lbl,
                        "score": float(sp["score"]),
                        "word": str(sp["text"]),
                        "start": int(sp["start"]),
                        "end": int(sp["end"]),
                    }
                )
        return out

    def _predict_batch_texts(
        self, batch_texts: List[str], params: Dict[str, Any]
    ) -> List[List[Dict[str, Any]]]:
        eff_policy = params.get("policy") or getattr(self.model.config, "default_policy", "strict_private")
        raw_results = self.model.predict(
            batch_texts,
            self.tokenizer,
            policy=eff_policy,
            operating_point=params.get("operating_point"),
            broad_operating_point=params.get("broad_operating_point"),
            confidence_threshold=float(params.get("confidence_threshold") or 0.0),
            max_window_tokens=int(params.get("max_window_tokens") or 16384),
            normalize_nfc=bool(True if params.get("normalize_nfc") is None else params["normalize_nfc"]),
        )
        return [self._format_spans(doc_spans, params) for doc_spans in raw_results]

    def preprocess(self, input_: Any, **preprocess_parameters: Any) -> Dict[str, Any]:
        del preprocess_parameters
        return {"raw_text": self._extract_text(input_)}

    def _forward(self, model_inputs: Dict[str, Any], **forward_parameters: Any) -> Dict[str, Any]:
        del forward_parameters
        return {"raw_text": model_inputs["raw_text"]}

    def postprocess(self, model_outputs: Dict[str, Any], **postprocess_parameters: Any) -> List[Dict[str, Any]]:
        return self._predict_batch_texts([model_outputs["raw_text"]], postprocess_parameters)[0]

    def __call__(
        self,
        inputs: Any,
        *args: Any,
        num_workers: Optional[int] = None,
        batch_size: Optional[int] = None,
        **kwargs: Any,
    ) -> Any:
        del args, num_workers
        _, _, call_post = self._sanitize_parameters(**kwargs)
        params = {**getattr(self, "_postprocess_params", {}), **call_post}
        eff_bs = max(1, int(batch_size or getattr(self, "_batch_size", None) or 8))

        if isinstance(inputs, str) or (isinstance(inputs, dict) and "text" in inputs):
            return self._predict_batch_texts([self._extract_text(inputs)], params)[0]

        if isinstance(inputs, (list, tuple)):
            texts = [self._extract_text(x) for x in inputs]
            outputs: List[List[Dict[str, Any]]] = []
            for start_i in range(0, len(texts), eff_bs):
                outputs.extend(self._predict_batch_texts(texts[start_i : start_i + eff_bs], params))
            return outputs

        if isinstance(inputs, Iterable):
            def _gen():
                chunk: List[str] = []
                for item in inputs:
                    chunk.append(self._extract_text(item))
                    if len(chunk) >= eff_bs:
                        yield from self._predict_batch_texts(chunk, params)
                        chunk = []
                if chunk:
                    yield from self._predict_batch_texts(chunk, params)

            return _gen()

        return self._predict_batch_texts([self._extract_text(inputs)], params)[0]


__all__ = [
    "BlotPIIConfig",
    "BlotPIIForTokenClassification",
    "BlotPIITokenClassificationOutput",
    "BlotPIITokenClassificationPipeline",
]
