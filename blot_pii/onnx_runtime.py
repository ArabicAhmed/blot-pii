"""Portable ONNX Runtime predictor for Blot-PII (exact BIOES CRF + boundary trimming)."""

from __future__ import annotations

import json
import math
import os
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

LENGTH_DAMPED_EXACT_ALPHA = 0.35

_NFC_NON_BOUNDARY_STARTERS = frozenset(
    {
        0x09BE, 0x09D7, 0x0B3E, 0x0B56, 0x0B57, 0x0BBE, 0x0BD7, 0x0CC2,
        0x0CD5, 0x0CD6, 0x0D3E, 0x0D57, 0x0DCF, 0x0DDF, 0x0F73, 0x0F75,
        0x0F81, 0x0FB5, 0x0FB7, 0x102E, 0x1B35, 0x11127, 0x1133E, 0x11357,
        0x114B0, 0x114BA, 0x114BD, 0x115AF, 0x11930,
    }
)


def _is_nfc_boundary(ch: str, prev_cp: int) -> bool:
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


def normalize_nfc_with_map(text: str) -> Tuple[str, List[int], List[int]]:
    """Normalize text to Unicode NFC while tracking exact raw character offsets."""
    n = len(text)
    if n == 0:
        return "", [], []
    if unicodedata.is_normalized("NFC", text):
        return text, list(range(n)), list(range(1, n + 1))

    norm = unicodedata.normalize
    clusters: List[List[Any]] = []
    cs = 0
    prev_cp = ord(text[0])
    for i in range(1, n):
        if _is_nfc_boundary(text[i], prev_cp):
            clusters.append([cs, i, norm("NFC", text[cs:i])])
            cs = i
        prev_cp = ord(text[i])
    clusters.append([cs, n, norm("NFC", text[cs:n])])

    full_nfc = norm("NFC", text)
    if "".join(c[2] for c in clusters) != full_nfc:
        clusters = [[0, n, full_nfc]]

    n2r_s: List[int] = []
    n2r_e: List[int] = []
    for rs, re_, chunk in clusters:
        clen = len(chunk)
        if clen == 0:
            continue
        if clen == re_ - rs and chunk == text[rs:re_]:
            for k in range(clen):
                n2r_s.append(rs + k)
                n2r_e.append(rs + k + 1)
        else:
            n2r_s.extend([rs] * clen)
            n2r_e.extend([re_] * clen)
    return "".join(c[2] for c in clusters), n2r_s, n2r_e


def remap_spans(
    spans: Sequence[Dict[str, Any]],
    n2r_s: Sequence[int],
    n2r_e: Sequence[int],
    raw_text: str,
) -> List[Dict[str, Any]]:
    """Map span coordinates from NFC-normalized text back onto raw input text."""
    nfc_len = len(n2r_s)
    raw_len = len(raw_text)
    if nfc_len == 0 or raw_len == 0:
        return []
    out: List[Dict[str, Any]] = []
    for sp in spans:
        s = max(0, min(int(sp["start"]), nfc_len))
        e = max(0, min(int(sp["end"]), nfc_len))
        if e <= s:
            continue
        rs = max(0, min(int(n2r_s[s]), raw_len))
        re_ = max(rs, min(int(n2r_e[e - 1]), raw_len))
        if re_ <= rs:
            continue
        item = dict(sp)
        item["start"] = rs
        item["end"] = re_
        item["text"] = raw_text[rs:re_]
        out.append(item)
    return out


def _parse_tag(tag: str) -> Tuple[str, str]:
    if tag == "O":
        return "O", ""
    prefix, entity = tag.split("-", 1)
    return prefix, entity


def build_calibration_masks(id2label: Dict[int, str]) -> Tuple[np.ndarray, ...]:
    """Build the 6 legal BIOES transition masks used by runtime operating points."""
    c = len(id2label)
    masks = [np.zeros((c, c), dtype=np.float32) for _ in range(6)]
    for i in range(c):
        pi, ei = _parse_tag(id2label[i])
        for j in range(c):
            pj, ej = _parse_tag(id2label[j])
            legal = (pi in ("O", "E", "S") and pj in ("O", "B", "S")) or (
                pi in ("B", "I") and pj in ("I", "E") and ei == ej
            )
            if not legal:
                continue
            if pi == "O" and pj == "O":
                masks[0][i, j] = 1.0
            elif pi == "O" and pj in ("B", "S"):
                masks[1][i, j] = 1.0
            elif pi in ("E", "S") and pj == "O":
                masks[2][i, j] = 1.0
            elif pi in ("E", "S") and pj in ("B", "S"):
                masks[3][i, j] = 1.0
            elif pi in ("B", "I") and pj == "I":
                masks[4][i, j] = 1.0
            elif pi in ("B", "I") and pj == "E":
                masks[5][i, j] = 1.0
    return tuple(masks)


def _adaptive_imp(em_range: float, seq_len: int, pot_max: float, fp64: bool) -> float:
    scale = (max(0.0, em_range) + max(0.0, pot_max)) * float(max(seq_len, 1)) * 4.0 + 1e6
    return -min(max(1e6, scale), 1e100 if fp64 else 1e30)


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    mx = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(mx + np.log(np.sum(np.exp(x - mx), axis=axis, keepdims=True)), axis=axis)


def _apply_emission_bias(em: np.ndarray, id2label: Dict[int, str], cal: Optional[Dict[str, Any]]) -> np.ndarray:
    if not cal:
        return em
    o_bias = float(cal.get("o_bias", 0.0))
    class_biases = cal.get("class_biases", {}) or {}
    if o_bias == 0.0 and not any(float(v) != 0.0 for v in class_biases.values()):
        return em
    bias = np.zeros((len(id2label),), dtype=np.float32)
    bias[0] = np.float32(o_bias)
    for idx, tag in id2label.items():
        if tag != "O":
            _, ent = tag.split("-", 1)
            if ent in class_biases:
                bias[idx] = np.float32(class_biases[ent])
    return em + bias[None, :]


def _build_potentials(
    crf_dict: Dict[str, Any],
    cal_masks: Tuple[np.ndarray, ...],
    cal: Optional[Dict[str, Any]],
    tau: float,
    em_range: float,
    seq_len: int,
    fp64: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    inv_t = 1.0 / max(float(tau), 1e-6)
    s_ok = np.asarray(crf_dict["start_ok"], dtype=np.bool_)
    e_ok = np.asarray(crf_dict["end_ok"], dtype=np.bool_)
    t_ok = np.asarray(crf_dict["trans_ok"], dtype=np.bool_)

    start = np.asarray(crf_dict["start_transitions"], dtype=np.float32) * inv_t
    end = np.asarray(crf_dict["end_transitions"], dtype=np.float32) * inv_t
    trans = np.asarray(crf_dict["transitions"], dtype=np.float32).copy()

    if crf_dict.get("center_transitions", True):
        lf = t_ok.astype(np.float32)
        col_c = np.maximum(lf.sum(axis=0, keepdims=True), 1.0)
        trans = trans - (trans * lf).sum(axis=0, keepdims=True) / col_c

    if cal:
        keys = (
            "transition_bias_background_stay",
            "transition_bias_background_to_start",
            "transition_bias_end_to_background",
            "transition_bias_end_to_start",
            "transition_bias_inside_to_continue",
            "transition_bias_inside_to_end",
        )
        for k, mk in zip(keys, cal_masks):
            b_val = float(cal.get(k, 0.0))
            if b_val != 0.0:
                trans = trans + np.float32(b_val) * mk

    trans = trans * inv_t
    pot_max = max(
        float(np.max(np.abs(start[s_ok]))) if s_ok.any() else 0.0,
        float(np.max(np.abs(end[e_ok]))) if e_ok.any() else 0.0,
        float(np.max(np.abs(trans[t_ok]))) if t_ok.any() else 0.0,
    )
    imp = _adaptive_imp(em_range, seq_len, pot_max, fp64=fp64)
    dt = np.float64 if fp64 else np.float32
    return (
        np.where(s_ok, start.astype(dt), imp),
        np.where(e_ok, end.astype(dt), imp),
        np.where(t_ok, trans.astype(dt), imp),
    )


def viterbi_decode_with_confidences(
    emissions: np.ndarray,
    crf_dict: Dict[str, Any],
    id2label: Dict[int, str],
    cal_masks: Tuple[np.ndarray, ...],
    cal: Optional[Dict[str, Any]] = None,
) -> Tuple[List[int], List[float]]:
    """Run constrained BIOES Viterbi decoding and length-damped Platt-calibrated confidences."""
    seq_len, c = emissions.shape
    if seq_len == 0:
        return [], []
    em = _apply_emission_bias(emissions.astype(np.float32, copy=False), id2label, cal)
    em_range = float(np.max(np.max(em, axis=-1, keepdims=True) - em))
    st, en, tr = _build_potentials(crf_dict, cal_masks, cal, 1.0, em_range, seq_len, fp64=False)

    scores = st + em[0]
    bps = np.zeros((max(seq_len - 1, 0), c), dtype=np.int32)
    for t in range(1, seq_len):
        cand = scores[:, None] + tr
        bps[t - 1] = np.argmax(cand, axis=0)
        scores = cand[bps[t - 1], np.arange(c)] + em[t]
    scores = scores + en
    path = [int(np.argmax(scores))]
    for t in range(seq_len - 2, -1, -1):
        path.append(int(bps[t, path[-1]]))
    path.reverse()

    tok_spans: List[Tuple[int, int, str]] = []
    cur_l: Optional[str] = None
    cur_s = -1
    for i, tid in enumerate(path):
        tag = id2label[tid]
        if tag == "O":
            cur_l, cur_s = None, -1
        elif tag.startswith("S-"):
            tok_spans.append((i, i, tag[2:]))
            cur_l, cur_s = None, -1
        elif tag.startswith("B-"):
            cur_l, cur_s = tag[2:], i
        elif tag.startswith("E-") and cur_l == tag[2:] and cur_s >= 0:
            tok_spans.append((cur_s, i, cur_l))
            cur_l, cur_s = None, -1
        elif tag.startswith("I-") and cur_l == tag[2:]:
            continue
        else:
            cur_l, cur_s = None, -1

    if not tok_spans:
        return path, []

    tau = max(1e-3, float(cal.get("tau_prob", 1.0))) if cal else 1.0
    em_t = (em / np.float32(tau)).astype(np.float64)
    em_shift = em_t - np.max(em_t, axis=-1, keepdims=True)
    em_r_t = float(np.max(-em_shift))
    st64, en64, tr64 = _build_potentials(crf_dict, cal_masks, cal, tau, em_r_t, seq_len, fp64=True)

    alpha = np.zeros((seq_len, c), dtype=np.float64)
    alpha[0] = st64 + em_shift[0]
    for t in range(1, seq_len):
        alpha[t] = _logsumexp(alpha[t - 1][:, None] + tr64, axis=0) + em_shift[t]
    log_z = float(_logsumexp(alpha[-1] + en64, axis=0))

    beta = np.zeros((seq_len, c), dtype=np.float64)
    beta[-1] = en64
    for t in range(seq_len - 2, -1, -1):
        beta[t] = _logsumexp(tr64 + em_shift[t + 1][None, :] + beta[t + 1][None, :], axis=1)

    ps = float(cal.get("platt_scale", 1.0)) if cal else 1.0
    pb = float(cal.get("platt_bias", 0.0)) if cal else 0.0
    confs: List[float] = []
    for s, e, _ in tok_spans:
        lp = float(alpha[s, path[s]] + beta[e, path[e]] - log_z)
        for t in range(s, e):
            lp += float(tr64[path[t], path[t + 1]] + em_shift[t + 1, path[t + 1]])
        lp = min(0.0, lp) / (float(max(1, e - s + 1)) ** LENGTH_DAMPED_EXACT_ALPHA)
        p = float(np.clip(math.exp(lp), 1e-6, 1.0 - 1e-6))
        if abs(ps - 1.0) > 1e-12 or abs(pb) > 1e-12:
            z = max(-30.0, min(30.0, ps * math.log(p / (1.0 - p)) + pb))
            p = 1.0 / (1.0 + math.exp(-z))
        confs.append(round(p, 6))
    return path, confs


def _strip_markup_span(text: str, s: int, e: int) -> Tuple[int, int]:
    s = max(0, min(s, len(text)))
    e = max(s, min(e, len(text)))
    changed = True
    while changed and s < e:
        changed = False
        while s < e and text[s] in "<>,;|\t\r\n ":
            s += 1
            changed = True
        while e > s and text[e - 1] in "<>,;|\t\r\n ":
            e -= 1
            changed = True
        if e - s >= 2 and text[s] == '"' and text[e - 1] == '"' and text[s + 1 : e - 1].count('"') % 2 == 0:
            s += 1
            e -= 1
            changed = True
    return s, e


def bioes_tags_to_spans(
    tag_ids: Sequence[int],
    offsets: Sequence[Tuple[int, int]],
    id2label: Dict[int, str],
    lead_trims: Optional[Sequence[int]],
    trail_trims: Optional[Sequence[int]],
    text: str,
    confidences: Sequence[float],
    strip_markup: bool = False,
) -> List[Dict[str, Any]]:
    """Convert BIOES tag sequences and subtoken trim offsets into character-level spans."""
    spans: List[Dict[str, Any]] = []
    cur_label: Optional[str] = None
    cur_start: Optional[int] = None
    cur_fb = -1
    cur_last = -1
    ci = 0
    n = len(text)

    def _emit(lbl: str, s: int, e: int, score: float) -> None:
        s, e = max(0, s), min(n, e)
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if strip_markup and e > s:
            s, e = _strip_markup_span(text, s, e)
        if e > s:
            spans.append({"label": lbl, "start": s, "end": e, "text": text[s:e], "score": score})

    for idx, tid in enumerate(tag_ids):
        tag = id2label[int(tid)]
        ts, te = offsets[idx]
        tlen = te - ts
        lt = max(0, int(lead_trims[idx])) if lead_trims is not None else 0
        rt = max(0, int(trail_trims[idx])) if trail_trims is not None else 0

        if tag == "O":
            cur_label, cur_start, cur_fb, cur_last = None, None, -1, -1
        elif tag.startswith("S-"):
            sc = float(confidences[ci]) if ci < len(confidences) else 1.0
            ci += 1
            if tlen > 0:
                if lt + rt >= tlen:
                    lt = min(lt, tlen - 1)
                    rt = min(rt, max(0, tlen - 1 - lt))
                s, e = ts + lt, te - rt
                if not text[s:e].strip():
                    s, e = ts, te
                _emit(tag[2:], s, e, sc)
            cur_label, cur_start, cur_fb, cur_last = None, None, -1, -1
        elif tag.startswith("B-"):
            cur_label = tag[2:]
            cur_fb, cur_last = ts, te
            cur_start = ts + min(lt, tlen - 1) if tlen > 0 else None
        elif tag.startswith("E-") and cur_label == tag[2:]:
            sc = float(confidences[ci]) if ci < len(confidences) else 1.0
            ci += 1
            if tlen > 0:
                s = ts if cur_start is None else cur_start
                e = max(s + 1, te - min(rt, tlen - 1))
                _emit(cur_label, s, e, sc)
            else:
                s = cur_start if cur_start is not None else cur_fb
                e = max(te, cur_last)
                if s >= 0 and e > s:
                    _emit(cur_label, s, e, sc)
            cur_label, cur_start, cur_fb, cur_last = None, None, -1, -1
        elif tag.startswith("I-") and cur_label == tag[2:]:
            if tlen > 0:
                if cur_start is None:
                    cur_start = ts
                cur_last = te
        else:
            cur_label, cur_start, cur_fb, cur_last = None, None, -1, -1
    return spans


def merge_dual_head_spans(
    strict_spans: Sequence[Dict[str, Any]],
    broad_spans: Sequence[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Merge strict and broad spans, giving strict private spans precedence on overlap."""
    strict_intervals = [(sp["start"], sp["end"]) for sp in strict_spans]
    merged = list(strict_spans)
    for sp in broad_spans:
        if any(sp["start"] < ae and a_s < sp["end"] for a_s, ae in strict_intervals):
            continue
        merged.append(sp)
    merged.sort(key=lambda x: (x["start"], x["end"], x["label"]))
    return merged


def redact_spans(
    text: str,
    spans: Sequence[Dict[str, Any]],
    placeholder: str = "[{label}]",
    mask_style: Optional[str] = None,
) -> str:
    """Replace detected spans in `text` with labeled placeholders or block masks."""
    parts: List[str] = []
    cursor = 0
    for sp in sorted(spans, key=lambda x: (int(x["start"]), int(x["end"]))):
        s, e = int(sp["start"]), int(sp["end"])
        if s < cursor:
            continue
        parts.append(text[cursor:s])
        lbl = str(sp["label"]).upper()
        if mask_style == "block":
            parts.append("\u2588" * max(4, min(14, e - s)))
        elif mask_style == "angle":
            parts.append(f"<{lbl}>")
        else:
            parts.append(placeholder.format(label=lbl))
        cursor = e
    parts.append(text[cursor:])
    return "".join(parts)


class BlotONNXPredictor:
    """Calibrated ONNX Runtime inference engine for Blot-PII (no PyTorch required)."""

    VARIANT_FILES: Dict[str, Tuple[str, str]] = {
        "q4": ("onnx/model_q4.onnx", "onnx/model_q4.onnx_data"),
        "q4f16": ("onnx/model_q4f16.onnx", "onnx/model_q4f16.onnx_data"),
        "fp16": ("onnx/model_fp16.onnx", "onnx/model_fp16.onnx_data"),
    }

    def __init__(
        self,
        model_id_or_dir: str = "ArabicAhmed/blot-pii",
        *,
        variant: str = "q4",
        providers: Optional[Sequence[str]] = None,
        token: Optional[str] = None,
        num_threads: Optional[int] = None,
    ) -> None:
        if variant not in self.VARIANT_FILES:
            raise ValueError(f"variant must be one of {tuple(self.VARIANT_FILES)}, got {variant!r}")

        import onnxruntime as ort
        from tokenizers import Tokenizer

        onnx_rel, data_rel = self.VARIANT_FILES[variant]
        local_path = Path(model_id_or_dir)
        if local_path.is_dir():
            onnx_p = local_path / onnx_rel
            tok_p = local_path / "tokenizer.json"
            crf_p = local_path / "crf_params.json"
            cal_p = local_path / "viterbi_calibration.json"
        else:
            from huggingface_hub import hf_hub_download

            dl_dir = str(Path(tempfile.gettempdir()) / "blot-pii-onnx" / model_id_or_dir.replace("/", "__"))
            onnx_p = Path(hf_hub_download(model_id_or_dir, onnx_rel, token=token, local_dir=dl_dir))
            hf_hub_download(model_id_or_dir, data_rel, token=token, local_dir=dl_dir)
            tok_p = Path(hf_hub_download(model_id_or_dir, "tokenizer.json", token=token, local_dir=dl_dir))
            crf_p = Path(hf_hub_download(model_id_or_dir, "crf_params.json", token=token, local_dir=dl_dir))
            cal_p = Path(hf_hub_download(model_id_or_dir, "viterbi_calibration.json", token=token, local_dir=dl_dir))

        self.tokenizer = Tokenizer.from_file(str(tok_p))
        self.crf_params = json.loads(crf_p.read_text(encoding="utf-8"))
        self.calibration = json.loads(cal_p.read_text(encoding="utf-8"))

        self.id2label_a = {int(k): str(v) for k, v in self.crf_params["strict_private"]["id2label"].items()}
        self.id2label_b = {int(k): str(v) for k, v in self.crf_params["broad_gdpr"]["id2label"].items()}
        self.cal_masks_a = build_calibration_masks(self.id2label_a)
        self.cal_masks_b = build_calibration_masks(self.id2label_b)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = int(num_threads or min(os.cpu_count() or 2, 4))
        self.session = ort.InferenceSession(
            str(onnx_p),
            sess_options=opts,
            providers=list(providers) if providers else ["CPUExecutionProvider"],
        )

    def predict(
        self,
        text: str,
        *,
        policy: str = "strict_private",
        operating_point: str = "default",
        broad_operating_point: Optional[str] = None,
        confidence_threshold: float = 0.0,
        max_window_tokens: int = 2048,
    ) -> List[Dict[str, Any]]:
        if policy not in ("strict_private", "broad_gdpr"):
            raise ValueError(f"policy must be 'strict_private' or 'broad_gdpr', got {policy!r}")
        if not text or not text.strip():
            return []

        proc_text, n2r_s, n2r_e = normalize_nfc_with_map(text)
        enc = self.tokenizer.encode(proc_text, add_special_tokens=False)
        ids_all = enc.ids
        offsets = [(int(a), int(b)) for a, b in enc.offsets]
        n_tok = len(ids_all)
        if n_tok == 0:
            return []

        if n_tok <= max_window_tokens:
            wins = [(0, n_tok)]
        else:
            stride = max(1, max_window_tokens // 2)
            wins = []
            pos = 0
            while pos < n_tok:
                end = min(pos + max_window_tokens, n_tok)
                wins.append((pos, end))
                if end >= n_tok:
                    break
                pos = min(pos + stride, n_tok - max_window_tokens)

        outs_acc: Optional[List[np.ndarray]] = None
        w_sum = np.zeros((n_tok,), dtype=np.float32)

        for wi, (ws, we) in enumerate(wins):
            w_ids = np.asarray([ids_all[ws:we]], dtype=np.int64)
            w_mask = np.ones_like(w_ids, dtype=np.int64)
            res = self.session.run(None, {"input_ids": w_ids, "attention_mask": w_mask})
            if outs_acc is None:
                outs_acc = [np.zeros((n_tok, r.shape[-1]), dtype=np.float32) for r in res]
            wlen = we - ws
            weights = np.ones((wlen,), dtype=np.float32)
            if len(wins) > 1:
                if wi > 0:
                    ov = max(0, min(wlen, wins[wi - 1][1] - ws))
                    if ov > 0:
                        j = np.arange(ov, dtype=np.float32)
                        weights[:ov] *= 0.5 * (1.0 - np.cos(np.pi * (j + 0.5) / float(ov)))
                if wi < len(wins) - 1:
                    ov = max(0, min(wlen, we - wins[wi + 1][0]))
                    if ov > 0:
                        j = np.arange(ov, dtype=np.float32)
                        weights[wlen - ov :] *= 0.5 * (1.0 + np.cos(np.pi * (j + 0.5) / float(ov)))
            for k, r in enumerate(res):
                outs_acc[k][ws:we] += weights[:, None] * r[0]
            w_sum[ws:we] += weights

        assert outs_acc is not None
        denom = np.maximum(w_sum, 1e-8)[:, None]
        logits_a, lead_a, trail_a, logits_b, lead_b, trail_b = [a / denom for a in outs_acc]

        op_map = self.calibration.get("operating_points", {})
        cal_a = op_map.get(operating_point, op_map.get("default", {}))
        tags_a, confs_a = viterbi_decode_with_confidences(
            logits_a, self.crf_params["strict_private"], self.id2label_a, self.cal_masks_a, cal_a
        )
        spans_a = bioes_tags_to_spans(
            tags_a, offsets, self.id2label_a, lead_a.argmax(-1).tolist(), trail_a.argmax(-1).tolist(), proc_text, confs_a
        )
        spans_a = remap_spans(spans_a, n2r_s, n2r_e, text)

        if policy == "broad_gdpr":
            b_op = broad_operating_point or (
                "broad_high_recall" if operating_point == "high_recall" else "broad_default"
            )
            cal_b = op_map.get(b_op, op_map.get("broad_default", {}))
            tags_b, confs_b = viterbi_decode_with_confidences(
                logits_b, self.crf_params["broad_gdpr"], self.id2label_b, self.cal_masks_b, cal_b
            )
            spans_b = bioes_tags_to_spans(
                tags_b,
                offsets,
                self.id2label_b,
                lead_b.argmax(-1).tolist(),
                trail_b.argmax(-1).tolist(),
                proc_text,
                confs_b,
                strip_markup=True,
            )
            spans_b = remap_spans(spans_b, n2r_s, n2r_e, text)
            spans = merge_dual_head_spans(spans_a, spans_b)
        else:
            spans = spans_a

        if confidence_threshold > 0.0:
            spans = [sp for sp in spans if float(sp["score"]) >= float(confidence_threshold)]
        return spans

    def redact(
        self,
        text: str,
        *,
        policy: str = "strict_private",
        operating_point: str = "default",
        broad_operating_point: Optional[str] = None,
        confidence_threshold: float = 0.0,
        placeholder: str = "[{label}]",
        mask_style: Optional[str] = None,
        max_window_tokens: int = 2048,
    ) -> Dict[str, Any]:
        spans = self.predict(
            text,
            policy=policy,
            operating_point=operating_point,
            broad_operating_point=broad_operating_point,
            confidence_threshold=confidence_threshold,
            max_window_tokens=max_window_tokens,
        )
        return {
            "text": redact_spans(text, spans, placeholder=placeholder, mask_style=mask_style),
            "spans": spans,
        }

    def predict_batch(
        self,
        texts: Sequence[str],
        *,
        policy: str = "strict_private",
        operating_point: str = "default",
        broad_operating_point: Optional[str] = None,
        confidence_threshold: float = 0.0,
        max_window_tokens: int = 2048,
    ) -> List[List[Dict[str, Any]]]:
        """Run calibrated PII detection over a sequence of texts."""
        return [
            self.predict(
                t,
                policy=policy,
                operating_point=operating_point,
                broad_operating_point=broad_operating_point,
                confidence_threshold=confidence_threshold,
                max_window_tokens=max_window_tokens,
            )
            for t in texts
        ]

    def redact_batch(
        self,
        texts: Sequence[str],
        *,
        policy: str = "strict_private",
        operating_point: str = "default",
        broad_operating_point: Optional[str] = None,
        confidence_threshold: float = 0.0,
        placeholder: str = "[{label}]",
        mask_style: Optional[str] = None,
        max_window_tokens: int = 2048,
    ) -> List[Dict[str, Any]]:
        """Run calibrated PII redaction over a sequence of texts."""
        return [
            self.redact(
                t,
                policy=policy,
                operating_point=operating_point,
                broad_operating_point=broad_operating_point,
                confidence_threshold=confidence_threshold,
                placeholder=placeholder,
                mask_style=mask_style,
                max_window_tokens=max_window_tokens,
            )
            for t in texts
        ]
