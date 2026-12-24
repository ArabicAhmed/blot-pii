"""Blot-PII Interactive Gradio Demo (CPU Q4 ONNX + Exact BIOES CRF + Subtoken Trimming)."""

from __future__ import annotations

import json
import math
import os
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import gradio as gr
import numpy as np
import onnxruntime as ort
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer

MODEL_REPO_ID = os.environ.get("BLOT_MODEL_ID", "ArabicAhmed/blot-pii")
MODEL_REVISION = os.environ.get("BLOT_REVISION") or ("583e2e54eb6070443bde9c380695a24c2ff582ab" if MODEL_REPO_ID == "ArabicAhmed/blot-pii" else None)
LOCAL_MODEL_DIR = os.environ.get("BLOT_LOCAL_DIR", "").strip()
HF_TOKEN = os.environ.get("HF_TOKEN") or None
LENGTH_DAMPED_EXACT_ALPHA = 0.35

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
# In the GitHub checkout use the same chart as the README and browser demo.
BENCHMARKS_IMG = Path(__file__).resolve().parent.parent.parent / "assets" / "benchmarks.png"
if not BENCHMARKS_IMG.is_file():
    BENCHMARKS_IMG = ASSETS_DIR / "benchmarks.png"

# Clean pastel palette matching warm editorial UI
ENTITY_COLOR_MAP: Dict[str, str] = {
    # Head A — Strict Private (8 classes)
    "private_person": "#FDE2E4",
    "private_email": "#DBEAFE",
    "private_phone": "#DCFCE7",
    "private_address": "#FEF3C7",
    "private_date": "#EDE9FE",
    "account_number": "#FFEDD5",
    "private_url": "#CFFAFE",
    "secret": "#FECACA",
    # Head B — Broad GDPR / Contextual (6 classes)
    "organization": "#E0E7FF",
    "location": "#D1FAE5",
    "public_person": "#F3E8FF",
    "role_title": "#F1F5F9",
    "quasi_id": "#FCE7F3",
    "public_date": "#E2E8F0",
}

EXAMPLES: List[List[Any]] = [
    [
        "Patient Sarah Jenkins (DOB: 1984-09-21) can be reached at s.jenkins@gmail.com or +1-415-829-3301, 742 Market Street, Apt 4B. Billing account #4532-8910-2231-4455 at Mercy General Hospital.",
        "Strict Private (8 classes)",
        "default",
        0.0,
        "[LABEL]",
    ],
    [
        "Barack Obama met with executives from Google and Microsoft in Paris on July 14, 2015 to discuss open standards.",
        "Strict Private (8 classes)",
        "default",
        0.0,
        "[LABEL]",
    ],
    [
        "Barack Obama met with executives from Google and Microsoft in Paris on July 14, 2015 to discuss open standards.",
        "Broad GDPR (14 classes)",
        "default",
        0.0,
        "[LABEL]",
    ],
    [
        "# Deployment config — Owner: David Miller (dmiller@northstar.io)\nexport GITHUB_TOKEN=ghp_" "9xK2mP7qL4vR8nW1zT6yB3cD5fH0jK2mN4pQ\nexport STRIPE_LIVE_KEY=sk_live_" "51N9xK2mP7qL4vR8nW1zT6yB3c",
        "Strict Private (8 classes)",
        "default",
        0.0,
        "[LABEL]",
    ],
    [
        "联系人张伟，手机13812345678，住址北京市朝阳区建国路88号。\nالاسم: أحمد محمد، البريد الإلكتروني: ahmed.h@gmail.com",
        "Strict Private (8 classes)",
        "default",
        0.0,
        "[LABEL]",
    ],
    [
        "My name is Alice Smith and my email is alice.smith@example.org (test phone: 555-0199).",
        "Strict Private (8 classes)",
        "default",
        0.0,
        "[LABEL]",
    ],
]


# ---------------------------------------------------------------------------
# Lossless Unicode NFC Normalization & Remapping
# ---------------------------------------------------------------------------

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


def _normalize_nfc_with_map(text: str) -> Tuple[str, List[int], List[int]]:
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


def _remap_spans(
    spans: Sequence[Dict[str, Any]],
    n2r_s: Sequence[int],
    n2r_e: Sequence[int],
    raw_text: str,
) -> List[Dict[str, Any]]:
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


# ---------------------------------------------------------------------------
# Pure-NumPy Exact BIOES CRF Decoder, Calibration & Span Extraction
# ---------------------------------------------------------------------------

def _parse_tag(tag: str) -> Tuple[str, str]:
    if tag == "O":
        return "O", ""
    p, e = tag.split("-", 1)
    return p, e


def _build_cal_masks(id2label: Dict[int, str]) -> Tuple[np.ndarray, ...]:
    c = len(id2label)
    m = [np.zeros((c, c), dtype=np.float32) for _ in range(6)]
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
                m[0][i, j] = 1.0
            elif pi == "O" and pj in ("B", "S"):
                m[1][i, j] = 1.0
            elif pi in ("E", "S") and pj == "O":
                m[2][i, j] = 1.0
            elif pi in ("E", "S") and pj in ("B", "S"):
                m[3][i, j] = 1.0
            elif pi in ("B", "I") and pj == "I":
                m[4][i, j] = 1.0
            elif pi in ("B", "I") and pj == "E":
                m[5][i, j] = 1.0
    return tuple(m)


def _adaptive_imp(em_range: float, seq_len: int, pot_max: float, fp64: bool) -> float:
    scale = (max(0.0, em_range) + max(0.0, pot_max)) * float(max(seq_len, 1)) * 4.0 + 1e6
    return -min(max(1e6, scale), 1e100 if fp64 else 1e30)


def _np_logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    mx = np.max(x, axis=axis, keepdims=True)
    return np.squeeze(mx + np.log(np.sum(np.exp(x - mx), axis=axis, keepdims=True)), axis=axis)


def _apply_emission_bias(em: np.ndarray, id2label: Dict[int, str], cal: Optional[Dict[str, Any]]) -> np.ndarray:
    if not cal:
        return em
    o_b = float(cal.get("o_bias", 0.0))
    cb = cal.get("class_biases", {}) or {}
    if o_b == 0.0 and not any(float(v) != 0.0 for v in cb.values()):
        return em
    bias = np.zeros((len(id2label),), dtype=np.float32)
    bias[0] = np.float32(o_b)
    for idx, tag in id2label.items():
        if tag != "O":
            _, ent = tag.split("-", 1)
            if ent in cb:
                bias[idx] = np.float32(cb[ent])
    return em + bias[None, :]


def _build_potentials(
    crf_dict: Dict[str, Any],
    id2label: Dict[int, str],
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


def _viterbi_and_confidences_np(
    emissions: np.ndarray,
    crf_dict: Dict[str, Any],
    id2label: Dict[int, str],
    cal_masks: Tuple[np.ndarray, ...],
    cal: Optional[Dict[str, Any]],
) -> Tuple[List[int], List[float]]:
    seq_len, c = emissions.shape
    if seq_len == 0:
        return [], []
    em = _apply_emission_bias(emissions.astype(np.float32, copy=False), id2label, cal)
    em_range = float(np.max(np.max(em, axis=-1, keepdims=True) - em))
    st, en, tr = _build_potentials(crf_dict, id2label, cal_masks, cal, 1.0, em_range, seq_len, fp64=False)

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

    # Extract token spans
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
    st64, en64, tr64 = _build_potentials(crf_dict, id2label, cal_masks, cal, tau, em_r_t, seq_len, fp64=True)

    alpha = np.zeros((seq_len, c), dtype=np.float64)
    alpha[0] = st64 + em_shift[0]
    for t in range(1, seq_len):
        alpha[t] = _np_logsumexp(alpha[t - 1][:, None] + tr64, axis=0) + em_shift[t]
    log_z = float(_np_logsumexp(alpha[-1] + en64, axis=0))

    beta = np.zeros((seq_len, c), dtype=np.float64)
    beta[-1] = en64
    for t in range(seq_len - 2, -1, -1):
        beta[t] = _np_logsumexp(tr64 + em_shift[t + 1][None, :] + beta[t + 1][None, :], axis=1)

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


def _bioes_to_spans(
    tag_ids: List[int],
    offsets: List[Tuple[int, int]],
    id2label: Dict[int, str],
    lead_trims: Optional[List[int]],
    trail_trims: Optional[List[int]],
    text: str,
    confs: List[float],
    strip_markup: bool = False,
) -> List[Dict[str, Any]]:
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
        tag = id2label[tid]
        ts, te = offsets[idx]
        tlen = te - ts
        lt = max(0, int(lead_trims[idx])) if lead_trims is not None else 0
        rt = max(0, int(trail_trims[idx])) if trail_trims is not None else 0

        if tag == "O":
            cur_label, cur_start, cur_fb, cur_last = None, None, -1, -1
        elif tag.startswith("S-"):
            sc = confs[ci] if ci < len(confs) else 1.0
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
            sc = confs[ci] if ci < len(confs) else 1.0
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


def _merge_dual_head(spans_a: List[Dict[str, Any]], spans_b: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    a_intervals = [(sp["start"], sp["end"]) for sp in spans_a]
    merged = list(spans_a)
    for sp in spans_b:
        if any(sp["start"] < ae and a_s < sp["end"] for a_s, ae in a_intervals):
            continue
        merged.append(sp)
    merged.sort(key=lambda x: (x["start"], x["end"], x["label"]))
    return merged


# ---------------------------------------------------------------------------
# Lazy Singleton ONNX Q4 Engine
# ---------------------------------------------------------------------------

class _BlotOnnxEngine:
    def __init__(self) -> None:
        if LOCAL_MODEL_DIR and Path(LOCAL_MODEL_DIR).is_dir():
            base = Path(LOCAL_MODEL_DIR)
        else:
            base = Path(snapshot_download(
                repo_id=MODEL_REPO_ID, revision=MODEL_REVISION, token=HF_TOKEN,
                allow_patterns=["onnx/model_q4.onnx", "onnx/model_q4.onnx_data",
                                "tokenizer.json", "crf_params.json", "viterbi_calibration.json"],
            ))
        onnx_p = base / "onnx" / "model_q4.onnx"
        tok_p = base / "tokenizer.json"
        crf_p = base / "crf_params.json"
        cal_p = base / "viterbi_calibration.json"

        self.tokenizer = Tokenizer.from_file(str(tok_p))
        self.crf_params = json.loads(crf_p.read_text(encoding="utf-8"))
        self.calibration = json.loads(cal_p.read_text(encoding="utf-8"))

        self.id2label_a = {int(k): str(v) for k, v in self.crf_params["strict_private"]["id2label"].items()}
        self.id2label_b = {int(k): str(v) for k, v in self.crf_params["broad_gdpr"]["id2label"].items()}
        self.cal_masks_a = _build_cal_masks(self.id2label_a)
        self.cal_masks_b = _build_cal_masks(self.id2label_b)

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = min(os.cpu_count() or 2, 4)
        self.session = ort.InferenceSession(str(onnx_p), sess_options=opts, providers=["CPUExecutionProvider"])

    def predict(
        self,
        raw_text: str,
        policy: str = "strict_private",
        operating_point: str = "default",
        confidence_threshold: float = 0.0,
        max_window_tokens: int = 2048,
    ) -> Tuple[List[Dict[str, Any]], float, int]:
        t0 = time.perf_counter()
        if not raw_text.strip():
            return [], 0.0, 0

        proc_text, n2r_s, n2r_e = _normalize_nfc_with_map(raw_text)
        enc = self.tokenizer.encode(proc_text, add_special_tokens=False)
        ids_all = enc.ids
        offsets = [(int(a), int(b)) for a, b in enc.offsets]
        n_tok = len(ids_all)
        if n_tok == 0:
            return [], (time.perf_counter() - t0) * 1000.0, 0

        # Sliding window cosine blend for long texts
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
        tags_a, confs_a = _viterbi_and_confidences_np(
            logits_a, self.crf_params["strict_private"], self.id2label_a, self.cal_masks_a, cal_a
        )
        spans_a = _bioes_to_spans(
            tags_a, offsets, self.id2label_a, lead_a.argmax(-1).tolist(), trail_a.argmax(-1).tolist(), proc_text, confs_a
        )
        spans_a = _remap_spans(spans_a, n2r_s, n2r_e, raw_text)

        if policy == "broad_gdpr":
            b_op_name = "broad_high_recall" if operating_point == "high_recall" else "broad_default"
            cal_b = op_map.get(b_op_name, op_map.get("broad_default", {}))
            tags_b, confs_b = _viterbi_and_confidences_np(
                logits_b, self.crf_params["broad_gdpr"], self.id2label_b, self.cal_masks_b, cal_b
            )
            spans_b = _bioes_to_spans(
                tags_b, offsets, self.id2label_b, lead_b.argmax(-1).tolist(), trail_b.argmax(-1).tolist(),
                proc_text, confs_b, strip_markup=True
            )
            spans_b = _remap_spans(spans_b, n2r_s, n2r_e, raw_text)
            spans = _merge_dual_head(spans_a, spans_b)
        else:
            spans = spans_a

        if confidence_threshold > 0.0:
            spans = [sp for sp in spans if float(sp["score"]) >= float(confidence_threshold)]

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return spans, elapsed_ms, n_tok


_ENGINE: Optional[_BlotOnnxEngine] = None


def get_engine() -> _BlotOnnxEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = _BlotOnnxEngine()
    return _ENGINE


def _format_redacted(text: str, spans: Sequence[Dict[str, Any]], mask_style: str) -> str:
    parts: List[str] = []
    cur = 0
    for sp in sorted(spans, key=lambda x: (x["start"], x["end"])):
        s, e = int(sp["start"]), int(sp["end"])
        if s < cur:
            continue
        parts.append(text[cur:s])
        lbl = str(sp["label"]).upper()
        if mask_style == "████":
            parts.append("\u2588" * max(4, min(14, e - s)))
        elif mask_style == "<LABEL>":
            parts.append(f"<{lbl}>")
        else:
            parts.append(f"[{lbl}]")
        cur = e
    parts.append(text[cur:])
    return "".join(parts)


def run_demo(
    text: str,
    policy_label: str,
    operating_point: str,
    conf_threshold: float,
    mask_style: str,
) -> Tuple[Dict[str, Any], str, List[List[Any]], str]:
    if not text or not text.strip():
        return {"text": "", "entities": []}, "", [], "_Enter text above to detect and redact PII._"

    policy = "broad_gdpr" if "Broad" in policy_label else "strict_private"
    eng = get_engine()
    spans, ms, n_tok = eng.predict(
        text,
        policy=policy,
        operating_point=operating_point,
        confidence_threshold=float(conf_threshold),
    )

    hl_entities = [
        {"entity": sp["label"], "start": sp["start"], "end": sp["end"], "score": sp["score"]}
        for sp in spans
    ]
    redacted = _format_redacted(text, spans, mask_style)
    table_rows = [
        [sp["label"], sp["text"], f"{sp['start']}:{sp['end']}", f"{sp['score']:.1%}"]
        for sp in spans
    ]
    tps = (n_tok / (ms / 1000.0)) if ms > 0 else 0.0
    status = (
        f"**{len(spans)} span{'s' if len(spans) != 1 else ''} detected** · "
        f"`{ms:.0f} ms` ({n_tok} tokens · {tps:.0f} tok/s) · "
        f"Runtime: `ONNX Q4 (376.7 MiB CPU)` · Policy: `{policy}` (`{operating_point}`)"
    )
    return {"text": text, "entities": hl_entities}, redacted, table_rows, status


# ---------------------------------------------------------------------------
# Gradio Interface
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
.gradio-container {
    max-width: 1180px !important;
    background: #FAF9F5 !important;
}
#hero-banner {
    background: #FFFFFF;
    border: 1px solid #E3DFD4;
    border-radius: 14px;
    padding: 20px 26px;
    margin-bottom: 14px;
}
.stat-pill {
    display: inline-block;
    background: #E6EDE0;
    color: #1A3314;
    border: 1px solid #C8D8BC;
    border-radius: 999px;
    padding: 4px 12px;
    font-size: 13px;
    font-weight: 600;
    margin: 4px 6px 2px 0;
}
"""

BENCHMARK_MD = """
### Benchmarks

Local `v52_final` evaluations of one checkpoint. [PII-Zero](https://huggingface.co/datasets/kalyan-ks/pii-zero) uses a 0.5 confidence threshold for the comparison. Without a cutoff, Strict scores 45.0% and Broad scores 84.2%. The other Blot-PII results use default decoding without a cutoff.

| Benchmark | Metric | **Blot-PII Strict (default)** | **Blot-PII Broad** | OpenAI Privacy Filter | OpenMed | Fastino GLiNER2 | NVIDIA GLiNER-PII | Perplexity PII-Tracer |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **[PIIMB](https://huggingface.co/spaces/piimb/pii-masking-benchmark-leaderboard)** | Six-task mean F2 ↑ | 68.9% | **84.2%** | 66.2% | 83.6% | 80.0% | 79.9% | – |
| **[PII-Zero](https://huggingface.co/datasets/kalyan-ks/pii-zero)** | Instance FPR at 0.5 ↓ | **43.6%** | 83.7% | 77.6% | 98.1% | 94.2% | 96.1% | 92.0% |
| **[PIIBench, ScienceSoft](https://huggingface.co/datasets/ScienceSoft/piibench)** | All-label F1 ↑ | 49.7% | **79.1%** | 51.0% | 68.9% | – | 75.3% | – |
| **[RedactionBench](https://huggingface.co/datasets/RedactionBench/RedactionBench)** | R-Score ↑ | **61.0%** | 40.7% | 53.3% | 38.1% | 44.5% | 33.9% | 60.1% |
| **[ai4privacy-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k)** | Token F1 ↑ | 90.2% | – | **96.0%** | – | – | – | – |
| **[CredData](https://github.com/Samsung/CredData)** | Span F1 ↑ | 38.3% | – | **52.9%** | – | – | – | – |

Bold marks the best score among models shown (lower is better on PII-Zero); no leaderboard positions are claimed. Both Blot-PII columns run from one checkpoint (`strict_private` default vs. `broad_gdpr`). On PIIMB, Broad scores 88.5% English / 75.5% multilingual (Strict: 78.7% / 49.2%); high recall on both heads reaches 85.3% six-task mean F2. On ScienceSoft PIIBench, OpenAI Privacy Filter scored 51.0% locally (simple all-label decoder), and a separate 5-class diagnostic yields 86.7% for Broad (77.7% for ScienceSoft's 5-class encoder). OpenAI's 96.0% on ai4privacy-300k is separately reported. Switching Strict to `high_precision` lowers PII-Zero false alarms to 33.0% (32.6% at a 0.5 threshold).
"""

CODE_MD = """
### 1. PyTorch / Transformers (`model.predict()` & `model.redact()`)
```python
from transformers import AutoModelForTokenClassification

model = AutoModelForTokenClassification.from_pretrained(
    "ArabicAhmed/blot-pii", revision="583e2e54eb6070443bde9c380695a24c2ff582ab", trust_remote_code=True
)  # add .to("cuda") for GPU

text = "Patient Sarah Jenkins (DOB: 1984-09-21) can be reached at s.jenkins@gmail.com."
print(model.predict(text))
print(model.redact(text, policy="broad_gdpr")["text"])
```

### 2. Ultra-Fast Local CPU (`onnxruntime` + `376.7 MiB` Q4 ONNX, zero `trust_remote_code`)
```python
import json
from pathlib import Path
import numpy as np, onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

model_id = "ArabicAhmed/blot-pii"
revision = "583e2e54eb6070443bde9c380695a24c2ff582ab"
tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
id2label = json.loads(Path(hf_hub_download(model_id, "config.json", revision=revision)).read_text(encoding="utf-8"))["id2label"]
onnx_path = hf_hub_download(model_id, "onnx/model_q4.onnx", revision=revision)
hf_hub_download(model_id, "onnx/model_q4.onnx_data", revision=revision)

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
enc = tokenizer("Patient Sarah Jenkins called from +1-415-829-3301.", add_special_tokens=False, return_tensors="np")
logits = sess.run(None, {
    "input_ids": enc["input_ids"].astype(np.int64),
    "attention_mask": enc["attention_mask"].astype(np.int64),
})[0]
print([id2label[str(int(i))] for i in logits[0].argmax(-1)])
```
"""


def build_ui() -> gr.Blocks:
    with gr.Blocks(title="Blot-PII — Multilingual PII & Secret Detector", css=CUSTOM_CSS) as demo:
        gr.HTML(
            """
            <div id="hero-banner">
              <h1 style="margin:0 0 6px 0; font-size:28px; color:#191918;">
                🛡️ Blot-PII <span style="font-size:15px; font-weight:500; color:#4E7342;">598M · Apache 2.0</span>
              </h1>
              <p style="margin:0 0 12px 0; color:#55524B; font-size:15px;">
                Bidirectional Qwen3 token classifier with BIOES CRF decoding &amp; subtoken boundary trimming —
                running live right here on CPU via its <b>376.7 MiB Q4 ONNX</b> export.
              </p>
              <div>
                <span class="stat-pill">11+ Languages</span>
                <span class="stat-pill">32,768-Token Context</span>
                <span class="stat-pill">Dual Policy: Strict (8 classes) + Broad GDPR (14 classes)</span>
                <span class="stat-pill">376.7 MiB Q4 ONNX · Local CPU</span>
              </div>
            </div>
            """
        )

        with gr.Tabs():
            with gr.Tab("Live Redaction Playground"):
                with gr.Row():
                    with gr.Column(scale=3):
                        text_in = gr.Textbox(
                            label="Input Text (English, Chinese, Arabic, Code, Legal, Clinical...)",
                            lines=6,
                            value=EXAMPLES[0][0],
                            placeholder="Paste text, logs, emails, or multilingual documents here...",
                        )
                        with gr.Row():
                            policy_in = gr.Radio(
                                choices=["Strict Private (8 classes)", "Broad GDPR (14 classes)"],
                                value="Strict Private (8 classes)",
                                label="Label Policy",
                            )
                            op_in = gr.Dropdown(
                                choices=["default", "high_precision", "high_recall"],
                                value="default",
                                label="Operating Point",
                            )
                        with gr.Row():
                            thresh_in = gr.Slider(
                                minimum=0.0, maximum=0.95, step=0.05, value=0.0, label="Min Confidence Threshold"
                            )
                            mask_in = gr.Radio(
                                choices=["[LABEL]", "<LABEL>", "████"],
                                value="[LABEL]",
                                label="Redaction Style",
                            )
                        run_btn = gr.Button("Detect & Redact PII", variant="primary")

                    with gr.Column(scale=3):
                        status_md = gr.Markdown("_Click **Detect & Redact PII** or pick an example below._")
                        hl_out = gr.HighlightedText(
                            label="Detected PII Spans",
                            color_map=ENTITY_COLOR_MAP,
                            combine_adjacent=False,
                            show_legend=True,
                        )
                        redacted_out = gr.Textbox(
                            label="Redacted Text",
                            lines=4,
                            interactive=False,
                            show_copy_button=True,
                        )
                        spans_tbl = gr.Dataframe(
                            headers=["Entity", "Span Text", "Chars", "Confidence"],
                            datatype=["str", "str", "str", "str"],
                            label="Structured Span Output",
                            interactive=False,
                        )

                gr.Examples(
                    examples=EXAMPLES,
                    inputs=[text_in, policy_in, op_in, thresh_in, mask_in],
                    outputs=[hl_out, redacted_out, spans_tbl, status_md],
                    fn=run_demo,
                    cache_examples=False,
                    label="Try Curated Scenarios (Notice Public Decoy & RFC Placeholder Handling!)",
                )

                run_btn.click(
                    fn=run_demo,
                    inputs=[text_in, policy_in, op_in, thresh_in, mask_in],
                    outputs=[hl_out, redacted_out, spans_tbl, status_md],
                )

            with gr.Tab("Why Blot-PII? (Verified Benchmarks)"):
                if BENCHMARKS_IMG.is_file():
                    gr.Image(
                        value=str(BENCHMARKS_IMG),
                        label="Blot-PII Benchmark Comparison",
                        show_download_button=True,
                        interactive=False,
                    )
                gr.Markdown(BENCHMARK_MD)

            with gr.Tab("Quickstart Code"):
                gr.Markdown(CODE_MD)

        demo.load(
            fn=run_demo,
            inputs=[text_in, policy_in, op_in, thresh_in, mask_in],
            outputs=[hl_out, redacted_out, spans_tbl, status_md],
        )
    return demo


if __name__ == "__main__":
    app = build_ui()
    app.launch()
