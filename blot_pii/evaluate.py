"""Evaluate Blot-PII on labeled JSONL datasets (exact span, overlap, per-class, and clean-doc FPR)."""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .release import checkpoint_revision


def load_jsonl(path: Path | str) -> List[Dict[str, Any]]:
    """Load labeled documents from a UTF-8 JSONL file.

    Each line must contain `"text"` and optionally `"spans"` (or `"entities"`),
    where each span is `{"start": int, "end": int, "label": str}`.
    """
    docs: List[Dict[str, Any]] = []
    p = Path(path)
    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, 1):
            line = raw_line.strip()
            if not line:
                continue
            row = json.loads(line)
            if "text" not in row:
                raise ValueError(f"{p}:{line_no}: missing required 'text' field")
            raw_spans = row.get("spans", row.get("entities", []))
            spans: List[Dict[str, Any]] = []
            for sp in raw_spans:
                s, e, lbl = int(sp["start"]), int(sp["end"]), str(sp["label"])
                if e > s:
                    spans.append({"start": s, "end": e, "label": lbl})
            docs.append({"text": str(row["text"]), "spans": spans})
    return docs


def _prf(tp: int, fp: int, fn: int) -> Dict[str, Any]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "support": tp + fn,
    }


def _greedy_overlap_match(
    gold: Sequence[Tuple[int, int, str]],
    pred: Sequence[Tuple[int, int, str]],
    *,
    typed: bool = True,
) -> Tuple[int, int, int]:
    """One-to-one greedy span overlap matching (IoU > 0, optionally typed)."""
    candidates: List[Tuple[float, int, int]] = []
    for gi, (gs, ge, gl) in enumerate(gold):
        for pi, (ps, pe, pl) in enumerate(pred):
            if typed and gl != pl:
                continue
            inter = min(ge, pe) - max(gs, ps)
            if inter > 0:
                union = max(ge, pe) - min(gs, ps)
                candidates.append((inter / max(union, 1), gi, pi))
    candidates.sort(key=lambda x: x[0], reverse=True)
    matched_g, matched_p = set(), set()
    for _, gi, pi in candidates:
        if gi not in matched_g and pi not in matched_p:
            matched_g.add(gi)
            matched_p.add(pi)
    tp = len(matched_g)
    return tp, len(pred) - tp, len(gold) - tp


def score_predictions(
    gold_docs: Sequence[Dict[str, Any]],
    pred_spans_per_doc: Sequence[Sequence[Dict[str, Any]]],
) -> Dict[str, Any]:
    """Compute strict exact-span, overlap-span, per-class, and clean-document FPR metrics."""
    if len(gold_docs) != len(pred_spans_per_doc):
        raise ValueError(f"Mismatched doc counts: {len(gold_docs)} gold vs {len(pred_spans_per_doc)} pred")

    strict_tp = strict_fp = strict_fn = 0
    overlap_tp = overlap_fp = overlap_fn = 0
    untyped_ov_tp = untyped_ov_fp = untyped_ov_fn = 0
    per_cls_counts: Dict[str, List[int]] = defaultdict(lambda: [0, 0, 0])  # [tp, fp, fn]

    clean_docs = 0
    clean_docs_with_fp = 0

    for doc, preds in zip(gold_docs, pred_spans_per_doc):
        gold_set = {(int(s["start"]), int(s["end"]), str(s["label"])) for s in doc.get("spans", [])}
        pred_set = {(int(s["start"]), int(s["end"]), str(s["label"])) for s in preds}

        if not gold_set:
            clean_docs += 1
            if pred_set:
                clean_docs_with_fp += 1

        tp_set = gold_set & pred_set
        fp_set = pred_set - gold_set
        fn_set = gold_set - pred_set

        strict_tp += len(tp_set)
        strict_fp += len(fp_set)
        strict_fn += len(fn_set)

        for _, _, lbl in tp_set:
            per_cls_counts[lbl][0] += 1
        for _, _, lbl in fp_set:
            per_cls_counts[lbl][1] += 1
        for _, _, lbl in fn_set:
            per_cls_counts[lbl][2] += 1

        gold_list = sorted(gold_set)
        pred_list = sorted(pred_set)
        otp, ofp, ofn = _greedy_overlap_match(gold_list, pred_list, typed=True)
        overlap_tp += otp
        overlap_fp += ofp
        overlap_fn += ofn

        utp, ufp, ufn = _greedy_overlap_match(gold_list, pred_list, typed=False)
        untyped_ov_tp += utp
        untyped_ov_fp += ufp
        untyped_ov_fn += ufn

    per_class = {lbl: _prf(*counts) for lbl, counts in sorted(per_cls_counts.items())}
    macro_f1 = (
        round(sum(m["f1"] for m in per_class.values()) / len(per_class), 4)
        if per_class
        else 0.0
    )

    return {
        "num_docs": len(gold_docs),
        "strict_span": {**_prf(strict_tp, strict_fp, strict_fn), "macro_f1": macro_f1},
        "overlap_span_typed": _prf(overlap_tp, overlap_fp, overlap_fn),
        "overlap_span_untyped": _prf(untyped_ov_tp, untyped_ov_fp, untyped_ov_fn),
        "clean_docs": clean_docs,
        "clean_docs_with_fp": clean_docs_with_fp,
        "clean_doc_fpr": round(clean_docs_with_fp / clean_docs, 4) if clean_docs > 0 else None,
        "per_class": per_class,
    }


def evaluate_dataset(
    data_path: Path | str,
    *,
    model_id_or_dir: str = "ArabicAhmed/blot-pii",
    revision: Optional[str] = None,
    backend: str = "onnx",
    variant: str = "q4",
    policy: str = "strict_private",
    operating_point: str = "default",
    confidence_threshold: float = 0.0,
) -> Dict[str, Any]:
    """Run Blot-PII over a labeled JSONL file and return a full evaluation report."""
    docs = load_jsonl(data_path)
    texts = [d["text"] for d in docs]

    t0 = time.perf_counter()
    if backend == "onnx":
        from .onnx_runtime import BlotONNXPredictor

        engine = BlotONNXPredictor(model_id_or_dir, variant=variant, revision=revision)
        resolved_revision = engine.revision
        preds = engine.predict_batch(
            texts,
            policy=policy,
            operating_point=operating_point,
            confidence_threshold=confidence_threshold,
        )
    elif backend == "pytorch":
        import torch
        from .modeling_blot import BlotPIIForTokenClassification

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = BlotPIIForTokenClassification.from_pretrained(
            model_id_or_dir,
            revision=checkpoint_revision(model_id_or_dir, revision),
            dtype=dtype,
        ).to(device)
        resolved_revision = model._blot_hub_options.get("revision")
        preds = model.predict(
            texts,
            policy=policy,
            operating_point=operating_point,
            confidence_threshold=confidence_threshold,
        )
    else:
        raise ValueError(f"Unsupported backend={backend!r}; choose 'onnx' or 'pytorch'")

    elapsed = max(time.perf_counter() - t0, 1e-6)
    report = score_predictions(docs, preds)
    report["config"] = {
        "data": str(data_path),
        "model": model_id_or_dir,
        "revision": resolved_revision,
        "backend": backend,
        "variant": variant if backend == "onnx" else "pytorch",
        "policy": policy,
        "operating_point": operating_point,
        "confidence_threshold": confidence_threshold,
    }
    report["timing"] = {
        "elapsed_sec": round(elapsed, 3),
        "ms_per_doc": round((elapsed * 1000.0) / max(len(docs), 1), 2),
        "docs_per_sec": round(len(docs) / elapsed, 2),
    }
    return report


def format_report(report: Dict[str, Any]) -> str:
    """Render an evaluation report as a compact readable table."""
    st = report["strict_span"]
    ov = report["overlap_span_typed"]
    lines = [
        f"Documents : {report['num_docs']} ({report['timing']['ms_per_doc']} ms/doc, {report['timing']['docs_per_sec']} docs/s)",
        f"Strict F1 : {st['f1']*100:.2f}%  (P={st['precision']*100:.2f}%, R={st['recall']*100:.2f}%, Macro F1={st['macro_f1']*100:.2f}%)",
        f"Overlap F1: {ov['f1']*100:.2f}%  (P={ov['precision']*100:.2f}%, R={ov['recall']*100:.2f}%)",
    ]
    if report["clean_doc_fpr"] is not None:
        lines.append(
            f"Clean FPR : {report['clean_doc_fpr']*100:.2f}%  ({report['clean_docs_with_fp']}/{report['clean_docs']} clean docs)"
        )
    if report["per_class"]:
        lines.append("")
        lines.append(f"{'Class':20s} {'Prec':>8s} {'Rec':>8s} {'F1':>8s} {'Support':>8s}")
        lines.append("-" * 56)
        for lbl, m in report["per_class"].items():
            lines.append(
                f"{lbl:20s} {m['precision']*100:7.2f}% {m['recall']*100:7.2f}% {m['f1']*100:7.2f}% {m['support']:8d}"
            )
    return "\n".join(lines)
