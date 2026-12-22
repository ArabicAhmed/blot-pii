"""Unit tests for Blot-PII configuration, decoding, boundary trimming, redaction, and CLI."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path

import numpy as np

from blot_pii import (
    BROAD_ENTITY_TYPES,
    STRICT_ENTITY_TYPES,
    BlotPIIConfig,
    build_bioes_label_maps,
    redact_spans,
)
from blot_pii.cli import build_parser
from blot_pii.onnx_runtime import (
    bioes_tags_to_spans,
    build_calibration_masks,
    merge_dual_head_spans,
    normalize_nfc_with_map,
    remap_spans,
    viterbi_decode_with_confidences,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_config_and_label_maps():
    cfg = BlotPIIConfig.from_json_file(str(REPO_ROOT / "configs" / "config.json"))
    assert cfg.model_type == "blot_pii"
    assert cfg.num_hidden_layers == 28
    assert cfg.max_position_embeddings == 32768
    assert tuple(cfg.entity_types) == STRICT_ENTITY_TYPES
    assert tuple(cfg.broad_entity_types) == BROAD_ENTITY_TYPES

    id2label, label2id = build_bioes_label_maps(STRICT_ENTITY_TYPES)
    assert len(id2label) == 33
    assert id2label[0] == "O"
    assert label2id["B-private_email"] > 0

    b_id2label, _ = build_bioes_label_maps(BROAD_ENTITY_TYPES)
    assert len(b_id2label) == 25


def test_calibration_and_crf_sidecars():
    cal = json.loads((REPO_ROOT / "configs" / "viterbi_calibration.json").read_text(encoding="utf-8"))
    ops = cal["operating_points"]
    for key in ("default", "high_precision", "high_recall", "broad_default", "broad_high_recall"):
        assert key in ops

    crf = json.loads((REPO_ROOT / "configs" / "crf_params.json").read_text(encoding="utf-8"))
    assert len(crf["strict_private"]["id2label"]) == 33
    assert len(crf["broad_gdpr"]["id2label"]) == 25


def test_nfc_lossless_roundtrip_and_span_remap():
    raw = "Patient Jose\u0301 Garci\u0301a called."
    assert not unicodedata.is_normalized("NFC", raw)
    proc, n2r_s, n2r_e = normalize_nfc_with_map(raw)
    assert unicodedata.is_normalized("NFC", proc)
    start = proc.index("Jos")
    end = proc.index(" called")
    remapped = remap_spans(
        [{"label": "private_person", "start": start, "end": end, "text": proc[start:end], "score": 0.95}],
        n2r_s,
        n2r_e,
        raw,
    )
    assert len(remapped) == 1
    assert remapped[0]["text"] == "Jose\u0301 Garci\u0301a"
    assert raw[remapped[0]["start"] : remapped[0]["end"]] == "Jose\u0301 Garci\u0301a"


def test_viterbi_decoding_and_boundary_trim():
    crf = json.loads((REPO_ROOT / "configs" / "crf_params.json").read_text(encoding="utf-8"))["strict_private"]
    cal = json.loads((REPO_ROOT / "configs" / "viterbi_calibration.json").read_text(encoding="utf-8"))[
        "operating_points"
    ]["default"]
    id2label = {int(k): str(v) for k, v in crf["id2label"].items()}
    label2id = {v: k for k, v in id2label.items()}
    masks = build_calibration_masks(id2label)

    text = 'Contact ("s.jenkins@gmail.com") today.'
    # 3 synthetic tokens covering the text
    offsets = [(0, 8), (8, 31), (31, len(text))]
    emissions = np.full((3, len(id2label)), -6.0, dtype=np.float32)
    emissions[0, label2id["O"]] = 6.0
    emissions[1, label2id["S-private_email"]] = 8.0
    emissions[2, label2id["O"]] = 6.0

    tags, confs = viterbi_decode_with_confidences(emissions, crf, id2label, masks, cal)
    assert [id2label[t] for t in tags] == ["O", "S-private_email", "O"]
    assert len(confs) == 1 and 0.5 < confs[0] <= 1.0

    # Trim leading `("` (2 chars) and trailing `")` (2 chars)
    spans = bioes_tags_to_spans(tags, offsets, id2label, [0, 2, 0], [0, 2, 0], text, confs)
    assert len(spans) == 1
    assert spans[0]["label"] == "private_email"
    assert spans[0]["text"] == "s.jenkins@gmail.com"


def test_dual_head_merge_prefers_strict_spans():
    strict = [{"label": "private_person", "start": 8, "end": 21, "text": "Sarah Jenkins", "score": 0.91}]
    broad = [
        {"label": "public_person", "start": 8, "end": 21, "text": "Sarah Jenkins", "score": 0.65},
        {"label": "organization", "start": 30, "end": 40, "text": "Acme Corp.", "score": 0.95},
    ]
    merged = merge_dual_head_spans(strict, broad)
    assert [(s["label"], s["text"]) for s in merged] == [
        ("private_person", "Sarah Jenkins"),
        ("organization", "Acme Corp."),
    ]


def test_redact_spans_styles():
    text = "Email Sarah Jenkins at s.jenkins@gmail.com."
    spans = [
        {"label": "private_person", "start": 6, "end": 19, "text": "Sarah Jenkins", "score": 0.91},
        {"label": "private_email", "start": 23, "end": 42, "text": "s.jenkins@gmail.com", "score": 0.94},
    ]
    assert redact_spans(text, spans) == "Email [PRIVATE_PERSON] at [PRIVATE_EMAIL]."
    assert redact_spans(text, spans, mask_style="angle") == "Email <PRIVATE_PERSON> at <PRIVATE_EMAIL>."
    blocked = redact_spans(text, spans, mask_style="block")
    assert "Sarah Jenkins" not in blocked and "s.jenkins@gmail.com" not in blocked


def test_cli_parser_defaults():
    args = build_parser().parse_args(["hello world", "--policy", "broad_gdpr", "--json"])
    assert args.text == "hello world"
    assert args.policy == "broad_gdpr"
    assert args.backend == "onnx"
    assert args.variant == "q4"
    assert args.as_json is True
