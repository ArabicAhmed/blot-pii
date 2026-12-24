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
from blot_pii.cli import _normalize_argv, build_parser
from blot_pii.evaluate import load_jsonl, score_predictions
from blot_pii.finetune import align_spans_to_bioes
from blot_pii.onnx_runtime import (
    BlotONNXPredictor,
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


def test_cli_parser_subcommands():
    # Shorthand direct text maps to `redact`
    args = build_parser().parse_args(_normalize_argv(["hello world", "--policy", "broad_gdpr", "--json"]))
    assert args.command == "redact"
    assert args.text == "hello world"
    assert args.policy == "broad_gdpr"
    assert args.backend == "onnx"
    assert args.variant == "q4"
    assert args.as_json is True

    # Explicit `eval` subcommand
    eval_args = build_parser().parse_args(["eval", "examples/sample_eval.jsonl", "--policy", "strict_private"])
    assert eval_args.command == "eval"
    assert eval_args.data == Path("examples/sample_eval.jsonl")

    # Explicit `train` subcommand
    train_args = build_parser().parse_args(
        ["train", "examples/sample_eval.jsonl", "--output-dir", "./out", "--epochs", "2", "--lora"]
    )
    assert train_args.command == "train"
    assert train_args.epochs == 2
    assert train_args.lora is True


def test_sample_eval_jsonl_and_scoring():
    docs = load_jsonl(REPO_ROOT / "examples" / "sample_eval.jsonl")
    assert len(docs) == 5
    # Verify every span slice in the synthetic fixture is valid and trimmed
    for doc in docs:
        txt = doc["text"]
        for sp in doc["spans"]:
            piece = txt[sp["start"] : sp["end"]]
            assert piece == piece.strip() and len(piece) > 0

    # Perfect predictions should score 1.0 F1 and 0.0 clean-doc FPR
    perfect = score_predictions(docs, [d["spans"] for d in docs])
    assert perfect["strict_span"]["f1"] == 1.0
    assert perfect["overlap_span_typed"]["f1"] == 1.0
    assert perfect["clean_docs"] == 2
    assert perfect["clean_doc_fpr"] == 0.0

    # Spurious prediction on a clean doc should raise clean_doc_fpr to 0.5
    noisy_preds = [list(d["spans"]) for d in docs]
    noisy_preds[1].append({"start": 0, "end": 12, "label": "private_person"})
    noisy = score_predictions(docs, noisy_preds)
    assert noisy["clean_doc_fpr"] == 0.5
    assert noisy["strict_span"]["fp"] == 1


def test_align_spans_to_bioes():
    _, label2id = build_bioes_label_maps(STRICT_ENTITY_TYPES)
    # Tokens: "Patient", " ", "Sarah", " ", "Jenkins", " ", "s@x.io"
    offsets = [(0, 7), (7, 8), (8, 13), (13, 14), (14, 21), (21, 22), (22, 28)]
    spans = [
        {"start": 8, "end": 21, "label": "private_person"},
        {"start": 22, "end": 28, "label": "private_email"},
    ]
    ids = align_spans_to_bioes(offsets, spans, label2id)
    assert ids == [
        0,
        0,
        label2id["B-private_person"],
        label2id["I-private_person"],
        label2id["E-private_person"],
        0,
        label2id["S-private_email"],
    ]


def test_onnx_predictor_batch_delegation():
    class _DummyPredictor(BlotONNXPredictor):
        def __init__(self) -> None:
            pass

        def predict(self, text: str, **kwargs):
            return [{"label": "private_email", "start": 0, "end": len(text), "text": text, "score": 0.99}]

    dummy = _DummyPredictor()
    batch_spans = dummy.predict_batch(["a@b.com", "c@d.com"])
    assert len(batch_spans) == 2
    batch_redacted = dummy.redact_batch(["a@b.com", "c@d.com"])
    assert [r["text"] for r in batch_redacted] == ["[PRIVATE_EMAIL]", "[PRIVATE_EMAIL]"]


def test_default_policy_and_custom_pipeline_config():
    import pytest

    raw_cfg = json.loads((REPO_ROOT / "configs" / "config.json").read_text(encoding="utf-8"))
    assert raw_cfg["default_policy"] == "strict_private"
    assert list(raw_cfg["custom_pipelines"].keys()) == ["token-classification"]
    assert raw_cfg["custom_pipelines"]["token-classification"]["impl"] == (
        "modeling_blot.BlotPIITokenClassificationPipeline"
    )

    cfg = BlotPIIConfig.from_json_file(str(REPO_ROOT / "configs" / "config.json"))
    assert cfg.default_policy == "strict_private"
    cfg_broad = BlotPIIConfig(default_policy="broad_gdpr")
    assert cfg_broad.default_policy == "broad_gdpr"
    with pytest.raises(ValueError, match="default_policy"):
        BlotPIIConfig(default_policy="invalid_policy")


def test_custom_token_classification_pipeline_bioes_and_policies():
    import transformers.utils.import_utils as _tf_iu

    try:
        import torchvision  # noqa: F401
    except Exception:
        _tf_iu._torchvision_available = False
    from blot_pii import BlotPIITokenClassificationPipeline

    class _DummyTokenizer:
        pass

    class _DummyModel:
        def __init__(self, default_policy: str = "strict_private") -> None:
            self.config = BlotPIIConfig(default_policy=default_policy)
            self.calls: list[tuple[list[str], str]] = []

        def predict(self, texts, tokenizer, *, policy="strict_private", **kwargs):
            del tokenizer, kwargs
            batch = [texts] if isinstance(texts, str) else list(texts)
            self.calls.append((batch, policy))
            out = []
            for text in batch:
                spans = []
                if "Sarah Jenkins" in text:
                    s = text.index("Sarah Jenkins")
                    # Represents a multi-token BIOES span (B-private_person + E-private_person)
                    spans.append(
                        {
                            "label": "private_person",
                            "start": s,
                            "end": s + len("Sarah Jenkins"),
                            "text": "Sarah Jenkins",
                            "score": 0.94,
                        }
                    )
                if policy == "broad_gdpr" and "Acme Corp." in text:
                    s = text.index("Acme Corp.")
                    spans.append(
                        {
                            "label": "organization",
                            "start": s,
                            "end": s + len("Acme Corp."),
                            "text": "Acme Corp.",
                            "score": 0.91,
                        }
                    )
                out.append(spans)
            return out[0] if isinstance(texts, str) else out

    def _make_pipe(model_obj, **init_kwargs):
        pipe = BlotPIITokenClassificationPipeline.__new__(BlotPIITokenClassificationPipeline)
        pipe.model = model_obj
        pipe.tokenizer = _DummyTokenizer()
        pipe._batch_size = init_kwargs.pop("batch_size", None)
        _, _, pipe._postprocess_params = pipe._sanitize_parameters(**init_kwargs)
        return pipe

    sample = "Contact Sarah Jenkins at Acme Corp."
    m_strict = _DummyModel(default_policy="strict_private")
    pipe = _make_pipe(m_strict, aggregation_strategy="simple")

    # Single string (strict default): intact multi-token span, no Acme Corp.
    res_strict = pipe(sample)
    assert res_strict == [
        {
            "entity_group": "private_person",
            "score": 0.94,
            "word": "Sarah Jenkins",
            "start": 8,
            "end": 21,
        }
    ]

    # Call-time policy="broad_gdpr" adds organization
    res_broad = pipe(sample, policy="broad_gdpr")
    assert [(r["entity_group"], r["word"]) for r in res_broad] == [
        ("private_person", "Sarah Jenkins"),
        ("organization", "Acme Corp."),
    ]

    # List input with batch_size=2
    batch_res = pipe([sample, sample, sample], batch_size=2)
    assert len(batch_res) == 3
    assert all(len(doc) == 1 and doc[0]["word"] == "Sarah Jenkins" for doc in batch_res)

    # Generator input streams cleanly
    gen_res = pipe((s for s in [sample, sample]), batch_size=2, policy="broad_gdpr")
    materialized = list(gen_res)
    assert len(materialized) == 2
    assert all(len(doc) == 2 for doc in materialized)

    # Transformers KeyDataset (torch.utils.data.Dataset) matches list output in order for both policies
    from transformers.pipelines.pt_utils import KeyDataset

    three_texts = [
        "Maya Chen works at Acme Corp. in Paris.",
        "Contact Sarah Jenkins at Acme Corp.",
        "No personal identifiers at Acme Corp.",
    ]
    key_ds = KeyDataset([{"text": t} for t in three_texts], "text")
    for pol in ("strict_private", "broad_gdpr"):
        list_out = pipe(three_texts, batch_size=2, policy=pol)
        ds_out = list(pipe(key_ds, batch_size=2, policy=pol))
        assert len(ds_out) == 3
        assert ds_out == list_out

    # aggregation_strategy="none" emits `entity` & `index`
    res_none = pipe(sample, aggregation_strategy="none")
    assert res_none[0]["entity"] == "S-private_person"
    assert res_none[0]["index"] == 0

    # config.default_policy="broad_gdpr" controls default without call-time policy arg
    m_broad_default = _DummyModel(default_policy="broad_gdpr")
    pipe_broad = _make_pipe(m_broad_default, aggregation_strategy="simple")
    res_cfg_broad = pipe_broad(sample)
    assert [r["entity_group"] for r in res_cfg_broad] == ["private_person", "organization"]


def test_crf_meta_device_buffer_reinit_and_empty_char_morph():
    import torch
    import transformers.utils.import_utils as _tf_iu

    try:
        import torchvision  # noqa: F401
    except Exception:
        _tf_iu._torchvision_available = False
    from blot_pii.modeling_blot import BlotCharMorphAdapter, ConstrainedBIOESCRF

    # Simulate transformers>=5 meta-device instantiation followed by to_empty()
    with torch.device("meta"):
        crf = ConstrainedBIOESCRF(list(STRICT_ENTITY_TYPES))
    assert crf._masks_initialized is False

    crf = crf.to_empty(device="cpu")
    with torch.no_grad():
        # Populate learned parameters with known sentinel values; scramble non-persistent masks
        crf.start_transitions.fill_(0.25)
        crf.end_transitions.fill_(-0.5)
        crf.transitions.fill_(0.125)
        crf.start_ok.zero_()
        crf.end_ok.zero_()
        crf.trans_ok.zero_()
        crf.m_bg_stay.fill_(99.0)

    # First call to _effective_potentials must lazily rebuild all 9 masks without touching learned weights
    start_p, end_p, trans_p = crf._effective_potentials()
    assert crf._masks_initialized is True
    assert int(crf.start_ok.sum().item()) == 17
    assert int(crf.end_ok.sum().item()) == 17
    assert int(crf.trans_ok.sum().item()) == 321
    assert float(crf.m_bg_stay.max().item()) == 1.0
    assert torch.allclose(crf.start_transitions, torch.full_like(crf.start_transitions, 0.25))
    assert torch.allclose(crf.end_transitions, torch.full_like(crf.end_transitions, -0.5))
    assert torch.allclose(crf.transitions, torch.full_like(crf.transitions, 0.125))
    assert bool(torch.isfinite(start_p).all()) and bool(torch.isfinite(end_p).all()) and bool(torch.isfinite(trans_p).all())

    # Empty sequence (seq_len=0) through multi-scale Conv1d char-morphology adapter must not crash
    morph = BlotCharMorphAdapter(hidden_size=32, vocab_size=64, morph_dim=8, morph_hidden=16, kernel_sizes=[3, 5, 9])
    empty_ids = torch.empty((1, 0), dtype=torch.long)
    delta, delta_out, feat = morph(empty_ids, dtype=torch.float32)
    assert tuple(delta.shape) == (1, 0, 32)
    assert delta_out is not None and tuple(delta_out.shape) == (1, 0, 32)
    assert tuple(feat.shape) == (1, 0, 8)


def test_optional_tokenizer_resolution_and_error():
    import pytest
    import transformers.utils.import_utils as _tf_iu

    try:
        import torchvision  # noqa: F401
    except Exception:
        _tf_iu._torchvision_available = False
    from blot_pii.modeling_blot import BlotPIIForTokenClassification

    stub = BlotPIIForTokenClassification.__new__(BlotPIIForTokenClassification)
    stub.config = BlotPIIConfig()
    stub.config._name_or_path = ""
    stub._tokenizer_cache = None

    sentinel = object()
    assert stub._resolve_tokenizer(sentinel) is sentinel
    with pytest.raises(ValueError, match="tokenizer was not provided"):
        stub._resolve_tokenizer(None)

    stub._tokenizer_cache = sentinel
    assert stub._resolve_tokenizer(None) is sentinel


def test_legacy_config_keys_ignored_and_unexpected_patterns():
    import re
    import transformers.utils.import_utils as _tf_iu

    try:
        import torchvision  # noqa: F401
    except Exception:
        _tf_iu._torchvision_available = False
    from blot_pii.modeling_blot import BlotPIIForTokenClassification

    legacy_keys = (
        "char_morph_kernel_size",
        "use_doc_presence_head",
        "crf_block_size",
        "use_token_privacy_head",
        "token_privacy_hidden",
        "token_privacy_use_doc_and_broad",
        "use_span_verifier",
        "span_verifier_layers",
        "span_verifier_dim",
        "span_verifier_heads",
        "span_verifier_max_k",
        "span_verifier_det_dim",
    )
    cfg = BlotPIIConfig(
        char_morph_kernel_size=5,
        use_doc_presence_head=True,
        crf_block_size=64,
        use_token_privacy_head=True,
        token_privacy_hidden=128,
        token_privacy_use_doc_and_broad=True,
        use_span_verifier=True,
        span_verifier_layers=2,
        span_verifier_dim=512,
        span_verifier_heads=8,
        span_verifier_max_k=32,
        span_verifier_det_dim=16,
    )
    cfg_dict = cfg.to_dict()
    for key in legacy_keys:
        assert key not in cfg_dict, f"Legacy key leaked into to_dict(): {key}"

    patterns = BlotPIIForTokenClassification._keys_to_ignore_on_load_unexpected
    assert patterns, "Expected legacy auxiliary key ignore patterns"
    for sample_key in (
        "span_verifier.class_head.weight",
        "token_privacy_head.fc1.bias",
        "doc_presence_head.fc2.weight",
    ):
        assert any(re.search(pat, sample_key) for pat in patterns), sample_key
    assert not any(re.search(pat, "score.weight") for pat in patterns)


def test_rebuild_strict_head_for_custom_labels(tmp_path):
    import torch
    import transformers.utils.import_utils as _tf_iu

    try:
        import torchvision  # noqa: F401
    except Exception:
        _tf_iu._torchvision_available = False
    from blot_pii.finetune import _rebuild_strict_head_for_custom_labels
    from blot_pii.modeling_blot import BlotPIIForTokenClassification

    tiny_cfg = BlotPIIConfig(
        vocab_size=256,
        pad_token_id=0,
        eos_token_id=0,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=128,
        char_morph_dim=8,
        char_morph_hidden=16,
        doc_film_hidden=16,
        broad_head_hidden=16,
    )
    model = BlotPIIForTokenClassification(tiny_cfg)
    _rebuild_strict_head_for_custom_labels(model, ["employee_id", "api_secret"])

    assert model.num_labels == 9
    assert model.score.out_features == 9
    assert model.crf is not None and model.crf.num_labels == 9
    assert model.boundary_head is not None and model.boundary_head.num_label_probs == 9
    assert model.config.entity_types == ["employee_id", "api_secret"]

    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    mask = torch.ones_like(ids)
    labels = torch.tensor([[0, 1, 3, 8]], dtype=torch.long)
    out = model(input_ids=ids, attention_mask=mask, labels=labels, return_dict=True)
    assert out.loss is not None and bool(torch.isfinite(out.loss).item())
    assert tuple(out.logits.shape) == (1, 4, 9)
    assert out.lead_trim_logits is not None and tuple(out.lead_trim_logits.shape) == (1, 4, 16)
    assert out.trail_trim_logits is not None and tuple(out.trail_trim_logits.shape) == (1, 4, 16)

    save_dir = tmp_path / "custom_ckpt"
    model.save_pretrained(save_dir)
    reloaded, load_info = BlotPIIForTokenClassification.from_pretrained(save_dir, output_loading_info=True)
    assert not load_info["missing_keys"], load_info
    assert not load_info["unexpected_keys"], load_info
    assert not load_info["mismatched_keys"], load_info
    assert reloaded.config.num_labels == 9
    assert reloaded.score.out_features == 9
    assert reloaded.boundary_head is not None and reloaded.boundary_head.num_label_probs == 9
