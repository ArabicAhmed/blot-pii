"""Export Blot-PII (`ArabicAhmed/blot-pii`) to WebGPU-ready ONNX formats + CRF sidecar.

Produces inside `onnx/`:
  - `model_fp16.onnx` + `model_fp16.onnx_data`   (FP16 body, FP32 I/O & norms)
  - `model_q4.onnx` + `model_q4.onnx_data`       (4-bit MatMulNBits, FP32 activations — fast CPU)
  - `model_q4f16.onnx` + `model_q4f16.onnx_data` (4-bit MatMulNBits, FP16 activations — fast WebGPU/GPU)
Plus `crf_params.json` (Head-A & Head-B constrained BIOES CRF parameters)
and updates `config.json` with `transformers.js_config`.

Guarantees:
  - 0 `NonZero`, 0 `If`, 0 `Loop`, 0 `Einsum`, 0 `Gather(UINT8)` ops (WebGPU WGSL safe)
  - Dynamic `[batch_size, sequence_length]` axes verified across multiple batch/length pairs
  - Live `onnxruntime.InferenceSession` numerical & span parity verification on every variant
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
import shutil
import tempfile
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization.matmul_nbits_quantizer import (
    DefaultWeightOnlyQuantConfig,
    MatMulNBitsQuantizer,
)

import transformers.utils.import_utils as tf_iu

tf_iu._torchvision_available = False

from transformers import AutoTokenizer
from blot_pii import BlotPIIForTokenClassification


class _BlotOnnxWrapper(nn.Module):
    """WebGPU-clean, static-control-flow ONNX wrapper around `BlotPIIForTokenClassification`.

    Eliminates `Einsum`, `Gather(UINT8)`, and Python `if seq_len % 8` branches so the exported
    graph uses strictly portable ops (`Gather(float)`, `MatMul`, `Conv`, `Softmax`, etc.).
    """

    def __init__(self, model: nn.Module, use_fp16: bool = False) -> None:
        super().__init__()
        self.use_fp16 = bool(use_fp16)
        self.model = copy.deepcopy(model).eval()
        if self.use_fp16:
            self.model = self.model.half()
            # Keep tiny depthwise Conv1d layers in FP32 for universal CPU/WebGPU Conv kernel support
            if self.model.char_morph is not None and self.model.char_morph.dw_convs is not None:
                self.model.char_morph.dw_convs.float()
        # Switch Qwen3 backbone to eager attention for 100% portable ONNX MatMul+Softmax ops
        if hasattr(self.model.backbone, "config"):
            self.model.backbone.config._attn_implementation = "eager"
        for layer in self.model.backbone.layers:
            if hasattr(layer, "self_attn"):
                layer.self_attn.is_causal = False
        # Constant-fold uint8 vocab_morph_table -> float16/float32 so WebGPU never hits Gather(UINT8)
        if self.model.char_morph is not None:
            morph_dt = torch.float16 if self.use_fp16 else torch.float32
            morph_f = (self.model.char_morph.vocab_morph_table.detach().float() * (1.0 / 255.0)).to(morph_dt).contiguous()
            self.register_buffer("morph_table_float", morph_f, persistent=True)
        else:
            self.morph_table_float = None

    def _run_char_morph(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cm = self.model.char_morph
        assert cm is not None and self.morph_table_float is not None
        out_dt = cm.fc1.weight.dtype
        ids = input_ids.long().clamp(0, cm.vocab_size - 1)
        raw_feat = F.embedding(ids, self.morph_table_float).float()
        mask_f = (attention_mask > 0).to(torch.float32).unsqueeze(-1)
        raw_feat = raw_feat * mask_f

        conv_in = raw_feat.to(cm.dw_convs[0].weight.dtype)
        conv_in_t = conv_in.transpose(1, 2)
        branches = [conv_in] + [conv(conv_in_t).transpose(1, 2) for conv in cm.dw_convs]
        conv_cat = torch.cat(branches, dim=-1).to(cm.conv_proj.weight.dtype)
        conv_feat = raw_feat.to(out_dt) + cm.conv_proj(conv_cat).to(out_dt)
        conv_feat = conv_feat * mask_f.to(out_dt)

        h = F.silu(cm.fc1(cm.morph_norm(conv_feat).to(out_dt)))
        delta = cm.fc2(h) * cm.residual_gate.to(out_dt) * mask_f.to(out_dt)
        delta_out = cm.fc2_out(h) * cm.residual_gate_out.to(out_dt) * mask_f.to(out_dt)
        return delta, delta_out, conv_feat

    def _run_doc_pool(self, hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        dp = self.model.doc_pool
        assert dp is not None
        bsz, seq_len, _ = hidden_states.shape
        device = hidden_states.device
        dtype = hidden_states.dtype

        valid = attention_mask > 0
        has_valid = valid.any(dim=1)
        pos_i = torch.arange(seq_len, device=device, dtype=torch.long)
        first_tok = (pos_i == 0).unsqueeze(0)
        safe_valid = valid | ((~has_valid.unsqueeze(1)) & first_tok)

        keys = dp.k_proj(dp.k_norm(hidden_states)).float()  # [B, T, D]
        # Pure MatMul (zero Einsum ops!): [B, T, D] @ [D, Q] -> [B, Q, T]
        scores = torch.matmul(keys, dp.reg_tokens.float().t()).transpose(1, 2) * dp.scale

        pos = pos_i.to(torch.float32).unsqueeze(0)  # [1, T]
        last_pos = pos[:, -1:]
        pos_exp = pos.expand_as(valid)
        last_valid = torch.where(valid, pos_exp, torch.zeros_like(pos_exp)).max(dim=1, keepdim=True).values
        first_valid = torch.where(valid, pos_exp, last_pos.expand_as(pos_exp)).min(dim=1, keepdim=True).values
        dist_start = (pos - first_valid).clamp(min=0.0)
        dist_end = (last_valid - pos).clamp(min=0.0)

        prefix_tau = dp.prefix_log_tau.float().clamp(-2.0, 12.0).exp()
        suffix_tau = dp.suffix_log_tau.float().clamp(-2.0, 12.0).exp()
        prefix_bias = dp.reg_prefix_gain.float() * torch.exp(-dist_start / prefix_tau)
        suffix_bias = dp.reg_suffix_gain.float() * torch.exp(-dist_end / suffix_tau)
        zero_tail = torch.zeros_like(prefix_bias).unsqueeze(1).expand(-1, dp.num_queries - 2, -1)
        pos_bias = torch.cat([prefix_bias.unsqueeze(1), suffix_bias.unsqueeze(1), zero_tail], dim=1)

        scores = (scores + pos_bias).masked_fill(~safe_valid.unsqueeze(1), -1e9)
        sink_logits = dp.global_bias.float().view(1, dp.num_queries, 1).expand(bsz, -1, 1)
        combined = torch.cat([scores, sink_logits], dim=-1)
        combined = combined - combined.max(dim=-1, keepdim=True).values
        attn_all = F.softmax(combined, dim=-1)
        attn = attn_all[..., :-1]  # [B, Q, T]
        keep_mass = (1.0 - attn_all[..., -1:]).clamp(min=0.0, max=1.0)  # [B, Q, 1]

        # Pure MatMul: [B, Q, T] @ [B, T, D] -> [B, Q, D]
        pooled = dp.reg_final_norm(torch.matmul(attn, hidden_states.float()).to(dtype))
        q_w = F.softmax(dp.query_weights.float(), dim=0).view(1, dp.num_queries, 1)
        doc_vec = (pooled.float() * keep_mass * q_w).sum(dim=1).to(dtype)
        return doc_vec * has_valid.unsqueeze(-1).to(dtype)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        position_ids = torch.arange(seq_len, device=device, dtype=torch.long).unsqueeze(0).expand(bsz, seq_len)
        hidden_states = self.model.backbone.embed_tokens(input_ids)

        morph_delta, morph_delta_out, morph_features = self._run_char_morph(input_ids, attention_mask)
        hidden_states = hidden_states + morph_delta.to(hidden_states.dtype)

        # Clean 4D broadcast bidirectional additive padding mask [B, 1, 1, T]
        valid_keys = attention_mask > 0
        has_any = valid_keys.any(dim=1, keepdim=True)
        first_tok = (torch.arange(seq_len, device=device) == 0).unsqueeze(0)
        safe_valid = valid_keys | ((~has_any) & first_tok)
        zeros = torch.zeros((), dtype=hidden_states.dtype, device=device)
        # Use finite -1e4 mask value so FP16 conversion never overflows -3.4e38 -> -inf NaNs
        neg_mask = torch.full((), -1e4, dtype=hidden_states.dtype, device=device)
        layer_mask = torch.where(safe_valid, zeros, neg_mask)[:, None, None, :]

        position_embeddings = self.model.backbone.rotary_emb(hidden_states, position_ids)
        for layer in self.model.backbone.layers:
            layer_out = layer(
                hidden_states,
                attention_mask=layer_mask,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
                use_cache=False,
            )
            hidden_states = layer_out[0] if isinstance(layer_out, tuple) else layer_out

        hidden_states = self.model.backbone.norm(hidden_states)
        hidden_states = hidden_states + morph_delta_out.to(hidden_states.dtype)

        doc_vec = self._run_doc_pool(hidden_states, attention_mask)
        hidden_states = self.model.doc_film(hidden_states, doc_vec)

        logits = self.model.score(hidden_states)
        broad_logits = self.model.broad_head(hidden_states)

        lbl_probs = F.softmax(logits.float(), dim=-1).to(hidden_states.dtype)
        lead_trim_logits, trail_trim_logits = self.model.boundary_head(
            hidden_states, morph_features=morph_features, label_probs=lbl_probs
        )
        b_probs = F.softmax(broad_logits.float(), dim=-1).to(hidden_states.dtype)
        broad_lead_trim_logits, broad_trail_trim_logits = self.model.broad_boundary_head(
            hidden_states, morph_features=morph_features, label_probs=b_probs
        )
        return (
            logits.float(),
            lead_trim_logits.float(),
            trail_trim_logits.float(),
            broad_logits.float(),
            broad_lead_trim_logits.float(),
            broad_trail_trim_logits.float(),
        )


def _save_with_single_external_data(model_proto: onnx.ModelProto, onnx_path: Path) -> Tuple[int, int]:
    """Save ONNX graph + single `<stem>.onnx_data` external tensor file matching Transformers.js layout."""
    data_name = f"{onnx_path.name}_data"
    data_path = onnx_path.parent / data_name
    if onnx_path.exists():
        onnx_path.unlink()
    if data_path.exists():
        data_path.unlink()
    onnx.save_model(
        model_proto,
        str(onnx_path),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location=data_name,
        size_threshold=1024,
        convert_attribute=False,
    )
    return onnx_path.stat().st_size, data_path.stat().st_size


def _audit_onnx_graph(onnx_path: Path) -> Dict[str, Any]:
    m = onnx.load(str(onnx_path), load_external_data=False)
    op_counts = Counter(n.op_type for n in m.graph.node)
    init_dtypes = {init.name: init.data_type for init in m.graph.initializer}
    gather_uint8 = sum(
        1
        for n in m.graph.node
        if n.op_type == "Gather" and init_dtypes.get(n.input[0]) == onnx.TensorProto.UINT8
    )
    forbidden = {op: op_counts[op] for op in ("NonZero", "If", "Loop", "Einsum") if op_counts[op] > 0}
    return {
        "nodes": len(m.graph.node),
        "matmul_nbits": op_counts.get("MatMulNBits", 0),
        "matmul": op_counts.get("MatMul", 0),
        "gather_uint8": gather_uint8,
        "forbidden": forbidden,
    }


def _export_crf_sidecar(model: nn.Module, out_path: Path) -> None:
    def _dump_crf(crf: nn.Module) -> Dict[str, Any]:
        return {
            "entity_types": list(crf.entity_types),
            "id2label": {str(k): v for k, v in crf.id2label.items()},
            "center_transitions": bool(crf.center_transitions),
            "start_transitions": crf.start_transitions.detach().float().cpu().tolist(),
            "end_transitions": crf.end_transitions.detach().float().cpu().tolist(),
            "transitions": crf.transitions.detach().float().cpu().tolist(),
            "start_ok": crf.start_ok.detach().bool().cpu().tolist(),
            "end_ok": crf.end_ok.detach().bool().cpu().tolist(),
            "trans_ok": crf.trans_ok.detach().bool().cpu().tolist(),
        }

    payload = {
        "strict_private": _dump_crf(model.crf),
        "broad_gdpr": _dump_crf(model.broad_crf),
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved CRF sidecar -> {out_path} ({out_path.stat().st_size:,} bytes)")


def _verify_ort_variant(
    onnx_path: Path,
    ref_outputs: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    tokenizer: Any,
    pt_model: nn.Module,
) -> Dict[str, Any]:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])

    max_diffs: List[float] = []
    mean_diffs: List[float] = []
    exact_tag_matches = 0
    total_tokens = 0
    exact_broad_matches = 0

    for text, ref_logits, ref_broad, ids_np, mask_np in ref_outputs:
        outs = sess.run(None, {"input_ids": ids_np, "attention_mask": mask_np})
        o_logits, o_broad = outs[0], outs[3]
        diff = np.abs(o_logits - ref_logits)
        max_diffs.append(float(diff.max()))
        mean_diffs.append(float(diff.mean()))

        # Compare CRF decoded tag sequences (exact production behavior!)
        ref_tags = pt_model.crf.decode(torch.from_numpy(ref_logits))[0]
        ort_tags = pt_model.crf.decode(torch.from_numpy(o_logits))[0]
        exact_tag_matches += sum(int(a == b) for a, b in zip(ref_tags, ort_tags))
        total_tokens += len(ref_tags)

        ref_btags = pt_model.broad_crf.decode(torch.from_numpy(ref_broad))[0]
        ort_btags = pt_model.broad_crf.decode(torch.from_numpy(o_broad))[0]
        exact_broad_matches += sum(int(a == b) for a, b in zip(ref_btags, ort_btags))

    # Also test dynamic batch=2 padded sequence!
    enc_b2 = tokenizer(
        [ref_outputs[0][0], ref_outputs[1][0]],
        padding=True,
        add_special_tokens=False,
        return_tensors="np",
    )
    b2_outs = sess.run(
        None,
        {
            "input_ids": enc_b2["input_ids"].astype(np.int64),
            "attention_mask": enc_b2["attention_mask"].astype(np.int64),
        },
    )
    assert b2_outs[0].shape == (2, enc_b2["input_ids"].shape[1], 33), f"Bad B=2 shape: {b2_outs[0].shape}"
    assert np.isfinite(b2_outs[0]).all(), f"Non-finite output in {onnx_path.name}"
    del sess
    gc.collect()

    return {
        "max_logit_diff": round(max(max_diffs), 5),
        "mean_logit_diff": round(float(np.mean(mean_diffs)), 5),
        "strict_crf_token_parity": round(exact_tag_matches / max(total_tokens, 1), 6),
        "broad_crf_token_parity": round(exact_broad_matches / max(total_tokens, 1), 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Blot-PII to FP16, Q4, and Q4F16 ONNX models.")
    parser.add_argument("--model-dir", type=Path, default=Path("."))
    args = parser.parse_args()

    model_dir: Path = args.model_dir
    onnx_dir = model_dir / "onnx"
    onnx_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading PyTorch Blot-PII from {model_dir} (FP32 for clean ONNX tracing)...")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    pt_model = BlotPIIForTokenClassification.from_pretrained(
        str(model_dir), dtype=torch.float32
    ).eval()

    # 1. Export CRF sidecar
    _export_crf_sidecar(pt_model, model_dir / "crf_params.json")

    # 2. Compute PyTorch reference outputs on diverse test docs
    test_texts = [
        "Patient Sarah Jenkins (DOB: 1984-09-21) can be reached at s.jenkins@gmail.com or +1-415-829-3301, 742 Market Street, Apt 4B.",
        "Barack Obama met with executives from Google and Microsoft in Paris on July 14, 2015.",
        "export GITHUB_TOKEN=ghp_" "9xK2mP7qL4vR8nW1zT6yB3cD5fH0jK2mN4pQ\n# Owner: David Miller",
        "联系人张伟，手机13812345678，住址北京市朝阳区建国路88号。",
    ]
    ref_outputs: List[Tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    with torch.no_grad():
        for txt in test_texts:
            enc = tokenizer(txt, add_special_tokens=False, return_tensors="pt")
            out = pt_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], all_valid=True)
            ref_outputs.append(
                (
                    txt,
                    out.logits.float().cpu().numpy(),
                    out.broad_logits.float().cpu().numpy(),
                    enc["input_ids"].numpy().astype(np.int64),
                    enc["attention_mask"].numpy().astype(np.int64),
                )
            )

    # 3. Export temporary FP32 ONNX graph in temp dir (avoids cluttering onnx/)
    tmp_dir = Path(tempfile.mkdtemp(prefix="blot_onnx_"))
    try:
        fp32_path = tmp_dir / "model_fp32.onnx"
        wrapper = _BlotOnnxWrapper(pt_model).eval()
        dummy_ids = torch.tensor([[5050, 829, 374, 29405, 9082, 13]], dtype=torch.long)
        dummy_mask = torch.ones_like(dummy_ids)

        print("Tracing FP32 ONNX graph (opset 17, legacy TorchScript exporter for 0 control-flow ops)...")
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy_ids, dummy_mask),
                str(fp32_path),
                input_names=["input_ids", "attention_mask"],
                output_names=[
                    "logits",
                    "lead_trim_logits",
                    "trail_trim_logits",
                    "broad_logits",
                    "broad_lead_trim_logits",
                    "broad_trail_trim_logits",
                ],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "sequence_length"},
                    "attention_mask": {0: "batch_size", 1: "sequence_length"},
                    "logits": {0: "batch_size", 1: "sequence_length"},
                    "lead_trim_logits": {0: "batch_size", 1: "sequence_length"},
                    "trail_trim_logits": {0: "batch_size", 1: "sequence_length"},
                    "broad_logits": {0: "batch_size", 1: "sequence_length"},
                    "broad_lead_trim_logits": {0: "batch_size", 1: "sequence_length"},
                    "broad_trail_trim_logits": {0: "batch_size", 1: "sequence_length"},
                },
                opset_version=18,
                do_constant_folding=True,
                dynamo=False,
            )

        audit_fp32 = _audit_onnx_graph(fp32_path)
        print("FP32 graph audit:", audit_fp32)
        assert not audit_fp32["forbidden"], f"Forbidden ops in FP32 ONNX: {audit_fp32['forbidden']}"
        assert audit_fp32["gather_uint8"] == 0, "Found Gather(UINT8) in FP32 ONNX!"

        # Repack FP32 into single external data file and run file-based shape inference (>2GB proto safe!)
        fp32_clean = tmp_dir / "model_fp32_clean.onnx"
        fp32_inferred = tmp_dir / "model_fp32_inferred.onnx"
        m_fp32 = onnx.load(str(fp32_path), load_external_data=True)
        _save_with_single_external_data(m_fp32, fp32_clean)
        del m_fp32
        gc.collect()
        print("Running file-based ONNX shape inference (>2 GB safe)...")
        onnx.shape_inference.infer_shapes_path(str(fp32_clean), str(fp32_inferred))

        # 4. Export native PyTorch FP16 -> model_fp16.onnx (zero mixed-cast converter hazards!)
        print("\nTracing native PyTorch FP16 ONNX graph (opset 18, FP32 I/O & norms)...")
        fp16_raw = tmp_dir / "model_fp16_raw.onnx"
        wrapper_fp16 = _BlotOnnxWrapper(pt_model, use_fp16=True).eval()
        with torch.no_grad():
            torch.onnx.export(
                wrapper_fp16,
                (dummy_ids, dummy_mask),
                str(fp16_raw),
                input_names=["input_ids", "attention_mask"],
                output_names=[
                    "logits",
                    "lead_trim_logits",
                    "trail_trim_logits",
                    "broad_logits",
                    "broad_lead_trim_logits",
                    "broad_trail_trim_logits",
                ],
                dynamic_axes={
                    "input_ids": {0: "batch_size", 1: "sequence_length"},
                    "attention_mask": {0: "batch_size", 1: "sequence_length"},
                    "logits": {0: "batch_size", 1: "sequence_length"},
                    "lead_trim_logits": {0: "batch_size", 1: "sequence_length"},
                    "trail_trim_logits": {0: "batch_size", 1: "sequence_length"},
                    "broad_logits": {0: "batch_size", 1: "sequence_length"},
                    "broad_lead_trim_logits": {0: "batch_size", 1: "sequence_length"},
                    "broad_trail_trim_logits": {0: "batch_size", 1: "sequence_length"},
                },
                opset_version=18,
                do_constant_folding=True,
                dynamo=False,
            )
        del wrapper_fp16
        gc.collect()
        fp16_out = onnx_dir / "model_fp16.onnx"
        m_fp16 = onnx.load(str(fp16_raw), load_external_data=True)
        g_sz, d_sz = _save_with_single_external_data(m_fp16, fp16_out)
        del m_fp16
        gc.collect()
        print(f"Saved {fp16_out.name}: graph={g_sz/1024:.1f} KB, data={d_sz/(1024*1024):.1f} MiB")

        # Identify non-embedding Gather nodes so only the 151936x1024 token embedding gets GatherBlockQuantized
        m_meta = onnx.load(str(fp32_inferred), load_external_data=False)
        init_shapes = {init.name: tuple(init.dims) for init in m_meta.graph.initializer}
        non_emb_gathers = [
            n.name
            for n in m_meta.graph.node
            if n.op_type == "Gather" and init_shapes.get(n.input[0]) != (151936, 1024)
        ]
        del m_meta

        # 5. Build model_q4.onnx (4-bit MatMulNBits + 4-bit GatherBlockQuantized embed_tokens, FP32 activations)
        print("\nQuantizing FP32 -> model_q4.onnx (4-bit MatMulNBits + 4-bit embeddings, bs32 symmetric)...")
        q4_cpu_cfg = DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            bits=4,
            op_types_to_quantize=("MatMul", "Gather"),
            quant_axes=(("MatMul", 0), ("Gather", 1)),
        )
        quant_q4 = MatMulNBitsQuantizer(
            model=str(fp32_inferred),
            nodes_to_exclude=non_emb_gathers,
            algo_config=q4_cpu_cfg,
        )
        quant_q4.process()
        # Quantized embeddings use INT4, which first appeared in ONNX IR 10.
        graph = quant_q4.model.model
        graph.ir_version = max(10, graph.ir_version)
        q4_out = onnx_dir / "model_q4.onnx"
        g_sz, d_sz = _save_with_single_external_data(graph, q4_out)
        del graph, quant_q4
        gc.collect()
        print(f"Saved {q4_out.name}: graph={g_sz/1024:.1f} KB, data={d_sz/(1024*1024):.1f} MiB")

        # 6. Build model_q4f16.onnx (4-bit MatMulNBits + FP16 embeddings & activations — universal WebGPU!)
        print("\nQuantizing FP16 -> model_q4f16.onnx (4-bit MatMulNBits + FP16 embeddings & activations)...")
        q4_webgpu_cfg = DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
            bits=4,
        )
        quant_q4f16 = MatMulNBitsQuantizer(
            model=str(fp16_out),
            algo_config=q4_webgpu_cfg,
        )
        quant_q4f16.process()
        q4f16_out = onnx_dir / "model_q4f16.onnx"
        g_sz, d_sz = _save_with_single_external_data(quant_q4f16.model.model, q4f16_out)
        del quant_q4f16
        gc.collect()
        print(f"Saved {q4f16_out.name}: graph={g_sz/1024:.1f} KB, data={d_sz/(1024*1024):.1f} MiB")

        # 7. Audit & Verify ALL 3 ONNX variants live in ONNX Runtime!
        print("\n=== Live ONNX Runtime Verification ===")
        summary: Dict[str, Any] = {}
        for variant in (fp16_out, q4_out, q4f16_out):
            # Validate from disk so the checker can resolve the adjacent weights.
            onnx.checker.check_model(str(variant.resolve()))
            audit = _audit_onnx_graph(variant)
            assert not audit["forbidden"], f"Forbidden ops in {variant.name}: {audit['forbidden']}"
            assert audit["gather_uint8"] == 0, f"Gather(UINT8) found in {variant.name}"
            metrics = _verify_ort_variant(variant, ref_outputs, tokenizer, pt_model)
            data_mb = (variant.parent / f"{variant.name}_data").stat().st_size / (1024 * 1024)
            summary[variant.name] = {
                "size_mib": round(data_mb, 1),
                "audit": audit,
                "parity": metrics,
            }
            print(f"[{variant.name:16s}] {data_mb:6.1f} MiB | MatMulNBits={audit['matmul_nbits']:3d} | {metrics}")

        # 8. Update config.json with transformers.js_config external data mapping
        cfg_path = model_dir / "config.json"
        cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_data["transformers.js_config"] = {
            "use_external_data_format": {
                "model_fp16.onnx": 1,
                "model_q4.onnx": 1,
                "model_q4f16.onnx": 1,
            }
        }
        cfg_path.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")
        print(f"\nUpdated {cfg_path} with transformers.js_config!")
        print("\nFINAL ONNX EXPORT SUMMARY:")
        print(json.dumps(summary, indent=2))
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
