"""Standalone PyTorch fine-tuning script for Blot-PII on custom JSONL data."""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .configuration_blot import build_bioes_label_maps
from .evaluate import load_jsonl, score_predictions
from .release import checkpoint_revision


def align_spans_to_bioes(
    offsets: Sequence[Tuple[int, int]],
    spans: Sequence[Dict[str, Any]],
    label2id: Dict[str, int],
) -> List[int]:
    """Align character-level spans to token-level BIOES label IDs."""
    n_tok = len(offsets)
    labels = [0] * n_tok  # 0 == "O"
    sorted_spans = sorted(spans, key=lambda sp: (int(sp["start"]), -(int(sp["end"]) - int(sp["start"]))))
    occupied = [False] * n_tok

    for sp in sorted_spans:
        s, e, lbl = int(sp["start"]), int(sp["end"]), str(sp["label"])
        b_id = label2id.get(f"B-{lbl}")
        i_id = label2id.get(f"I-{lbl}")
        e_id = label2id.get(f"E-{lbl}")
        s_id = label2id.get(f"S-{lbl}")
        if b_id is None or i_id is None or e_id is None or s_id is None:
            continue

        tok_idxs: List[int] = []
        for idx, (ts, te) in enumerate(offsets):
            if te <= ts or occupied[idx]:
                continue
            if ts < e and te > s:
                tok_idxs.append(idx)

        if not tok_idxs:
            continue
        if len(tok_idxs) == 1:
            labels[tok_idxs[0]] = s_id
            occupied[tok_idxs[0]] = True
        else:
            labels[tok_idxs[0]] = b_id
            for mid in tok_idxs[1:-1]:
                labels[mid] = i_id
            labels[tok_idxs[-1]] = e_id
            for idx in tok_idxs:
                occupied[idx] = True
    return labels


def _rebuild_strict_head_for_custom_labels(model: Any, custom_labels: Sequence[str]) -> None:
    """Replace the strict classification head, CRF, and boundary head to match a custom label schema."""
    import torch
    import torch.nn as nn
    from .modeling_blot import ConstrainedBIOESCRF, SubtokenBoundaryHead

    labels_list = list(dict.fromkeys(str(x).strip() for x in custom_labels if str(x).strip()))
    if not labels_list:
        raise ValueError("custom_labels must contain at least one non-empty label")
    id2label, label2id = build_bioes_label_maps(labels_list)
    model.config.entity_types = labels_list
    model.config.id2label = id2label
    model.config.label2id = label2id
    model.num_labels = len(id2label)

    hidden = int(model.config.hidden_size)
    old_device = model.score.weight.device
    old_dtype = model.score.weight.dtype
    model.score = nn.Linear(hidden, len(id2label), bias=True).to(device=old_device, dtype=old_dtype)
    if model.crf is not None:
        model.crf = ConstrainedBIOESCRF(
            entity_types=labels_list,
            center_transitions=bool(model.config.crf_center_transitions),
        ).to(device=old_device)
    if model.boundary_head is not None and model.boundary_head.num_label_probs > 0:
        old_bh = model.boundary_head
        base_cols = old_bh.hidden_size + old_bh.morph_dim
        new_bh = SubtokenBoundaryHead(
            hidden_size=old_bh.hidden_size,
            max_trim_bins=old_bh.max_trim_bins,
            morph_dim=old_bh.morph_dim,
            mlp_hidden=old_bh.mlp_hidden,
            num_label_probs=len(id2label),
        ).to(device=old_device, dtype=old_dtype)
        with torch.no_grad():
            new_bh.fc1.weight.zero_()
            new_bh.fc1.weight[:, :base_cols].copy_(old_bh.fc1.weight[:, :base_cols])
            new_bh.fc1.weight[:, base_cols].copy_(old_bh.fc1.weight[:, base_cols])
            if old_bh.num_label_probs > 1 and (old_bh.num_label_probs - 1) % 4 == 0:
                old_n_ent = (old_bh.num_label_probs - 1) // 4
                role_mean = (
                    old_bh.fc1.weight[:, base_cols + 1 :]
                    .reshape(old_bh.mlp_hidden, old_n_ent, 4)
                    .mean(dim=1)
                )
                new_bh.fc1.weight[:, base_cols + 1 :].copy_(role_mean.repeat(1, len(labels_list)))
            new_bh.fc1.bias.copy_(old_bh.fc1.bias)
            new_bh.proj.weight.copy_(old_bh.proj.weight)
            new_bh.proj.bias.copy_(old_bh.proj.bias)
        model.boundary_head = new_bh


def finetune(
    train_path: Path | str,
    output_dir: Path | str,
    *,
    model_id_or_dir: str = "ArabicAhmed/blot-pii",
    revision: Optional[str] = None,
    val_path: Optional[Path | str] = None,
    policy: str = "strict_private",
    custom_labels: Optional[Sequence[str]] = None,
    epochs: int = 3,
    batch_size: int = 4,
    grad_accum: int = 1,
    lr: float = 2e-4,
    backbone_lr: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    max_length: int = 2048,
    freeze_backbone: bool = False,
    use_lora: bool = False,
    lora_r: int = 16,
    lora_alpha: int = 32,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fine-tune Blot-PII on a JSONL dataset and save a ready-to-load Hugging Face checkpoint."""
    import torch
    import torch.nn.functional as F
    from .modeling_blot import BlotPIIForTokenClassification

    if policy not in ("strict_private", "broad_gdpr"):
        raise ValueError(f"policy must be 'strict_private' or 'broad_gdpr', got {policy!r}")
    if custom_labels and policy != "strict_private":
        raise ValueError("--custom-labels is supported with --policy strict_private")

    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    model = BlotPIIForTokenClassification.from_pretrained(
        model_id_or_dir,
        revision=checkpoint_revision(model_id_or_dir, revision),
        dtype=torch.bfloat16 if use_bf16 else torch.float32,
    ).to(device)
    tokenizer = model._resolve_tokenizer(None)

    if custom_labels:
        _rebuild_strict_head_for_custom_labels(model, custom_labels)

    if freeze_backbone:
        for name, param in model.named_parameters():
            if name.startswith("backbone."):
                param.requires_grad = False
    elif use_lora:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as exc:
            raise ImportError("Install `peft` (`pip install peft`) to enable --lora fine-tuning.") from exc
        lora_cfg = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        model.backbone = get_peft_model(model.backbone, lora_cfg)

    train_docs = load_jsonl(train_path)
    if not train_docs:
        raise ValueError(f"No training documents found in {train_path}")
    val_docs = load_jsonl(val_path) if val_path is not None else []

    strict_l2i = {str(k): int(v) for k, v in model.config.label2id.items()}
    broad_l2i = {str(k): int(v) for k, v in model.config.broad_label2id.items()}

    def _encode_doc(doc: Dict[str, Any]) -> Dict[str, List[int]]:
        enc = tokenizer(
            doc["text"],
            add_special_tokens=False,
            truncation=True,
            max_length=max_length,
            return_offsets_mapping=True,
        )
        ids = [int(x) for x in enc["input_ids"]]
        offsets = [(int(a), int(b)) for a, b in enc["offset_mapping"]]
        item: Dict[str, List[int]] = {
            "input_ids": ids,
            "strict_labels": align_spans_to_bioes(offsets, doc["spans"], strict_l2i),
        }
        if policy == "broad_gdpr":
            item["broad_labels"] = align_spans_to_bioes(offsets, doc["spans"], broad_l2i)
        return item

    encoded_train = [e for e in (_encode_doc(d) for d in train_docs) if e["input_ids"]]
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    backbone_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("backbone.")]
    head_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("backbone.")]
    param_groups = []
    if backbone_params:
        param_groups.append({"params": backbone_params, "lr": backbone_lr})
    if head_params:
        param_groups.append({"params": head_params, "lr": lr})

    optimizer = torch.optim.AdamW(param_groups, weight_decay=weight_decay)
    steps_per_epoch = max(1, math.ceil(len(encoded_train) / (batch_size * max(1, grad_accum))))
    total_steps = steps_per_epoch * epochs
    warmup_steps = int(total_steps * warmup_ratio)

    def _lr_mult(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_mult)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_f1 = -1.0
    history: List[Dict[str, Any]] = []
    global_step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        random.shuffle(encoded_train)
        running_loss = 0.0
        n_batches = 0
        optimizer.zero_grad(set_to_none=True)

        for start in range(0, len(encoded_train), batch_size):
            batch = encoded_train[start : start + batch_size]
            max_len = max(len(x["input_ids"]) for x in batch)
            bsz = len(batch)

            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            attention_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            strict_labels = torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
            broad_labels = (
                torch.full((bsz, max_len), -100, dtype=torch.long, device=device)
                if policy == "broad_gdpr"
                else None
            )

            for bi, ex in enumerate(batch):
                L = len(ex["input_ids"])
                input_ids[bi, :L] = torch.tensor(ex["input_ids"], dtype=torch.long, device=device)
                attention_mask[bi, :L] = 1
                strict_labels[bi, :L] = torch.tensor(ex["strict_labels"], dtype=torch.long, device=device)
                if broad_labels is not None:
                    broad_labels[bi, :L] = torch.tensor(ex["broad_labels"], dtype=torch.long, device=device)

            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                out = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=strict_labels,
                    return_dict=True,
                )
                loss = out.loss
                if policy == "broad_gdpr" and out.broad_logits is not None and broad_labels is not None:
                    b_ce = F.cross_entropy(
                        out.broad_logits.float().reshape(-1, out.broad_logits.shape[-1]),
                        broad_labels.reshape(-1),
                        ignore_index=-100,
                    )
                    if model.broad_crf is not None:
                        b_crf = model.broad_crf(out.broad_logits, broad_labels, mask=attention_mask)
                        b_loss = 0.35 * b_crf + 0.65 * b_ce
                    else:
                        b_loss = b_ce
                    loss = loss + b_loss

            (loss / max(1, grad_accum)).backward()
            running_loss += float(loss.detach().cpu())
            n_batches += 1

            if (n_batches % max(1, grad_accum) == 0) or (start + batch_size >= len(encoded_train)):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], max_norm=1.0
                )
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

        epoch_record: Dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(running_loss / max(n_batches, 1), 4),
        }

        if val_docs:
            model.eval()
            val_preds = model.predict([d["text"] for d in val_docs], tokenizer, policy=policy)
            val_metrics = score_predictions(val_docs, val_preds)
            val_f1 = float(val_metrics["strict_span"]["f1"])
            epoch_record["val_strict_f1"] = val_f1
            print(f"Epoch {epoch}/{epochs} | train_loss={epoch_record['train_loss']:.4f} | val_f1={val_f1*100:.2f}%")
            if val_f1 >= best_val_f1:
                best_val_f1 = val_f1
                _save_checkpoint(model, tokenizer, out_dir, use_lora=use_lora)
        else:
            print(f"Epoch {epoch}/{epochs} | train_loss={epoch_record['train_loss']:.4f}")

        history.append(epoch_record)

    if not val_docs:
        _save_checkpoint(model, tokenizer, out_dir, use_lora=use_lora)

    summary = {
        "output_dir": str(out_dir),
        "train_docs": len(encoded_train),
        "val_docs": len(val_docs),
        "policy": policy,
        "custom_labels": list(custom_labels) if custom_labels else None,
        "history": history,
    }
    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _save_checkpoint(model: Any, tokenizer: Any, out_dir: Path, *, use_lora: bool) -> None:
    if use_lora and hasattr(model.backbone, "merge_and_unload"):
        merged = model.backbone.merge_and_unload()
        old_backbone = model.backbone
        model.backbone = merged
        model.save_pretrained(out_dir)
        model.backbone = old_backbone
    else:
        model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)

    # Copy standalone HF modeling code & calibration file so output_dir loads with trust_remote_code=True
    pkg_dir = Path(__file__).resolve().parent
    for fn in ("configuration_blot.py", "modeling_blot.py"):
        src = pkg_dir / fn
        if src.is_file():
            shutil.copy2(src, out_dir / fn)
    cal_src = pkg_dir.parent / "configs" / "viterbi_calibration.json"
    if cal_src.is_file() and not (out_dir / "viterbi_calibration.json").exists():
        shutil.copy2(cal_src, out_dir / "viterbi_calibration.json")
