"""Blot-PII: Dual-policy multilingual PII and secret detection."""

from __future__ import annotations

from typing import Dict, List, Tuple

from .evaluate import evaluate_dataset, load_jsonl, score_predictions
from .onnx_runtime import BlotONNXPredictor, redact_spans

STRICT_ENTITY_TYPES: Tuple[str, ...] = (
    "account_number",
    "private_address",
    "private_date",
    "private_email",
    "private_person",
    "private_phone",
    "private_url",
    "secret",
)

BROAD_ENTITY_TYPES: Tuple[str, ...] = (
    "organization",
    "location",
    "quasi_id",
    "role_title",
    "public_person",
    "public_date",
)


def build_bioes_label_maps(entity_types: List[str]) -> Tuple[Dict[int, str], Dict[str, int]]:
    """Build BIOES `id2label` and `label2id` mappings for a list of entity types."""
    id2label: Dict[int, str] = {0: "O"}
    idx = 1
    for ent in entity_types:
        for prefix in ("B", "I", "E", "S"):
            id2label[idx] = f"{prefix}-{ent}"
            idx += 1
    label2id = {label: i for i, label in id2label.items()}
    return id2label, label2id


__version__ = "1.0.0"

__all__ = [
    "BROAD_ENTITY_TYPES",
    "STRICT_ENTITY_TYPES",
    "BlotPIIConfig",
    "BlotPIIForTokenClassification",
    "BlotPIITokenClassificationPipeline",
    "BlotONNXPredictor",
    "build_bioes_label_maps",
    "evaluate_dataset",
    "load_jsonl",
    "redact_spans",
    "score_predictions",
]


def __getattr__(name: str):
    if name == "BlotPIIConfig":
        from .configuration_blot import BlotPIIConfig

        return BlotPIIConfig
    if name == "BlotPIIForTokenClassification":
        from .modeling_blot import BlotPIIForTokenClassification

        return BlotPIIForTokenClassification
    if name == "BlotPIITokenClassificationPipeline":
        from .modeling_blot import BlotPIITokenClassificationPipeline

        return BlotPIITokenClassificationPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
