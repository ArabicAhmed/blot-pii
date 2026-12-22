"""Blot-PII: Dual-policy multilingual PII and secret detection."""

from __future__ import annotations

from .configuration_blot import (
    BROAD_ENTITY_TYPES,
    STRICT_ENTITY_TYPES,
    BlotPIIConfig,
    build_bioes_label_maps,
)
from .evaluate import evaluate_dataset, load_jsonl, score_predictions
from .onnx_runtime import BlotONNXPredictor, redact_spans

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
    if name == "BlotPIIForTokenClassification":
        from .modeling_blot import BlotPIIForTokenClassification

        return BlotPIIForTokenClassification
    if name == "BlotPIITokenClassificationPipeline":
        from .modeling_blot import BlotPIITokenClassificationPipeline

        return BlotPIITokenClassificationPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
