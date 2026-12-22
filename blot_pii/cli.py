"""Command-line interface for Blot-PII detection and redaction."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

from .onnx_runtime import BlotONNXPredictor, redact_spans


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blot-pii",
        description="Detect and redact PII and secrets locally with Blot-PII.",
    )
    parser.add_argument("text", nargs="?", help="Input text to redact (or pipe via stdin / pass -f).")
    parser.add_argument("-f", "--file", type=Path, help="Read input text from a UTF-8 file.")
    parser.add_argument(
        "--model",
        default="ArabicAhmed/blot-pii",
        help="Hugging Face model repo ID or local model directory (default: ArabicAhmed/blot-pii).",
    )
    parser.add_argument(
        "--backend",
        choices=("onnx", "pytorch"),
        default="onnx",
        help="Inference backend: 'onnx' (fast CPU Q4, default) or 'pytorch' (Transformers).",
    )
    parser.add_argument(
        "--variant",
        choices=("q4", "q4f16", "fp16"),
        default="q4",
        help="ONNX quantization variant when --backend onnx (default: q4).",
    )
    parser.add_argument(
        "--policy",
        choices=("strict_private", "broad_gdpr"),
        default="strict_private",
        help="Detection policy: strict_private (8 classes) or broad_gdpr (14 classes).",
    )
    parser.add_argument(
        "--operating-point",
        choices=("default", "high_precision", "high_recall"),
        default="default",
        help="Calibrated CRF operating point (default: default).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Minimum calibrated span confidence in [0.0, 1.0] (default: 0.0).",
    )
    parser.add_argument(
        "--mask-style",
        choices=("bracket", "angle", "block"),
        default="bracket",
        help="Redaction style: bracket ([LABEL]), angle (<LABEL>), or block (████).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print structured JSON with both redacted text and detected spans.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.file is not None:
        text = args.file.read_text(encoding="utf-8")
    elif args.text is not None:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        parser.error("Provide input text, pass -f FILE, or pipe text via stdin.")
        return 2

    style_arg = None if args.mask_style == "bracket" else args.mask_style

    if args.backend == "onnx":
        engine = BlotONNXPredictor(args.model, variant=args.variant)
        result = engine.redact(
            text,
            policy=args.policy,
            operating_point=args.operating_point,
            confidence_threshold=args.threshold,
            mask_style=style_arg,
        )
    else:
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = AutoModelForTokenClassification.from_pretrained(
            args.model,
            trust_remote_code=True,
            dtype=dtype,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        spans = model.predict(
            text,
            tokenizer,
            policy=args.policy,
            operating_point=args.operating_point,
            confidence_threshold=args.threshold,
        )
        result = {
            "text": redact_spans(text, spans, mask_style=style_arg),
            "spans": spans,
        }

    if args.as_json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(result["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
