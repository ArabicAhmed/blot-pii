"""Command-line interface for Blot-PII: redact, eval, and train."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from .evaluate import evaluate_dataset, format_report
from .onnx_runtime import BlotONNXPredictor, redact_spans
from .release import checkpoint_revision

SUBCOMMANDS = ("redact", "eval", "train")


def _add_inference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--revision", help="Hub commit or tag. Defaults to the packaged Blot-PII revision.")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="blot-pii",
        description="Detect, redact, evaluate, and fine-tune Blot-PII locally.",
    )
    sub = parser.add_subparsers(dest="command")

    # 1. redact (also default when invoked directly with text / -f / stdin)
    p_red = sub.add_parser("redact", help="Detect and redact PII in text, a file, or stdin.")
    p_red.add_argument("text", nargs="?", help="Input text to redact (or pipe via stdin / pass -f).")
    p_red.add_argument("-f", "--file", type=Path, help="Read input text from a UTF-8 file.")
    _add_inference_args(p_red)
    p_red.add_argument(
        "--mask-style",
        choices=("bracket", "angle", "block"),
        default="bracket",
        help="Redaction style: bracket ([LABEL]), angle (<LABEL>), or block (████).",
    )
    p_red.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Print redacted text and spans as JSON. Spans contain the original sensitive values.",
    )

    # 2. eval
    p_eval = sub.add_parser("eval", help="Evaluate Blot-PII on a labeled JSONL file.")
    p_eval.add_argument("data", type=Path, help="Path to labeled JSONL file ({text, spans}).")
    _add_inference_args(p_eval)
    p_eval.add_argument("--out-json", type=Path, help="Optional path to save full JSON metrics.")

    # 3. train
    p_tr = sub.add_parser("train", help="Fine-tune Blot-PII on a labeled JSONL file (PyTorch).")
    p_tr.add_argument("train_file", type=Path, help="Path to training JSONL file ({text, spans}).")
    p_tr.add_argument("--output-dir", type=Path, required=True, help="Directory to save the fine-tuned checkpoint.")
    p_tr.add_argument("--model", default="ArabicAhmed/blot-pii", help="Base checkpoint repo ID or local path.")
    p_tr.add_argument("--revision", help="Base checkpoint commit or tag on the Hub.")
    p_tr.add_argument("--val-file", type=Path, default=None, help="Optional validation JSONL file.")
    p_tr.add_argument("--policy", choices=("strict_private", "broad_gdpr"), default="strict_private")
    p_tr.add_argument(
        "--custom-labels",
        nargs="+",
        default=None,
        help="Optional custom entity labels (replaces the strict head; requires --policy strict_private).",
    )
    p_tr.add_argument("--epochs", type=int, default=3)
    p_tr.add_argument("--batch-size", type=int, default=4)
    p_tr.add_argument("--grad-accum", type=int, default=1)
    p_tr.add_argument("--lr", type=float, default=2e-4, help="Head / CRF learning rate.")
    p_tr.add_argument("--backbone-lr", type=float, default=2e-5, help="Backbone learning rate.")
    p_tr.add_argument("--max-length", type=int, default=2048)
    p_tr.add_argument("--freeze-backbone", action="store_true", help="Train only the classification & CRF heads.")
    p_tr.add_argument("--lora", action="store_true", help="Apply LoRA adapters to the Qwen3 backbone (requires peft).")
    p_tr.add_argument("--lora-r", type=int, default=16)
    p_tr.add_argument("--seed", type=int, default=42)

    return parser


def _normalize_argv(argv: Sequence[str]) -> List[str]:
    """Allow `blot-pii "some text"` or `blot-pii --policy ...` as shorthand for `blot-pii redact ...`."""
    args = list(argv)
    if not args:
        return ["redact"]
    if args[0] in ("-h", "--help") or args[0] in SUBCOMMANDS:
        return args
    return ["redact"] + args


def _cmd_redact(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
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
        engine = BlotONNXPredictor(args.model, variant=args.variant, revision=args.revision)
        result = engine.redact(
            text,
            policy=args.policy,
            operating_point=args.operating_point,
            confidence_threshold=args.threshold,
            mask_style=style_arg,
        )
    else:
        import torch
        from .modeling_blot import BlotPIIForTokenClassification

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        model = BlotPIIForTokenClassification.from_pretrained(
            args.model,
            revision=checkpoint_revision(args.model, args.revision),
            dtype=dtype,
        ).to(device)
        spans = model.predict(
            text,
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


def main(argv: Optional[Sequence[str]] = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    parser = build_parser()
    args = parser.parse_args(_normalize_argv(raw_argv))

    if args.command == "redact":
        return _cmd_redact(args, parser)

    if args.command == "eval":
        report = evaluate_dataset(
            args.data,
            model_id_or_dir=args.model,
            revision=args.revision,
            backend=args.backend,
            variant=args.variant,
            policy=args.policy,
            operating_point=args.operating_point,
            confidence_threshold=args.threshold,
        )
        print(format_report(report))
        if args.out_json is not None:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0

    if args.command == "train":
        from .finetune import finetune

        summary = finetune(
            args.train_file,
            args.output_dir,
            model_id_or_dir=args.model,
            revision=args.revision,
            val_path=args.val_file,
            policy=args.policy,
            custom_labels=args.custom_labels,
            epochs=args.epochs,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lr=args.lr,
            backbone_lr=args.backbone_lr,
            max_length=args.max_length,
            freeze_backbone=args.freeze_backbone,
            use_lora=args.lora,
            lora_r=args.lora_r,
            seed=args.seed,
        )
        print(f"Saved fine-tuned Blot-PII checkpoint -> {summary['output_dir']}")
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
