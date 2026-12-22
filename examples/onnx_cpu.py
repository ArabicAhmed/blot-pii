"""Local CPU inference using Blot-PII 4-bit ONNX weights (395 MB, no PyTorch needed)."""

import json
from blot_pii import BlotONNXPredictor

predictor = BlotONNXPredictor("ArabicAhmed/blot-pii", variant="q4")

text = (
    "Patient Sarah Jenkins (DOB: 1984-09-21) can be reached at "
    "s.jenkins@gmail.com or +1-415-829-3301 regarding Acme Corp."
)

result = predictor.redact(text, policy="strict_private", operating_point="default")
print("Redacted:", result["text"])
print("Spans   :", json.dumps(result["spans"], indent=2))
