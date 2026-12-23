"""Quick Start: PyTorch PII detection and redaction with Blot-PII."""

import json
import torch
from blot_pii import BlotPIIForTokenClassification
from blot_pii.release import MODEL_REVISION

MODEL_ID = "ArabicAhmed/blot-pii"

device = "cuda" if torch.cuda.is_available() else "cpu"
model = BlotPIIForTokenClassification.from_pretrained(
    MODEL_ID,
    revision=MODEL_REVISION,
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
).to(device)

text = (
    "Patient Sarah Jenkins (DOB: 1984-09-21) can be reached at "
    "s.jenkins@gmail.com or +1-415-829-3301 regarding Acme Corp."
)

print("=== Strict Private Policy (8 classes) ===")
strict_result = model.redact(text, policy="strict_private")
print(strict_result["text"])
print(json.dumps(strict_result["spans"], indent=2))

print("\n=== Broad GDPR Policy (14 classes) ===")
broad_result = model.redact(text, policy="broad_gdpr")
print(broad_result["text"])
print(json.dumps(broad_result["spans"], indent=2))

decoy = "Barack Obama met with executives from Google in Paris on July 14, 2015."
print("\n=== Public Entity Contrast ===")
print("strict_private:", model.predict(decoy, policy="strict_private"))
print("broad_gdpr    :", [s["text"] for s in model.predict(decoy, policy="broad_gdpr")])
