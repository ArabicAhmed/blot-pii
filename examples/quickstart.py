"""Quick Start: PyTorch PII detection and redaction with Blot-PII."""

import json
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

MODEL_ID = "ArabicAhmed/blot-pii"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForTokenClassification.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
    device_map="auto" if torch.cuda.is_available() else None,
)

text = (
    "Patient Sarah Jenkins (DOB: 1984-09-21) can be reached at "
    "s.jenkins@gmail.com or +1-415-829-3301 regarding Acme Corp."
)

print("=== Strict Private Policy (8 classes) ===")
strict_result = model.redact(text, tokenizer, policy="strict_private")
print(strict_result["text"])
print(json.dumps(strict_result["spans"], indent=2))

print("\n=== Broad GDPR Policy (14 classes) ===")
broad_result = model.redact(text, tokenizer, policy="broad_gdpr")
print(broad_result["text"])
print(json.dumps(broad_result["spans"], indent=2))

decoy = "Barack Obama met with executives from Google in Paris on July 14, 2015."
print("\n=== Public Entity Contrast ===")
print("strict_private:", model.predict(decoy, tokenizer, policy="strict_private"))
print("broad_gdpr    :", [s["text"] for s in model.predict(decoy, tokenizer, policy="broad_gdpr")])
