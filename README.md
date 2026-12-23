# Blot-PII

**Blot-PII** is a 598M-parameter bidirectional token-classification model for personally identifiable information (PII) and secret detection. It handles multilingual text across **11+ languages**, structured enterprise formats (JSON, XML, SQL, CSV, emails), and long documents up to **32,768 tokens**.

Built on a bidirectional Qwen3 encoder ([`perplexity-ai/pplx-embed-v1-0.6b`](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b)), Blot-PII labels an entire sequence in a single forward pass and decodes coherent spans with a constrained BIOES CRF decoder. Two built-in policies let you switch at runtime between **`strict_private`** (8 personal PII & secret categories that leave public figures and companies untouched) and **`broad_gdpr`** (14 categories adding organizations, locations, job titles, and public entities) without retraining.

> [!NOTE]
> **Weights & Live Demo:** Pre-trained PyTorch and ONNX weights are hosted on **[Hugging Face (`ArabicAhmed/blot-pii`)](https://huggingface.co/ArabicAhmed/blot-pii)**, and you can test the model directly in your browser on the **[Blot-PII Space](https://huggingface.co/spaces/ArabicAhmed/blot-pii)** (WebGPU / CPU WASM — no text leaves your device).

### Highlights

- **Dual-policy control:** Switch between `strict_private` (8 classes) and `broad_gdpr` (14 classes) at runtime.
- **Low false alarms:** Trained to separate private personal data from public figures, organizations, and placeholders.
- **Long context:** 32,768-token context window, with sliding-window stitching for longer documents.
- **Runs anywhere:** Ships with PyTorch BF16 weights (1.20 GB) and ONNX exports down to 395 MB (4-bit) for CPU and WebGPU browsers.
- **Permissive license:** Apache 2.0 for commercial and on-premises deployment.

---

## Quick Start

```bash
pip install torch transformers
```

### Transformers `pipeline`

```python
from transformers import pipeline

classifier = pipeline(
    task="token-classification",
    model="ArabicAhmed/blot-pii",
    trust_remote_code=True,
)

text = (
    "Patient Sarah Jenkins (DOB: 1984-09-21) can be reached at "
    "s.jenkins@gmail.com or +1-415-829-3301 regarding Acme Corp."
)

# Strict private PII (default, 8 classes — leaves Acme Corp. untouched)
classifier(text)

# Broad GDPR policy (14 classes — also tags Patient and Acme Corp.)
classifier(text, policy="broad_gdpr")
```

> **Note:** Pass the model repo ID with `trust_remote_code=True` so `pipeline("token-classification")` loads Blot-PII's BIOES CRF decoder and character-level boundary trimmer automatically.

### PyTorch (`model.predict` & `model.redact`)

For direct span extraction, one-line redaction, or runtime operating points (`high_precision` / `high_recall`), load the model directly (add `.to("cuda")` for GPU):

```python
from transformers import AutoModelForTokenClassification

model = AutoModelForTokenClassification.from_pretrained(
    "ArabicAhmed/blot-pii",
    trust_remote_code=True,
)

text = (
    "Patient Sarah Jenkins (DOB: 1984-09-21) can be reached at "
    "s.jenkins@gmail.com or +1-415-829-3301 regarding Acme Corp."
)

# 1. Strict private PII (8 classes — leaves Acme Corp. untouched)
spans = model.predict(text)
redacted = model.redact(text)
print(redacted["text"])

# 2. Broad GDPR policy (14 classes — also tags Patient and Acme Corp.)
broad_spans = model.predict(text, policy="broad_gdpr")
```

<details>
<summary>See example output</summary>

**`redacted["text"]` (`strict_private`)**
```text
Patient [PRIVATE_PERSON] (DOB: [PRIVATE_DATE]) can be reached at [PRIVATE_EMAIL] or [PRIVATE_PHONE] regarding Acme Corp.
```

**`spans` (`strict_private`)**
```json
[
  {"label": "private_person", "start": 8, "end": 21, "text": "Sarah Jenkins", "score": 0.91},
  {"label": "private_date",   "start": 28, "end": 38, "text": "1984-09-21", "score": 0.97},
  {"label": "private_email",  "start": 58, "end": 77, "text": "s.jenkins@gmail.com", "score": 0.94},
  {"label": "private_phone",  "start": 81, "end": 96, "text": "+1-415-829-3301", "score": 0.97}
]
```

**`broad_spans` (`broad_gdpr`)** adds:
```json
[
  {"label": "role_title",   "start": 0,   "end": 7,   "text": "Patient",    "score": 0.68},
  {"label": "organization", "start": 107, "end": 117, "text": "Acme Corp.", "score": 0.95}
]
```

On public-entity text (`"Barack Obama met with executives from Google in Paris on July 14, 2015."`), `strict_private` returns `[]` while `broad_gdpr` tags `Barack Obama`, `executives`, `Google`, `Paris`, and `July 14, 2015`.

</details>

> **Running without `trust_remote_code`:** With this package installed, both `BlotONNXPredictor` (static `.onnx` + `.json` files) and PyTorch via `from blot_pii import BlotPIIForTokenClassification` (`BlotPIIForTokenClassification.from_pretrained("ArabicAhmed/blot-pii")`) run with **zero remote code execution**. If you load directly via `AutoModelForTokenClassification` with `trust_remote_code=True` in production, pin a commit SHA with `revision="<commit_sha>"`.

### Command-Line Interface & Local Package

Install this repository to run calibrated ONNX or PyTorch redaction from the terminal:

```bash
pip install -e ".[onnx]"

# One-line redaction (downloads 4-bit ONNX weights automatically on first run)
blot-pii "Patient Sarah Jenkins (DOB: 1984-09-21) can be reached at s.jenkins@gmail.com."

# Broad GDPR policy with structured JSON output
blot-pii --policy broad_gdpr --json "Barack Obama met with executives from Google in Paris."

# Pipe a file through stdin
cat document.txt | blot-pii --operating-point high_precision

# Evaluate on your own labeled JSONL dataset
blot-pii eval examples/sample_eval.jsonl --policy strict_private

# Fine-tune on custom JSONL data (full fine-tune, --freeze-backbone, or --lora)
blot-pii train train.jsonl --val-file val.jsonl --output-dir ./blot-finetuned --epochs 3
```

Or use `BlotONNXPredictor` in Python for full BIOES CRF decoding and boundary trimming on CPU without PyTorch (single text or batch):

```python
from blot_pii import BlotONNXPredictor

predictor = BlotONNXPredictor("ArabicAhmed/blot-pii", variant="q4")
result = predictor.redact(
    "Patient Sarah Jenkins (DOB: 1984-09-21) can be reached at s.jenkins@gmail.com.",
    policy="strict_private",
)
print(result["text"])

# Batch redaction
results = predictor.redact_batch(["Email alice@acme.io", "Call +1-415-829-3301"])
```

### ONNX Runtime (CPU & WebGPU)

Pre-exported ONNX checkpoints are included under `onnx/`, paired with `crf_params.json` and `viterbi_calibration.json` for portable CRF decoding in Python, JavaScript, Rust, or C#.

| File | Weight Size | Target |
|---|---:|---|
| `onnx/model_q4.onnx` | 395 MB | CPU, laptops, edge devices |
| `onnx/model_q4f16.onnx` | 571 MB | WebGPU browsers and GPUs |
| `onnx/model_fp16.onnx` | 1.21 GB | Full FP16 GPU serving |

#### Python (`onnxruntime`)

```bash
pip install onnxruntime numpy huggingface_hub transformers
```

```python
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

model_id = "ArabicAhmed/blot-pii"
tokenizer = AutoTokenizer.from_pretrained(model_id)
id2label = json.loads(Path(hf_hub_download(model_id, "config.json")).read_text(encoding="utf-8"))["id2label"]

onnx_path = hf_hub_download(model_id, "onnx/model_q4.onnx")
hf_hub_download(model_id, "onnx/model_q4.onnx_data")

sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
enc = tokenizer(
    "Patient Sarah Jenkins called from +1-415-829-3301.",
    add_special_tokens=False,
    return_tensors="np",
)
logits = sess.run(
    None,
    {
        "input_ids": enc["input_ids"].astype(np.int64),
        "attention_mask": enc["attention_mask"].astype(np.int64),
    },
)[0]
print([id2label[str(int(i))] for i in logits[0].argmax(-1)])
```

<details>
<summary>Browser / JavaScript (<code>onnxruntime-web</code> WebGPU)</summary>

```js
import * as ort from "onnxruntime-web/webgpu";
import { AutoTokenizer } from "@huggingface/transformers";

const tokenizer = await AutoTokenizer.from_pretrained("ArabicAhmed/blot-pii");
const session = await ort.InferenceSession.create(
  "https://huggingface.co/ArabicAhmed/blot-pii/resolve/main/onnx/model_q4f16.onnx",
  {
    executionProviders: ["webgpu", "wasm"],
    externalData: [
      {
        path: "model_q4f16.onnx_data",
        data: "https://huggingface.co/ArabicAhmed/blot-pii/resolve/main/onnx/model_q4f16.onnx_data",
      },
    ],
  }
);

const enc = await tokenizer("Patient Sarah Jenkins called from +1-415-829-3301.", {
  add_special_tokens: false,
});
const ids = BigInt64Array.from(Array.from(enc.input_ids.data, BigInt));
const mask = BigInt64Array.from(Array.from(enc.attention_mask.data, BigInt));
const outputs = await session.run({
  input_ids: new ort.Tensor("int64", ids, [1, ids.length]),
  attention_mask: new ort.Tensor("int64", mask, [1, mask.length]),
});
console.log("Strict logits shape:", outputs.logits.dims);
```

</details>

---

## Supported Entity Types

### Strict Private (`policy="strict_private"`, 8 classes)

Matches the 8-category privacy taxonomy of `openai/privacy-filter`, focusing strictly on personally identifying data and secrets while preserving public context.

| Label | Covers |
|---|---|
| `account_number` | Financial, government, medical, and customer ID or account numbers |
| `private_address` | Street addresses, apartment or unit numbers, personal postal coordinates |
| `private_date` | Dates of birth and other person-linked dates |
| `private_email` | Personal email addresses |
| `private_person` | Private individual names |
| `private_phone` | Personal phone and fax numbers |
| `private_url` | Personal profiles, private links, and user-identifying URLs |
| `secret` | API keys, access tokens, passwords, private keys, and credentials |

### Broad GDPR (`policy="broad_gdpr"`, adds 6 classes — 14 total)

Adds broader contextual and organizational entities for compliance workflows. Overlapping predictions always prioritize private spans from the strict policy.

| Label | Covers |
|---|---|
| `organization` | Companies, hospitals, universities, and agencies |
| `location` | Cities, regions, countries, and facilities |
| `quasi_id` | Indirect identifiers such as demographic, vehicle, or case attributes |
| `role_title` | Job titles, professions, and institutional roles |
| `public_person` | Public figures, historical individuals, and authors |
| `public_date` | General or non-private dates and timestamps |

### Operating Points

Pass `operating_point` to `model.predict()` or `model.redact()` to tune the precision–recall tradeoff at runtime:

| Operating Point | Behavior |
|---|---|
| `default` | Balanced precision and recall |
| `high_precision` | Stricter span entry for minimal false alarms |
| `high_recall` | Lower span entry threshold to minimize missed PII |

When using `policy="broad_gdpr"`, `broad_operating_point` accepts `broad_default` (default) or `broad_high_recall`.

---

## Benchmarks

All scores below use default unthresholded decoding with no regex rules or checksum post-filters. Because PII benchmarks define scope differently, both Blot-PII policies—**`strict_private`** (8 classes) and **`broad_gdpr`** (14 classes)—are reported side by side from the same checkpoint. Reference scores for other open-weight PII models are shown for context; bold highlights the top score in each row.

![Blot-PII Benchmark Comparison](assets/benchmarks.png)

| Benchmark | Metric | **Blot-PII Strict** | **Blot-PII Broad** | OpenAI Privacy Filter | OpenMed | Fastino GLiNER2 | NVIDIA GLiNER-PII | Perplexity PII-Tracer |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **PIIMB** | Avg F2 ↑ | 68.9% | **84.2%** | 66.2% | 83.6% | 80.0% | 79.9% | – |
| **PII-Zero** | False-Alarm Rate ↓ | **45.0%** | 84.2% | 77.6% | 98.1% | 94.2% | 96.1% | 92.0% |
| **ScienceSoft PIIBench** | Avg F1 ↑ | 49.7% | **79.1%** | 51.1% | 68.9% | – | 75.3% | – |
| **RedactionBench** | R-Score ↑ | **61.0%** | 40.7% | 53.3% | 38.1% | 44.5% | 33.9% | 60.1% |
| **ai4privacy-300k** | Token F1 ↑ | 90.2% | – | **96.0%** | – | – | – | – |
| **CredData** | Span F1 ↑ | 38.3% | – | **52.9%** | – | – | – | – |

*OpenMed reports `v2` on PIIMB and PII-Zero, `Small` on ScienceSoft PIIBench, and `Large` on RedactionBench. ScienceSoft PIIBench shows raw all-class scores (OpenAI Privacy Filter evaluated locally on the same harness; restricting predictions to PIIBench's 5 target classes yields 86.7% for Blot-PII Broad and 77.7% for ScienceSoft's 5-class encoder). RedactionBench compares dedicated open-weight PII models (multi-step frontier LLM agents reach up to 83.2%).*

### Evaluation Notes

- **Choosing a policy:** In production, each pipeline runs one policy. `strict_private` targets personal identifiers and secrets while preserving public context (`PII-Zero`, `RedactionBench`). `broad_gdpr` adds organizations, locations, job titles, and public figures for broader anonymization schemas (`PIIMB`, `ScienceSoft PIIBench`).
- **Operating points:** Switching `broad_gdpr` to `broad_high_recall` reaches 85.3% Avg F2 on PIIMB; switching `strict_private` to `high_precision` lowers PII-Zero false alarms to 33.0% (32.6% at a 0.5 confidence threshold).
- **Known trade-offs:** Recall is lower on unprefixed codebase secrets (CredData 38.3% span F1) and raw terminal logs or code segments in RedactionBench, where dedicated secret scanners or general-purpose LLMs are better suited. On zero-shot `ai4privacy-300k`, Blot-PII scores 90.2% token F1 (81.7% span F1).
- **Data hygiene:** `RedactionBench`, `ai4privacy-300k`, `CredData`, `PII-Scope`, `SPY`, `PIIBench-ZH`, and `Kaggle Educational PII` are out-of-distribution. `PIIMB` and `ScienceSoft PIIBench` include subsets from dataset families with separate training splits (Blot-PII Broad averages 73.3% raw / 82.7% 5-class on PIIBench's 3 out-of-distribution NER subsets, and 92.2%–92.4% F2 on PIIMB's zero-shot `ai4privacy` tasks). Training also includes independently generated synthetic public-entity decoys and API traces. All evaluation sets were audited for zero exact or document-level near-duplicate overlap with training data.

<details>
<summary>Additional benchmarks</summary>

| Benchmark | Metric | Blot-PII | Notes |
|---|---|---:|---|
| **PII-Scope** *(8,030 docs)* | Strict Span F1 ↑ | 85.5% | Same-harness reference: OpenAI Privacy Filter 74.6% |
| **PIIBench-ZH** *(8,000 ZH docs)* | Exact Span F1 ↑ | 94.5% | Strict policy (99.3% Char F1; 4 Chinese ID types grouped as `account_number`) |
| **SPY** *(8,688 legal & medical docs)* | Exact Span F1 ↑ | 55.3% | Strict 7-class (63.8% when merging `NAME` and `USERNAME`; Faker `seed=42`) |
| **Kaggle Educational PII** *(6,807 essays)* | Token F5 ↑ | 88.8% | Zero-shot (67.3% F1); fine-tuned Kaggle DeBERTa ensembles reach ~95–97% F5 |
| **PII-TRACE** *(500 EN conversations)* | Char F1 ↑ | 89.8% | Public HF subset; not directly comparable to Perplexity's private multilingual test split |
| **Nemotron-PII Test** *(5,000 docs)* | Strict Span F1 ↑ | 95.1% | Held-out in-domain test split |

</details>

---

## Model Details

| Detail | Specification |
|---|---|
| **Base model** | [`perplexity-ai/pplx-embed-v1-0.6b`](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b) (MIT) |
| **Architecture** | 28-layer bidirectional Qwen3 encoder with character-morphology adapter and dual BIOES CRF heads |
| **Parameters** | 598M |
| **Context length** | 32,768 tokens (automatic sliding-window stitching for longer texts) |
| **Languages** | English, Chinese, Korean, Japanese, Arabic, Russian, German, French, Spanish, Italian, Dutch (plus broader multilingual coverage) |
| **Output tags** | 33 strict BIOES tags (8 classes + `O`) and 25 broad BIOES tags (6 classes + `O`) |
| **License** | Apache 2.0 |

At inference time, Blot-PII encodes the entire input in a single bidirectional pass, decodes coherent entity spans using a constrained BIOES Viterbi decoder, refines subtoken character offsets (trimming attached punctuation, quotes, and markup), and returns temperature- and Platt-calibrated confidence scores.

---

## Training Details

| Detail | Value |
|---|---|
| **Base model** | [`perplexity-ai/pplx-embed-v1-0.6b`](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b) |
| **Total training corpus** | 515,702 audited documents (~156M+ training tokens) |
| **Public open corpora** | 391,422 documents (17 permissive-license PII, clinical, legal, code, and NER datasets) |
| **Programmatic synthetic & hard negatives** | 115,949 documents (public-entity decoys, obfuscated formats, API traces, URLs, long-context disambiguation) |
| **Verified gold annotations** | 8,331 dual-policy and strict-PII documents (web prose, Enron emails, Wikipedia hard negatives, dialogues, and prompt-injection text) |
| **Training schedule** | 3-stage BF16 full fine-tune: 4,096-token context (3,000 steps) → 16,384-token context (2,400 steps) → 16,384-token polish (1,200 steps), EMA weights, 5-fold out-of-fold Viterbi & Platt calibration |
| **Hardware** | 1× NVIDIA H100 80GB |
| **Leakage audit** | Verified 0 exact or document-level near-duplicate overlap against all held-out and public evaluation sets |

### Training Data Sources

The 391,422 public training documents come from training splits of commercially permissive open datasets:

- **Multilingual & general PII:** [`nvidia/Nemotron-PII`](https://huggingface.co/datasets/nvidia/Nemotron-PII), [`nvidia/Nemotron-PII-Japan`](https://huggingface.co/datasets/nvidia/Nemotron-PII-Japan), [`gretelai/gretel-pii-masking-en-v1`](https://huggingface.co/datasets/gretelai/gretel-pii-masking-en-v1), [`DataikuNLP/kiji-pii-training-data`](https://huggingface.co/datasets/DataikuNLP/kiji-pii-training-data), [`Wismut/nym-pii-multilingual-data`](https://huggingface.co/datasets/Wismut/nym-pii-multilingual-data), [`CheezOne/pii-synthetic-chinese-japanese-korean-english`](https://huggingface.co/datasets/CheezOne/pii-synthetic-chinese-japanese-korean-english), [`mabahboh/sitr-arabic-pii`](https://huggingface.co/datasets/mabahboh/sitr-arabic-pii), [`yusuf-said/turkish-privacy-filter-dataset`](https://huggingface.co/datasets/yusuf-said/turkish-privacy-filter-dataset)
- **Clinical, legal & code:** [`bigbio/meddocan`](https://huggingface.co/datasets/bigbio/meddocan), [`masterofaudio2077/medical-pii-multilingual`](https://huggingface.co/datasets/masterofaudio2077/medical-pii-multilingual), [`LukasKunhardt/multilingual-clinical-deid-benchmark`](https://huggingface.co/datasets/LukasKunhardt/multilingual-clinical-deid-benchmark), [`ildpil/text-anonymization-benchmark`](https://huggingface.co/datasets/ildpil/text-anonymization-benchmark), [`josh-hud/code-pii`](https://huggingface.co/datasets/josh-hud/code-pii)
- **Public-entity NER (broad policy & decoy contrast):** [`EmergentMethods/AskNews-NER-v0`](https://huggingface.co/datasets/EmergentMethods/AskNews-NER-v0), DFKI Smartdata (German), [`HebArabNlpProject/ShamNER`](https://huggingface.co/datasets/HebArabNlpProject/ShamNER), [`Sayedyousef/arabic-name-pairs`](https://huggingface.co/datasets/Sayedyousef/arabic-name-pairs)

---

## Limitations & Intended Use

- **Privacy aid, not a compliance guarantee:** Automated PII detection is probabilistic and can still miss sensitive spans or flag benign text. Use Blot-PII as one layer in a defense-in-depth pipeline, evaluate on your own domain data, and keep human review in high-stakes medical, legal, financial, or regulatory workflows.
- **Source code and raw logs:** Recall on unprefixed codebase secrets and terminal logs is lower than on natural-language documents (CredData 38.3% span F1). Pair Blot-PII with dedicated pattern or entropy-based secret scanners for CI/CD and log pipelines.
- **Fixed taxonomy:** Detecting entity categories outside the 14 built-in classes requires fine-tuning.
- **Language coverage:** Performance is strongest across the 11 primary languages listed above and may vary on underrepresented scripts or regional naming conventions.

---

## Repository Structure

This repository contains the standalone Blot-PII Python package, CLI, ONNX export script, and browser/Gradio demos. Model weights (`model.safetensors` and quantized ONNX files) are hosted on [Hugging Face](https://huggingface.co/ArabicAhmed/blot-pii).

| Path | Description |
|---|---|
| `blot_pii/` | Standalone PyTorch model (`modeling_blot.py`, `configuration_blot.py`), calibrated ONNX predictor (`onnx_runtime.py`), JSONL evaluator (`evaluate.py`), fine-tuner (`finetune.py`), and `blot-pii` CLI |
| `configs/` | Model architecture config, Viterbi operating points, and portable CRF parameters |
| `demo/web/` | 100% client-side WebGPU / WASM browser demo (`index.html`, `blot_engine.js`) |
| `demo/gradio/` | Local CPU Gradio application (`app.py`) |
| `examples/` | PyTorch and ONNX CPU quickstarts plus synthetic `sample_eval.jsonl` fixture |
| `scripts/` | ONNX FP16/Q4/Q4F16 exporter (`export_onnx.py`) and benchmark chart renderer (`render_benchmark_card.py`) |
| `tests/` | Unit tests for configuration, NFC remapping, BIOES CRF decoding, evaluation, fine-tuning alignment, and CLI |
| `SECURITY.md` | Security reporting policy and privacy deployment guidance |

### Running Tests

```bash
pip install -e ".[dev,onnx]"
pytest tests/ -q
```

---

## Credits & Citation

Built on Perplexity's open-weight bidirectional encoder [`perplexity-ai/pplx-embed-v1-0.6b`](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b), and evaluated against open community benchmarks including PIIMB, PII-Zero, ScienceSoft PIIBench, RedactionBench, SPY, PIIBench-ZH, AI4Privacy, and CredData.

```bibtex
@misc{hatem2026blotpii,
  author       = {Hatem, Ahmed},
  title        = {Blot-PII: Dual-Policy Multilingual PII and Secret Detection},
  year         = {2026},
  publisher    = {Hugging Face},
  howpublished = {\url{https://huggingface.co/ArabicAhmed/blot-pii}}
}
```
