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

For CPU inference without PyTorch, jump to the [ONNX installation](#cpu-inference-and-evaluation). For Transformers, install the following dependencies.

```bash
pip install torch "transformers>=4.51"
```

### Transformers `pipeline`

```python
from transformers import pipeline

classifier = pipeline(
    task="token-classification",
    model="ArabicAhmed/blot-pii",
    revision="f137a4b56396e2d5fba610a3f790520d42168040",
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
    revision="f137a4b56396e2d5fba610a3f790520d42168040",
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

The Transformers examples load Python code from the selected Hub revision; review it before use. For deployments that prohibit remote code, install `blot-pii` and use `BlotONNXPredictor` or the local class in [examples/quickstart.py](https://github.com/ArabicAhmed/blot-pii/blob/main/examples/quickstart.py).

```bash
pip install "blot-pii[torch]"
```

### Command-Line Interface & Python Package

Use Python 3.10+. Version `1.0.2` pins the [model snapshot](https://huggingface.co/ArabicAhmed/blot-pii/tree/f137a4b56396e2d5fba610a3f790520d42168040) for the CLI and ONNX predictor. Use `--revision` to select another Hub commit or tag. A local `--model` directory works offline.

#### CPU inference and evaluation

```bash
pip install "blot-pii[onnx]"
blot-pii "Maya Chen works at Acme Corp in Paris."
blot-pii --policy broad_gdpr "Maya Chen works at Acme Corp in Paris."
```

From a local checkout (with the bundled evaluation fixture):

```bash
pip install -e ".[onnx]"
blot-pii eval examples/sample_eval.jsonl --policy strict_private
```

ONNX Runtime 1.20 or later is required for Q4. The first run fetches five files totaling about 408 MB. For private text, prefer a file or standard input so the text stays out of the command history.

```bash
blot-pii -f document.txt --operating-point high_precision
```

**Sensitive output.** Default CLI output is the redacted text. `--json` also includes original identifiers in `spans[].text`. Avoid logging or forwarding those values.

#### Fine-tuning

Install the training dependencies, including PyTorch, Transformers and PEFT. Use labeled JSONL with the same span format as [the sample](https://github.com/ArabicAhmed/blot-pii/blob/main/examples/sample_eval.jsonl). Supply separate training and validation data.

```bash
pip install "blot-pii[train]"
blot-pii train train.jsonl --val-file val.jsonl --output-dir ./blot-finetuned --epochs 3
```

Use `--freeze-backbone` or `--lora` to limit the parameters updated during training.

#### Python on CPU

Use `BlotONNXPredictor` in Python for full BIOES CRF decoding and boundary trimming on CPU without PyTorch (single text or batch):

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
pip install "onnxruntime>=1.20" numpy huggingface_hub "transformers>=4.51"
```

```python
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

model_id = "ArabicAhmed/blot-pii"
revision = "f137a4b56396e2d5fba610a3f790520d42168040"
tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
id2label = json.loads(Path(hf_hub_download(model_id, "config.json", revision=revision)).read_text(encoding="utf-8"))["id2label"]

onnx_path = hf_hub_download(model_id, "onnx/model_q4.onnx", revision=revision)
hf_hub_download(model_id, "onnx/model_q4.onnx_data", revision=revision)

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

const tokenizer = await AutoTokenizer.from_pretrained("ArabicAhmed/blot-pii", { revision: "f137a4b56396e2d5fba610a3f790520d42168040" });
const session = await ort.InferenceSession.create(
  "https://huggingface.co/ArabicAhmed/blot-pii/resolve/f137a4b56396e2d5fba610a3f790520d42168040/onnx/model_q4f16.onnx",
  {
    executionProviders: ["webgpu", "wasm"],
    externalData: [
      {
        path: "model_q4f16.onnx_data",
        data: "https://huggingface.co/ArabicAhmed/blot-pii/resolve/f137a4b56396e2d5fba610a3f790520d42168040/onnx/model_q4f16.onnx_data",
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

Local evaluations of one Blot-PII checkpoint alongside reported baselines (OpenAI Privacy Filter, OpenMed, Fastino GLiNER2, NVIDIA GLiNER-PII, and Perplexity PII-Tracer). Both policies use default decoding; PII-Zero uses a 0.5 confidence cutoff.

![Six benchmarks comparing both Blot-PII policies with five other PII models. The full scores follow in a text table.](https://raw.githubusercontent.com/ArabicAhmed/blot-pii/main/assets/benchmarks.png)

| Benchmark | Strict | Broad |
|---|---:|---:|
| [PII-Zero](https://huggingface.co/datasets/kalyan-ks/pii-zero) · instance false positives ↓ | **43.6%** | 83.7% |
| [RedactionBench](https://huggingface.co/datasets/RedactionBench/RedactionBench) · mean R-Score ↑ | **0.610** | 0.407 |
| [PIIMB English](https://huggingface.co/spaces/piimb/pii-masking-benchmark-leaderboard) · F2 ↑ | 78.7% | **88.5%** |
| [PIIMB multilingual](https://huggingface.co/spaces/piimb/pii-masking-benchmark-leaderboard) · F2 ↑ | 49.2% | **75.5%** |
| [PIIBench, ScienceSoft](https://huggingface.co/datasets/ScienceSoft/piibench) · F1, all predictions ↑ | 49.7% | **79.1%** |
| [PIIBench-ZH](https://huggingface.co/datasets/wan9yu/pii-bench-zh) · 5-class exact span F1 ↑ | **94.5%** | — |
| [ai4privacy-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k) · 8-class token F1 ↑ | **90.2%** | — |
| [PII-SCOPE](https://huggingface.co/datasets/Protegrity/pii-scope) · 8-class mapped span F1 ↑ | **85.5%** | — |

<details>
<summary>Full results and methods</summary>

These are local evaluations of the released Blot-PII checkpoint. Both policies use default decoding and no confidence cutoff except on PII-Zero. No regex or checksum filters were applied. Leaderboard positions are not claimed.

### Model comparison table

| Benchmark | Metric | Strict (default) | Broad | OpenAI Privacy Filter | OpenMed | Fastino GLiNER2 | NVIDIA GLiNER-PII | Perplexity PII-Tracer |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| [PIIMB](https://huggingface.co/spaces/piimb/pii-masking-benchmark-leaderboard) | Six-task mean F2 ↑ | 68.9% | **84.2%** | 66.2% | 83.6% | 80.0% | 79.9% | — |
| [PII-Zero](https://huggingface.co/datasets/kalyan-ks/pii-zero) | Instance FPR at 0.5 ↓ | **43.6%** | 83.7% | 77.6% | 98.1% | 94.2% | 96.1% | 92.0% |
| [PIIBench, ScienceSoft](https://huggingface.co/datasets/ScienceSoft/piibench) | Mean F1, all predictions ↑ | 49.7% | **79.1%** | 51.0% | 68.9% | — | 75.3% | — |
| [RedactionBench](https://huggingface.co/datasets/RedactionBench/RedactionBench) | Mean R-Score ↑ | **61.0%** | 40.7% | 53.3% | 38.1% | 44.5% | 33.9% | 60.1% |
| [ai4privacy-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k) | Eight-class token F1 ↑ | 90.2% | — | **96.0%** | — | — | — | — |
| [CredData](https://github.com/Samsung/CredData) | Secret-only span F1 ↑ | 38.3% | — | **52.9%** | — | — | — | — |

Bold marks the best score among models shown. A dash means no score is reported. Reference scores come from separately reported evaluations unless noted: OpenAI Privacy Filter was evaluated locally in the same harness on ScienceSoft PIIBench (51.0%, simple all-label decoder) and CredData (52.9%), while its 96.0% ai4privacy-300k score is separately reported. OpenMed uses v2 on PIIMB and PII-Zero, Small on ScienceSoft PIIBench and Large on RedactionBench.

### Additional evaluations (Strict)

| Benchmark | Scope | Result | Notes |
|---|---|---|---|
| [PII-TRACE](https://huggingface.co/datasets/perplexity-ai/PII-TRACE#evaluation) | 500 public English conversations, 9 classes | **74.9% micro / 59.1% macro** exact typed F1 | Label-agnostic character F1 is 89.8% (secondary). Public subset differs from Perplexity’s private multilingual test set. |
| [Kaggle Educational PII](https://www.kaggle.com/competitions/pii-detection-removal-from-educational-data) | 6,807 public training essays, zero-shot | **88.6%** seven-class token F5 | Merging student names and usernames gives 88.8% six-class F5 (token F1: 67.3%). Hidden test requires a separate late submission. |
| [PII-SCOPE](https://huggingface.co/datasets/Protegrity/pii-scope) | 8,030 documents, 71,456 gold spans (8-class mapping) | **85.5%** mapped span F1 | OpenAI Privacy Filter scored 74.6% in the same evaluation. Source lists 114,887 spans across 69 types; full-taxonomy scoring requires separate protocol confirmation. |
| [ai4privacy-300k](https://huggingface.co/datasets/ai4privacy/pii-masking-300k) | 47,728 validation documents, 8 mapped classes | **90.2%** token F1 | Coalesced span F1 is 81.7% (zero-shot). OpenAI Privacy Filter’s 96.0% is separately reported. |
| [PIIBench-ZH](https://huggingface.co/datasets/wan9yu/pii-bench-zh) | 8,000 Chinese documents (8 classes mapped to 5) | **94.5%** exact span F1 | Formal split: 96.8% (5,000 rows); chat split: 89.8% (3,000 rows). ID numbers, bank cards, passports and plates map to `account_number`. |
| [SPY](https://huggingface.co/datasets/mks-logic/SPY) | 8,688 legal and medical documents, Faker seed 42 | **55.3%** seven-class exact span F1 | Merging names and usernames gives 63.8%. |
| [Nemotron-PII](https://huggingface.co/datasets/nvidia/Nemotron-PII) | 5,000 held-out, in-domain documents (8-class mapping) | **95.1%** mapped span F1 | Same dataset family as training (held-out split). Keep separate from PIIMB sentence-level F2. |
| [CredData](https://github.com/Samsung/CredData) | Local 2,000-document subset | **38.3%** secret-only exact span F1 | OpenAI Privacy Filter scored 52.9% on the same subset. Separate from Samsung’s scanner benchmark corpus. |

### Evaluation settings, label mappings and training overlap

- **PIIMB.** The leaderboard ranks English (4 tasks) and multilingual (2 tasks) separately. Our six-task mean is 68.9% for Strict and 84.2% for Broad (78.7% / 88.5% English; 49.2% / 75.5% multilingual). With high recall on both heads (`high_recall` + `broad_high_recall`), Broad reaches 85.3% six-task mean F2 (89.6% English, 76.5% multilingual).
- **PII-Zero.** Measures false alarms only on 5,082 documents containing 31,519 planted decoys and no genuine PII. At the 0.5 confidence cutoff, Strict flags 43.6% of documents (2,216/5,082) and 12.2% of planted decoys (3,833/31,519); Broad flags 83.7% of documents. Without a cutoff, Strict flags 45.0% and Broad flags 84.2%. With `high_precision`, Strict flags 32.6% at 0.5 and 33.0% without a cutoff.
- **PIIBench, ScienceSoft.** Evaluated across all 3,500 published rows (7 datasets) with all predicted labels retained. A separate five-class diagnostic yields 86.7% F1 for Broad (compared with 77.7% for ScienceSoft’s five-class encoder); filtering changes predictions, so the main tables report all-label F1.
- **RedactionBench.** Scored with the official `score.py` on all 200 documents with zero invalid outputs and no confidence cutoff (Strict 0.610, Broad 0.407). The comparison table covers dedicated open-weight PII models; multi-step language model agents have scored up to 83.2%. Blot-PII missed more secrets in terminal logs and code than in prose.
- **Training overlap.** PIIMB and ScienceSoft PIIBench include dataset families also used for training, with separate splits. On PIIBench’s three out-of-distribution NER subsets, Broad averaged 73.3% F1 across all labels and 82.7% with five labels. On PIIMB’s unseen ai4privacy tasks, Broad scored 92.2–92.4% F2. RedactionBench, ai4privacy-300k, CredData, PII-SCOPE, SPY, PIIBench-ZH and Kaggle Educational PII were outside the training distribution. The training set includes independently generated public-entity decoys and API traces. The overlap audit found no exact matches or document-level near-duplicates between training and evaluation sets.

</details>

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

Run from the checkout root. The test suite imports the PyTorch configuration and model classes as well as the ONNX runtime.

```bash
pip install -e ".[dev,torch,onnx]"
python -m pytest tests/ -q
```

---

## Credits

Blot-PII was made by Ahmed Hatem.

Built on Perplexity's open-weight bidirectional encoder [`perplexity-ai/pplx-embed-v1-0.6b`](https://huggingface.co/perplexity-ai/pplx-embed-v1-0.6b), and evaluated against open community benchmarks including PIIMB, PII-Zero, ScienceSoft PIIBench, RedactionBench, SPY, PIIBench-ZH, AI4Privacy, and CredData.
