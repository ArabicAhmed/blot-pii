---
title: Blot-PII
emoji: ✒️
colorFrom: gray
colorTo: gray
sdk: gradio
sdk_version: 5.49.1
python_version: '3.12'
app_file: app.py
pinned: true
license: apache-2.0
short_description: Multilingual PII & secret redaction with dual policies
models:
  - ArabicAhmed/blot-pii
tags:
  - pii
  - privacy
  - redaction
  - secret-detection
  - onnx
  - webgpu
thumbnail: https://huggingface.co/spaces/ArabicAhmed/blot-pii/resolve/main/assets/social_card.png
---

# Blot-PII Interactive Demo

Interactive demo for **[ArabicAhmed/blot-pii](https://huggingface.co/ArabicAhmed/blot-pii)**, running locally on CPU via its 4-bit ONNX checkpoint (`onnx/model_q4.onnx`) with full BIOES CRF decoding and character-level boundary trimming.
