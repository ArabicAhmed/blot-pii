# Security Policy

## Reporting a Vulnerability

If you discover a security issue in Blot-PII's code, ONNX/WebGPU inference runtime, or packaging, please report it privately via [GitHub Security Advisories](https://github.com/ArabicAhmed/blot-pii/security/advisories/new) rather than opening a public issue.

## Scope & Privacy Expectations

- **Probabilistic detection:** Automated PII detection models can produce false negatives (missed sensitive spans) and false positives (over-redacted benign text). Model mispredictions on specific inputs are expected limitations rather than software vulnerabilities, though bug reports with synthetic reproduction cases are welcome.
- **Defense in depth:** Do not rely on Blot-PII alone as a compliance, anonymization, or regulatory guarantee. Evaluate it on your target domain and combine it with deterministic validators, secret scanners (for source code and CI logs), and human review in high-stakes workflows.
- **Local execution:** Blot-PII runs entirely on-device (PyTorch, ONNX Runtime, or WebGPU/WASM). No input text is transmitted to external servers by this library or its browser demo.
