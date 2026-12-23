"""Offline regression checks for release-specific download and compatibility behavior."""
from pathlib import Path
from unittest.mock import patch
import json

import pytest

from blot_pii.cli import build_parser
from blot_pii.onnx_runtime import BlotONNXPredictor
from blot_pii.release import MODEL_ID, MODEL_REVISION, checkpoint_revision


def test_default_revision_is_scoped():
    assert checkpoint_revision(MODEL_ID, None) == MODEL_REVISION
    assert checkpoint_revision(MODEL_ID, "my-tag") == "my-tag"
    assert checkpoint_revision("org/custom", None) is None
    for argv in (["redact", "hello"], ["eval", "data.jsonl"],
                 ["train", "data.jsonl", "--output-dir", "out"]):
        assert build_parser().parse_args(argv + ["--revision", "abc"]).revision == "abc"


@pytest.mark.parametrize("revision", [None, "experiment"])
def test_onnx_requests_only_one_snapshot(revision):
    class StopAfterRequest(Exception):
        pass

    with patch("huggingface_hub.snapshot_download", side_effect=StopAfterRequest) as snapshot:
        with pytest.raises(StopAfterRequest):
            BlotONNXPredictor(MODEL_ID, variant="q4", revision=revision, local_files_only=True)
    assert snapshot.call_count == 1
    options = snapshot.call_args.kwargs
    assert options["revision"] == (revision or MODEL_REVISION)
    assert options["local_files_only"] is True
    assert set(options["allow_patterns"]) == {
        "onnx/model_q4.onnx", "onnx/model_q4.onnx_data",
        "tokenizer.json", "crf_params.json", "viterbi_calibration.json",
    }


def test_remote_revision_propagates_to_tokenizer_and_calibration(tmp_path):
    from types import SimpleNamespace
    from transformers import AutoTokenizer, PreTrainedModel
    from blot_pii.modeling_blot import BlotPIIForTokenClassification as Blot

    commit = "b" * 40
    cfg = tmp_path / "snapshots" / commit / "config.json"
    cal = tmp_path / "viterbi_calibration.json"
    cal.write_text(json.dumps({"operating_points": {"default": {"tau_prob": 2}}}))
    stub = Blot.__new__(Blot)
    stub.config = SimpleNamespace(_name_or_path=MODEL_ID)
    stub._tokenizer_cache = stub._calibration_cache = None
    with (patch("transformers.utils.hub.cached_file", return_value=str(cfg)) as metadata,
          patch.object(PreTrainedModel, "from_pretrained", return_value=stub) as weights,
          patch.object(AutoTokenizer, "from_pretrained", return_value=object()) as tokenizer,
          patch("huggingface_hub.hf_hub_download", return_value=str(cal)) as calibration):
        model = Blot.from_pretrained(MODEL_ID, revision="pilot", local_files_only=True)
        model._resolve_tokenizer(None)
        assert model._resolve_operating_point("default")["tau_prob"] == 2
    assert metadata.call_args.kwargs["revision"] == "pilot"
    for request in (weights, tokenizer, calibration):
        assert request.call_args.kwargs["revision"] == commit
        assert request.call_args.kwargs["local_files_only"] is True


def test_release_config_compatibility():
    project = Path(__file__).resolve().parents[1]
    manifest = (project / "pyproject.toml").read_text(encoding="utf8")
    for extra, minimum in (("onnx", "1.20.0"), ("demo", "1.20.0"), ("export", "1.22.0")):
        requirements = manifest.split(f"\n{extra} = [", 1)[1].split("]", 1)[0]
        assert f'"onnxruntime>={minimum}"' in requirements
    for rel_path in ("README.md", "demo/web/index.html", "demo/gradio/app.py"):
        doc = (project / rel_path).read_text(encoding="utf8")
        assert all(score in doc for score in ("43.6%", "83.7%", "45.0%", "84.2%"))
    assert (project / "assets/benchmarks.png").read_bytes() == (
        project / "demo/web/assets/benchmarks.png"
    ).read_bytes()
