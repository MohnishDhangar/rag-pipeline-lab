"""Offline regression coverage for the branch reconciliation."""
import json
from types import SimpleNamespace

import pytest

from rag_lab.core.pipeline import EvidenceAwarePipeline, check_support
from rag_lab.evaluation import benchmark as legacy


def test_provider_aware_support_uses_structured_transport(monkeypatch):
    class Verifier:
        calls = 0

        def generate_structured(self, items, instructions, schema):
            self.calls += 1
            assert set(schema.model_fields) == {"supported", "reason"}
            assert json.loads(items[0]["content"])["evidence"] == ["evidence"]
            return '{"supported": true, "reason": "fixture"}', {
                "input_tokens": 10, "output_tokens": 5, "total_tokens": 15
            }

    transport = Verifier()
    monkeypatch.setattr("rag_lab.core.pipeline.build_transport", lambda: transport)
    result = check_support("q", "answer", ["evidence"])
    assert result["supported"] is True
    assert result["gpt_requests"] == 1
    strategy = SimpleNamespace(llm=SimpleNamespace(_transport=transport))
    assert EvidenceAwarePipeline(strategy).verifier is transport


def test_legacy_judging_binds_provider_and_resumes(tmp_path, monkeypatch):
    row = dict(id="q", strategy="naive", backend="dense", question="q",
               answer="a", contexts=["evidence"], sources=[])
    generation = tmp_path / "generation.jsonl"
    generation.write_text(json.dumps(row) + "\n")
    output = tmp_path / "judgments.jsonl"
    transport = object()
    calls = []
    monkeypatch.setattr(legacy, "build_transport", lambda provider, model: transport)
    def evaluate(item, supplied):
        assert supplied is transport
        calls.append(item["id"])
        return {"judge_version": legacy.RUBRIC_VERSION, "answer_correctness": 1.0}
    monkeypatch.setattr(legacy, "evaluate_row", evaluate)
    kwargs = dict(judge_provider="groq", judge_model="fixture")
    assert legacy.benchmark(generation, output, "judge", **kwargs) == 1
    assert legacy.benchmark(generation, output, "judge", **kwargs) == 0
    assert calls == ["q"]
    assert json.loads(output.read_text())["judge_inference"]["provider"] == "groq"
    with pytest.raises(ValueError, match="configuration mismatch"):
        legacy.benchmark(generation, output, "judge", judge_provider="gemini", judge_model="fixture")
