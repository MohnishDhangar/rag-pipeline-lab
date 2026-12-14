from dataclasses import fields, replace

from pydantic import BaseModel, ConfigDict, ValidationError
import pytest

from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.judge_cache import JudgeCache, JudgeContract


class FixtureAssessment(BaseModel):
    model_config = ConfigDict(extra='forbid')
    supported: bool


def _contract(revision='002'):
    return JudgeContract(
        generation_sha256=digest('generation'), evidence_view_sha256=digest('evidence'),
        reference_version='v0.1', reference_sha256=digest('references'), rubric='candidate-v2',
        prompt_sha256=digest('prompt'), output_schema_sha256=digest(FixtureAssessment.model_json_schema()),
        provider='example', model='judge', model_revision=revision, tier='standard', location='global',
        reasoning_sha256=digest('MEDIUM'), request_sha256=digest({'temperature': None, 'max_output': 3072}))


def _save(cache, contract, **changes):
    options = {'response_model': FixtureAssessment, 'response': {'supported': True}, 'scores': {'support': 1},
               'usage': {'output_tokens': 12}, 'request_id': 'response-one', 'observed_revision': '002', **changes}
    return cache.archive(contract, **options)


def test_every_contract_field_binds_reuse_and_records_survive_reopen(tmp_path):
    path = tmp_path / 'judge.sqlite'
    cache, contract = JudgeCache(path), _contract()
    assert _save(cache, contract) == _save(cache, contract) == contract.key
    reopened = JudgeCache(path)
    record = reopened.get(contract)
    assert record['response'] == {'supported': True}
    assert record['usage'] == {'output_tokens': 12}
    assert record['scores'] == {'support': 1}
    assert record['request_id'] == 'response-one'
    for field in fields(contract):
        value = digest('different') if field.name.endswith('_sha256') else 'different'
        assert reopened.get(replace(contract, **{field.name: value})) is None
    with pytest.raises(ValueError, match='Conflicting'):
        _save(reopened, contract, request_id='conflict')
    assert reopened.get(contract) == record


def test_rejects_bad_output_or_revision_and_archives_unknown_revision_without_reuse(tmp_path):
    cache, contract = JudgeCache(tmp_path / 'judge.sqlite'), _contract()
    with pytest.raises(ValidationError):
        _save(cache, contract, response={'supported': 'true'})
    with pytest.raises(ValueError, match='revision differs'):
        _save(cache, contract, observed_revision='003')
    with pytest.raises(ValueError, match='schema differs'):
        _save(cache, replace(contract, output_schema_sha256=digest('different')))
    assert cache.get(contract) is None
    alias = _contract(None)
    first = _save(cache, alias, observed_revision=None)
    assert first != _save(cache, alias, observed_revision=None, request_id='response-two')
    assert cache.get(alias) is None
