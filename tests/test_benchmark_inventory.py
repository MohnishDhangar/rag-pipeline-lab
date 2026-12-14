import json

import pytest

from rag_lab.evaluation.batch_judge import judge_identity
from rag_lab.evaluation.benchmark_inventory import inventory, main
from rag_lab.evaluation.experiment import bind, digest
from rag_lab.evaluation.identity import RUBRIC_VERSION, row_fingerprint


@pytest.fixture
def historical(tmp_path):
    directory = tmp_path / 'historical'
    directory.mkdir()
    dataset = tmp_path / 'dataset.json'
    question = {'id': 'q1', 'question': 'What was measured?', 'ground_truth': 'A value.',
                'source_documents': ['fixture']}
    data = {'questions': [question]}
    dataset.write_text(json.dumps(data))
    identity = judge_identity(4096)
    generation = directory / 'generation.jsonl'
    config = {'strategies': ['naive'], 'backends': ['dense', 'colbert'], 'question_ids': ['q1'],
              'model': 'generator', 'inference': {'model': 'generator'}, 'batch_judge': identity}
    manifest = {'config': config, 'dataset_sha256': digest(data), 'code_sha256': digest('fixture source')}
    experiment = bind(generation, {**manifest, 'experiment_id': digest(manifest)})
    row = {**question, 'experiment_id': experiment, 'model': 'generator', 'inference': config['inference'],
           'strategy': 'naive', 'backend': 'dense', 'generation_status': 'answered',
           'answer': 'A value.', 'contexts': ['A value was measured.'], 'sources': [{'id': 'fixture:1'}]}
    generation.write_text(json.dumps(row) + '\n')
    generation.with_suffix('.jsonl.batch-submissions.json').write_text('{}')
    generation.with_suffix('.jsonl.spend.json').write_text(json.dumps({
        'schema': 'benchmark-estimates-v1', 'charges': {'fixture': 100},
    }))
    score_path = directory / 'judgments.jsonl'
    sidecar = {'schema': 'batch-judge-v1', 'experiment_id': experiment, 'rubric': RUBRIC_VERSION,
               'inference': identity}
    score_path.with_suffix('.jsonl.manifest.json').write_text(json.dumps(sidecar))
    score = {'strategy': 'naive', 'backend': 'dense', 'id': 'q1', 'input_fingerprint': row_fingerprint(row),
             'judge_inference': identity, 'judge_version': RUBRIC_VERSION, 'judge_provider': identity['provider'],
             'model': identity['model'], 'faithfulness': 1, 'answer_correctness': 1, 'answer_relevance': 1,
             'citation_support': 1, 'reason': 'supported'}
    score_path.write_text(json.dumps(score) + '\n')
    return directory, dataset, row, score


def test_inventory_seals_without_modifying_inputs(historical, tmp_path):
    directory, dataset, row, _ = historical
    before = {path.name: path.read_bytes() for path in directory.iterdir()}
    output = tmp_path / 'sealed.json'
    args = ['--directory', str(directory), '--dataset', str(dataset), '--output', str(output)]
    main(args)
    result = json.loads(output.read_text())
    assert result['inventory_sha256'] == digest({k: v for k, v in result.items() if k != 'inventory_sha256'})
    assert result['rows'][0]['fingerprint'] == row_fingerprint(row)
    assert (result['expected'], result['generated'], result['judged']) == (2, 1, 1)
    assert result['missing_generation_keys'] == [['naive', 'colbert', 'q1']]
    assert result['actual_settled_micro_usd'] is None
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 1
    assert json.loads(output.read_text()) == result
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == before


@pytest.mark.parametrize(('change', 'message'), [
    ('score_bool', 'Malformed historical judgment'), ('score_stale', 'Invalid or duplicate existing score'),
    ('score_duplicate', 'Duplicate historical judgment'), ('row_duplicate', 'Duplicate or foreign generation'),
    ('row_foreign', 'Duplicate or foreign generation'), ('row_reference', 'Malformed or mismatched generation'),
])
def test_inventory_rejects_unlinked_or_malformed_rows(historical, change, message):
    directory, dataset, row, score = historical
    path = directory / 'generation.jsonl' if change.startswith('row') else directory / 'judgments.jsonl'
    if change == 'score_bool':
        path.write_text(json.dumps({**score, 'faithfulness': True}) + '\n')
    elif change == 'score_stale':
        path.write_text(json.dumps({**score, 'input_fingerprint': 'stale'}) + '\n')
    elif change == 'score_duplicate':
        (directory / 'other-judgments.jsonl').write_bytes(path.read_bytes())
        (directory / 'other-judgments.jsonl.manifest.json').write_bytes(
            path.with_suffix('.jsonl.manifest.json').read_bytes())
    elif change == 'row_duplicate':
        path.write_text(path.read_text() * 2)
    elif change == 'row_foreign':
        path.write_text(json.dumps({**row, 'experiment_id': 'foreign'}) + '\n')
    else:
        path.write_text(json.dumps({**row, 'ground_truth': 'Unfrozen label.'}) + '\n')
    with pytest.raises(ValueError, match=message):
        inventory(directory, dataset)


@pytest.mark.parametrize('prefix', ['"id":"overwritten",', '"metadata":NaN,'])
def test_inventory_rejects_nonstandard_json_even_if_linkage_matches(historical, prefix):
    directory, dataset, _, score = historical
    (directory / 'judgments.jsonl').write_text('{' + prefix + json.dumps(score)[1:] + '\n')
    with pytest.raises(ValueError, match='Malformed JSONL'):
        inventory(directory, dataset)
