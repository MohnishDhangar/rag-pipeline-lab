"""Seal a read-only inventory of a historical RC2 benchmark directory."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .batch_judge import FINAL_STATES, generation_rows, load_prepared, prior_scores
from .experiment import digest, file_digest
from .identity import RUBRIC_VERSION, row_fingerprint
from .jsonl_io import read_jsonl
from .judge import JudgeScores
from .provider_judge import eligible


def _hashes(directory):
    return {str(path.relative_to(directory)): file_digest(path)
            for path in sorted(directory.rglob('*'))
            if path.is_file() and not path.name.endswith('.lock')
            and '__pycache__' not in path.relative_to(directory).parts}


def inventory(directory, dataset_path):
    directory = Path(directory)
    hashes = _hashes(directory)
    generation = directory / 'generation.jsonl'
    manifest = json.loads(generation.with_suffix('.jsonl.manifest.json').read_text())
    experiment, rows = generation_rows(generation)
    config = manifest['config']
    dataset = json.loads(Path(dataset_path).read_text())
    if digest(dataset) != manifest['dataset_sha256']:
        raise ValueError('Historical dataset does not match the frozen manifest')
    questions = {question['id']: question for question in dataset['questions']}
    axes = [config[name] for name in ('strategies', 'backends', 'question_ids')]
    if (len(questions) != len(dataset['questions']) or set(axes[2]) - questions.keys()
            or any(not axis or len(set(axis)) != len(axis) for axis in axes)):
        raise ValueError('Duplicate or missing identities in the frozen benchmark matrix')
    suffix = '+graph' if config.get('graph_path') else ''
    expected = {(strategy, backend + suffix, qid) for strategy in axes[0]
                for backend in axes[1] for qid in axes[2]}

    fingerprints, outcomes = {}, Counter()
    for key, row in rows.items():
        question = questions[key[2]]
        status = row.get('generation_status')
        if (status not in ('answered', 'abstained', 'failed')
                or any(row.get(field) != question.get(field)
                       for field in ('question', 'ground_truth', 'source_documents'))
                or row.get('model') != config['model'] or row.get('inference') != config['inference']
                or not isinstance(row.get('answer'), str)
                or not isinstance(row.get('contexts'), list)
                or not all(isinstance(context, str) for context in row['contexts'])
                or not isinstance(row.get('sources'), list)
                or not all(isinstance(source, dict) for source in row['sources'])
                or eligible(row) != (status == 'answered')):
            raise ValueError(f'Malformed or mismatched generation for {key}')
        outcomes[status] += 1
        fingerprints[key] = row_fingerprint(row)

    accepted, tiers, contracts = {}, Counter(), {}
    score_paths = set(directory.glob('*judgments*.jsonl'))
    for sidecar in directory.glob('*judgments*.jsonl.manifest.json'):
        if sidecar.with_suffix('').with_suffix('') not in score_paths:
            raise ValueError(f'Missing score file for {sidecar.name}')
    for path in sorted(score_paths):
        identity = json.loads(path.with_suffix('.jsonl.manifest.json').read_text())['inference']
        if identity.get('provider') != 'gemini_cloud' or identity.get('model') != 'gemini-4-hydrogen':
            raise ValueError(f'Unexpected historical inference identity for {path.name}')
        if identity['tier'] == 'batch' and identity != config['batch_judge']:
            raise ValueError(f'Batch identity differs from the generation manifest for {path.name}')
        _, _, scores = prior_scores(path, experiment, identity, rows)
        if accepted.keys() & scores.keys():
            raise ValueError(f'Duplicate historical judgment across score files at {path.name}')
        for key, score in scores.items():
            values = {field: score.get(field) for field in JudgeScores.model_fields}
            metrics = [value for field, value in values.items() if field != 'reason']
            if (any(type(value) not in (int, float) or not 0 <= value <= 1 for value in metrics)
                    or not isinstance(values['reason'], str) or not values['reason'].strip()
                    or score.get('model') != identity['model'] or score.get('judge_provider') != identity['provider']):
                raise ValueError(f'Malformed historical judgment for {key}')
        accepted.update(dict.fromkeys(scores, path.name))
        tiers[identity['tier']] += len(scores)
        contracts[path.name] = {'rows': len(scores), 'inference_sha256': digest(identity)}

    def checkpoint(suffix):
        return generation.with_name(generation.name + suffix)

    events = read_jsonl(checkpoint('.events.jsonl'))
    for event in events:
        key = tuple(event.get(field) for field in ('strategy', 'backend', 'id'))
        if event.get('experiment_id') != experiment or key not in expected or event.get('status') != 'interrupted':
            raise ValueError(f'Unexpected generation event for {key}')

    jobs, seen_jobs = [], set()
    for path in sorted(directory.glob('*/job.json')):
        job = json.loads(path.read_text())
        prepared = load_prepared(path.parent)
        batch_id = job['batch_id']
        if (prepared['batch_id'] != batch_id or prepared['experiment_id'] != experiment
                or prepared['inference'] != config['batch_judge'] or batch_id in seen_jobs):
            raise ValueError(f'Mismatched or duplicate Batch checkpoint for {path.parent.name}')
        for request in prepared['requests'].values():
            if (fingerprints.get(tuple(request['key'])) != request['input_fingerprint']
                    or digest(request['request']) != request['request_sha256']):
                raise ValueError(f'Mismatched Batch request for {path.parent.name}')
        seen_jobs.add(batch_id)
        jobs.append({'batch_id': batch_id, 'directory': path.parent.name, 'state': job['state'],
                     'requests': len(prepared['requests']), 'ledger_key': job['reservation']})
    if set(directory.glob('*/prepared.json')) != {path.parent / 'prepared.json' for path in directory.glob('*/job.json')}:
        raise ValueError('Prepared directories and local Batch job records do not correspond')

    active = json.loads(checkpoint('.batch-submissions.json').read_text())
    ledger = json.loads(checkpoint('.spend.json').read_text())
    charges = ledger['charges']
    if (ledger['schema'] != 'benchmark-estimates-v1' or not isinstance(charges, dict)
            or any(type(cost) is not int or cost < 0 for cost in charges.values())):
        raise ValueError('Invalid historical estimated-spend ledger')
    if hashes != _hashes(directory):
        raise ValueError('Benchmark artifacts changed during inventory')

    unjudged = [key for key in sorted(rows) if eligible(rows[key]) and key not in accepted]
    result = {
        'schema': 'historical-benchmark-inventory-v1', 'experiment_id': experiment,
        'dataset_sha256': manifest['dataset_sha256'], 'historical_code_sha256': manifest['code_sha256'],
        'rubric': RUBRIC_VERSION, 'expected': len(expected), 'generated': len(rows),
        'outcomes': dict(outcomes), 'interrupted_attempts': dict(Counter(event['error_code'] for event in events)),
        'judged': len(accepted), 'unjudged': len(unjudged), 'tiers': dict(tiers), 'contracts': contracts,
        'unique_fingerprints': len(set(fingerprints.values())), 'missing_generation_keys': sorted(expected - rows.keys()),
        'unjudged_keys': unjudged,
        'rows': [{'key': key, 'fingerprint': fingerprints[key], 'judgment_file': accepted.get(key)}
                 for key in sorted(rows)],
        'artifact_sha256': hashes,
        'batch_jobs': jobs, 'batch_states': dict(Counter(job['state'] for job in jobs)),
        'nonterminal_batch_jobs': [job['batch_id'] for job in jobs if job['state'] not in FINAL_STATES],
        'active_batch_rows': len(active),
        'legacy_estimated_or_reserved_micro_usd': sum(charges.values()), 'legacy_ledger_entries': len(charges),
        'actual_settled_micro_usd': None, 'outstanding_liabilities_micro_usd': None,
    }
    return {**result, 'inventory_sha256': digest(result)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.resolve().is_relative_to(args.directory.resolve()):
        parser.error('Inventory output must be outside the historical snapshot directory')
    try:
        result = inventory(args.directory, args.dataset)
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=args.output.parent) as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write('\n')
            handle.flush()
            os.fsync(handle.fileno())
            os.link(handle.name, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f'Inventory failed: {exc}\n')
    print(f"Inventoried {result['generated']} generations and {result['judged']} judgments")


if __name__ == '__main__':
    main()
