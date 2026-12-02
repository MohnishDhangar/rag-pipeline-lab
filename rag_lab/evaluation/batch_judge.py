"""Prepare, submit, track and import a manifest-bound Gemini judge batch."""
import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from rag_lab.evaluation.batch_cloud import BatchSubmissionRejected, storage_request_payload
from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.identity import RUBRIC_VERSION
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.judge import JudgeScores, SYSTEM, judge_items, judge_scores
from rag_lab.evaluation.provider_judge import eligible, row_key
from rag_lab.evaluation.spend import BenchmarkSpend, atomic_json, estimate, output_lock, request_estimate
from rag_lab.llms.cloud import gemini_request, gemini_text, gemini_usage
from rag_lab.llms.gpt_adapter import InferenceError

MODEL = 'gemini-4-hydrogen'
DEFAULT_MAX_ROWS = 60
DEFAULT_OUTPUT_TOKENS = 4096
BATCH_SYSTEM = SYSTEM + '\nIgnore benchmark_row_id. It only identifies this evaluation record.'
FINAL_STATES = {'JOB_STATE_SUCCEEDED', 'JOB_STATE_FAILED', 'JOB_STATE_CANCELLED', 'JOB_STATE_EXPIRED',
                'JOB_STATE_PARTIALLY_SUCCEEDED'}
JOB_TIMING = ('createTime', 'startTime', 'endTime')


def generation_manifest(path):
    manifest_path = path.with_name(path.name + '.manifest.json')
    manifest = json.loads(manifest_path.read_text())
    experiment = manifest.pop('experiment_id')
    if digest(manifest) != experiment:
        raise ValueError('Generation manifest digest is invalid')
    return experiment, manifest['config']


def generation_rows(path):
    experiment, config = generation_manifest(path)
    rows = {}
    suffix = '+graph' if config.get('graph_path') else ''
    expected = {(strategy, backend + suffix, question) for strategy in config['strategies']
                for backend in config['backends'] for question in config['question_ids']}
    for row in read_jsonl(path):
        key = row_key(row)
        if row.get('experiment_id') != experiment or key[:3] in rows or key[:3] not in expected:
            raise ValueError('Duplicate or foreign generation checkpoint row')
        rows[key[:3]] = row
    return experiment, rows


def judge_identity(max_output_tokens):
    return {'provider': 'gemini_cloud', 'model': MODEL, 'tier': 'batch', 'location': 'global',
            'max_output_tokens': max_output_tokens,
            'contract_sha256': digest({'system': BATCH_SYSTEM, 'schema': JudgeScores.model_json_schema()})}


def require_cloud_parent(config, parent):
    inference = config.get('inference') or {}
    project = (inference.get('cloud') or {}).get('project')
    if inference.get('provider') != 'gemini_cloud' or not project:
        raise ValueError('Live Batch requires a Cloud project frozen in the generation manifest')
    if parent != f'projects/{project}/locations/global':
        raise ValueError('Batch Cloud project and location must match the frozen generation project and global location')


def submission_path(generation):
    return generation.with_name(generation.name + '.batch-submissions.json')


def release_rows(path, directory, requests):
    with output_lock(path):
        active = json.loads(path.read_text()) if path.exists() else {}
        for row_id in requests:
            if active.get(row_id) == str(directory):
                del active[row_id]
        atomic_json(path, active)


def prior_scores(output, experiment, identity, rows):
    sidecar = output.with_name(output.name + '.manifest.json')
    expected = {'schema': 'batch-judge-v1', 'experiment_id': experiment,
                'rubric': RUBRIC_VERSION, 'inference': identity}
    if sidecar.exists() and json.loads(sidecar.read_text()) != expected:
        raise ValueError('Judge output belongs to a different benchmark or rubric configuration')
    scores = {}
    for score in read_jsonl(output):
        key = (score['strategy'], score['backend'], score['id'])
        row = rows.get(key)
        if (not sidecar.exists() or not row or not eligible(row) or key in scores
                or row_key(row)[3] != score.get('input_fingerprint') or score.get('judge_inference') != identity
                or score.get('judge_version') != RUBRIC_VERSION):
            raise ValueError('Invalid or duplicate existing score')
        scores[key] = score
    return sidecar, expected, scores


def prepare(generation, output, directory, *, max_output_tokens=None, max_rows=DEFAULT_MAX_ROWS,
            max_estimated_usd=None):
    generation, output, directory = (Path(value).resolve() for value in (generation, output, directory))
    if generation == output or max_rows < 1 or (max_output_tokens is not None and max_output_tokens < 1):
        raise ValueError('Use a distinct score file and positive Batch row and output limits')
    experiment, rows = generation_rows(generation)
    _, config = generation_manifest(generation)
    frozen_judge = config.get('batch_judge')
    identity = judge_identity(max_output_tokens or (frozen_judge or {}).get('max_output_tokens', DEFAULT_OUTPUT_TOKENS))
    if frozen_judge and identity != frozen_judge:
        raise ValueError('Batch judge settings differ from the frozen generation manifest')
    path = directory / 'prepared.json'
    spend = BenchmarkSpend(generation, max_estimated_usd) if max_estimated_usd is not None else None
    headroom = spend.available() if spend else None
    with output_lock(path):
        if path.exists():
            record = load_prepared(directory)
            if (record['experiment_id'] != experiment or record['generation_path'] != str(generation)
                    or record['output_path'] != str(output) or record['inference'] != identity
                    or record.get('max_rows') != max_rows):
                raise ValueError('Batch directory already contains a different request snapshot')
            return record
        record = _prepare_rows(generation, output, experiment, rows, identity, max_rows, headroom)
        atomic_json(path, record)
    return record


def _prepare_rows(generation, output, experiment, rows, identity, max_rows, headroom, *, excluded_keys=()):
    _, _, scores = prior_scores(output, experiment, identity, rows)
    submissions = submission_path(generation)
    active = json.loads(submissions.read_text()) if submissions.exists() else {}
    requests = {}
    reservation = 0
    candidates = 0
    remaining = 0
    for key in sorted(rows):
        row = rows[key]
        if key in scores or key in excluded_keys or not eligible(row):
            continue
        fingerprint = row_key(row)[3]
        row_id = digest([experiment, *key, fingerprint])[:48]
        if row_id in active:
            continue
        candidates += 1
        if remaining or len(requests) >= max_rows:
            remaining += 1
            continue
        if row_id in requests:
            raise ValueError('Duplicate Batch row ID')
        items = judge_items(row)
        payload = json.loads(items[0]['content'])
        items[0]['content'] = json.dumps({**payload, 'benchmark_row_id': row_id}, ensure_ascii=False)
        request = gemini_request(items, BATCH_SYSTEM, JudgeScores.model_json_schema(), identity['max_output_tokens'])
        request['labels'] = {'rag_row': row_id}
        estimate_for_row = request_estimate(MODEL, 'batch', request)
        if headroom is not None and reservation + estimate_for_row > headroom:
            remaining += 1
            continue
        reservation += estimate_for_row
        requests[row_id] = {'key': list(key), 'input_fingerprint': fingerprint,
                            'request_sha256': digest(request), 'request': request}
    if not requests:
        if candidates:
            raise ValueError('The next eligible Batch row exceeds available benchmark estimate headroom')
        raise ValueError('No eligible unjudged rows to prepare; check existing submissions and scores')
    record = {'schema': 'cloud-judge-request-v2', 'experiment_id': experiment, 'rubric': RUBRIC_VERSION,
              'generation_path': str(generation), 'output_path': str(output), 'inference': identity,
              'generation_snapshot_sha256': digest([row_key(rows[key]) for key in sorted(rows)]),
              'max_rows': max_rows, 'remaining_rows': remaining, 'reserved_micro_usd': reservation,
              'requests': requests}
    record['batch_id'] = digest(record)[:32]
    return record


def load_prepared(directory):
    path = Path(directory) / 'prepared.json'
    prepared = json.loads(path.read_text())
    batch_id = prepared.pop('batch_id')
    if (prepared.get('schema') not in ('cloud-judge-request-v1', 'cloud-judge-request-v2')
            or prepared.get('rubric') != RUBRIC_VERSION
            or digest(prepared)[:32] != batch_id):
        raise ValueError('Batch request snapshot fails manifest verification')
    return {**prepared, 'batch_id': batch_id}


def _validate_job(job, specification, cloud):
    name = job.get('name', '')
    parts = name.split('/')
    parent = cloud.parent.split('/')
    # Google can return the project number even when the URL used a project ID.
    if (len(parts) != 6 or parts[0] != 'projects' or (parts[1] != parent[1] and not parts[1].isdigit())
            or parts[2:4] != parent[2:4] or parts[4] != 'batchPredictionJobs' or not parts[5].isdigit()
            or any(not _matches_spec(job.get(field), specification[field])
                   for field in ('displayName', 'inputConfig', 'outputConfig'))
            or not str(job.get('model', '')).endswith('/' + MODEL)):
        raise ValueError('Cloud job does not match the prepared Batch submission')
    return name


def _matches_spec(value, expected):
    if isinstance(expected, dict):
        return isinstance(value, dict) and all(_matches_spec(value.get(key), item) for key, item in expected.items())
    return value == expected


def _release_rejected(path, state, spend, submissions, directory, requests, phase, error):
    state.update(state='REJECTED', rejection={'phase': phase, 'http_status': getattr(error, 'status', None),
                                             'error_type': type(error).__name__})
    atomic_json(path, state)
    spend.release(state['reservation'])
    release_rows(submissions, directory, requests)


def submit(directory, cloud, max_usd):
    prepared = load_prepared(directory)
    directory = Path(directory).resolve()
    path = directory / 'job.json'
    output = Path(prepared['output_path'])
    with output_lock(path), output_lock(output):
        saved = json.loads(path.read_text()) if path.exists() else None
        if saved and saved['state'] not in ('STAGING', 'REJECTED'):
            raise ValueError('Submission already started. Use status or adopt the matching Cloud job.')
        generation = Path(prepared['generation_path'])
        _, config = generation_manifest(generation)
        require_cloud_parent(config, cloud.parent)
        experiment, rows = generation_rows(generation)
        _, _, accepted = prior_scores(output, experiment, prepared['inference'], rows)
        if experiment != prepared['experiment_id']:
            raise ValueError('Generation experiment does not match the Batch snapshot')
        if config.get('batch_judge') != prepared['inference']:
            raise ValueError('Live Batch requires the judge settings frozen in the generation manifest')
        for request in prepared['requests'].values():
            key = tuple(request['key'])
            if key in accepted or key not in rows or row_key(rows[key])[3] != request['input_fingerprint']:
                raise ValueError('Batch contains stale or already accepted generations')
        job_id = prepared['batch_id']
        inputs, outputs = cloud.staging.spec(job_id)
        specification = {'displayName': 'rag-judge-' + job_id, 'model': 'publishers/google/models/' + MODEL,
                         'inputConfig': inputs, 'outputConfig': outputs}
        requests = [{'row_id': row_id, 'request_sha256': value['request_sha256'], 'request': value['request']}
                    for row_id, value in prepared['requests'].items()]
        spend = BenchmarkSpend(generation, max_usd)
        reserved = sum(request_estimate(MODEL, 'batch', value['request']) for value in requests)
        reservation = 'batch-' + job_id
        state = {'batch_id': job_id, 'specification': specification, 'parent': cloud.parent,
                 'state': 'STAGING', 'reservation': reservation, 'reserved_micro_usd': reserved}
        if saved and saved['state'] == 'STAGING' and saved != state:
            raise ValueError('Staging configuration differs from the existing Batch attempt')
        # Lock the parent across directories so two submitters cannot reserve the same rows.
        submissions = submission_path(generation)
        with output_lock(submissions):
            active = json.loads(submissions.read_text()) if submissions.exists() else {}
            if any(row_id in active and active[row_id] != str(directory) for row_id in prepared['requests']):
                raise ValueError('Some Batch rows already belong to a submitted or unresolved job')
            atomic_json(path, state)
            spend.reserve(reserved, key=reservation, reuse=True)
            active.update(dict.fromkeys(prepared['requests'], str(directory)))
            atomic_json(submissions, active)
        try:
            cloud.staging.stage(job_id, requests)
        except Exception as exc:
            _release_rejected(path, state, spend, submissions, directory, prepared['requests'], 'staging', exc)
            raise
        state['state'] = 'SUBMITTING'
        atomic_json(path, state)
        try:
            job = cloud.submit(specification)
        except BatchSubmissionRejected as exc:
            _release_rejected(path, state, spend, submissions, directory, prepared['requests'], 'submission', exc)
            raise
        state.update(job_name=_validate_job(job, specification, cloud), state=job['state'],
                     **{field: job.get(field) for field in JOB_TIMING})
        atomic_json(path, state)
        return state


def status(directory, cloud, *, adopt=None):
    prepared = load_prepared(directory)
    _, config = generation_manifest(Path(prepared['generation_path']))
    require_cloud_parent(config, cloud.parent)
    path = Path(directory) / 'job.json'
    with output_lock(path):
        state = json.loads(path.read_text())
        if state.get('batch_id') != prepared['batch_id'] or state.get('parent') != cloud.parent:
            raise ValueError('Configured Cloud project does not match the submitted job')
        if state['state'] in ('STAGING', 'REJECTED'):
            raise ValueError('No remote Batch job was created. Review the local job state and rerun submit.')
        name = state.get('job_name') or adopt
        if not name or adopt and adopt != name:
            raise ValueError('Submission state is ambiguous. Locate the recorded display name in Cloud and adopt its job name.')
        inputs, outputs = cloud.staging.spec(prepared['batch_id'])
        if inputs != state['specification']['inputConfig'] or outputs != state['specification']['outputConfig']:
            raise ValueError('Configured staging destination differs from the submitted job')
        job = cloud.status(name)
        state.update(job_name=_validate_job(job, state['specification'], cloud), state=job['state'],
                     **{field: job.get(field) for field in JOB_TIMING})
        atomic_json(path, state)
        return job


def _write_scores(path, scores):
    temp_name = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as temp:
            temp_name = Path(temp.name)
            for row in scores.values():
                temp.write(json.dumps(row, ensure_ascii=False) + '\n')
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp_name, path)
    finally:
        if temp_name:
            temp_name.unlink(missing_ok=True)


def import_results(directory, results, *, cloud_final=False):
    prepared = load_prepared(directory)
    output = Path(prepared['output_path'])
    generation = Path(prepared['generation_path'])
    identity = prepared['inference']
    with output_lock(output):
        experiment, rows = generation_rows(generation)
        if experiment != prepared['experiment_id']:
            raise ValueError('Generation experiment does not match the Batch snapshot')
        sidecar, manifest, scores = prior_scores(output, experiment, identity, rows)
        seen, failures, added, measured = set(), {}, 0, 0
        uncertain_cost = False
        for result in results:
            row_id = result.get('row_id')
            request = prepared['requests'].get(row_id)
            if not request or row_id in seen:
                raise ValueError('Unknown or duplicate row ID in Batch output')
            if result.get('request_sha256', request['request_sha256']) != request['request_sha256']:
                raise ValueError('Batch output carries a mismatched request digest')
            if isinstance(result.get('request'), dict):
                echoed = storage_request_payload(result['request'])
                if echoed and echoed != storage_request_payload(request['request']):
                    raise ValueError('Batch output carries a mismatched echoed request')
            seen.add(row_id)
            key = tuple(request['key'])
            row = rows.get(key)
            if not row or not eligible(row) or row_key(row)[3] != request['input_fingerprint']:
                raise ValueError('Batch generation fingerprint no longer matches the parent experiment')
            response = result.get('response') or {}
            usage = None
            try:
                if isinstance(response, str):
                    response = json.loads(response)
                usage = gemini_usage(response)
                measured += estimate(MODEL, 'batch', usage['input_tokens'], usage['output_tokens'])
                uncertain_cost |= bool(response and not usage['total_tokens'])
                if result.get('status') and not response:
                    failures[row_id] = 'provider_error'
                    continue
                text = gemini_text(response)
                score = judge_scores(text, MODEL, 'gemini_cloud', usage, strict=True)
            except (InferenceError, ValueError, TypeError, AttributeError):
                uncertain_cost |= not result.get('status') and (not usage or not usage['total_tokens'])
                failures[row_id] = 'invalid_judge_response'
                continue
            if key not in scores:
                scores[key] = {'strategy': key[0], 'backend': key[1], 'id': key[2],
                               'input_fingerprint': request['input_fingerprint'], 'judge_inference': identity,
                               'judge_inference_usage': usage, **score}
                added += 1
        missing = sorted(set(prepared['requests']) - seen)
        if not sidecar.exists():
            atomic_json(sidecar, manifest)
        _write_scores(output, scores)
        report = {'imported': added, 'judged_total': len(scores), 'missing': missing, 'failed': failures,
                  'estimated_inference_usd': measured / 1_000_000, 'incomplete': bool(missing or failures)}
        atomic_json(Path(directory) / 'import.json', report)
        if cloud_final:
            state = json.loads((Path(directory) / 'job.json').read_text())
            spend = BenchmarkSpend(generation, 1)
            spent = max(measured, state['reserved_micro_usd']) if uncertain_cost or missing else measured
            spend.settle(state['reservation'], spent)
            release_rows(submission_path(generation), Path(directory).resolve(), prepared['requests'])
        return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('prepare', 'submit', 'status', 'import'):
        command = actions.add_parser(name)
        command.add_argument('--directory', type=Path, required=True)
        if name == 'prepare':
            command.add_argument('--generation', type=Path, required=True)
            command.add_argument('--output', type=Path, required=True)
            command.add_argument('--max-output-tokens', type=int, help='Use the output limit frozen for Cloud judging')
            command.add_argument('--max-rows', type=int, default=DEFAULT_MAX_ROWS)
            command.add_argument('--max-estimated-usd', help='Use current ledger headroom to bound the prepared rows')
        else:
            staging = command.add_mutually_exclusive_group()
            staging.add_argument('--bigquery-dataset')
            staging.add_argument('--gcs-bucket')
        if name == 'submit':
            command.add_argument('--max-estimated-usd', required=True)
        if name == 'status':
            command.add_argument('--adopt-job', help='Recover an interrupted submission using its verified job name')
        if name == 'import':
            command.add_argument('--results', type=Path, help='Local JSONL output fixture for offline imports')
    args = parser.parse_args(argv)
    try:
        if args.action == 'prepare':
            record = prepare(args.generation, args.output, args.directory, max_output_tokens=args.max_output_tokens,
                             max_rows=args.max_rows, max_estimated_usd=args.max_estimated_usd)
            report = {'batch_id': record['batch_id'], 'requests': len(record['requests']),
                      'remaining_rows': record['remaining_rows'],
                      'estimated_reservation_usd': record['reserved_micro_usd'] / 1_000_000}
        elif args.action == 'import' and args.results:
            if (args.directory / 'job.json').exists():
                raise ValueError('Import results from Cloud for a submitted job; --results is for offline fixtures')
            if not args.results.is_file():
                raise FileNotFoundError(args.results)
            report = import_results(args.directory, read_jsonl(args.results))
        else:
            from rag_lab.evaluation.batch_cloud import BatchCloud, BigQueryStaging, StorageStaging
            from rag_lab.llms.cloud import CloudSettings

            settings = CloudSettings(os.getenv('RAG_CLOUD_PROJECT', ''))
            prepared = load_prepared(args.directory)
            _, config = generation_manifest(Path(prepared['generation_path']))
            require_cloud_parent(config, settings.resource)
            if args.bigquery_dataset:
                staging = BigQueryStaging(settings.project, args.bigquery_dataset)
            elif args.gcs_bucket:
                staging = StorageStaging(settings.project, args.gcs_bucket)
            else:
                raise ValueError('Specify --bigquery-dataset or --gcs-bucket for live Batch work')
            cloud = BatchCloud(settings.project, settings.location, staging)
            if args.action == 'submit':
                report = submit(args.directory, cloud, args.max_estimated_usd)
            else:
                job = status(args.directory, cloud, adopt=getattr(args, 'adopt_job', None))
                report = {key: job.get(key) for key in ('name', 'state', 'createTime', 'startTime', 'endTime',
                                                        'completionStats')}
                if args.action == 'import':
                    if job['state'] not in FINAL_STATES:
                        raise ValueError('Wait for a terminal Cloud Batch job state before importing')
                    prepared = load_prepared(args.directory)
                    results = cloud.staging.results(job, prepared['batch_id']) if job.get('outputInfo') else []
                    report.update(import_results(args.directory, results, cloud_final=True))
    except (OSError, ValueError, InferenceError) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    print(json.dumps(report, indent=2))
    return int(report.get('incomplete', False))


if __name__ == '__main__':
    raise SystemExit(main())
