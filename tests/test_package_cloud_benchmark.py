"""Credential-free coverage of the installed benchmark and Cloud boundaries."""
import json
import re
from types import SimpleNamespace
from unittest.mock import Mock

from langchain_core.documents import Document
import pytest
import requests

from rag_lab.evaluation import generate
from rag_lab.evaluation.batch_cloud import BatchCloud, BatchSubmissionRejected, storage_row_id
from rag_lab.evaluation.batch_judge import import_results, judge_identity, prepare, status, submit
from rag_lab.evaluation.experiment import bind, digest
from rag_lab.evaluation.package_report import report
from rag_lab.evaluation.spend import BenchmarkSpend, estimate
from rag_lab.llms.cloud import gemini_text
from rag_lab.llms.gpt_adapter import InferenceError
from rag_lab.llms.providers import APITransport, ProviderChatModel, usage_snapshot
from rag_lab.llms.rate_limits import RetryPolicy


def gemini_response(text, traffic='ON_DEMAND_FLEX', finish='STOP'):
    return {'candidates': [{'finishReason': finish, 'content': {'parts': [{'text': text}]}}],
            'usageMetadata': {'promptTokenCount': 20, 'candidatesTokenCount': 8, 'thoughtsTokenCount': 2,
                              'totalTokenCount': 30, 'trafficType': traffic}}


def test_spend_ceiling_survives_reopening_and_retains_unsettled_charges(tmp_path):
    generation = tmp_path / 'generation.jsonl'
    generation_budget = BenchmarkSpend(generation, '0.001')
    request = generation_budget.reserve(700)
    restarted = BenchmarkSpend(generation, '0.001')
    with pytest.raises(InferenceError, match='authorized ceiling'):
        restarted.reserve(400, key='batch')
    generation_budget.settle(request, 300)
    assert restarted.reserve(400, key='batch') == 'batch'


@pytest.mark.parametrize('value', [-1, 0.25, True, '100'])
def test_spend_rejects_amounts_that_can_corrupt_headroom(tmp_path, value):
    spend = BenchmarkSpend(tmp_path / 'generation.jsonl', '0.001')
    key = spend.reserve(700)
    with pytest.raises(ValueError, match='nonnegative integer'):
        spend.reserve(value)
    with pytest.raises(ValueError, match='nonnegative integer'):
        spend.settle(key, value)
    with pytest.raises(ValueError, match='nonnegative integer'):
        estimate('gemini-4-hydrogen', 'batch', value, 0)
    assert spend.available() == 300
    spend.path.write_text(json.dumps({'schema': 'benchmark-estimates-v1', 'charges': {key: value}}))
    with pytest.raises(ValueError, match='Invalid charge'):
        spend.available()


@pytest.mark.parametrize('status_code, body, code, retain', [
    (503, {}, 'ambiguous_transport', True),
    (408, {}, 'ambiguous_transport', True),
    (429, {'error': {'details': [{'@type': 'type.googleapis.com/google.rpc.QuotaFailure',
                                  'metadata': 'private provider metadata'}]}}, 'quota_exhausted', False),
])
def test_cloud_stops_ambiguous_or_explicit_quota_failures(tmp_path, monkeypatch, status_code, body, code, retain):
    monkeypatch.setenv('RAG_CLOUD_PROJECT', 'test-project')
    monkeypatch.delenv('RAG_LLM_CACHE', raising=False)
    response = requests.Response()
    response.status_code = status_code
    response._content = json.dumps(body).encode()
    http = Mock()
    http.post.return_value = response
    spend = BenchmarkSpend(tmp_path / 'generation.jsonl', 1)
    transport = APITransport('gemini_cloud', None, http=http, retry_policy=RetryPolicy(max_retries=2))
    transport.spend = spend

    with pytest.raises(InferenceError) as error:
        transport.generate([{'role': 'user', 'content': 'question'}])
    assert error.value.code == code
    assert 'private provider metadata' not in str(error.value)
    assert http.post.call_count == 1
    assert (spend.available() < 1_000_000) is retain


def test_gemini_reports_output_token_exhaustion_separately():
    with pytest.raises(InferenceError) as error:
        gemini_text(gemini_response('truncated', finish='MAX_TOKENS'))
    assert error.value.code == 'output_token_limit'


def test_flex_requests_and_ambiguous_timeouts(monkeypatch):
    monkeypatch.setenv('RAG_CLOUD_PROJECT', 'test-project')
    monkeypatch.delenv('RAG_CLOUD_TIER', raising=False)
    monkeypatch.delenv('RAG_LLM_CACHE', raising=False)

    class HTTP:
        def __init__(self):
            self.calls = 0

        def post(self, url, *, headers, json, timeout):
            assert url == ('https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/'
                           'publishers/google/models/gemini-3.5-flash-lite:generateContent')
            assert headers['X-Vertex-AI-LLM-Request-Type'] == 'shared'
            assert headers['X-Vertex-AI-LLM-Shared-Request-Type'] == 'flex'
            assert 'x-goog-api-key' not in headers
            self.calls += 1
            response = requests.Response()
            response.status_code = 429 if self.calls == 1 else 200
            if self.calls == 4:
                raise requests.ReadTimeout()
            traffic = 'ON_DEMAND' if self.calls == 3 else 'ON_DEMAND_FLEX'
            from json import dumps
            response._content = dumps(gemini_response('answer', traffic)).encode()
            return response

    http = HTTP()
    transport = APITransport('gemini_cloud', None, http=http, retry_policy=RetryPolicy(max_retries=1),
                             sleep=lambda _: None)
    items = [{'role': 'user', 'content': 'question'}]
    assert transport.generate(items)[1]['thinking_tokens'] == 2
    with pytest.raises(InferenceError, match='did not confirm'):
        transport.generate(items)
    with pytest.raises(InferenceError) as caught:
        transport.generate(items)
    assert caught.value.code == 'ambiguous_transport'
    usage = usage_snapshot(transport)
    assert (http.calls, usage['rate_limit_events'], usage['flex_responses'], usage['output_tokens'],
            usage['ambiguous_failures']) == (4, 1, 1, 20, 1)


class FixtureStore:
    def as_retriever(self, **kwargs):
        return self

    def invoke(self, question, **kwargs):
        return self.similarity_search(question, **kwargs)

    def similarity_search(self, query, k=4, **kwargs):
        return [Document(page_content='The fixture measures a stable signal.',
                         metadata={'source': 'fixture.pdf', 'page': 1})]


class FixtureGenerator:
    def generate(self, items, instructions=None):
        text = items[-1]['content']
        citations = re.findall(r'\[SOURCE [^\]]+\]', text)
        source = next((value for value in citations if 'fixture:' in value), None)
        answer = f'The fixture measures a stable signal. {source}' if source else 'What signal does the fixture measure?'
        return answer, {'input_tokens': 8, 'output_tokens': 4, 'total_tokens': 12}


def _result(item, row_id):
    text = json.dumps({'faithfulness': 1, 'answer_correctness': 1, 'answer_relevance': 1,
                       'citation_support': 1, 'reason': 'supported'})
    return {'row_id': row_id, 'request_sha256': item['request_sha256'], 'response': gemini_response(text)}


def test_full_matrix_resumes_and_merges_immutable_batches(tmp_path, monkeypatch):
    papers = [{'file': 'fixture.pdf', 'short_id': 'fixture', 'title': 'Synthetic Fixture'}]
    questions = [{'id': str(i), 'question': f'What does observation {i} measure?',
                  'source_documents': ['fixture'], 'ground_truth': 'A stable signal'} for i in range(63)]
    dataset = tmp_path / 'questions.json'
    dataset.write_text(json.dumps({'metadata': {'papers': papers}, 'questions': questions}))
    monkeypatch.setattr(generate, 'create_backend', lambda *args, **kwargs: FixtureStore())
    monkeypatch.setattr(generate, 'build_chat_model', lambda **kwargs: ProviderChatModel(
        provider='gemini', model_name='fixture', transport=FixtureGenerator()))
    generation = tmp_path / 'generated.jsonl'
    scores = tmp_path / 'scores.jsonl'
    first_batch = tmp_path / 'first'
    second_batch = tmp_path / 'second'
    args = (tmp_path, generation, generate.DEFAULT_STRATEGIES, ['dense', 'colbert'])
    opening_ids = ['0', '13', '25', '51', '62']
    options = {'provider': 'gemini', 'model': 'fixture', 'eval_set': dataset, 'opening_ids': opening_ids}
    preflight = generate.generate(*args, **options, preflight=True, opening_only=True)
    assert (preflight['expected_rows'], preflight['work_rows'], preflight['opening_question_ids']) == (756, 60, opening_ids)
    with pytest.raises(ValueError, match='manifest mismatch'):
        generate.generate(*args, **{**options, 'opening_ids': ['0', '1']}, preflight=True, opening_only=True)
    assert generate.generate(*args, **options, opening_only=True) == 60
    original_rows = generation.read_bytes()
    assert {json.loads(line)['id'] for line in original_rows.splitlines()} == set(opening_ids)
    first = prepare(generation, scores, first_batch)
    assert len(first['requests']) == 60
    first_results = [_result(item, key) for key, item in reversed(list(first['requests'].items()))]
    blocked = {**first_results[0], 'response': gemini_response('blocked', finish='SAFETY')}
    rejected = import_results(first_batch, [blocked])
    assert rejected['failed'] == {blocked['row_id']: 'invalid_judge_response'}
    assert len(rejected['missing']) == 59
    assert import_results(first_batch, first_results)['imported'] == 60
    opening = report(generation, scores, opening_only=True)
    assert opening['expected_rows'] == opening['judged_rows'] == 60 and not opening['incomplete']
    assert generate.generate(*args, **options) == 696
    assert generation.read_bytes().startswith(original_rows)
    assert prepare(generation, scores, first_batch) == first
    assert import_results(first_batch, first_results)['imported'] == 0
    second = prepare(generation, scores, second_batch)
    assert len(second['requests']) == 60 and second['remaining_rows'] == 636
    second_results = [_result(item, key) for key, item in second['requests'].items()]
    with pytest.raises(ValueError, match='duplicate row ID'):
        import_results(second_batch, second_results + second_results[:1])
    partial = import_results(second_batch, second_results[:-1])
    assert partial['incomplete'] and partial['judged_total'] == 119
    repaired = prepare(generation, scores, tmp_path / 'retry', max_rows=1)
    assert len(repaired['requests']) == 1
    assert import_results(tmp_path / 'retry', second_results[-1:])['judged_total'] == 120
    for i in range(11):
        batch_dir = tmp_path / f'rest-{i}'
        rest = prepare(generation, scores, batch_dir)
        assert len(rest['requests']) <= 60
        import_results(batch_dir, [_result(item, key) for key, item in rest['requests'].items()])
    summary = report(generation, scores)
    assert (summary['expected_rows'], summary['completed_rows'], summary['judged_rows']) == (756, 756, 756)
    assert not summary['incomplete']


def _cloud_checkpoint(tmp_path, count=1):
    generation, job_dir, scores = (tmp_path / name for name in ('generated', 'job', 'scores'))
    manifest = {'config': {'strategies': ['naive'], 'backends': ['dense'], 'question_ids': [str(i) for i in range(count)],
                           'inference': {'provider': 'gemini_cloud', 'cloud': {'project': 'test-project'}},
                           'batch_judge': judge_identity(4096)}}
    experiment = digest(manifest)
    bind(generation, {**manifest, 'experiment_id': experiment})
    generation.write_text(''.join(json.dumps({'experiment_id': experiment, 'strategy': 'naive', 'backend': 'dense',
                                              'id': str(i), 'question': 'fixture', 'answer': 'fixture answer',
                                              'contexts': ['fixture evidence'], 'generation_status': 'answered'})
                                  + '\n' for i in range(count)))
    return generation, job_dir, scores


def test_wrong_cloud_project_is_rejected_before_staging_or_submit(tmp_path):
    generation, job_dir, scores = _cloud_checkpoint(tmp_path)
    prepare(generation, scores, job_dir)
    staging, http = Mock(), Mock()
    wrong = BatchCloud('wrong-project', 'global', staging, http=http)
    with pytest.raises(ValueError, match='frozen generation project'):
        submit(job_dir, wrong, '1.00')
    assert not staging.mock_calls and not http.mock_calls
    assert not (job_dir / 'job.json').exists()
    assert not BenchmarkSpend(generation, '1.00').path.exists()


def test_legacy_cloud_paths_stop_before_credentials_and_staging(tmp_path, monkeypatch):
    monkeypatch.setenv('RAG_CLOUD_PROJECT', 'test-project')
    transport = APITransport('gemini_cloud', None)
    with pytest.raises(InferenceError, match='authorized project budget'):
        transport.generate([{'role': 'user', 'content': 'offline fixture'}])
    assert transport.calls == 0 and transport.http is None

    staging = Mock()
    cloud = BatchCloud('test-project', 'global', staging)
    with pytest.raises(InferenceError, match='authorized project budget'):
        submit(tmp_path / 'no-checkpoint', cloud, '1.00')
    with pytest.raises(InferenceError, match='authorized project budget'):
        cloud.submit({})
    assert not staging.mock_calls and not list(tmp_path.iterdir())


@pytest.mark.parametrize('command', [['submit', '--max-estimated-usd', '1'], ['import']])
def test_batch_cli_blocks_live_cost_but_keeps_offline_forms(command, tmp_path, capsys):
    from rag_lab.evaluation.batch_judge import main

    with pytest.raises(SystemExit) as error:
        main([*command, '--directory', str(tmp_path), '--gcs-bucket', 'fixture-bucket'])
    assert error.value.code == 1
    assert 'authorized project budget' in capsys.readouterr().err
    assert not list(tmp_path.iterdir())


def test_definitive_batch_rejection_releases_spend_and_allows_retry(tmp_path):
    generation, job_dir, scores = _cloud_checkpoint(tmp_path)
    prepare(generation, scores, job_dir)
    staging = SimpleNamespace(spec=lambda _: ({'input': 'fixture'}, {'output': 'fixture'}), stage=Mock())
    http = Mock()

    def post(url, *, json, timeout):
        if http.post.call_count == 1:
            return Mock(status_code=403)
        response = {**json, 'name': 'projects/123456/locations/global/batchPredictionJobs/765',
                    'state': 'JOB_STATE_PENDING', 'outputConfig': {**json['outputConfig'], 'provider_extra': 1}}
        return Mock(status_code=200, ok=True, **{'json.return_value': response})

    http.post.side_effect = post
    cloud = BatchCloud('test-project', 'global', staging, http=http)
    with pytest.raises(BatchSubmissionRejected, match='403'):
        submit(job_dir, cloud, '1.00')
    state = json.loads((job_dir / 'job.json').read_text())
    assert state['state'] == 'REJECTED' and state['rejection']['http_status'] == 403
    assert BenchmarkSpend(generation, '1.00').available() == 1_000_000
    assert json.loads((tmp_path / 'generated.batch-submissions.json').read_text()) == {}
    assert submit(job_dir, cloud, '1.00')['state'] == 'JOB_STATE_PENDING'
    assert http.post.call_count == 2


def test_ambiguous_batch_job_requires_adoption(tmp_path):
    generation, job_dir, scores = _cloud_checkpoint(tmp_path)
    batch = prepare(generation, scores, job_dir)

    class Staging:
        def spec(self, job_id):
            return {'input': job_id}, {'output': job_id}

        def stage(self, job_id, uploads):
            assert job_id == batch['batch_id'] and len(uploads) == 1

    class Cloud:
        staging = Staging()
        parent = 'projects/test-project/locations/global'
        name = 'projects/123456/locations/global/batchPredictionJobs/765'
        calls = 0

        def submit(self, specification):
            self.specification = specification
            self.calls += 1
            raise TimeoutError('ambiguous fixture')

        def status(self, name):
            assert name == self.name
            return {**self.specification, 'name': name, 'state': 'JOB_STATE_SUCCEEDED'}

    cloud = Cloud()
    with pytest.raises(TimeoutError):
        submit(job_dir, cloud, '1.00')
    with pytest.raises(ValueError, match='Submission already started'):
        submit(job_dir, cloud, '1.00')
    with pytest.raises(ValueError, match='ambiguous'):
        status(job_dir, cloud)
    assert status(job_dir, cloud, adopt=cloud.name)['state'] == 'JOB_STATE_SUCCEEDED'
    row_id, item = next(iter(batch['requests'].items()))
    assert import_results(job_dir, [_result(item, row_id)], cloud_final=True)['judged_total'] == 1
    assert cloud.calls == 1


def test_batch_adoption_reads_through_the_bound_project():
    http = Mock()
    http.get.return_value = Mock(ok=True, **{'json.return_value': {'state': 'JOB_STATE_PENDING'}})
    cloud = BatchCloud('test-project', 'global', None, http=http)
    cloud.status('projects/123456/locations/global/batchPredictionJobs/765')
    http.get.assert_called_once_with(
        'https://aiplatform.googleapis.com/v1/projects/test-project/locations/global/batchPredictionJobs/765', timeout=(20, 60))


def test_batch_headroom_and_storage_echo_with_duplicate_content(tmp_path):
    generation, job_dir, scores = _cloud_checkpoint(tmp_path, count=3)
    full = prepare(generation, scores, job_dir)
    with pytest.raises(ValueError, match='judge settings differ'):
        prepare(generation, scores, tmp_path / 'changed-judge', max_output_tokens=123)
    reservations = BenchmarkSpend(generation, '1.00')
    reservations.reserve(full['reserved_micro_usd'] // 3)
    ceiling = full['reserved_micro_usd'] / 1_000_000
    bounded = prepare(generation, scores, tmp_path / 'bounded', max_estimated_usd=ceiling)
    assert len(bounded['requests']) == 2 and bounded['remaining_rows'] == 1
    assert bounded['reserved_micro_usd'] <= BenchmarkSpend(generation, ceiling).available()
    for row_id, item in full['requests'].items():
        request = dict(item['request'])
        request.pop('labels')
        assert storage_row_id(request) == row_id
        echoed = json.loads(json.dumps(request))
        part = echoed['contents'][0]['parts'][0]
        part['text'] = json.dumps({**json.loads(part['text']), 'answer': 'different text'})
        with pytest.raises(ValueError, match='mismatched echoed request'):
            import_results(job_dir, [{**_result(item, row_id), 'request': echoed}])
        request['labels'] = {'rag_row': 'wrong'}
        with pytest.raises(ValueError, match='inconsistent row IDs'):
            storage_row_id(request)


@pytest.mark.parametrize('invalid', [{'reason': None}, {'reason': {}}, {'reason': ' '}, {'extra': 1}, {'citation_support': True}])
def test_batch_rejects_malformed_complete_scores(tmp_path, invalid):
    generation, job_dir, scores = _cloud_checkpoint(tmp_path)
    batch = prepare(generation, scores, job_dir)
    row_id, item = next(iter(batch['requests'].items()))
    result = _result(item, row_id)
    part = result['response']['candidates'][0]['content']['parts'][0]
    part['text'] = json.dumps({**json.loads(part['text']), **invalid})
    assert import_results(job_dir, [result])['failed'] == {row_id: 'invalid_judge_response'}
    assert not scores.read_text()


def test_generation_cli_preserves_rows_and_exits_nonzero_on_interruption(tmp_path, monkeypatch):
    dataset = tmp_path / 'questions.json'
    dataset.write_text(json.dumps({'metadata': {'papers': [{'file': 'fixture.pdf', 'short_id': 'fixture'}]},
                                   'questions': [{'id': 'one', 'question': 'What does the first test measure?'},
                                                 {'id': 'two', 'question': 'What does the second test measure?'}]}))

    class FailingGenerator(FixtureGenerator):
        def generate(self, items, instructions=None):
            if 'second test' in items[-1]['content']:
                raise InferenceError('fixture throttle', code='rate_limit', status=429)
            return super().generate(items, instructions)

    monkeypatch.setattr(generate, 'create_backend', lambda *args, **kwargs: FixtureStore())
    monkeypatch.setattr(generate, 'build_chat_model', lambda **kwargs: ProviderChatModel(
        provider='gemini', model_name='fixture', transport=FailingGenerator()))
    output = tmp_path / 'generation.jsonl'
    with pytest.raises(SystemExit) as stopped:
        generate.main(['--root', str(tmp_path), '--eval-set', str(dataset), '--output', str(output),
                       '--provider', 'gemini', '--model', 'fixture', '--strategies', 'naive'])
    assert stopped.value.code == 1
    assert json.loads(output.read_text())['id'] == 'one'
    event = json.loads((tmp_path / 'generation.jsonl.events.jsonl').read_text())
    assert event['id'] == 'two' and event['error_code'] == 'rate_limit'
