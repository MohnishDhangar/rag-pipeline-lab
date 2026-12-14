"""M5 token-audited cost quotes and approved, resumable Cloud dispatch."""
from decimal import Decimal, InvalidOperation, ROUND_CEILING
from hashlib import sha256
import json
import time

from rag_lab.llms.cloud import cloud_session
from rag_lab.llms.gpt_adapter import InferenceError
import requests

from .experiment import digest, require_sha256
from .judge_v2 import INPUT_TOKENS
from .m5 import cloud_environment, receipt_result, seal, unique, verify
from .qualification import _receive
from .spend import output_lock


ACTIVITY = 'm5_comparative_evaluation'
JOURNAL = 'm5_attempts_v1'


def packet_phase(packet):
    phase = {'rag-m5-generation-requests-v1': 'generation', 'rag-m5-judge-requests-v1': 'judge'}.get(packet.get('schema'))
    if phase is None:
        raise ValueError('Unsupported M5 request packet')
    verify(packet, packet['schema'])
    return phase


def count_inputs(packet):
    """Audit exact prompt counts without dispatching generation or judging."""
    packet_phase(packet)
    env = packet['environment']
    if env != cloud_environment(env['project'], env['model'], env['expected_revision']):
        raise ValueError('CountTokens must target the frozen Global Standard model')
    rows = []
    endpoint = env['endpoint'].removesuffix(':generateContent') + ':countTokens'
    with cloud_session(env['project']) as session:
        for item in packet['requests']:
            if sha256(item['body'].encode()).hexdigest() != item['body_sha256']:
                raise ValueError('CountTokens input does not match the frozen body digest')
            payload = json.loads(item['body'])
            prompt = {key: payload[key] for key in ('contents', 'systemInstruction') if key in payload}
            response = session.post(endpoint, json=prompt, timeout=(10, 30), allow_redirects=False)
            if response.status_code != 200:
                raise ValueError(f'CountTokens returned HTTP {response.status_code}')
            tokens = response.json().get('totalTokens')
            if type(tokens) is not int or tokens <= 0:
                raise ValueError('CountTokens did not return a positive token count')
            allowance = len(json.dumps(payload['generationConfig'], ensure_ascii=False).encode()) + 256
            rows.append({'id': item['id'], 'body_sha256': item['body_sha256'], 'prompt_tokens': tokens,
                         'framing_allowance': allowance, 'input_tokens': tokens + allowance})
    return {'request_identity': packet['identity'], 'rows': rows}


def quote_requests(packet, audit, prices):
    phase = packet_phase(packet)
    env = packet['environment']
    if env != cloud_environment(env['project'], env['model'], env['expected_revision']):
        raise ValueError('M5 requires the exact Global Standard endpoint and headers')
    identity = ('project', 'provider', 'model', 'location', 'tier')
    if (audit.get('request_identity') != packet['identity']
            or any(prices.get(key) != env[key] for key in identity)):
        raise ValueError('Token audit or account price record does not match the request packet')
    require_sha256(prices['verified_price_record_sha256'])
    token_rows = unique(audit['rows'], 'id')
    requests_by_id = unique(packet['requests'], 'id')
    if not requests_by_id or token_rows.keys() != requests_by_id.keys():
        raise ValueError('A cost quote requires token counts for every exact request')
    try:
        input_price = Decimal(prices['input_text_usd_per_million'])
        output_price = Decimal(prices['output_text_usd_per_million'])
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError('Invalid account prices') from exc
    if any(not price.is_finite() or price <= 0 for price in (input_price, output_price)):
        raise ValueError('Expected finite, positive account prices')
    priced, ineligible = [], []
    for rid, request in requests_by_id.items():
        row = token_rows[rid]
        if row['body_sha256'] != request['body_sha256'] or sha256(request['body'].encode()).hexdigest() != row['body_sha256']:
            raise ValueError(f'Token audit for {rid} has a mismatched payload')
        tokens = row['input_tokens']
        maximum = json.loads(request['body'])['generationConfig']['maxOutputTokens']
        if type(tokens) is not int or tokens <= 0:
            raise ValueError(f'{rid}: invalid input token count')
        if type(maximum) is not int or maximum <= 0:
            raise ValueError('Invalid output token bound')
        if phase == 'judge' and tokens > INPUT_TOKENS:
            ineligible.append({'id': rid, 'body_sha256': request['body_sha256'],
                               'input_token_bound': tokens, 'error': 'judge_input_cap_exceeded'})
            continue
        ceiling = int((tokens * input_price + maximum * output_price).to_integral_value(rounding=ROUND_CEILING))
        priced.append({
            'id': rid, 'body_sha256': request['body_sha256'], 'input_tokens': tokens, 'max_output_tokens': maximum,
            'ceiling_micro_usd': ceiling,
            'ledger_request': digest([packet['identity'], rid, request['body_sha256'], tokens, ceiling, digest(prices)]),
        })
    return seal('rag-m5-cost-quote-v1', {
        'request_identity': packet['identity'], 'phase': phase, 'token_audit': audit, 'prices': prices,
        'ceiling_micro_usd': sum(row['ceiling_micro_usd'] for row in priced), 'rows': priced, 'ineligible': ineligible,
    })


def _send(environment, body):
    with cloud_session(environment['project']) as session:
        return session.post(environment['endpoint'], data=body.encode(), headers=environment['headers'],
                            timeout=(20, environment['timeout_seconds']), allow_redirects=False)


def register_approval(packet, quote, approval, ledger):
    verify(quote, 'rag-m5-cost-quote-v1')
    if quote != quote_requests(packet, quote['token_audit'], quote['prices']):
        raise ValueError('Cannot register a quote for a different request packet')
    authority = approval.get('approved_by')
    total = approval.get('maximum_gross_micro_usd')
    if (approval.get('schema') != 'rag-m5-approval-v1'
            or ledger.project != packet['environment']['project']
            or approval.get('project') != ledger.project or approval.get('quote_identity') != quote['identity']
            or not isinstance(authority, str) or not authority.strip()
            or type(total) is not int or total != quote['ceiling_micro_usd']):
        raise ValueError('Approval must authorize the exact quote, project and gross ceiling')
    limits = {row['ledger_request']: row['ceiling_micro_usd'] for row in quote['rows']}
    approval_sha = digest(approval)
    identity = digest({'project': ledger.project, 'activity': ACTIVITY, 'limits': limits})
    with ledger._transaction() as (conn, _):
        previous = conn.execute('SELECT approval FROM workloads WHERE identity=?', (identity,)).fetchone()
    if previous is not None:
        if previous != (approval_sha,):
            raise ValueError('The workload already has a different approval')
        return identity
    return ledger.register_workload(ACTIVITY, limits, approval=approval_sha)


def dispatch(packet, quote, ledger, workload, *, send=_send):
    """Require an already approved ledger workload. Never repeat an uncertain POST."""
    verify(quote, 'rag-m5-cost-quote-v1')
    if quote != quote_requests(packet, quote['token_audit'], quote['prices']):
        raise ValueError('The cost quote does not match the exact request packet')
    result = {'request_identity': packet['identity'], 'quote_identity': quote['identity'],
              'approved_workload': workload, 'rows': quote['ineligible'][:], 'stopped': None}
    if not quote['rows']:
        return result
    environment = packet['environment']
    if ledger is None or ledger.project != environment['project']:
        raise ValueError('Ledger project does not match inference project')
    limits = {row['ledger_request']: row['ceiling_micro_usd'] for row in quote['rows']}
    requests_by_id = unique(packet['requests'], 'id')
    with ledger._transaction(write=True) as (conn, _):
        approved = dict(conn.execute(
            'SELECT a.request, a.ceiling FROM attempts a JOIN workloads w ON w.identity=a.workload '
            'WHERE a.workload=? AND w.activity=?', (workload, ACTIVITY),
        ))
        if not approved or approved != limits:
            raise ValueError('The exact M5 workload must be approved in the project ledger')
        conn.execute(f"""CREATE TABLE IF NOT EXISTS {JOURNAL} (
            request TEXT PRIMARY KEY REFERENCES attempts(request),
            state TEXT NOT NULL,
            receipt TEXT
        )""")
        conn.commit()

    receipts = result['rows']
    stopped = None
    with output_lock(ledger.path.with_suffix('.qualification')):
        for row in quote['rows']:
            rid, key = row['id'], row['ledger_request']
            with ledger._transaction(write=True) as (conn, budget):
                prior = conn.execute(
                    f'SELECT m.state, m.receipt, a.settled FROM {JOURNAL} m '
                    'JOIN attempts a ON m.request=a.request WHERE m.request=?', (key,),
                ).fetchone()
                if prior is None:
                    ledger._reserve(conn, budget, workload, key, activity_required=ACTIVITY,
                                    expected_ceiling=row['ceiling_micro_usd'])
                    conn.execute(f'INSERT INTO {JOURNAL} (request, state) VALUES (?, ?)', (key, 'dispatching'))
                    conn.commit()
            try:
                if prior is None:
                    start = time.perf_counter()
                    response = send(environment, requests_by_id[rid]['body'])
                    state, receipt = _receive(response, round((time.perf_counter() - start) * 1000, 2))
                    with ledger._transaction(write=True) as (conn, _):
                        conn.execute(f'UPDATE {JOURNAL} SET state=?, receipt=? WHERE request=? AND state=?',
                                     (state, json.dumps(receipt), key, 'dispatching'))
                        conn.commit()
                elif prior[1] is not None:
                    state, receipt = prior[0], json.loads(prior[1])
                elif prior[2] is not None:
                    state, receipt = 'reconciled_missing', {'error': 'reconciled_without_receipt'}
                else:
                    stopped = 'prior_dispatch_needs_reconciliation'
                    break
            except (requests.RequestException, InferenceError):
                stopped = 'uncertain_transport_requires_reconciliation'
                break
            exported = {'id': rid, 'body_sha256': row['body_sha256'], 'input_token_bound': row['input_tokens'], **receipt}
            assessed = receipt_result(exported, environment, quote['phase'], requests_by_id[rid])
            verified_usage = assessed['state'] in ('received', 'judge_truncated')
            if verified_usage:
                tokens = 'generated' if quote['phase'] == 'generation' else 'judge'
                estimated = (
                    assessed[f'{tokens}_input_tokens'] * Decimal(quote['prices']['input_text_usd_per_million'])
                    + assessed[f'{tokens}_output_tokens'] * Decimal(quote['prices']['output_text_usd_per_million'])
                )
                exported['estimated_gross_micro_usd'] = int(estimated.to_integral_value(rounding=ROUND_CEILING))
            receipts.append(exported)
            if (state != 'received' or not verified_usage) and (prior is None or prior[2] is None):
                stopped = 'provider_receipt_requires_review'
                break
    return {**result, 'stopped': stopped}
