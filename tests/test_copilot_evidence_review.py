"""Only synthetic sources and temporary ledgers are used for the evidence judge."""
from copy import deepcopy
from dataclasses import replace
import json
from random import Random

import pytest

from rag_lab.copilot.bundles import active_root
from rag_lab.copilot.contracts import Policy, quote
from rag_lab.copilot.dispatch import Dispatcher
from rag_lab.copilot.fixture import install_fixture
from rag_lab.copilot.search import Search
from rag_lab.copilot.simulation import (Clock, Simulated, enqueue, fixture_call, mock_policy,
                                        success, temporary_authority)
from rag_lab.evaluation.evidence_review import PHASE, body_for, outcome, prepare, reconcile, validate
from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.judge_v2 import ReferenceContents
from rag_lab.evaluation.m5 import seal


@pytest.fixture(scope='module')
def review(tmp_path_factory):
    root = tmp_path_factory.mktemp('blind')
    install_fixture(root)
    engine = Search(active_root(root)[0])
    ids = [next(i for i in engine.docs if engine.passage(i).paper_id == p) for p in ('alder', 'birch')]
    p = engine.passage(ids[0])
    ref = ReferenceContents.model_validate(dict(
        version='private-study', question_id='secret-question', question='How many points?', criteria=[],
        source_family='private-family', answerability='answerable',
        facets=[dict(id='secret-fact', claim='The cavity used fifty points.', sufficient_sets=[['secret-span']])],
        spans=[dict(id='secret-span', paper_id='alder', physical_pdf_page=p.page,
                    pdf_sha256=p.edition, quote='50 sampling points', passage_ids=[p.id])]))
    packet, key = prepare(engine, ref, ids, rng=Random(42))
    assert packet == prepare(engine, ref, ids[::-1], rng=Random(42))[0]
    assert digest(packet.model_dump()) == key['packet_sha256']
    with pytest.raises(ValueError):
        prepare(engine, ref, ids * 2)
    source = next(item for item in packet.passages if item.source == packet.facts[0].source)
    reply = dict(case=packet.case, findings=[dict(fact='f0', verdict='supported',
                 citations=[dict(passage=source.key, quote='The cavity experiment used 50 sampling points.')])])
    return packet, reply


def test_review_is_blinded_and_checks_every_source_and_exact_quote(review):
    packet, reply = review
    raw = json.dumps(body_for(packet))
    for forbidden in ('secret-', 'private-', 'candidate_ids', 'bm25', 'colbert', 'sufficient_sets', 'alder:'):
        assert forbidden not in raw
    assert validate(packet, json.dumps(reply)).findings[0].verdict == 'supported'
    other = next(p for p in packet.passages if p.source != packet.facts[0].source)
    good, = reply['findings']
    for invalid in (dict(reply, case='wrong'), dict(reply, findings=[]),
                    dict(reply, findings=[good, good]), dict(reply, arm='bm25'),
                    *[dict(reply, findings=[dict(good, **change)]) for change in (
                        dict(fact='f1'), dict(verdict='uncertain'), dict(citations=[]),
                        dict(citations=good['citations'] * 2),
                        dict(citations=[dict(passage=other.key, quote=other.text)]),
                        dict(citations=[dict(good['citations'][0], quote='500 points.')] ))]):
        with pytest.raises(ValueError):
            validate(packet, json.dumps(invalid))
    with pytest.raises(ValueError):
        validate(packet, '{"case":"a","case":"b","findings":[]}')


def test_evidence_admission_and_dispatch_are_separate_and_default_off(tmp_path, review):
    packet, reply = review
    clock = Clock()
    original = mock_policy(clock)
    body = body_for(packet)
    with pytest.raises(ValueError):
        fixture_call(original, 'review', body, phase=PHASE)
    with pytest.raises(ValueError):
        fixture_call(original, 'review', body, phase='judge')
    with pytest.raises(ValueError):
        mock_policy(clock, phases=(PHASE,))
    policy = mock_policy(clock, phases=(PHASE,), max_evidence_posts=1)
    with pytest.raises(ValueError):
        Policy.model_validate(dict(policy.model_dump(), mode='approved',
            models=tuple(m.model_copy(update={'tier_verified': True}) for m in policy.models)))
    authority = temporary_authority(tmp_path, policy, clock)
    c = fixture_call(policy, 'review', body, phase=PHASE)
    with pytest.raises(ValueError):
        quote(policy, [c, replace(c, attempt='another')])
    altered = deepcopy(body)
    altered['contents'][0]['parts'][0]['text'] = json.dumps(dict(packet.model_dump(), answer='Yes'))
    with pytest.raises(ValueError):
        fixture_call(policy, 'tampered', altered, phase=PHASE)
    enqueue(authority, [c])
    receipt = Dispatcher(authority, Simulated(success(json.dumps(reply)))).send(c, authorize=lambda: True)
    assert outcome(packet, c, receipt)['state'] == 'provisional'
    assert outcome(packet, c, None)['state'] == 'missing'
    assert outcome(packet, c, replace(receipt, text='{}'))['state'] == 'invalid'
    with pytest.raises(ValueError):
        outcome(packet, c, replace(receipt, request='mismatch'))
    with pytest.raises(ValueError):
        outcome(packet.model_copy(update={'question': 'Changed?'}), c, receipt)


def test_disagreement_and_uncertainty_stay_open(review):
    packet, reply = review
    blind = seal('copilot-evidence-packets-v1', dict(packets=[packet.model_dump()]))
    first = dict(reviewer='one', reviewed_at='2026-12-01T00:00:00Z', packet_sha256=blind['identity'],
                 reviews=[reply])
    second = dict(deepcopy(first), reviewer='two')
    with pytest.raises(ValueError):
        reconcile(blind, [first, first])
    assert reconcile(blind, [first, second])['rows'][0]['verdict'] == 'supported'
    second['reviews'][0]['findings'][0].update(verdict='insufficient', citations=[])
    assert reconcile(blind, [first, second])['rows'][0]['verdict'] is None
    second['reviews'][0]['findings'][0].update(verdict='uncertain')
    assert reconcile(blind, [dict(second, reviewer='three'), second])['rows'][0]['verdict'] is None
