"""The serving and historical control denominators must remain visible."""
from copy import deepcopy
import json

import pytest

from scripts.copilot.aggregate import paired, serving
from scripts.copilot.experiment import LEXICAL_MEASURED
from scripts.copilot.report import summarize


def test_aggregate_redacts_family_keys_and_checks_inheritance():
    stage = dict(coverage=.5, paired_colbert=dict(delta=.25, family_mean={'source_key': .25}))
    shape = dict(candidate=stage, final=stage)
    summary = dict(groups={'single': {'colbert': shape, 'copy': deepcopy(shape)}})
    result = paired(summary, {'source_key': 'group-1'})
    assert 'source_key' not in json.dumps(result)
    assert list(result['groups']['single']) == ['colbert']
    assert 'source_key' in stage['paired_colbert']['family_mean']
    summary['groups']['single']['copy']['candidate']['coverage'] = 0
    with pytest.raises(ValueError, match='Unexpected change'):
        paired(summary, {'source_key': 'group-1'})


def test_lexical_sensitivity_is_paired_with_its_own_pool_and_anonymized():
    def arm(final):
        return dict(candidate=1., final=final, candidate_sources=1., final_sources=1.,
                    trace={'elapsed_ms': 8})

    rows = [dict(family='private_family', arms={
        'bm25': arm(.5), 'colbert': arm(1.), LEXICAL_MEASURED: arm(.75)})]
    result = summarize(rows, LEXICAL_MEASURED)
    summary = dict(groups={'comparison': {LEXICAL_MEASURED: result}})
    safe = paired(summary, {'private_family': 'group-1'})
    assert 'private_family' not in json.dumps(safe)
    stats = safe['groups']['comparison'][LEXICAL_MEASURED]
    assert stats['candidate']['paired_bm25']['ties'] == 1
    assert stats['final']['paired_bm25']['family_mean'] == {'group-1': .25}
    assert 'paired_colbert' not in stats['final']


def test_serving_charges_answerable_clarifications_and_rejects_changed_context():
    trace = dict(request=dict(question='Synthetic question', paper_ids=['alpha', 'beta']),
                 elapsed_ms=1., bundle='sealed',
                 context_sha256='same', context_wordpieces=30, context_ids=['a'],
                 candidate_ids=['a'], lookups=[dict(requested=20)])
    arm = dict(candidate=1., candidate_sources=1., final=1., final_sources=1., trace=trace)
    row = dict(stratum='comparison', arms={'colbert': arm}, papers=['alpha', 'beta'], scope_exact=True,
               serving_clarification=False, resolved=trace['request'])
    observed = dict(trace=trace, clarify=False, candidate_match=True, context_match=True,
                    stratum='comparison', displayed=1)
    rows = {'r': row, 'c': dict(row, serving_clarification=True)}
    decisions = {'r': observed, 'c': dict(observed, clarify=True, displayed=0,
                 trace=dict(trace, candidate_ids=[], context_ids=[], lookups=[]))}
    totals = serving(rows, decisions, 'colbert')['comparison']
    assert totals['answerable'] == 2 and totals['answerable_clarifications'] == 1
    assert totals['final'] == dict(coverage=.5, complete=1, all_sources=1, source_mean=.5)
    assert totals['complete_with_exact_scope'] == 1
    different = dict(trace, request=dict(question='Synthetic question', paper_ids=[]))
    with pytest.raises(ValueError, match='Serving input'):
        serving(rows, dict(decisions, r=dict(observed, trace=different)), 'colbert')
    fallback = dict(row, resolved=different['request'], scope_exact=False)
    broad = serving({'r': fallback}, {'r': dict(observed, trace=different)}, 'colbert')['comparison']
    assert broad['final']['complete'] == 1 and broad['complete_with_exact_scope'] == 0
    assert broad['unscoped_answerable'] == 1
    decisions['r'] = dict(observed, trace=dict(trace, context_sha256='changed'))
    with pytest.raises(ValueError, match='Serving output'):
        serving(rows, decisions, 'colbert')
