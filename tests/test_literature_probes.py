"""Re-extraction must not silently change what an exposed probe asks for."""
from copy import deepcopy

import pytest


def test_rebind_preserves_original_document_location_and_literal_words():
    from scripts.copilot.window_study import rebind_anchor

    old = 'Reference. Heat flux is −2.5 W. Figure 7.'
    new = 'Figure 7. Reference. Heat\nflux   is −2.5 W.'
    a = dict(id='a1', paper='flow', edition='1'*64, page=3, start=11, end=31,
             text='Heat flux is −2.5 W.')
    original = deepcopy(a)
    b = rebind_anchor(a, old, new)
    assert a == original
    assert new[b['start']:b['end']] == b['text'] == 'Heat\nflux   is −2.5 W.'
    assert all(b[k] == v for k, v in a.items() if k not in {'start', 'end', 'text'})
    for invalid in (new.replace('−', ''), new.replace(' W.', ' mW.'), new + old):
        with pytest.raises(ValueError):
            rebind_anchor(a, old, invalid)
    for invalid in (dict(a, page=0), dict(a, start=-1), dict(a, end=30),
                    dict(a, text=''), dict(a, text='Heat flux is +2.5 W.')):
        with pytest.raises(ValueError):
            rebind_anchor(invalid, old, new)


def test_do_not_pair_questions_across_extractions_or_retrofit_scores():
    from scripts.copilot.window_study import check_pairing
    trace = dict(backend='windows', bundle='b', request={'question':'Q'}, candidate_ids=['a'],
                 context_ids=['a'], context_wordpieces=21, lookups=[dict(requested=20, returned_ids=['a'])])
    row = dict(trace=trace, facts=dict(x=dict(candidate=True, final=True)),
               metrics=dict(candidate=1, final=1), stratum='single', clarify=False)
    binding = check_pairing('windows', row)
    for key, value in [('bundle','other'), ('request',{'question':'different'}), ('backend','bm25'),
                       ('candidate_ids',[]), ('context_wordpieces',4001)]:
        changed = deepcopy(row)
        changed['trace'][key] = value
        with pytest.raises(ValueError):
            check_pairing('windows', changed, binding)
    moved = deepcopy(row)
    moved['facts']['x']['final'] = False
    with pytest.raises(ValueError):
        check_pairing('windows', moved, binding)
    moved['metrics']['final'] = 0
    assert check_pairing('windows', moved, binding) == binding


def test_serving_workload_only_uses_verified_exposed_development_inputs():
    from rag_lab.evaluation.m5 import seal
    from scripts.copilot.window_study import serving_probes

    record = dict(corpus_sha256='c', identity='b', fixture=False)
    row = dict(question_id='a', question='Which chips?', stratum='single', anchors=['gold'])
    source = seal('literature-probes-v1', dict(corpus='c', bundle='b', rows=[row]))
    assert serving_probes(record, source) == [('a', 'single', 'Which chips?')]
    for broken in (dict(source, rows=[]), dict(version='copilot-intake-v1', questions=[row]),
                   seal('literature-probes-v1', dict(corpus='c', rows=[row])),
                   seal('literature-probes-v1', dict(corpus='c', bundle='b', rows=[row, row]))):
        with pytest.raises(ValueError):
            serving_probes(record, broken)
    for bad in (dict(record, identity='d'), dict(record, corpus_sha256='e'), dict(record, fixture=True)):
        with pytest.raises(ValueError):
            serving_probes(bad, source)


def test_wording_requires_one_new_form_for_each_unchanged_source_and_fact():
    from scripts.copilot.wording import match_variants

    first = dict(question_id='old', cluster='heat', stratum='single', papers=['a'],
                 question='What is the velocity?', anchors=[dict(id='v', page=1, text='2 m/s')])
    other = dict(first, question_id='new', question='How fast does it move?')
    assert match_variants([first], [other]) == [(first, other)]
    for bad in (dict(other, cluster='new'), dict(other, question=' what Is the velocity?  '),
                dict(other, anchors=[dict(id='v', page=2, text='2 m/s')]), dict(other, papers=['z']),
                dict(other, question_id='old')):
        with pytest.raises(ValueError):
            match_variants([first], [bad])
    with pytest.raises(ValueError):
        match_variants([first], [other, other])


def test_warnings_and_reference_coverage_are_separate_measures():
    from scripts.copilot.wording import warnings

    def row(score, cells):
        return dict(focused=dict(final=score), diagnostics=dict(focused=dict(cells=cells)))
    sample = [row(0, ['located']), row(1, ['incomplete']), row(1, ['located', 'located']),
              row(0, []), row(.5, ['located', 'incomplete']), row(1, ['conflicting'])]
    assert warnings(sample) == dict(complete_all_located=1, complete_other=2, incomplete_all_located=1,
                                    incomplete_other=2, conflict_flags=1)
