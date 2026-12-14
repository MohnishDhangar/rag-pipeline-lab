from copy import deepcopy

import pytest

from scripts.copilot.wording_series import align, robust


def forms():
    return [[dict(question_id=f'{stem}-{i}', question=f'{stem} question {i}',
                  papers=[f'p{i}'], stratum='comparison', cluster=f'family{i}',
                  anchors=[{'id': 'a1', 'page': 12, 'start': i*10}])
             for i in (1, 2, 3)] for stem in ('first', 'second', 'third')]


def test_join_by_source_data_not_position_or_identifier():
    data = forms()
    data[1].reverse()
    zipped = align(data)
    assert [[a['question_id'] for a in r] for r in zipped] == [
        [f'{stem}-{i}' for stem in ('first', 'second', 'third')] for i in (1, 2, 3)]


@pytest.mark.parametrize('change', ['paper', 'anchor', 'extra', 'missing', 'repeat', 'id', 'family'])
def test_no_edition_or_question_substitution(change):
    data = forms()
    row = data[2][1]
    if change == 'paper':
        row['papers'] = ['different']
    if change == 'anchor':
        row['anchors'][0]['start'] += 1
    if change == 'extra':
        data[2].append(deepcopy(row))
    if change == 'missing':
        data[1].pop()
    if change == 'repeat':
        row['question'] = data[1][0]['question']
    if change == 'id':
        row['question_id'] = data[0][2]['question_id']
    if change == 'family':
        row['cluster'] = 'other'
    with pytest.raises(ValueError):
        align(data)


def test_all_forms_success_is_a_per_question_intersection():
    data = forms()
    # Each form scored two of three. The misses are on different questions.
    for i, group in enumerate(data):
        for j, row in enumerate(group):
            row['a'] = dict(final=float(i != j), candidate=1.0)
            row['b'] = dict(final=float(j > 0), candidate=1.0)
            row['exact'] = j != 2
    report = robust(list(zip(*data)), ('a', 'b'))
    assert report['n'] == 3
    assert report['arms']['a']['final']['all'] == 0
    assert report['arms']['b']['final']['all'] == 2
    assert report['arms']['b']['exact_complete_all'] == 1
    assert report['arms']['a']['final']['challenger_vs_arm']['wins'] == 2
