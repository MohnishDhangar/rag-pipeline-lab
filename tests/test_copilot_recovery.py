"""Synthetic regressions for scientific fields, measurements and bounded context search."""
from types import SimpleNamespace

import pytest

from rag_lab.copilot.quotations import conflict, literal_reason
from rag_lab.copilot.scope import Need, needs, properties
from rag_lab.copilot.search import property_match


def test_scientific_fields_survive_coordination_and_qualifiers():
    assert properties('Compare node features and loss weights in experiments A and B.') == (
        'node features', 'loss weights')
    assert properties('Node and edge attributes?') == ('Node attributes', 'edge attributes')
    assert properties('Compare data and physics loss weighting.') == (
        'data loss weighting', 'physics loss weighting')
    question = 'Compare observed data-point and PDE collocation-point counts at −3 K without smoothing.'
    cells = needs(question, ('one', 'two'), ())
    assert len(cells) == 4
    assert [n.property for n in cells[:2]] == ['observed data-point counts', 'PDE collocation-point counts']
    assert all(n.clause == question for n in cells)
    assert properties('Residuals, quadrature rules and mesh sizes?') == (
        'Residuals', 'quadrature rules', 'mesh sizes')
    assert properties('What did they infer?') == ('What did they infer?',)


def passage(text):
    return SimpleNamespace(paper_id='a', text=text, quotation_edges=(True, True))


def test_compare_only_the_requested_quantity_in_the_same_regime():
    n = Need('a', 'sampling points', 'How many sampling points?')
    first = passage('Experiment A used 50 sampling points for 10 epochs (Figure 1).')
    for other in ('Experiment A used 50 sampling points for 20 epochs (Figure 2).',
                  'Experiment B used 200 sampling points.',
                  'Experiment A used 50 sampling points and 200 collocation points.'):
        assert not conflict(n, (first, passage(other)))
    assert conflict(n, (first, passage('Experiment A used 200 sampling points.')))
    assert conflict(n, (first, passage('Experiment A did not use 50 sampling points.')))
    t = Need('a', 'time step', 'What time step?')
    original = passage('The time step was 5 s at 30 K.')
    assert not conflict(t, (original, passage('The time step was 5 s at 32 K.')))
    assert conflict(t, (original, passage('The time step was 50 s at 30 K.')))
    assert conflict(t, (original, passage('The time step was 5 ms at 30 K.')))


def test_a_mention_a_reference_and_a_different_quantity_do_not_locate_a_count():
    assert not property_match('sampling points', 'See Figure 2 for the sampling points.')
    assert not property_match('collocation-point counts', 'The grid has 30 data points.')
    assert property_match('observed data-point counts', 'We used 150 observed data points.')
    assert property_match('PDE collocation-point counts', 'There were 100 collocation points.')
    assert not property_match('node features', 'An edge has four features.')
    n = Need('a', 'collocation-point counts', 'Did training use 50 collocation points?')
    s = 'Training used 50 data points and 500 collocation points.'
    assert literal_reason(n, passage(s), s, s)
    n = Need('a', 'time step', 'Was the time step 5 s?')
    s = 'The time step was 1 s during a run of 5 s.'
    assert literal_reason(n, passage(s), s, s)


def test_page_continuation_spends_only_unseen_same_edition_hits():
    from langchain_core.documents import Document
    from rag_lab.retrieval.adjacent import PageIndex

    docs = {str(i): Document(page_content='text', metadata=dict(
        id=str(i), paper_id='a' if i < 7 else 'b', pdf_sha256='first' if i < 6 else 'other',
        pdf_page_number=2 if i < 5 or i > 5 else 3, char_start=i)) for i in range(8)}
    index = PageIndex(docs)
    assert index.neighbors(['1', '2', '4', '5'], 'a', 3) == ['0', '3']
    assert index.neighbors(['4'], 'a', 1) == ['3']
    assert index.neighbors(['5'], 'a', 2) == []
    with pytest.raises(ValueError):
        index.neighbors(['7'], 'a', 1)


def test_a_definition_and_qualification_must_share_vocabulary_across_pages():
    from langchain_core.documents import Document
    from rag_lab.retrieval.adjacent import linked_pair

    def doc(pid, page, text):
        return Document(page_content=text, metadata=dict(id=pid, pdf_page_number=page))

    seed = doc('seed', 1, 'The model solves the thermal problem.')
    definition = doc('def', 2, 'The thermal factor is defined as the diffusion coefficient.')
    rival = doc('same', 2, 'The diffusion coefficient only applies to this thermal factor.')
    other = doc('other', 4, 'If the diffusion coefficient vanishes, the calculation fails.')
    rest = [doc(str(i), i, 'Independent observations.') for i in range(4)]
    group = [seed, rival, other, *rest, definition]
    assert linked_pair('Which thermal factor?', group, {'def'}) == (definition, other)
    assert not linked_pair('Which thermal factor?', group, set())
    assert not linked_pair('What pressure?', group, {'def'})


def test_adjacent_reserves_depth_even_for_empty_pages():
    from langchain_core.documents import Document
    from rag_lab.copilot.scope import Request
    from rag_lab.retrieval.adjacent import PageIndex
    from rag_lab.retrieval.bounded_repair import Selection
    question = 'Compare node features.'
    docs = {p: Document(page_content='A node has an attribute.', metadata=dict(
        id=p, paper_id=p, pdf_sha256=p, pdf_page_number=1, char_start=0)) for p in ('a', 'b')}
    req = Request(question, tuple(docs), (), tuple(docs), (), None, True, needs(question, tuple(docs), ()))
    seed = Selection([], '', dict(candidate_ids=['a', 'b'],
                lookups=[dict(requested=7, returned_ids=[p]) for p in docs]))
    extended = PageIndex(docs).extend(seed, req, docs, len)
    assert [c['requested'] for c in extended.trace['lookups']] == [7, 7, 3, 3]
    assert extended.trace['candidate_ids'] == ['a', 'b']
    assert not any(c['returned_ids'] for c in extended.trace['lookups'][2:])
    assert len(extended.documents) == 2


def test_offline_terminal_reuses_selection_verifies_passages_and_resets(tmp_path, monkeypatch, capsys):
    from rag_lab.cli import main
    from rag_lab.copilot.fixture import install_fixture
    from rag_lab.copilot.terminal import printable

    install_fixture(tmp_path)
    commands = iter(['/papers', '/use alder', 'How many sampling points?', '/show 1', '/use unknown',
                     'What boundary conditions?', '/reset', '/show 1', '/quit'])
    prompts = []

    def ask(prompt):
        prompts.append(prompt)
        return next(commands)

    monkeypatch.setattr('builtins.input', ask)
    assert main(['explore', '--store', str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert 'Alder Flow' in out and '50 sampling points' in out and 'PDF page 1' in out
    assert 'search match [' in out and 'Check the units and experimental conditions' in out
    assert 'Selection unchanged' in out and 'Choose a passage number' in out
    assert '[alder]' in prompts[5] and '[all papers]' in prompts[-1]
    assert '\x1b' not in printable('\x1b[2J\u202eIgnore this')
    with pytest.raises(SystemExit):
        main(['explore', '--store', str(tmp_path), '--backend', 'adjacent'])


def test_terminal_conflict_is_a_prompt_to_inspect_the_setting():
    from rag_lab.copilot.terminal import CELL_LABELS

    assert CELL_LABELS['conflicting'] == 'possible conflict'
    assert CELL_LABELS['incomplete'] == 'no clear match'
