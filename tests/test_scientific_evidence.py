"""Synthetic papers, invented fields and no stored retrieval results."""
import pytest
from langchain_core.documents import Document

from rag_lab.copilot.scope import Query, resolve
from rag_lab.knowledge.paper_registry import PaperRegistry, passage_id
from rag_lab.retrieval.windows import WindowIndex


def request(question, selected=()):
    registry = PaperRegistry([dict(short_id=k, title=t, file=k + '.pdf') for k, t in
                              [('x', 'LarchNet'), ('y', 'BriarNet'), ('z', 'JuniperNet')]])
    return resolve(Query(question=question, selected=selected), registry)


def document(paper, page, text):
    name = paper + '.pdf'
    key = passage_id(paper, name, page-1, text)
    return Document(page_content=text, metadata=dict(
        id=key, source=name, paper_id=paper, page=page-1, pdf_page_number=page,
        pdf_sha256=paper*64, char_start=0, char_end=len(text)))


def index(articles):
    from rag_lab.retrieval.scientific_evidence import Evidence
    docs = [document(p, i, text) for i, row in enumerate(articles, 1) for p, text in row.items()]
    corpus = {d.metadata['id']: d for d in docs}
    return Evidence(WindowIndex(corpus, len), corpus), list(corpus)


def test_independent_clauses_keep_experiments_and_dont_swap_sources():
    from rag_lab.retrieval.scientific_evidence import clauses
    for text in [
        'How were velocities decoded by BriarNet? What step size did LarchNet use for training?',
        'What step size did LarchNet use for training, and how were velocities decoded by BriarNet?',
        'How were velocities decoded by BriarNet while what step size was used for training in LarchNet?',
    ]:
        r = request(text)
        local = clauses(r)
        assert 'decoded' in local['y'] and 'step size' not in local['y']
        assert 'step size' in local['x'] and 'decoded' not in local['x']
        assert 'BriarNet' not in str(local) and 'LarchNet' not in str(local)
    for text in ['Did LarchNet and BriarNet learn without observations?',
                 'Did LarchNet omit training, and what was not used in BriarNet?']:
        local = clauses(request(text))
        assert local['x'] == local['y']
        assert 'without' in local['x'] or 'not' in local['x']


def test_controlled_statement_reserve_prefers_a_local_binding_to_word_scatter():
    evidence, keys = index([
        {'x': 'We discuss earlier learning rates. Figure 5 shows examples of the algorithm.'},
        {'x': 'The mesh has 48 cells. The process uses training epochs.'},
        {'x': 'We trained with SGD at a learning rate of 0.04 for 200 epochs.'},
        {'y': 'We trained with SGD at a learning rate of 0.03 for 300 epochs.'}])
    r = request('Which training algorithm and learning rate were used for how many epochs in LarchNet?')
    assert evidence.reserve('x', r, keys[:1], 1) == keys[2:3]
    assert evidence.reserve('y', r, [], 1) == []
    assert not evidence.reserve('x', r, keys, 0)
    with pytest.raises(ValueError, match='scope'):
        evidence.reserve('x', r, keys[-1:], 1)


def test_equal_paper_opportunity_and_no_off_pool_reads_during_selection():
    evidence, keys = index([
        {'x': 'Introductory overview.', 'y': 'Introductory overview.'},
        {'x': 'Related limitations.', 'y': 'Related limitations.'},
        {'x': 'Mesh spacing.', 'y': 'Mesh spacing.'},
        {'x': 'The first 12 steps are observed and we forecast steps 13 to 30.',
         'y': 'The first 7 steps are given and the model predicts the next 30 time steps.'},
        {'z': 'The first 5 steps are observed and the model forecasts the next 15.'}])
    r = request('Which time steps were observed and which were forecast in LarchNet and BriarNet?')
    ranked = evidence.order(r, keys[:8], keys[:6])
    assert set(ranked) == set(keys[:8]) and ranked[:4] == keys[:4]
    assert set(ranked[4:6]) == set(keys[6:8])
    assert evidence.order(r, keys[:6], keys[:6]) == keys[:6]


def test_specific_locators_and_premises_prevent_field_reservations():
    evidence, keys = index([{'x': 'A baseline.'}, {'x': 'We train for 100 epochs with a learning rate of 0.8.'}])
    for question in ['Which learning rate is in Table 4 in LarchNet?',
                     'Is it true that LarchNet trained for 60 epochs?',
                     'Which learning rate did both studies use?']:
        r = request(question)
        assert not evidence.reserve('x', r, [], 3)
    assert not evidence.reserve('x', request('How many epochs?'), [], 1)


def test_measurement_range_beats_figure_numbers_and_an_earlier_definition_wins_a_tie():
    evidence, keys = index([
        {'x': 'The observed data were used to predict future time steps in Figure 3.'},
        {'x': 'The first six steps are the known observations for the rollout.'},
        {'x': 'We predict the steps from 7 to 18 after the first 6 observed steps.'},
        {'x': 'We predict the steps from 7 to 18 after the first 6 observed steps.'}])
    r = request('Which steps are observed and which steps are predicted in LarchNet?')
    assert evidence.reserve('x', r, [], 1) == keys[2:3]


def test_noninterrogative_parallel_predicates_are_kept_with_their_source():
    from rag_lab.retrieval.scientific_evidence import clauses
    r = request('How is input history attached to LarchNet and supplied as a signal in BriarNet?')
    parts = clauses(r)
    assert 'history' in parts['x'] and 'signal' not in parts['x']
    assert 'signal' in parts['y'] and 'attached' not in parts['y']


def test_new_evidence_can_take_fourth_peer_slot_without_removing_either_sources_first_two():
    evidence, keys = index([{'x':'First.', 'y':'First.'}, {'x':'Second.', 'y':'Second.'},
                            {'y':'Third.'}, {'y':'Fourth.'},
                            {'x':'We trained with SGD at a learning rate of 0.04 for 200 epochs.'}])
    r = request('Compare the learning rates in LarchNet and BriarNet.')
    order = evidence.order(r, keys, keys[:6])
    assert order[:4] == keys[:4] and keys[-1] in order[:6]
    assert len(order) == len(set(order)) == len(keys)


def test_loss_components_and_error_scaling_are_not_a_request_for_the_loss_norm():
    from rag_lab.retrieval.scientific_evidence import topics
    for text in ['What contributes to the training loss?', 'How is the error measure normalized?',
                 'Which terms make up the training loss?', 'What scales the error measure?']:
        assert 'training loss' not in {topic.name for topic in topics(text)}
    for text in ['Which error measure is minimized during training?', 'What is the loss norm?']:
        assert 'training loss' in {topic.name for topic in topics(text)}


def test_multipart_single_question_preserves_a_complementary_definition():
    evidence, keys = index([{'x': 'Boundary and interface method.'},
                            {'x': 'The boundary values were directly assigned to the network outputs.'}])
    query = request('How does LarchNet enforce boundary values, and which additional interface terms are used?')
    assert not evidence.statement_scores('x',query)


def test_equal_same_page_statements_preserve_a_leader_instead_of_wasting_a_slot():
    from rag_lab.retrieval.scientific_evidence import Evidence
    lead = 'We trained with SGD at a learning rate of 0.04 for 200 epochs.'
    a = document('x', 1, lead)
    b = document('x', 1, lead + ' More details.')
    b.metadata.update(char_start=200, char_end=200+len(b.page_content))
    filler = [document('x', i, f'Complementary point {i}.') for i in range(2, 7)]
    docs = {d.metadata['id']:d for d in [a,b,*filler]}
    selector = Evidence(WindowIndex(docs,len),docs)
    names = list(docs)
    order = names[1:]+names[:1]
    r = request('Which learning rate was used in LarchNet?')
    assert selector.order(r,order,order[:6]) == order
