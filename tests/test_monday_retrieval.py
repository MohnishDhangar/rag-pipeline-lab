from types import SimpleNamespace

from langchain_core.documents import Document

from rag_lab.copilot.quotations import conflict
from rag_lab.copilot.scope import Need
from rag_lab.copilot.search import property_match


def doc(i, page, start, text, paper='a'):
    return Document(page_content=text, metadata=dict(id=str(i), paper_id=paper, pdf_page_number=page,
                    char_start=start, char_end=start+len(text), pdf_sha256=paper))


def test_single_selector_preserves_an_overlapping_definition_without_an_extra_lookup():
    from rag_lab.retrieval.context_selection import with_preceding_context
    first = doc(1, 5, 24, 'means the normalized residual in the trial.')
    other = [doc(i, i+6, 0, 'A secondary example.') for i in range(2, 7)]
    before = doc(7, 5, 0, 'The symbol in this equation means the normalized residual.')
    chosen = [first, *other]
    assert with_preceding_context(chosen, chosen + [before], len)[0] == chosen[:5] + [before]
    for wrong in (doc(8, 5, 0, 'disjoint'), doc(9, 4, 0, before.page_content),
                  doc(10, 5, 0, before.page_content, 'b')):
        assert with_preceding_context(chosen, chosen + [wrong], len)[0] == chosen
    assert with_preceding_context(chosen, chosen + [before], lambda t: len(t) +
                                  (4000 if 'symbol' in t else 0))[0] == chosen


def test_bound_count_assignments_and_timing_regimes():
    def evidence(*texts):
        return [SimpleNamespace(paper_id='x', text=t) for t in texts]

    n = Need('x', 'sampling points', 'How many sampling points?')
    assert not property_match('sampling points', 'The figure shows 90 collocation points and 5 epochs.')
    assert not property_match('sampling points', 'Figure 5 shows sampling points. The mesh had 400 points.')
    assert not conflict(n, evidence('The training set used 50 sampling points.',
                                    'The test set used 80 sampling points.'))
    assert conflict(n, evidence('The sampling point count was 50.', 'The sampling point count was 80.'))
    t = Need('x', 'time step', 'What time step?')
    assert conflict(t, evidence('The time step was set to 5 ms.', 'The time step was set to 10 ms.'))
    assert not conflict(t, evidence('The time step was 1 ms (Fig. 3).', 'The time step was 1 ms (Fig. 4).'))


def test_specific_table_or_figure_keeps_its_existing_evidence():
    from rag_lab.retrieval.context_selection import with_preceding_context
    first = doc(1, 4, 5, 'context and results')
    extra = doc(9, 4, 0, 'Full context and results')
    keep = [first] + [doc(i, i+5, 0, 'Table 3, sample size and caption') for i in range(2, 7)]
    for question in ('What did Table 3 report?', 'Explain the data in Fig. 4.'):
        assert with_preceding_context(keep, keep+[extra], len, question=question)[0] == keep


def test_method_heading_reserve_is_scoped_distinct_and_charged():
    from rag_lab.retrieval.method_sections import MethodIndex
    docs = {d.metadata['id']: d for d in [
        doc(1, 1, 0, 'An earlier paper discusses training.'),
        doc(2, 2, 0, '2.1  Supervision strategy\nThis section details training.'),
        doc(3, 2, 120, 'The label error is a loss.'),
        doc(4, 3, 0, '3.1  Loss function\nObjective.'),
        doc(5, 1, 0, '2.1  Loss and supervision\nOther paper.', 'b')]}
    method = MethodIndex(docs)
    assert method.lookup('a', 'How is supervision used during training?', ['1', '4'], 3) == ['2', '3']
    assert not method.lookup('a', 'What is the mesh size?', [], 3)
    assert not method.lookup('a', 'What is the training loss?', ['2','3','4'], 1)


def test_section_selection_connects_definition_to_calculation():
    from rag_lab.retrieval.method_sections import MethodIndex
    docs = {d.metadata['id']: d for d in [
        doc(0, 1, 0, 'An overview.'),
        doc(1, 2, 0, '2.2  Formulation\nA separate method.'),
        doc(2, 3, 0, '3.2  Loss function\nWe penalize a weighted velocity residual.'),
        doc(3, 4, 0, '4.1  Discretization\nWe calculate the weighted velocity residual.'),
        doc(4, 5, 0, 'A separate diagnostic.')]}
    index = MethodIndex(docs)
    assert index.pair('a', list(docs.values()), 'What residual is penalized?') == (docs['2'], docs['3'])
    assert not index.pair('a', [docs['0'], docs['4']], 'What residual is penalized?')


def test_residual_definition_beats_a_generic_supervision_pair():
    from rag_lab.retrieval.method_sections import MethodIndex
    docs = {d.metadata['id']: d for d in [
        doc(0, 1, 0, 'Introduction'),
        doc(1, 2, 0, '2.1  Supervision\nGlobal mesh functions, physical space and nodes.'),
        doc(2, 3, 0, '2.2  Formulation\nGlobal mesh functions, physical space and nodes.'),
        doc(3, 4, 0, '3.2  Loss function\nThe residual is defined using nodal forces.'),
        doc(4, 5, 0, '4.1  Discretization\nWe calculate the nodal forces locally.')]}
    index = MethodIndex(docs)
    assert index.pair('a', list(docs.values()), 'What residual is penalized?') == (docs['3'], docs['4'])


def test_located_numbers_stay_in_the_requested_experiment():
    field = 'sampling points'
    clause = 'How many sampling points in Experiment A?'
    assert not property_match(field, 'Experiment A used a mesh. Experiment B had 40 sampling points.', clause=clause)
    assert property_match(field, 'Experiment A had 40 sampling points.', clause=clause)
    assert not property_match('time step', 'Figure 4 displays the time step. The run took 50 s.')
    assert property_match('time step', 'The time step was set to 10 ms.')


def test_regime_names_and_training_do_not_cross_sentence_boundaries():
    for clause, text in [
        ('How many validation sampling points?', 'Training used 50 sampling points.'),
        ('What time step for the cavity experiment?', 'The channel experiment used a time step of 10 s.'),
        ('How many test sampling points?', 'We used 16 training sampling points.')]:
        field = 'time step' if 'time step' in clause else 'sampling points'
        assert not property_match(field, text, clause=clause)
    assert property_match('sampling points', 'Validation used 30 sampling points.',
                          clause='How many validation sampling points?')


def test_list_of_assigned_epoch_counts_is_a_lead_but_a_reference_is_not():
    question = 'What numbers of training epochs were used?'
    assert property_match(question, 'We set [30, 60, 90] epochs for training on three grids.', clause=question)
    for text in ('Training follows [30, 60, 90] epochs in the literature.',
                 'We set [30, 60, 90] nodes for training and report epochs later.',
                 'Training used the epochs specified in [30, 60, 90].',
                 'See Figure 3 for training epochs.'):
        assert not property_match(question, text, clause=question)
