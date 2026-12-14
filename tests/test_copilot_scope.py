"""Synthetic regressions for requests that the wording-only router missed."""
from types import SimpleNamespace

from rag_lab.core.pipeline import EvidenceAwarePipeline
from rag_lab.core.trace import RAGResult
from rag_lab.knowledge.paper_registry import PaperRegistry


def registry():
    return PaperRegistry([
        dict(short_id=key, title=key.title() + ' Flow', file=key + '.pdf',
             aliases=[key.title(), 'Flow study'])
        for key in ('alpha', 'beta')
    ])


def test_five_distinct_papers_do_not_satisfy_a_missing_required_paper():
    question = 'What residual does each model penalize in Alpha Flow and Beta Flow?'
    sources = [dict(id=str(i), paper_id=p, pdf_page_number=1)
               for i, p in enumerate(('alpha', 'other', 'third', 'fourth', 'fifth'))]
    archived = RAGResult(question, 'A claim [SOURCE 0:pdfpage1]', 'fixture', ['x'] * 5, sources, 0)
    runner = SimpleNamespace(registry=registry(), run_with_trace=lambda q: archived)
    checked = EvidenceAwarePipeline(runner).run_with_trace(question)
    assert checked.generation_status == 'abstained'
    assert checked.trace['missing_required_papers'] == ['beta']
    assert checked.trace['reliability']['action'] == 'abstain'


def test_permissions_before_aliases_followups_and_ambiguous_scope():
    from rag_lab.copilot.scope import Query, resolve, permitted_registry
    reg = registry()
    limited = permitted_registry(reg, {'alpha'})
    assert resolve(Query(question='In Flow study, what was measured?'), reg).unresolved_scope
    assert resolve(Query(question='In Flow study, what was measured?'), limited).paper_ids == ('alpha',)
    for q in ('Compare Alpha with Beta', 'Compare Alpha with Gamma',
              'What did each study find?', 'In this paper, which grid?'):
        assert resolve(Query(question=q), limited).unresolved_scope
    assert resolve(Query(question='Which grid?', selected=('beta',)), limited).paper_ids == ()
    assert resolve(Query(question='Which grid?'), limited, previous=('beta',)).unresolved_scope
    assert resolve(Query(question='What changed in Beta?', selected=('alpha',)), reg).unresolved_scope
    assert resolve(Query(question='And now?', reset=True), reg, previous=('alpha',)).paper_ids == ()
    request = resolve(Query(question='Compare sampling counts and boundary conditions at −5 °C.'),
                      reg, previous=('alpha', 'beta'))
    assert request.comparison and request.inherited and not request.unresolved_scope
    assert len(request.needs) == 4
    assert all('−5 °C' in need.clause for need in request.needs)


def test_runtime_rejects_reference_or_experiment_fields():
    import pytest
    from rag_lab.copilot.scope import Query
    for field in ('question_id', 'reference', 'arm', 'paper_ids', 'gold', 'benchmark', 'principal'):
        with pytest.raises(ValueError):
            Query.model_validate({'question': 'Which grid?', field: 'wrong'})


def test_unrecognized_title_or_peer_is_never_replaced_with_previous_selection():
    from rag_lab.copilot.scope import Query, resolve
    reg = registry()
    for q in ('In Gamma Basin, how many samples were used?', 'According to Gamma, what was observed?',
              'What did Gamma et al. report?', 'Compare Alpha Flow with Gamma Basin.',
              'Gamma versus Alpha Flow', 'Contrast Alpha Flow vs. gamma',
              'What does the Gamma study conclude?', 'Compare Alpha and Beta with Gamma',
              'Which did the paper “Gamma” use?', 'Compare “Alpha Flow” to “Gamma”'):
        response = resolve(Query(question=q), reg, previous=('alpha', 'beta'))
        assert response.unresolved_scope, q
    assert not resolve(Query(question='In Alpha Flow, how many samples?'), reg).unresolved_scope
    assert not resolve(Query(question='Compare “Alpha Flow” to “Beta Flow”.'), reg).unresolved_scope


def test_ambiguous_alias_and_explicit_selection_are_distinguishable():
    from rag_lab.copilot.scope import Query, resolve
    reg = registry()
    q = Query(question='What did the Flow study report?')
    assert resolve(q, reg).ambiguity == 'ambiguous_title'
    resolved = resolve(Query(question=q.question, selected=('beta',)), reg)
    assert not resolved.unresolved_scope and resolved.paper_ids == ('beta',)
    # Explicitly named unrelated sources still require a fresh decision.
    assert resolve(Query(question='What do Alpha and Beta report?', selected=('beta',)), reg).unresolved_scope


def test_multiple_and_singular_followups_and_restricted_unknown_names():
    from rag_lab.copilot.scope import Query, resolve, permitted_registry
    reg = registry()
    for phrase in ('Both papers', 'EACH STUDY', 'Those two papers', 'The two studies', 'These papers'):
        assert resolve(Query(question=phrase + ' report which quantity?'), reg).unresolved_scope
        assert not resolve(Query(question=phrase + ' report which quantity?'), reg,
                           previous=('alpha', 'beta')).unresolved_scope
    limited = permitted_registry(reg, ('alpha',))
    for paper in ('Beta', 'Gamma'):
        assert resolve(Query(question=f'In {paper} Flow, what was measured?'), limited).ambiguity == 'choose_source'
    assert resolve(Query(question='What does this study say?'), reg).unresolved_scope
    assert not resolve(Query(question='Within one run, compare sampling counts and boundary conditions.'),
                       reg, previous=('alpha',)).unresolved_scope


def test_named_subject_does_not_fall_back_to_the_previous_paper():
    from rag_lab.copilot.scope import Query, resolve, permitted_registry

    limited = permitted_registry(registry(), ('alpha',))
    for question in ('How many samples did Beta Flow use?', 'What does Gamma Basin report?',
                     'What did Beta conclude?', 'What does Gamma say about sampling?'):
        for selected in ((), ('alpha',)):
            request = resolve(Query(question=question, selected=selected), limited, previous=('alpha',))
            assert request.unresolved_scope and request.unresolved, question
    for q in ('How many samples did Alpha Flow use?', 'What did the authors conclude?',
              'What does the model report?', 'How did the sampling method change?'):
        assert not resolve(Query(question=q), limited, previous=('alpha',)).unresolved_scope
