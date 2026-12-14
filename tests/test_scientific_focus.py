"""A comparison may lose a shared qualifier, or bury a concrete measurement."""
from langchain_core.documents import Document

from rag_lab.copilot.scope import Query, resolve
from rag_lab.knowledge.paper_registry import PaperRegistry, passage_id
from rag_lab.retrieval.windows import WindowIndex


def fixture():
    return PaperRegistry([dict(short_id=k, title=t, file=k+'.pdf') for k,t in
                          [('a', 'RiverNet'), ('b', 'OceanNet'), ('c','HiddenNet')]])


def make_doc(paper, page, text):
    name = paper + '.pdf'
    key = passage_id(paper, name, page-1, text)
    return Document(page_content=text, metadata=dict(
        id=key, source=name, paper_id=paper, page=page-1, pdf_page_number=page,
        pdf_sha256=paper*64, char_start=0, char_end=len(text)))


def test_shared_predicate_and_negation_reach_both_papers():
    from rag_lab.retrieval.scientific_focus import focus_queries
    cases = [('How do the RiverNet baseline and OceanNet differ in their time steps?', 'time steps'),
             ('What statistics do RiverNet experiments and OceanNet use for validation?', 'validation'),
             ('Do RiverNet models and OceanNet train without any labels?', 'without any labels')]
    for question, predicate in cases:
        request = resolve(Query(question=question), fixture())
        assert not request.unresolved_scope
        queries = focus_queries(request)
        assert set(queries) == {'a', 'b'}
        for q in queries.values():
            assert predicate in q
            assert 'RiverNet' not in q and 'OceanNet' not in q
    # Two independent interrogatives are local, not shared.
    question = 'How is pressure measured in RiverNet, and which optimizer does OceanNet use?'
    separate = focus_queries(resolve(Query(question=question), fixture()))
    assert 'pressure' in separate['a'] and 'optimizer' not in separate['a']
    assert 'optimizer' in separate['b'] and 'pressure' not in separate['b']


def test_one_concrete_field_per_paper_in_fixed_pool_with_no_extra_reads():
    from rag_lab.retrieval.scientific_focus import Focus
    docs = [make_doc(p, i, text) for i, text in enumerate([
        'Model architecture.', 'The optimizer.', 'GPU training [27].', 'Our model trained on 4 GPUs.'
    ], 1) for p in 'ab'] + [make_doc('c', 1, 'We trained on 12 GPUs.')]
    catalog = {d.metadata['id']: d for d in docs}
    windows = WindowIndex(catalog, len)
    focus = Focus(windows, catalog)
    keys = list(catalog)[:-1]
    request = resolve(Query(question='How many accelerators did RiverNet and OceanNet use for training?'), fixture())
    ranked = focus.order(request, keys, keys[:6])
    assert ranked[:4] == keys[:4]
    assert set(ranked[:6]) == set(keys[:4] + keys[-2:])
    assert set(ranked) == set(keys) and len(ranked) == len(keys)
    assert focus.order(request, keys[:6], keys[:6]) == keys[:6]
    named = resolve(Query(question='How many GPUs are listed in Table 3 of RiverNet and OceanNet?'), fixture())
    assert focus.order(named, keys, keys[:6]) == keys


def test_action_statement_takes_precedence_over_repeated_terms_and_references():
    from rag_lab.retrieval.scientific_focus import Focus
    texts = ['Previous work can construct a cluster hierarchy to study geometric hierarchy construction.',
             'The hierarchy is constructed by a pass over all mesh points.',
             'The graph is discussed in prior work (2001) (2002) (2003) (2004).']
    docs = [make_doc('a', page, text) for page, text in enumerate(texts,1)]
    docs += [make_doc('c', 1, texts[1])]
    catalog = {d.metadata['id']: d for d in docs}
    focus = Focus(WindowIndex(catalog, len), catalog)
    request = resolve(Query(question='How does geometric hierarchy construction work in RiverNet?'), fixture())
    keys = list(catalog)
    assert focus.reserve('a', request, [], 1) == keys[1:2]
    assert focus.reserve('a', request, keys[1:2], 2) == keys[:1]
    assert not focus.reserve('c', request, [], 2)
    assert not focus.reserve('a', request, [], 0)
    specific = resolve(Query(question='How is the hierarchy constructed in Section 2 of RiverNet?'), fixture())
    assert not focus.reserve('a', specific, [], 2)


def test_evidence_action_is_matched_in_the_same_statement():
    from rag_lab.retrieval.scientific_focus import Focus
    texts = ['A software survey. Elsewhere we solved the reference problem.',
             'We solved the problem with a commercial solver.',
             'A commercial solver is described in the text.']
    docs = [make_doc('a', page, text) for page, text in enumerate(texts,1)]
    catalog = {d.metadata['id']: d for d in docs}
    focus = Focus(WindowIndex(catalog, len), catalog)
    request = resolve(Query(question='Which software solved the problem in RiverNet?'), fixture())
    assert focus.reserve('a', request, [], 3) == list(catalog)[1:2]


def test_focused_reserves_do_not_increase_the_lookup_budget_or_cross_sources():
    from rag_lab.copilot.scope import Request, Need
    from rag_lab.retrieval.adjacent import PageIndex
    from rag_lab.retrieval.bounded_repair import Selection
    from rag_lab.retrieval.scientific_focus import Focus
    docs = [make_doc(p, i, 'Heading.' if i < 6 else 'The model was trained on 3 GPUs.')
            for i in range(1, 7) for p in 'abc']
    catalog = {d.metadata['id']: d for d in docs}
    keys = list(catalog)
    index = WindowIndex(catalog, len)
    focus = Focus(index, catalog)
    q = 'How many accelerators were used for training?'
    for names, depth in [(('a',), 18), (('a','b'), 14)]:
        req = Request(q, names, (), names, (), None, len(names)>1, tuple(Need(p,q,q) for p in names))
        seed_keys = keys[:len(names)]
        seed = Selection(docs[:len(names)], '', dict(version='s', candidate_ids=seed_keys,
                         lookups=[dict(returned_ids=seed_keys, requested=depth)]))
        if len(names) == 1:
            result = focus.extend(seed, req)
        else:
            result = PageIndex(catalog).extend(seed, req, catalog, len, structure=focus)
        calls = result.trace['lookups']
        assert sum(c['requested'] for c in calls) == 20
        assert {c['paper'] for c in calls[1:]} == set(names)
        assert all(len(c['returned_ids']) <= c['requested'] for c in calls)
        assert set(keys[-3:-3+len(names)]) <= set(result.trace['candidate_ids'])
        assert all(focus.source[i] in names for i in result.trace['candidate_ids'])
        assert len(seed.trace['lookups']) == 1


def test_primary_lookup_keeps_scientific_context_and_distinct_local_modifiers():
    from rag_lab.retrieval.scientific_focus import primary_queries
    from rag_lab.retrieval.comparison_evidence import comparison_queries
    for text in ('Compare the error in RiverNet field tests and OceanNet laboratory runs.',
                 'How is a grid assembled in RiverNet, and which numerical method is used in OceanNet?'):
        req = resolve(Query(question=text), fixture())
        assert primary_queries(req) == comparison_queries(text, req)
    text = 'How do the RiverNet baseline and OceanNet differ in training time?'
    req = resolve(Query(question=text), fixture())
    assert all('training time' in part for part in primary_queries(req).values())


def test_unbalanced_leads_preserve_both_best_statements():
    from rag_lab.retrieval.scientific_focus import Focus
    docs = [make_doc(p, i + 1, 'An overview.') for i,p in enumerate('ababaa')]
    docs += [make_doc(p, 7, 'Training used 3 GPUs.') for p in 'ab']
    catalog = {d.metadata['id']: d for d in docs}
    keys = list(catalog)
    focus = Focus(WindowIndex(catalog, len), catalog)
    req = resolve(Query(question='How many GPUs did RiverNet and OceanNet each use?'), fixture())
    order = focus.order(req, keys, keys[:6])
    assert set(order[:6]) == set(keys[:4]+keys[6:])
    assert set(order) == set(keys)


def test_direct_definition_of_a_quantity_is_preferred_to_incidental_mentions():
    from rag_lab.retrieval.scientific_focus import Focus
    docs = [make_doc('a', i, t) for i,t in enumerate([
        'A training loss is reduced to a single curve. The optimizer is specified elsewhere.',
        'The boundary loss is reduced to an average when the error is minimized.',
        'The weights are trained by minimizing the elastic energy functional (Equation 3).',
    ],1)]
    catalog = {d.metadata['id']: d for d in docs}
    focus = Focus(WindowIndex(catalog, len), catalog)
    req = resolve(Query(question='What is minimized during training in RiverNet?'), fixture())
    assert focus.reserve('a', req, [], 1) == list(catalog)[2:]


def test_focused_policy_can_be_used_consistently_by_cli_service_and_review():
    from argparse import ArgumentParser
    from rag_lab.application.research_access import Settings
    from rag_lab.copilot import BACKENDS
    from rag_lab.copilot.commands import configure
    from rag_lab.evaluation.copilot_review import Draft
    from typing import get_args

    parser = ArgumentParser()
    configure(parser.add_subparsers(dest='command', required=True))
    for backend in (*BACKENDS, 'terms', 'compact'):
        args = parser.parse_args(['search', '--backend', backend, '--store', 'local', 'A question'])
        assert args.backend == backend
    assert set(get_args(Settings.model_fields['backend'].annotation)) == set(BACKENDS)
    assert Settings.model_fields['backend'].default == 'bm25'
    assert 'focused' in get_args(Draft.model_fields['policy'].annotation)


def test_equation_number_does_not_override_the_requested_training_relation():
    from rag_lab.retrieval.scientific_focus import Focus
    docs = [make_doc('a', i, text) for i,text in enumerate([
        'The boundary conditions are assigned to test nodes in Equation 5.',
        'The displacement boundary conditions are enforced by a smooth transformation.'],1)]
    catalog = {d.metadata['id']: d for d in docs}
    focus = Focus(WindowIndex(catalog, len), catalog)
    req = resolve(Query(question='How does RiverNet impose displacement boundary conditions?'), fixture())
    assert focus.reserve('a', req, [], 1) == list(catalog)[1:]


def test_comparisons_can_show_a_second_definition_instead_of_repeating_one_page():
    from rag_lab.retrieval.scientific_focus import Focus
    texts = ['The gradient is computed by a previous model.',
             'The gradient is computed by a previous model for prior observations.',
             'The gradient is computed by a previous model for prior observations on a grid.']
    parts = [make_doc('a', 1, text) for text in texts]
    for i, doc in enumerate(parts):
        doc.metadata.update(char_start=i*200, char_end=i*200+len(doc.page_content))
    catalog = {d.metadata['id']: d for pair in zip(parts, [make_doc('b',j,'Setup.') for j in range(1,4)])
               for d in pair}
    alt = make_doc('a', 2, 'The gradient kernel is used throughout the simulation.')
    catalog[alt.metadata['id']] = alt
    keys = list(catalog)
    focus = Focus(WindowIndex(catalog, len), catalog)
    req = resolve(Query(question='How do RiverNet and OceanNet compute the gradient on a grid?'), fixture())
    order = focus.order(req, keys, keys[:6])
    assert keys[-1] in order[:6] and set(order) == set(keys)
    assert set(keys[:4]) <= set(order[:6])
