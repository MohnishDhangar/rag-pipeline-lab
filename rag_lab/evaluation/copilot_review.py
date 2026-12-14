"""Private, offline source review and one-use qualification for the copilot."""
from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import os
from pathlib import Path
from secrets import token_hex
from types import SimpleNamespace
from typing import Literal

from pydantic import Field

from rag_lab.copilot.scope import Query
from rag_lab.evaluation.experiment import digest, require_sha256, snapshot
from rag_lab.evaluation.judge_v2 import Reference, ReferenceContents, StrictModel, Text, verify_sources
from rag_lab.evaluation.m5 import coverage, family_ids, normalized, seal, unique, verify
from rag_lab.evaluation.m5_analysis import connected_clusters

STUDY = 'copilot-reviewed-v1'
EXPOSURES = 'copilot-exposure-v1'
SEARCH_RULES = dict(max_requested_hits=20, context_passages=6, bge_wordpieces=4000, min_groups=8,
                    answerable=.80, comparison=.75, negative=1., wrong_source_or_page=0)
PILOT_RULES = dict(comparison=16, ordinary=4, neutral=4, reversal=4, negative=4)
ANSWER_RULES = dict(questions=32, min_groups=8, primary_gain=.05, error_margin=.03,
                    initial_pairs=4, review_fraction=.25, seed=20261213, caps=[4096, 3072, 8192, 4864],
                    minimum_valid_per_phase=61)
CONFIRMATION_RULES = dict(correctness=.90, citation_precision=.95, citation_completeness=.95,
                          negative_handling=.95, inappropriate_abstentions=.10, unresolved_critical=0,
                          upper_critical_exclusive=.03, confidence=.95, independent_reviewers=2)


def rules(purpose, size):
    if purpose == 'confirmation':
        return dict(CONFIRMATION_RULES, questions=size)
    return dict(SEARCH_RULES if purpose == 'search' else ANSWER_RULES)


class Item(StrictModel):
    reference: ReferenceContents
    paper_ids: list[Text] = Field(min_length=1, max_length=6)
    # Equivalence classes also connect versions, related questions and paraphrases.
    related: Text
    stratum: Literal['comparison', 'ordinary', 'neutral', 'reversal', 'negative']
    expect: Literal['evidence', 'clarify', 'gap']
    missing_paper: str | None = None
    missing_property: str | None = None


class Draft(StrictModel):
    version: Literal['copilot-intake-v1']
    purpose: Literal['search', 'pilot', 'confirmation']
    author: Text
    policy: Literal['bm25', 'comparison', 'adjacent', 'sections', 'bm25-windows', 'windows', 'focused', 'evidence']
    bundle: Text
    families: dict[Text, Text]
    questions: list[Item] = Field(min_length=1)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fingerprint(paper, edition, family):
    values = family_ids(paper) | {normalized(family), require_sha256(edition)}
    return {digest(v) for v in values if v}


def exposure(papers, editions, texts, related=(), families=None, *, previous=(), phases=None):
    """Publish only fingerprints internally. Keep full histories in restricted storage."""
    families = families or {}
    seen = set()
    wording = {digest(normalized(q)) for q in texts if normalized(q)}
    links = {digest(normalized(q)) for q in related if normalized(q)}
    completed = dict(phases or {})
    for p in papers:
        key = p['short_id']
        if key in editions:
            seen.update(fingerprint(p, editions[key], families.get(key, key)))
        else:
            seen.update(digest(v) for v in family_ids(p))
    for record in previous:
        verify(record, EXPOSURES)
        seen.update(record['sources'])
        wording.update(record['questions'])
        links.update(record['related'])
        completed.update(record['phases'])
    return seal(EXPOSURES, dict(sources=sorted(seen), questions=sorted(wording), related=sorted(links),
                                phases=completed))


def review_form(draft):
    """A blank form is never affirmative evidence of independent review."""
    return dict(version='copilot-review-v1', draft_sha256=digest(draft), reviewer='', decisions=[
        dict(question_id=row['reference']['question_id'], row_sha256=digest(row),
             approved=False, reviewed_at='', notes='') for row in draft['questions']])


def _reviewers(draft, forms):
    need = 1 if draft.purpose == 'search' else 2
    require(len(forms) >= need, 'Missing independent review')
    items = {q.reference.question_id: q for q in draft.questions}
    reviewers = {}
    for form in forms:
        reviewer = form.get('reviewer')
        require(form.get('version') == 'copilot-review-v1' and isinstance(reviewer, str)
                and normalized(reviewer) and normalized(reviewer) != normalized(draft.author)
                and normalized(reviewer) not in reviewers
                and form.get('draft_sha256') == digest(draft.model_dump()), 'Unbound or non-independent review')
        decisions = unique(form['decisions'], 'question_id')
        require(decisions.keys() == items.keys(), 'Review must cover every question')
        for key, item in items.items():
            entry = decisions[key]
            require(entry.get('row_sha256') == digest(item.model_dump()) and entry.get('approved') is True
                    and isinstance(entry.get('reviewed_at'), str) and entry['reviewed_at'].strip(),
                    'Reference, alternatives, scope or disposition lacks acceptance')
            when = datetime.fromisoformat(entry['reviewed_at'])
            require(when.tzinfo is not None, 'Supply a review timestamp with UTC offset')
        reviewers[normalized(reviewer)] = form
    return reviewers


def plan(purpose, size=None):
    if purpose == 'search':
        return ['comparison'] * 16 + ['ordinary'] * 16 + ['negative'] * 8
    if purpose == 'pilot':
        return [key for key, n in PILOT_RULES.items() for _ in range(n)]
    if purpose != 'confirmation' or not size or size < 3:
        raise ValueError('Set confirmation size from the reviewed pilot')
    # Illustrative slots only. The operator prespecifies the actual strata, family
    # allocation, sample size and precision before review and freeze.
    return ['comparison', 'negative'] + ['ordinary'] * (size - 2)


def packet(purpose, *, size=None):
    template = Item.model_json_schema()
    questions = []
    for i, kind in enumerate(plan(purpose, size), start=1):
        pair = f'pair-{(i-21)%4+1}' if kind in ('neutral', 'reversal') else ''
        negative = kind == 'negative'
        ref = dict(version='reference-v1', question_id=f'{purpose}-{i:03}', question='',
                   source_family='', answerability='ambiguous' if negative else 'answerable',
                   facets=[], spans=[], criteria=[])
        questions.append(dict(reference=ref, paper_ids=[], related=pair, stratum=kind,
                              expect='clarify' if negative else 'evidence',
                              missing_paper=None, missing_property=None))
    return (dict(version='copilot-intake-v1', purpose=purpose, author='', policy='bm25' if purpose == 'search'
                 else 'comparison', bundle='', families={}, questions=questions), template)


def validate(draft, engine, history, *, simulation=False):
    verify(history, EXPOSURES)
    require('development' in history['phases'] and history['sources'] and history['questions'],
            'The exposed studies must be registered')
    if draft.purpose != 'search':
        require('search' in history['phases'] and draft.policy == 'comparison', 'Missing search exclusions or challenger')
    if draft.purpose == 'confirmation':
        require('pilot' in history['phases'], 'Need independent pilot exclusions')
    require(simulation == engine.record['fixture'], 'Never qualify on synthetic or unverified sources')
    require(draft.bundle == engine.record['identity'] and draft.policy == engine.backend, 'Wrong bundle or policy')
    registry = {p['short_id']: p for p in engine.registry.papers}
    used = {p for item in draft.questions for p in item.paper_ids}
    require(normalized(draft.author) and used == draft.families.keys() and used <= registry.keys(),
            'Supply an author and canonical family for every used paper')
    require(all(normalized(v) for v in draft.families.values()), 'Blank family')
    canonical = {}
    for key in used:
        ids = fingerprint(registry[key], engine.record['editions'][key], draft.families[key])
        require(not ids.intersection(history['sources']), 'An exposed edition, title or family cannot be reused')
        for ident in ids:
            family = normalized(draft.families[key])
            require(canonical.setdefault(ident, family) == family, 'Related editions must stay in one family')
    texts, pairs, connections, counts = set(), defaultdict(list), [], Counter()
    for item in draft.questions:
        ref = item.reference
        qid, text, related = ref.question_id, normalized(ref.question), normalized(item.related)
        Query(question=ref.question)
        require(qid.strip() and text not in texts and digest(text) not in history['questions']
                and related and digest(related) not in history['related'], 'Reused question or paraphrase group')
        texts.add(text)
        require(len(set(item.paper_ids)) == len(item.paper_ids) and ref.criteria and
                all(v.strip() for v in ref.criteria), 'Duplicate source or missing critical-error criteria')
        positive = item.stratum != 'negative'
        require(positive == (ref.answerability == 'answerable') == (item.expect == 'evidence'),
                'Expected disposition differs from answerability')
        if item.expect == 'gap':
            require(item.missing_paper in item.paper_ids and ref.answerability in ('partial', 'unanswerable'),
                    'A gap needs a specific required paper')
        elif item.expect == 'clarify':
            require(ref.answerability == 'ambiguous', 'Clarification needs an ambiguous source request')
        if item.expect != 'gap':
            require(item.missing_paper is item.missing_property is None, 'Unexpected missing field')
        if positive:
            require((item.stratum == 'comparison') == (len(item.paper_ids) > 1), 'Wrong comparison stratum')
        span_papers = {s.paper_id for s in ref.spans}
        referenced = {sid for f in ref.facets for group in f.sufficient_sets for sid in group}
        require(span_papers <= set(item.paper_ids) and (not positive or span_papers == set(item.paper_ids))
                and referenced == {s.id for s in ref.spans}, 'Missing source, unused span or insufficient evidence')
        require(all(len(set(s.passage_ids)) == len(s.passage_ids) for s in ref.spans), 'Duplicate span mapping')
        if item.stratum in ('neutral', 'reversal'):
            pairs[related].append(item)
        connections.append(dict(question_id=qid, paper_ids=[
            *('family/' + normalized(draft.families[p]) for p in item.paper_ids), 'related/' + related]))
        counts[item.stratum] += 1
    require(len(unique(connections, 'question_id')) == len(draft.questions), 'Duplicate question ID')
    clusters = connected_clusters(connections)
    require(len(set(clusters.values())) >= 8, 'Need at least eight disconnected paper-family groups')
    for group in pairs.values():
        require(len(group) == 2 and {v.stratum for v in group} == {'neutral', 'reversal'}
                and group[0].paper_ids == group[1].paper_ids, 'A premise pair must share papers and grouping')
    if draft.purpose == 'search':
        require(len(texts) >= 40 and counts['comparison'] >= 16 and counts['negative'] >= 8,
                'Search needs 40 questions including 16 comparisons and 8 negatives')
    elif draft.purpose == 'pilot':
        require(counts == Counter(PILOT_RULES) and len(pairs) == 4, 'Incorrect pilot allocation')
    else:
        require(counts['negative'] > 0 and counts['comparison'] > 0, 'Missing confirmation strata')

    # Search on short keys can return a different immutable display passage.
    # A review mapped only to a non-displayable key could never be satisfied.
    windows = getattr(engine, 'windows', None)
    visible = windows.documents if windows else engine.docs
    corpus = {pid: dict(text=d.page_content, metadata=d.metadata) for pid, d in visible.items()}
    for item in draft.questions:
        ref = item.reference
        # Reuse the v2 source verifier without interpreting a draft as adjudicated.
        verify_sources(SimpleNamespace(reference=ref, evidence=()), corpus)
        for span in ref.spans:
            for pid in span.passage_ids:
                passage = engine.passage(pid)
                engine.page(passage)
                require(span.quote in passage.text, 'New reviews require an exact PDF excerpt')
    return clusters


def freeze(raw, forms, engine, history, *, simulation=False):
    draft = Draft.model_validate(raw)
    clusters = validate(draft, engine, history, simulation=simulation)
    reviewers = _reviewers(draft, forms)
    if not simulation:
        require(not any(k.startswith('synthetic-') for k in reviewers), 'Synthetic review has no authority')
    rows = []
    for item in draft.questions:
        qid = item.reference.question_id
        adjudication = digest([digest(item.model_dump()), *sorted(digest(r) for r in forms)])
        ref = item.reference.model_dump()
        if len(reviewers) >= 2:
            ref = Reference(**ref, independent_reviewers=sorted(reviewers),
                            adjudication_sha256=adjudication).model_dump()
        # A single search reviewer suffices only for search, never for the answer judge.
        rows.append(dict(**item.model_dump(exclude={'reference'}), reference=ref, query_id=token_hex(16),
                         group=clusters[qid], review_sha256=adjudication))
    cohort = seal(STUDY, dict(draft_sha256=digest(draft.model_dump()), purpose=draft.purpose,
        bundle=draft.bundle, policy=draft.policy, history=history['identity'], software=snapshot(Path(__file__).parents[1]),
        rules=rules(draft.purpose, len(rows)), rows=rows, simulation=simulation))
    runtime = seal('copilot-queries-v1', dict(cohort=cohort['identity'],
        queries=[dict(id=r['query_id'], question=r['reference']['question']) for r in rows]))
    updated = exposure([p for p in engine.registry.papers if p['short_id'] in draft.families],
                       engine.record['editions'], [r['question'] for r in runtime['queries']],
                       [row.related for row in draft.questions], draft.families, previous=[history],
                       phases={draft.purpose: cohort['identity']})
    return cohort, runtime, updated


def bind(cohort, runtime):
    verify(cohort, STUDY)
    verify(runtime, 'copilot-queries-v1')
    require(runtime['cohort'] == cohort['identity'] and runtime['queries'] == [
        dict(id=r['query_id'], question=r['reference']['question']) for r in cohort['rows']],
        'Query-only runtime view differs from the reviewed cohort')
    require(cohort['software'] == snapshot(Path(__file__).parents[1]), 'Changed implementation needs a new freeze')


def _claim_search(claims, cohort, runtime):
    """Consume the draft and its normalized questions together before ranking."""
    import fcntl

    claims.mkdir(mode=0o700, parents=True, exist_ok=True)
    markers = [claims / (require_sha256(cohort['draft_sha256']) + '.started')]
    markers.extend(claims / ('question-' + digest(normalized(q['question'])) + '.started')
                   for q in runtime['queries'])
    directory = os.open(claims, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW)
    try:
        # Serialize overlapping cohorts. An interrupted publication may consume
        # markers, but a search cannot begin until every marker is durable.
        fcntl.flock(directory, fcntl.LOCK_EX)
        if any(marker.exists() for marker in markers):
            raise FileExistsError('This blind draft or one of its questions was already used')
        for marker in markers:
            marker.touch(mode=0o600, exist_ok=False)
        os.fsync(directory)
    finally:
        os.close(directory)


def search_once(engine, cohort, runtime, claims):
    """An interrupted blind run stays consumed. Never silently retest a viewed cohort."""
    bind(cohort, runtime)
    require(cohort['purpose'] == 'search' and cohort['rules'] == SEARCH_RULES
            and engine.record['identity'] == cohort['bundle'] and engine.backend == cohort['policy']
            and engine.record['fixture'] == cohort['simulation'], 'Changed search policy')
    _claim_search(claims, cohort, runtime)
    results = {}
    for runtime_query in runtime['queries']:
        result = engine.search(Query(question=runtime_query['question']), allowed=engine.titles)
        results[runtime_query['id']] = result
    rows = []
    for item in cohort['rows']:
        ref = ReferenceContents.model_validate({k: item['reference'][k] for k in ReferenceContents.model_fields})
        result = results[item['query_id']]
        clear = result.request.unresolved_scope
        expected = set(item['paper_ids'])
        wrong_scope = not clear and expected != set(result.request.paper_ids)
        sources = all(p == engine.passage(p.id) and engine.page(p)[p.start:p.end] == p.text
                      and engine.pdf_path(p.edition) for p in result.passages)
        score = coverage(ref, set(result.trace['context_ids']))
        if item['expect'] == 'clarify':
            complete = clear and not result.passages
        elif item['expect'] == 'gap':
            complete = not clear and not wrong_scope and (
                item['missing_paper'] in result.missing or any(
                    cell.paper_id == item['missing_paper'] and cell.property == item['missing_property']
                    and cell.status == 'incomplete' for cell in result.cells))
        else:
            complete = not (clear or result.missing or wrong_scope) and score == 1
        rows.append(dict(question_id=ref.question_id, group=item['group'], stratum=item['stratum'],
                         correct_identity=sources, silent_substitution=wrong_scope, complete=bool(complete),
                         coverage=score, trace=result.trace))
    return score_search(rows, simulation=cohort['simulation'])


def score_search(rows, *, simulation):
    def stats(items):
        return dict(total=len(items), complete=sum(r['complete'] for r in items),
                    rate=sum(r['complete'] for r in items) / len(items) if items else None,
                    failures=[r['question_id'] for r in items if not r['complete']])
    answerable = stats([r for r in rows if r['stratum'] != 'negative'])
    comparisons = stats([r for r in rows if r['stratum'] == 'comparison'])
    negative = stats([r for r in rows if r['stratum'] == 'negative'])
    groups = {k: stats([r for r in rows if r['group'] == k]) for k in sorted({r['group'] for r in rows})}
    passed = (all(r['correct_identity'] and not r['silent_substitution'] for r in rows)
              and len(rows) >= 40 and len(groups) >= 8 and comparisons['total'] >= 16
              and negative['total'] >= 8 and negative['rate'] == 1
              and answerable['rate'] >= .8 and comparisons['rate'] >= .75)
    return dict(quality_met=passed, simulation=simulation, answerable=answerable, comparisons=comparisons,
                negative=negative, groups=groups, rows=rows, wrong_identity=sum(not r['correct_identity'] for r in rows),
                silent_substitutions=sum(r['silent_substitution'] for r in rows))
