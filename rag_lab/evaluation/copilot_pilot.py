"""Paired, blinded answer feasibility workflow. No online runner is enabled here."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from math import ceil, log
from random import Random, SystemRandom
from secrets import token_hex
from statistics import mean, variance

from rag_lab.copilot.answers import body_for, check
from rag_lab.copilot.contracts import FrozenCall, preflight, quote
from rag_lab.copilot.scope import Query
from rag_lab.evaluation.copilot_review import ANSWER_RULES, CONFIRMATION_RULES, STUDY, bind, require, rules
from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.judge_v2 import (Case, Passage, Reference, build_request, material_facet_errors,
                                        validate_assessment)
from rag_lab.evaluation.m5 import coverage, request_bytes, seal, unique, verify
from rag_lab.evaluation.m5_analysis import ARMS, analyze, paired


@dataclass(frozen=True)
class Phase:
    """Only calls cross the sender boundary. The map and evidence remain private."""
    kind: str
    calls: tuple[FrozenCall, ...]
    private: dict
    opening: frozenset
    quote: dict
    cohort: str

    def artifacts(self):
        """Separate sealed request bodies from the operator-only arm map."""
        requests = [{**asdict(c), 'body': c.body.decode('utf-8')} for c in self.calls]
        packet = seal('copilot-phase-v1', dict(kind=self.kind, cohort=self.cohort, quote=self.quote,
                      opening=sorted(self.opening), requests=requests))
        mapping = {}
        for key, link in self.private.items():
            row = {k: v for k, v in link.items() if k not in ('result', 'case')}
            if 'result' in link:
                row['result'] = asdict(link['result'])
            if 'case' in link:
                row['case'] = link['case'].model_dump()
            mapping[key] = row
        return packet, seal('copilot-map-v1', dict(phase=packet['identity'], mapping=mapping))

    def operational(self, receipts, *, opening=False):
        """Examine identities and validity counts only. Never look at arm scores."""
        expected = {c.identity for c in self.calls}
        if not set(receipts) <= expected or any(key != r.request for key, r in receipts.items()):
            raise ValueError('Unknown or replacement receipt')
        keys = self.opening if opening else expected
        links = {row['request']: row for row in self.private.values() if 'request' in row}
        bad = []
        for key in keys & receipts.keys():
            if self.kind == 'generation':
                valid = 'missing' not in _visible(links[key], receipts)
            else:
                valid = _grade(links[key], receipts[key])['state'] == 'scored'
            if not valid:
                bad.append(key)
        planned = [row for row in self.private.values() if not opening or row['opening']]
        local = sum('local' in row for row in planned)
        skipped = len(planned) - local - len(keys)
        eligible = len(keys & receipts.keys()) - len(bad)
        remaining = len(keys - receipts.keys())
        target = ANSWER_RULES['minimum_valid_per_phase']
        return dict(requests=len(keys), valid=eligible, missing=len(bad), pending=remaining,
                    local_dispositions=local, excluded_missing_generation=skipped,
                    complete=not remaining, opening=opening,
                    may_continue=(not bad and not remaining and not skipped) if opening
                    else eligible + remaining + local >= target)


def frozen_requests(packet, policy, approved_quote):
    """Only restore exact identities. The durable authority still checks whether each is unsent."""
    verify(packet, 'copilot-phase-v1')
    calls = tuple(FrozenCall(**{**row, 'body': row['body'].encode('utf-8')}) for row in packet['requests'])
    require(calls and all(c.phase == packet['kind'] for c in calls)
            and quote(policy, calls) == packet['quote'] and digest(packet['quote']) == approved_quote
            and set(packet['opening']) <= {c.identity for c in calls}, 'Incorrect phase or quote')
    return calls


def trial_scope(cohort, runtime, engines, policy, *, challenger=None):
    bind(cohort, runtime)
    require(cohort['purpose'] == 'pilot' and cohort['rules'] == ANSWER_RULES
            and len(runtime['queries']) == ANSWER_RULES['questions'], 'Unexpected pilot contract')
    require(set(engines) == set(ARMS) and engines['bm25'].backend == 'bm25'
            and engines['colbert'].backend == cohort['policy'] == 'comparison',
            'Expected scoped BM25 and one comparison challenger')
    for engine in engines.values():
        require(engine.record['identity'] == cohort['bundle']
                and engine.record['fixture'] == cohort['simulation'], 'Unmatched source or fixture mode')
    require(cohort['simulation'] == (policy.mode == 'simulation'), 'Synthetic study cannot authorize live work')
    if not cohort['simulation']:
        require(challenger is not None, 'No qualified challenger')
        verify(challenger, 'copilot-challenger-v1')
        require(challenger['software'] == cohort['software'] and challenger['policy'] == cohort['policy']
                and challenger['candidate_gain'] >= .05 and challenger['preserved'] is True
                and challenger['final_complete'] >= 3 and challenger['approval'] == policy.authorization_sha256,
                'No qualifying search change')
    policy.capacity('generation')
    policy.capacity('judge')


def _phase(kind, todo, private, opening, policy, cohort):
    calls = tuple(todo)
    require(len(private) == 2 * ANSWER_RULES['questions'] and len(calls) <= 64,
            'Missing an arm or too many requests')
    empty = dict(phase=kind, posts=0, gross_micro_usd=0, mode=policy.mode, policy=policy.identity)
    return Phase(kind, calls, private, frozenset(opening), quote(policy, calls) if calls else empty,
                 cohort['identity'])


def prepare_generation(cohort, runtime, engines, policy, *, counter, authorize, challenger=None):
    """Bind the evaluation before exposing only question text to retrieval."""
    trial_scope(cohort, runtime, engines, policy, challenger=challenger)
    calls, links, first = [], {}, set()
    rng = Random(ANSWER_RULES['seed']) if cohort['simulation'] else SystemRandom()
    order = list(runtime['queries'])
    rng.shuffle(order)
    for i, row in enumerate(order):
        require(set(row) == {'id', 'question'}, 'Forbidden runtime input')
        arms = list(ARMS)
        rng.shuffle(arms)
        for arm in arms:
            engine = engines[arm]
            result = engine.search(Query(question=row['question']), allowed=engine.titles)
            ident = token_hex(16)
            link = dict(query_id=row['id'], arm=arm, result=result, opening=i < ANSWER_RULES['initial_pairs'])
            links[ident] = link
            if result.request.unresolved_scope or result.missing or not result.passages:
                link['local'] = result.notice
                continue
            require(authorize(result) is True, 'Unapproved external processing')
            call = preflight(policy, 'generation', ident, body_for(result), principal='pilot',
                             authorization=policy.authorization_sha256, counter=counter)
            link['request'] = call.identity
            if link['opening']:
                first.add(call.identity)
            calls.append(call)
    return _phase('generation', calls, links, first, policy, cohort)


def _visible(link, receipts):
    if 'local' in link:
        return dict(outcome='abstained', answer=link['local'], binding=digest(link['local']))
    receipt = receipts.get(link['request'])
    if not receipt or receipt.state != 'received':
        return dict(missing=receipt.reason if receipt else 'no_generation_receipt')
    try:
        visible = check(link['result'], receipt.text)
    except (ValueError, RecursionError):
        return dict(missing='invalid_generation_schema')
    return dict(outcome=visible.outcome, answer=visible.text, binding=digest(
        [link['request'], receipt.response_sha256, visible.text]))


def prepare_judging(cohort, runtime, generation, receipts, policy, *, counter, authorize):
    """Freeze this separate quote only after final generation dispositions are available."""
    bind(cohort, runtime)
    require(generation.kind == 'generation' and generation.cohort == cohort['identity']
            and generation.quote['mode'] == policy.mode and generation.quote['policy'] == policy.identity
            and cohort['simulation'] == (policy.mode == 'simulation'), 'Wrong phase or mode')
    status = generation.operational(receipts)
    require(status['complete'], 'Finish or explicitly close unsent work first')
    require(generation.operational(receipts, opening=True)['may_continue'] and status['may_continue'],
            'Generation validity check failed')
    questions = unique(cohort['rows'], 'query_id')
    ordered = {call.identity: call for call in generation.calls}
    cases, opening, calls = {}, set(), []
    seen = set()
    for gid, link in generation.private.items():
        query_id, arm = link['query_id'], link['arm']
        question = questions[query_id]
        ref = Reference.model_validate(question['reference'])
        result = link['result']
        require(result.request.question == ref.question and result.trace['bundle'] == cohort['bundle'],
                'Generation context belongs to another question or source')
        require((query_id, arm) not in seen and arm in ARMS, 'Duplicate or foreign arm')
        seen.add((query_id, arm))
        if 'local' in link:
            require(link['local'] == result.notice and result.notice is not None, 'Foreign local disposition')
        else:
            call = ordered[link['request']]
            require(call.attempt == gid and call.body == request_bytes(body_for(result)),
                    'Synthesis evidence differs from the dispatched generation body')
        identity = token_hex(16)
        visible = _visible(link, receipts)
        record = dict(query_id=query_id, generation_id=gid, arm=arm, displayed=visible, opening=link['opening'],
                      retrieval_facet_coverage=coverage(ref, set(result.trace['context_ids'])),
                      candidate_facet_coverage=coverage(ref, set(result.trace['candidate_ids'])))
        cases[identity] = record
        if 'missing' in visible:
            continue
        # Never insert hidden model fields, a retrieval label, gold attributes in
        # the generation prompt, or passages that were absent from this view.
        case = Case(id=identity, generation_sha256=visible['binding'], answer=visible['answer'],
                    outcome=visible['outcome'], visibility='exact_synthesis',
                    evidence=[Passage(**p.label(), text=p.text) for p in result.passages], reference=ref)
        require(authorize(case) is True, 'Unapproved evaluation evidence')
        request = build_request(case, compact=True, verified=True)
        call = preflight(policy, 'judge', identity, request, principal='pilot',
                         authorization=policy.authorization_sha256, counter=counter)
        calls.append(call)
        record.update(case=case, request=call.identity)
        if link['opening']:
            opening.add(call.identity)
    rng = Random(ANSWER_RULES['seed'] + 1) if cohort['simulation'] else SystemRandom()
    rng.shuffle(calls)
    calls.sort(key=lambda c: c.identity not in opening)
    return _phase('judge', calls, cases, opening, policy, cohort)


def _grade(record, receipt):
    visible = record['displayed']
    base = dict(state='missing', critical_error=None, facet_correctness=None,
                outcome=visible.get('outcome'), candidate_facet_coverage=record['candidate_facet_coverage'],
                retrieval_facet_coverage=record['retrieval_facet_coverage'])
    if 'missing' in visible:
        return dict(base, reason=visible['missing'])
    case = record['case']
    missed = case.reference.answerability == 'answerable' and case.outcome == 'abstained'
    if missed:
        base['facet_correctness'] = 0.
    if not receipt or receipt.state != 'received':
        return dict(base, reason=receipt.reason if receipt else 'no_judge_receipt')
    try:
        parsed, values = validate_assessment(case, receipt.text, compact=True, verified=True)
    except (ValueError, TypeError, RecursionError):
        return dict(base, reason='invalid_judgment')
    values['critical_error'] |= bool(material_facet_errors(case, parsed))
    if missed:
        values['facet_correctness'] = 0.
    return {**base, **values, 'state': 'scored', 'assessment': parsed}


def summarize_trial(cohort, judging, receipts):
    """No missing pair is discarded from the bounds or from the review queue."""
    verify(cohort, STUDY)
    require(judging.kind == 'judge' and judging.cohort == cohort['identity'], 'Wrong assessment phase')
    status = judging.operational(receipts)
    initial = judging.operational(receipts, opening=True)
    questions = unique(cohort['rows'], 'query_id')
    pairs, groups, audit = {}, {}, {}
    for jid, record in judging.private.items():
        q = questions[record['query_id']]
        ref = q['reference']
        key = ref['question_id']
        groups[key] = q['group']
        pair = pairs.setdefault(key, dict(question_id=key, paper_ids=q['paper_ids'],
            premise_reversal=q['stratum'] == 'reversal', stratum=q['stratum'],
            answerability=ref['answerability'], arms={}))
        grade = _grade(record, receipts.get(record.get('request')))
        pair['arms'][record['arm']] = grade
        audit[jid] = dict(question=key, grade=grade, visible=record['displayed'],
                          case=record['case'].model_dump() if 'case' in record else None)
    rows = list(pairs.values())
    report = analyze(rows, clusters=groups)
    report['subgroups'] = {}
    for stratum in ('comparison', 'ordinary', 'neutral', 'reversal', 'negative'):
        subset = [r for r in rows if r['stratum'] == stratum]
        report['subgroups'][stratum] = dict(planned=len(subset),
            correctness=paired(subset, 'facet_correctness', groups) if stratum != 'negative' else None,
            critical_error=paired(subset, 'critical_error', groups))
    report['valid'] = sum(entry['grade']['state'] == 'scored' for entry in audit.values())
    report['validity_met'] = initial['may_continue'] and status['complete'] and status['may_continue']
    report['decision_checks']['operational_validity'] = report['validity_met']
    if not report['validity_met'] or cohort['simulation']:
        report['decision'] = 'advancement_not_established'
    report['simulation'] = cohort['simulation']
    report['release'] = 'human_audit_and_independent_confirmation_required'
    return report, rows, audit


def review_sample(audit):
    """Select all mandatory cases plus a prespecified quarter of the rest."""
    by_question = defaultdict(list)
    for jid, entry in audit.items():
        by_question[entry['question']].append(jid)
    required = set()
    for keys in by_question.values():
        grades = [audit[k]['grade'] for k in keys]
        if len({(g.get('facet_correctness'), g.get('critical_error'), g.get('disposition'),
                 g.get('citation_precision'), g.get('citation_completeness')) for g in grades}) != 1:
            required.update(keys)
        for key, grade in zip(keys, grades, strict=True):
            if grade['state'] != 'scored' or grade['critical_error'] or grade['outcome'] == 'abstained':
                required.add(key)
    rng = Random(ANSWER_RULES['seed'])
    remaining = sorted(set(audit) - required)
    sampled = rng.sample(remaining, ceil(ANSWER_RULES['review_fraction'] * len(remaining)))
    keys = sorted(required | set(sampled))
    rng.shuffle(keys)
    rows = [dict(id=k, case=audit[k]['case'], judgment=audit[k]['grade'].get('assessment'),
                 missing=audit[k]['grade'].get('reason')) for k in keys]
    return seal('copilot-human-audit-v1', dict(rows=rows, mandatory=len(required), random=len(sampled)))


def disagreement(packet, reviews):
    verify(packet, 'copilot-human-audit-v1')
    require(len(reviews) >= 2 and len({r['reviewer'].strip().casefold() for r in reviews}) == len(reviews),
            'Missing independent human checks')
    rows = unique(packet['rows'], 'id')
    maps = []
    for review in reviews:
        decisions = unique(review['rows'], 'id')
        require(review['reviewer'].strip() and review['packet'] == packet['identity']
                and decisions.keys() == rows.keys(), 'Incomplete or unbound checks')
        require(all(d['decision'] in ('agree', 'disagree', 'unresolved') for d in decisions.values()),
                'Missing decision')
        maps.append(decisions)
    disagreements = [k for k in rows if len({m[k]['decision'] for m in maps}) != 1]
    pending = [k for k in rows if any(m[k]['decision'] != 'agree' for m in maps)]
    return dict(total=len(rows), disagreement=len(disagreements), pending=pending)


def zero_event_upper(sizes):
    """Conservative question-weighted bound via independent any-event clusters.

    The product of no-event probabilities is at most (1 - mean cluster risk)^G.
    Inflate by the maximum relative cluster size for unequal question weights.
    """
    if not sizes or any(type(n) is not int or n <= 0 for n in sizes):
        return None
    n = len(sizes)
    return min(1., n * max(sizes) / sum(sizes) * (1 - .05 ** (1/n)))


def design_confirmation(rows, groups, *, arm='colbert', half_width=.03):
    """Planning approximation, not a power claim. Report missingness and design effect."""
    primary = [r for r in rows if r['answerability'] == 'answerable']
    observed = [(groups[r['question_id']], r['arms'][arm].get('facet_correctness')) for r in primary]
    kept = [(key, value) for key, value in observed if value is not None]
    count, n = len(kept), len(primary)
    clusters = Counter(key for key, _ in kept)
    minimum_groups = int(log(.05)/log(.97)) + 1
    if count < 2 or len(clusters) < 2:
        return dict(estimate=None, min_balanced_independent_groups=minimum_groups)
    avg = mean(v for _, v in kept)
    sample_var = variance(v for _, v in kept)
    residuals = defaultdict(float)
    for key, value in kept:
        residuals[key] += value - avg
    g = len(residuals)
    robust = g / (g-1) * sum(x*x for x in residuals.values()) / count**2
    design = max(1., robust * count / sample_var) if sample_var else max(clusters.values())
    use_var = sample_var or .25
    needed = ceil(1.96**2 * use_var * design / half_width**2 / (count/n))
    return dict(estimate=max(needed, minimum_groups), observed_variance=sample_var,
                missing_fraction=1-count/n, observed_groups=g, half_width=half_width,
                design_effect=design, min_balanced_independent_groups=minimum_groups,
                precision_only=needed)


def confirmation(rows, groups, *, arm='colbert', unresolved=(), human_complete=False):
    """Compute absolute thresholds. This calculation cannot authorize a release."""
    keys = [r['question_id'] for r in rows]
    require(rows and len(set(keys)) == len(keys) and set(keys) == set(groups), 'Invalid confirmation units')
    cases = [r['arms'][arm] for r in rows]
    limits = CONFIRMATION_RULES
    answerable = [r['arms'][arm] for r in rows if r['answerability'] == 'answerable']
    negatives = [r for r in rows if r['answerability'] != 'answerable']
    answered = [r for r in cases if r.get('outcome') == 'answered']
    rates, conditions = {}, {}
    for label, values, limit in (
        ('correctness', [0 if c.get('outcome') == 'abstained' else c.get('facet_correctness')
                         for c in answerable], limits['correctness']),
        ('citation_precision', [c.get('citation_precision') for c in answered], limits['citation_precision']),
        ('citation_completeness', [c.get('citation_completeness') for c in answered], limits['citation_completeness']),
        ('negative_handling', [int(r['arms'][arm].get('disposition') == (
            'appropriate_partial' if r['answerability'] == 'partial' else 'appropriate_abstention'))
                               for r in negatives], limits['negative_handling']),
        ('answered_when_warranted', [int(c.get('outcome') == 'answered') for c in answerable],
         1 - limits['inappropriate_abstentions']),
    ):
        require(all(v is None or (type(v) in (int, float) and 0 <= v <= 1) for v in values),
                'Invalid confirmation score')
        lower = mean(0 if v is None else v for v in values) if values else None
        rates[label] = dict(lower=lower, total=len(values), missing=values.count(None))
        conditions[label] = lower is not None and lower >= limit
    sizes = Counter(groups[r['question_id']] for r in rows)
    zero = bool(cases) and all(c.get('state') == 'scored' and c.get('critical_error') is False for c in cases)
    upper = zero_event_upper(list(sizes.values())) if zero else None
    conditions.update(critical=zero and upper is not None and upper < limits['upper_critical_exclusive'],
                      independent_review=bool(human_complete and not unresolved))
    return dict(rates=rates, conditions=conditions, groups=len(sizes), critical_upper_95=upper,
                meets_absolute_thresholds=all(conditions.values()), release_authorized=False)


def assess_confirmation(cohort, runtime, history, rows, audit, reviews, *, arm='colbert'):
    """Check a separately reviewed study. Never use the pilot as the confirmation."""
    from rag_lab.evaluation.copilot_review import EXPOSURES
    bind(cohort, runtime)
    verify(history, EXPOSURES)
    require(cohort['purpose'] == 'confirmation' and cohort['history'] == history['identity']
            and 'pilot' in history['phases'] and not cohort['simulation']
            and cohort['rules'] == rules('confirmation', len(rows)), 'Need a separate blind confirmation')
    units = {r['reference']['question_id']: r for r in cohort['rows']}
    require(set(unique(rows, 'question_id')) == units.keys(), 'Incomplete confirmation')
    for row in rows:
        unit = units[row['question_id']]
        require(row['answerability'] == unit['reference']['answerability']
                and row['paper_ids'] == unit['paper_ids'] and arm in row['arms'],
                'Changed confirmation strata')
    by_question = Counter(entry['question'] for entry in audit.values())
    require(by_question == Counter({k: len(row['arms']) for k, row in unique(rows, 'question_id').items()}),
            'Incomplete human audit population')
    for row in rows:
        expected = sorted(digest(g) for g in row['arms'].values())
        present = sorted(digest(e['grade']) for e in audit.values() if e['question'] == row['question_id'])
        require(expected == present, 'Human checks do not cover these grades')
    checks = disagreement(review_sample(audit), reviews)
    report = confirmation(rows, {k: unit['group'] for k, unit in units.items()}, arm=arm,
                          human_complete=True, unresolved=checks['pending'])
    return dict(report, review=checks, cohort=cohort['identity'])
