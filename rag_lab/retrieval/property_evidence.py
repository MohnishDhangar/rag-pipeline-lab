"""Exposed development experiment. No model generation, corpus-specific rules or references."""
from __future__ import annotations

import re
from time import perf_counter

from rag_lab.retrieval.bounded_repair import Selection, pack_context, query_terms, word_set
from rag_lab.retrieval.comparison_evidence import divide_budget, interleave

CANDIDATE = 'property-depth-v1'
RESERVED = 'property-reserve-v2'
SELECTOR = 'complementary-numeric-v1'
MEASURED = 'complementary-measurements-v2'
MARKER = re.compile(r'\[[\d,–—\s-]+\]|\b(?:fig(?:ure)?s?|tables?|pages?|eq(?:uation)?s?|'
                    r'sections?|chapters?|refs?)\.?\s*\(?\d+(?:\.\d+)*\)?|\(\d+\)', re.I)
QUANTITY = re.compile(r'\b(?:counts?|number of|how many|how much|amounts?|sizes?|sampling points?|'
                      r'temperature|durations?|times?|rates?|magnitudes?|percentages?)\b', re.I)
VALUE = re.compile(r'(?<!\w)[+−-]?(?:\d[\d,]*\.?\d*|\.\d+)(?:[Ee][+−-]?\d+)?')
# Only shorten the interrogative lead. Leave equations, numbers, units and
# negations untouched. Every focused field retains its full local clause.
LEAD = re.compile(r'^(?:compare|contrast|what|which|how|why|where|when)\s+(?:(?:do|does|is|are|the)\s+)*', re.I)


def focus(need):
    clause = need.clause.strip()
    if need.property in clause and need.property != clause:
        return need.property + ' — ' + clause
    return LEAD.sub('', clause) or clause


def allocation(request, paths, depth=20):
    """Round-robin among papers, then fields, then paths. No backfill on duplicates."""
    if not 0 < depth <= 20 or request.unresolved_scope or not request.paper_ids:
        raise ValueError('Need a resolved, bounded request')
    planned, skipped = [], []
    limits = dict(divide_budget(depth, request.paper_ids))
    for paper in request.paper_ids:
        fields = [n for n in request.needs if n.paper_id == paper]
        share = limits.get(paper, 0)
        skipped.extend((paper, n.property) for n in fields[share:])
        if not fields or not paths.get(paper):
            raise ValueError('Missing field or authorized source')
        by_field = []
        for need, n in divide_budget(share, fields):
            by_field.append([(paper, need.property, source, focus(need), k)
                             for source, k in divide_budget(n, sorted(paths[paper]))])
        planned.append(interleave(by_field))
    return interleave(planned), skipped


def reserve_allocation(request, paths, depth=20):
    """Reserve enough of the unchanged lookup to fill six slots, then target fields.

    Half of remaining depth stays on that original lookup to protect late matches.
    A scoped clause is already present in request.needs, including exclusions.
    """
    planned, skipped = [], []
    for paper, k in divide_budget(depth, request.paper_ids):
        fields = [n for n in request.needs if n.paper_id == paper]
        if not fields or not paths.get(paper):
            raise ValueError('Missing field or authorized source')
        keep = min(k, (6 + len(request.paper_ids) - 1) // len(request.paper_ids))
        budget = (k - keep) // 2
        original = fields[0].clause
        lookups = [(paper, None, path, original, n)
                   for path, n in divide_budget(k - budget, sorted(paths[paper]))]
        skipped.extend((paper, n.property) for n in fields[budget:])
        for need, n in divide_budget(budget, fields):
            # Put the question first when a premise precedes it. Keep the complete
            # premise, including conditions and negation, in this same lookup.
            prefix, _, tail = original.rpartition('. ')
            target = (tail + ' ' + prefix + '.' if prefix and tail.endswith('?') else focus(need))
            lookups.extend((paper, need.property, path, target, share)
                           for path, share in divide_budget(n, sorted(paths[paper])))
        planned.append(lookups)
    return interleave(planned), skipped


def retrieve(retriever, request, permitted_sources, *, reserve=False):
    """Run only the independent paper/property lookup treatment."""
    plan, skipped = (reserve_allocation if reserve else allocation)(request, retriever.paths)
    groups, calls = [], []
    for paper, field, source, question, k in plan:
        if source not in permitted_sources:
            raise ValueError('Out-of-scope source')
        start = perf_counter()
        docs = retriever.store.similarity_search(question, k=k, filter={'source': source},
                                                  permitted_sources=permitted_sources)
        if len(docs) > k or any(d.metadata['paper_id'] != paper or d.metadata['source'] != source for d in docs):
            raise ValueError('Invalid constrained retrieval result')
        calls.append(dict(paper=paper, property=field, query=question, source=source, requested=k,
                          returned_ids=[d.metadata['id'] for d in docs], latency_ms=1000 * (perf_counter()-start)))
        groups.append(docs)
    pool = {}
    # In v2, order the original scoped list before any additional field matches.
    for doc in (sum(groups, []) if reserve else interleave(groups)):
        pool.setdefault(doc.metadata['id'], doc)
    docs = list(pool.values())
    front = interleave([[d for d in docs if d.metadata['paper_id'] == p] for p in request.paper_ids])
    chosen, context = pack_context(front, retriever.count, passages=6, tokens=4000)
    return Selection(chosen, context, dict(version=RESERVED if reserve else CANDIDATE,
                                           lookups=calls, skipped=skipped, candidate_ids=list(pool)))


def _near_numbers(doc, terms, *, measured=False):
    # Distinguish measurement-bearing sentences from introductions and from
    # lists of references. Keep the original passage for display and synthesis.
    text = MARKER.sub(' ', doc.page_content) if measured else doc.page_content
    windows = [text[max(0, m.start()-140):m.end()+140] for m in VALUE.finditer(text)]
    strongest = max((len(terms & word_set(w).keys()) for w in windows), default=0)
    return strongest, len(terms & word_set(text).keys())


def complementary(request, docs, count, *, measured=False):
    """On identical candidates fill field gaps while protecting each paper's top hit."""
    groups = []
    for paper in request.paper_ids:
        group = [d for d in docs if d.metadata['paper_id'] == paper]
        if not group:
            continue
        first, rest = group[:1], group[1:]
        for need in request.needs:
            if need.paper_id != paper or not rest:
                continue
            field = need.property if need.property != request.question else need.clause
            if not QUANTITY.search(field):
                continue
            terms = set(query_terms(field, request.explicit_matches))
            # Avoid making ancillary qualifications outweigh the requested quantity.
            terms.update(query_terms(need.clause.split('. ')[0], request.explicit_matches))
            pick = max(rest, key=lambda doc: _near_numbers(doc, terms, measured=measured))
            if _near_numbers(pick, terms, measured=measured)[0] >= 2:
                first.append(pick)
                rest.remove(pick)
        groups.append(first + rest)
    front = interleave(groups)
    outside = [d for d in docs if d.metadata['paper_id'] not in request.paper_ids]
    return pack_context(front + outside, count, passages=6, tokens=4000)
