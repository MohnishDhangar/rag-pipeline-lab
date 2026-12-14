"""Select complementary passages from one ranked candidate list."""
from collections import Counter
from math import log
import re

from rag_lab.knowledge.citations import format_context
from rag_lab.retrieval.bounded_repair import query_terms, word_set
from rag_lab.retrieval.source_aware import requested_sources

VERSION = 'source-scoped-coverage-v2'


def select_context(question, docs, registry, count_tokens, *, passages, tokens, request=None):
    """Use question text, rank, and passage text and metadata to build a context."""
    if passages <= 0 or tokens <= 0:
        raise ValueError('Context limits must be positive')
    ids = [doc.metadata['id'] for doc in docs]
    if len(set(ids)) != len(ids):
        raise ValueError('Context candidates must have unique passage IDs')
    if not docs:
        return [], ''

    request = request or requested_sources(question, registry)
    terms = set(query_terms(question, request.explicit_matches))
    words = [word_set(doc.page_content).keys() for doc in docs]
    matches = [frozenset(terms & passage_words) for passage_words in words]
    frequencies = Counter(term for overlap in matches for term in overlap)
    weights = {term: log(1 + (len(docs) - freq + 0.5) / (freq + 0.5)) for term, freq in frequencies.items()}
    total_weight = sum(weights[term] for term in sorted(weights)) or 1.0
    papers = [
        doc.metadata.get('paper_id') or (registry.resolve(doc.metadata.get('source')) if registry else None)
        for doc in docs
    ]
    requested = set(request.paper_ids)

    def weighted_overlap(matched):
        return sum(weights[term] for term in sorted(matched)) / total_weight

    relevance = [6 / (6 + i) + weighted_overlap(matched) for i, matched in enumerate(matches)]
    available = list(range(len(docs)))
    selected = []
    covered_terms, covered_papers = set(), set()
    redundancy = [0.0] * len(docs)
    rendered = [format_context(doc) for doc in docs]
    context = ''
    while available and len(selected) < passages:
        missing = requested - covered_papers

        def priority(i):
            novel = weighted_overlap(matches[i] - covered_terms)
            score = relevance[i] + 0.5 * novel - 0.25 * redundancy[i]
            # Represent each named paper first, then keep filling from named sources.
            return papers[i] in missing, papers[i] in requested, score, -i

        best = max(available, key=priority)
        available.remove(best)
        candidate = '\n\n'.join(filter(None, (context, rendered[best])))
        if count_tokens(candidate) > tokens:
            continue
        context = candidate
        selected.append(docs[best])
        covered_terms.update(matches[best])
        covered_papers.add(papers[best])
        for i in available:
            if papers[i] and papers[i] == papers[best]:
                overlap = len(words[i] & words[best]) / max(1, min(len(words[i]), len(words[best])))
                redundancy[i] = max(redundancy[i], overlap)

    return selected, context


def with_preceding_context(chosen, candidates, count_tokens, *, question="", tokens=4000):
    """Use the last slot to restore the opening of a top-ranked passage.

    PDF chunks often start halfway through an argument. Prefer the immediately
    overlapping predecessor of either leading excerpt. Keep an already selected
    same-page pair intact. Never read text outside the original candidate pool.
    """
    from rag_lab.retrieval.bounded_repair import pack_context

    def page(d):
        m = d.metadata
        return m['paper_id'], m['pdf_sha256'], m['pdf_page_number']

    def pack(group):
        return pack_context(group, count_tokens, passages=6, tokens=tokens)

    # A caption, equation or result table can be far from its in-text reference.
    locator = re.search(r'\b(?:fig(?:ure)?s?|tables?|eq(?:uation)?s?|sections?|pages?)\.?\s*\(?\d', question, re.I)
    if locator or len(chosen) != 6 or any(page(d) == page(chosen[-1]) for d in chosen[:-1]):
        return pack(chosen)
    seen = {d.metadata['id'] for d in chosen}
    options = []
    for anchor in chosen[:2]:
        start = anchor.metadata['char_start']
        previous = [d for d in candidates if page(d) == page(anchor)
                    and d.metadata['char_start'] < start < d.metadata['char_end']]
        if previous:
            before = max(previous, key=lambda d: d.metadata['char_start'])
            if before.metadata['id'] not in seen:
                options.append(before)
    if options:
        terms = set(query_terms(question))
        before = max(options, key=lambda d: len(terms.intersection(word_set(d.page_content))))
        return pack([*chosen[:-1], before, chosen[-1]])
    return pack(chosen)
