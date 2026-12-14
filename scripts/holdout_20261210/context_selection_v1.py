"""Select complementary passages from one ranked candidate list."""
from collections import Counter
from math import log

from rag_lab.knowledge.citations import format_context
from rag_lab.retrieval.bounded_repair import query_terms, word_set
from rag_lab.retrieval.source_aware import requested_sources

VERSION = 'query-coverage-v1'


def select_context(question, docs, registry, count_tokens, *, passages, tokens):
    """Use question text, rank, and passage text and metadata to build a context."""
    if passages <= 0 or tokens <= 0:
        raise ValueError('Context limits must be positive')
    ids = [doc.metadata['id'] for doc in docs]
    if len(set(ids)) != len(ids):
        raise ValueError('Context candidates must have unique passage IDs')
    if not docs:
        return [], ''

    request = requested_sources(question, registry)
    terms = set(query_terms(question, request.explicit_matches))
    words = [word_set(doc.page_content).keys() for doc in docs]
    matches = [frozenset(terms & passage_words) for passage_words in words]
    frequencies = Counter(term for overlap in matches for term in overlap)
    weights = {term: log(1 + (len(docs) - freq + 0.5) / (freq + 0.5)) for term, freq in frequencies.items()}
    total_weight = sum(weights[term] for term in sorted(weights)) or 1.0
    papers = [doc.metadata.get('paper_id') for doc in docs]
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
            requested_paper = papers[i] in missing
            return relevance[i] + 0.5 * novel - 0.25 * redundancy[i] + 0.45 * requested_paper, -i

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
