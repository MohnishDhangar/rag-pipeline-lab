"""Reserve part of the comparison budget for fragments on the same physical page."""
from collections import Counter, defaultdict
import re
from time import perf_counter

from rag_lab.retrieval.bounded_repair import Selection, pack_context, query_terms
from rag_lab.retrieval.comparison_evidence import divide_budget, interleave
from rag_lab.retrieval.property_evidence import QUANTITY, complementary

VERSION = 'comparison-adjacent-v2'
SEED_DEPTH = 14
DEFINITION = re.compile(r'\b(?:defined as|we (?:can )?define|is (?:given by|expressed as|computed as|'
                        r'calculated as))\b', re.I)
QUALIFIER = re.compile(r'\b(?:only|unless|if|except|exactly|fails?|failure)\b', re.I)


def linked_pair(clause, group, additions):
    """Connect a newly retrieved definition to a qualification elsewhere in the paper.

    Avoid treating the text duplicated at overlapping chunk edges as corroboration.
    Use local document frequency so the paper's common vocabulary cannot dominate.
    """
    terms = set(query_terms(clause))
    texts = [' '.join(doc.page_content.split()) for doc in group]
    words = [set(query_terms(t)) for t in texts]
    frequency = Counter(w for terms_in_doc in words for w in terms_in_doc)
    best, pair = 1, ()
    for i, definition in enumerate(group):
        if (definition.metadata['id'] not in additions or not DEFINITION.search(texts[i])
                or not terms.intersection(words[i])):
            continue
        for j, other in enumerate(group[1:], 1):
            if (definition.metadata['pdf_page_number'] == other.metadata['pdf_page_number']
                    or not QUALIFIER.search(texts[j])):
                continue
            shared = {w for w in words[i] & words[j]
                      if w.isalpha() and len(w) >= 4 and 2 * frequency[w] <= len(group)}
            if len(shared) > best:
                best, pair = len(shared), (definition, other)
    return pair


def select(request, candidates, additions, count, *, methods=None, targeted=()):
    """Keep the top per source and measurement selection. Test links for conceptual pairs."""
    if len(request.paper_ids) != 2:
        return complementary(request, candidates, count, measured=True)
    groups = []
    for paper in request.paper_ids:
        group = [d for d in candidates if d.metadata['paper_id'] == paper]
        fields = [n for n in request.needs if n.paper_id == paper]
        if any(QUANTITY.search(n.property) or 'weight' in n.property.casefold() for n in fields):
            return complementary(request, candidates, count, measured=True)
        pair = methods.pair(paper, group, fields[0].clause) if paper in targeted else ()
        pair = pair or linked_pair(fields[0].clause, group, additions)
        groups.append(group[:1] + list(pair) + [d for d in group[1:] if d not in pair])
    return pack_context(interleave(groups), count, passages=6, tokens=4000)


class PageIndex:
    """Metadata only. No secondary ranking or inspection of off-budget passage text."""

    def __init__(self, docs):
        groups = defaultdict(list)
        for pid, doc in docs.items():
            m = doc.metadata
            key = m['paper_id'], m['pdf_sha256'], m['pdf_page_number']
            groups[key].append((m['char_start'], pid))
        self.edges = {}
        for key, group in groups.items():
            ordered = [pid for _, pid in sorted(group)]
            for i, pid in enumerate(ordered):
                before = ordered[i-1:i] if i else []
                self.edges[pid] = key, ordered[i+1:i+2] + before

    def neighbors(self, seeds, paper, depth):
        # Prefer the body over the title page. Take one continuation per page
        # before a second from the same page. Break ties by seed rank.
        by_page = defaultdict(list)
        for pid in seeds:
            key, adjacent = self.edges[pid]
            if key[0] != paper:
                raise ValueError('Out-of-scope seed')
            by_page[key].extend(i for i in adjacent if i not in seeds)
        ranked = [by_page[key] for key in sorted(by_page, key=lambda k: k[2] == 1)]
        return list(dict.fromkeys(interleave(ranked)))[:depth]

    def extend(self, seed, request, docs, count, *, methods=None, structure=None):
        papers = request.paper_ids
        calls = list(seed.trace['lookups'])
        if (len(papers) < 2 or request.unresolved_scope
                or sum(c['requested'] for c in calls) != SEED_DEPTH):
            raise ValueError('Expected a resolved comparison and a bounded primary lookup')
        primary = seed.trace['candidate_ids']
        groups = {p: [] for p in papers}
        for pid in primary:
            paper = self.edges[pid][0][0]
            if paper not in groups:
                raise ValueError('Out-of-scope seed')
            groups[paper].append(pid)
        extra, targeted = [], []
        limits = dict(divide_budget(SEED_DEPTH, papers))
        for paper, total in divide_budget(20, papers):
            k = total - limits[paper]
            if not k:
                continue
            start = perf_counter()
            # Merge metadata priorities before fetching any reserved text.
            clause = next(n.clause for n in request.needs if n.paper_id == paper)
            headings = methods.lookup(paper, clause, groups[paper], k) if methods else []
            if headings:
                targeted.append(paper)
            overview = structure.overview(paper, request, groups[paper], k) if structure and not headings else []
            neighbors = self.neighbors(groups[paper], paper, k)
            focused = structure.reserve(paper, request, groups[paper], k) if structure else []
            # Keep two slots for a linked heading and definition when possible.
            hits = list(dict.fromkeys(headings[:2] + focused + headings + overview + neighbors))[:k]
            extra.append(hits)
            kind = 'method_section' if headings else 'overview' if overview else 'same_page'
            if focused and set(hits).intersection(focused):
                kind = 'field'
            calls.append(dict(kind=kind, paper=paper, seed_ids=groups[paper],
                              query=clause if kind == 'method_section' else request.question, requested=k, returned_ids=hits,
                              latency_ms=(perf_counter() - start) * 1000))
        ids = primary + interleave(extra)
        chosen, context = select(request, [docs[pid] for pid in ids], set(ids) - set(primary), count,
                                 methods=methods, targeted=targeted)
        return Selection(chosen, context, dict(version='method-sections-v1' if methods else VERSION,
                                               candidate_ids=ids, lookups=calls))
