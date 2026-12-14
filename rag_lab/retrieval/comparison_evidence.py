"""Budgeted ColBERT retrieval and packing for scientific comparisons."""
from collections import defaultdict
from hashlib import sha256
from itertools import zip_longest
import re
from time import perf_counter_ns
import unicodedata

from rag_lab.retrieval.bounded_repair import Selection, pack_context, query_terms
from rag_lab.retrieval.context_selection import select_context
from rag_lab.retrieval.provenance import ProvenanceStore
from rag_lab.retrieval.scoped_colbert import remove_source_mentions
from rag_lab.retrieval.source_aware import requested_sources

VERSION = 'comparison-evidence-v2'
MODES = ('global', 'scoped_raw', 'scoped_clean', 'comparison')
ATTRIBUTED_CLAIM = re.compile(
    r'\b(?:claims?|concludes?|alleges?|asserts?|describes?|says|is it (?:true|correct)|'
    r'does (?:this|that) (?:mean|imply))\b', re.I)
CONJUNCTION = re.compile(r',?\s+(?:and|whereas|while|versus)\s+', re.I)


def interleave(groups):
    return [item for group in zip_longest(*groups) for item in group if item is not None]


def divide_budget(depth, groups):
    base, extra = divmod(depth, len(groups))
    return [(group, base + int(index < extra)) for index, group in enumerate(groups) if index < depth]


def partial_comparison(question, request):
    """A named paper paired with an unrecognized proper name needs the global pool."""
    if len(request.paper_ids) != 1 or not request.explicit_matches:
        return False
    alias = re.escape(request.explicit_matches[0])
    conjunction = r'\s+(?i:and|versus|vs\.?|with)\s+'
    peer = r'[A-Z][\w-]*'
    return bool(re.search(rf'\b(?:(?i:{alias}){conjunction}{peer}|{peer}{conjunction}(?i:{alias}))\b', question))


def comparison_queries(question, request):
    """Keep the shared question stem and the modifiers attached to each named paper."""
    cleaned = remove_source_mentions(question, request.explicit_matches)
    queries = dict.fromkeys(request.paper_ids, cleaned if query_terms(cleaned) else question)
    if len(request.paper_ids) != 2 or len(request.explicit_matches) != 2:
        return queries
    positions = []
    for paper, alias in zip(request.paper_ids, request.explicit_matches, strict=True):
        match = re.search(r'(?<!\w)' + re.escape(alias) + r"(?:['’]s)?(?!\w)", question, re.I)
        if match is None:
            return queries
        positions.append((match.start(), match.end(), paper))
    (a, b, first), (c, d, second) = sorted(positions)
    connectors = list(CONJUNCTION.finditer(question, b, c))
    if not connectors:
        return queries
    split = connectors[-1]
    detail = question[b:split.start()].strip()
    if detail and query_terms(detail):
        # Preserve shared follow-up instructions and scientific qualifications.
        suffix, separator, instruction = question[d:].partition('. ')
        if re.search(r'\b(?:not|never|except|without|unless|only)\b|[<>≤≥±]', detail + ' ' + suffix, re.I):
            return queries
        tail = separator + instruction
        queries[first] = ' '.join((question[:a] + ' ' + detail + tail).split())
        queries[second] = ' '.join((question[:a] + ' ' + question[split.end():c] + ' ' + suffix + tail).split())
    return queries


class ComparisonEvidenceRetriever:
    def __init__(self, store, registry, count_tokens):
        self.store = store if isinstance(store, ProvenanceStore) else ProvenanceStore(store, registry)
        self.registry = registry
        self.count = count_tokens
        self.paths = defaultdict(set)
        for meta in self.store.base.id_to_metadata.values():
            path = meta.get('source')
            paper = registry.resolve(path) or meta.get('paper_id')
            if path and paper:
                self.paths[paper].add(path)

    def retrieve(self, question, *, mode='comparison', depth=20, passages=6, tokens=4000, request=None,
                 permitted_sources=None, focused=False, count_tokens=None):
        count = self.count if count_tokens is None else count_tokens
        if mode not in MODES or min(depth, passages, tokens) <= 0:
            raise ValueError('Unsupported retrieval policy or invalid limits')
        normalized = ' '.join(unicodedata.normalize('NFKC', question).split())
        resolved = request is not None
        request = request or requested_sources(normalized, self.registry)
        if resolved and request.question != question:
            raise ValueError('Question and resolved scope differ')
        papers = request.paper_ids
        partial = (request.unresolved_scope or any(not self.paths.get(p) for p in papers)
                   or (not resolved and mode == 'comparison' and partial_comparison(normalized, request)))
        scoped = bool(papers and not partial)
        guard = mode == 'comparison' and bool(ATTRIBUTED_CLAIM.search(question))
        # A title can also be a method name inside a table. Keep both method
        # names in the frozen raw lookup while honoring the resolved source.
        raw_peer = (mode == 'comparison' and resolved and scoped and not request.selected
                    and partial_comparison(normalized, request))
        if mode == 'global' or not scoped or raw_peer or (guard and not getattr(request, 'selected', ())):
            plan = [(None, question, depth)]
        else:
            cleaned = remove_source_mentions(normalized, request.explicit_matches)
            queries = dict.fromkeys(papers, normalized if mode == 'scoped_raw' or not query_terms(cleaned) else cleaned)
            if mode == 'comparison':
                queries = comparison_queries(normalized, request)
                if focused and resolved:
                    from rag_lab.retrieval.scientific_focus import primary_queries
                    queries = primary_queries(request)
            by_paper = []
            for paper, paper_budget in divide_budget(depth, papers):
                paths = divide_budget(paper_budget, sorted(self.paths[paper]))
                by_paper.append([(path, queries[paper], k) for path, k in paths])
            plan = interleave(by_paper)

        calls, rankings = [], []
        paired = None
        if (focused and len(plan) == 2 and plan[0][2] == plan[1][2] and all(p[0] for p in plan)
                and callable(getattr(self.store.base, 'similarity_search_pair', None))):
            start = perf_counter_ns()
            paired = self.store.similarity_search_pair([(path, query) for path, query, _ in plan],
                                                       k=plan[0][2], permitted_sources=permitted_sources)
            # Log the shared wall time once, apportioned across both charged lookups.
            shared_ms = (perf_counter_ns() - start) / 1e6
            if len(paired) != len(plan):
                raise ValueError('Incomplete paired source response')
        for index, (path, query, k) in enumerate(plan):
            if paired is None:
                start = perf_counter_ns()
                options = {'filter': {'source': path}} if path else {}
                if permitted_sources is not None:
                    options['permitted_sources'] = permitted_sources
                docs = self.store.similarity_search(query, k=k, **options)
                elapsed = (perf_counter_ns() - start) / 1e6
            else:
                docs = paired[index]
                elapsed = shared_ms / len(plan)
            ids = [doc.metadata['id'] for doc in docs]
            if len(ids) > k or (path and any(d.metadata.get('source') != path for d in docs)):
                raise ValueError('Backend exceeded the allocated lookup depth or source filter')
            calls.append(dict(query=query, source=path, requested=k, returned_ids=ids, latency_ms=elapsed))
            if paired is not None:
                calls[-1]['shared_batch'] = True
            rankings.append(docs)
        unique = {}
        for doc in interleave(rankings):
            unique.setdefault(doc.metadata['id'], doc)
        candidates = list(unique.values())
        start = perf_counter_ns()
        if raw_peer:
            local = [doc for doc in candidates if doc.metadata.get('paper_id') in papers]
            selected, context = pack_context(local, count, passages=passages, tokens=tokens)
        elif mode == 'comparison' and scoped and (len(papers) > 1 or guard):
            # Preserve the retriever's order within each paper. Applying lexical
            # novelty to an asserted premise can favor restatements of that claim.
            per_paper = [[d for d in candidates if d.metadata.get('paper_id') == paper] for paper in papers]
            front = interleave(per_paper)
            outside = [d for d in candidates if d.metadata.get('paper_id') not in papers]
            selected, context = pack_context(front + outside, count, passages=passages, tokens=tokens)
        elif mode == 'comparison' and partial:
            selected, context = pack_context(candidates, count, passages=passages, tokens=tokens)
        else:
            selected, context = select_context(question, candidates, self.registry, count,
                                               passages=passages, tokens=tokens, request=request)
        return Selection(selected, context, dict(
            version=VERSION, mode=mode, requested_papers=list(papers), unresolved_scope=partial,
            attributed_claim=guard, lookups=calls, candidate_ids=list(unique),
            context_ids=[doc.metadata['id'] for doc in selected], context_wordpieces=count(context),
            context_sha256=sha256(context.encode()).hexdigest(), packing_ms=(perf_counter_ns()-start)/1e6,
        ))
