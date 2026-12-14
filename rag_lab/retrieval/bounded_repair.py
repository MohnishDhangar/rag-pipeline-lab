"""Evidence selection with one optional, budgeted corrective lookup."""
from dataclasses import asdict, dataclass
import re
import unicodedata

from rag_lab.knowledge.citations import format_context
from rag_lab.retrieval.source_aware import requested_sources

VERSION = 'bounded-evidence-repair-v1'
STOP_WORDS = frozenset('''
a about after against all also am an and are as at be been before between both but
by can compare contrast could did differ different distinguish do does each for
from had has have how in into is it its many may of on one or our should so some
than that the their then there these they this those through to two under use
used using was were what when where which while who why will with would
'''.split())


@dataclass(frozen=True)
class RepairPolicy:
    candidates: int = 20
    repair_depth: int = 6
    context_passages: int = 6
    context_tokens: int = 4000
    promoted_passages: int = 2
    source_correction: bool = True
    lexical_correction: bool = True

    def __post_init__(self):
        if not (1 <= self.repair_depth < self.candidates
                and 1 <= self.promoted_passages <= self.context_passages <= self.candidates
                and self.context_tokens > 0):
            raise ValueError('Invalid evidence repair limits')


def word_set(text):
    words = re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold())
    return dict.fromkeys(word.removesuffix('s') if len(word) >= 5 and word.endswith('s') else word
                         for word in words)


def query_terms(question, aliases=()):
    named = {word for alias in aliases for word in word_set(alias)}
    return [word for word in word_set(question) if word not in STOP_WORDS and word not in named]


def pack_context(docs, count_tokens, *, passages, tokens):
    chosen, context = [], ''
    for doc in docs:
        candidate = '\n\n'.join(filter(None, (context, format_context(doc))))
        if count_tokens(candidate) <= tokens:
            chosen.append(doc)
            context = candidate
            if len(chosen) == passages:
                break
    return chosen, context


@dataclass(frozen=True)
class Gap:
    reason: str
    paper_id: str | None = None
    missing_terms: tuple[str, ...] = ()


@dataclass
class Selection:
    documents: list
    prompt_context: str
    trace: dict


def source_first(docs, papers):
    front = []
    for paper in papers:
        match = next((doc for doc in docs if doc.metadata.get('paper_id') == paper), None)
        if match is not None:
            front.append(match)
    seen = {doc.metadata['id'] for doc in front}
    return front + [doc for doc in docs if doc.metadata['id'] not in seen]


class BoundedEvidenceRetriever:
    def __init__(self, store, registry, count_tokens, policy=RepairPolicy()):
        self.store = store
        self.registry = registry
        self.count_tokens = count_tokens
        self.policy = policy
        self._sources = None

    def _source_path(self, paper):
        # Read artifact metadata once. Source targeting consumes exactly one
        # filtered lookup even when several PDFs map to the same paper.
        if self._sources is None:
            base = getattr(self.store, 'base', self.store)
            if hasattr(base, 'id_to_metadata'):
                metadata = base.id_to_metadata.values()
            elif hasattr(base, 'get'):
                metadata = base.get(include=['metadatas']).get('metadatas', [])
            else:
                metadata = []
            self._sources = {}
            for row in metadata or []:
                path = (row or {}).get('source')
                resolved = self.registry.resolve(path)
                if resolved and path:
                    self._sources.setdefault(resolved, set()).add(path)
        return next(iter(sorted(self._sources.get(paper, ()))), None)

    def _search(self, query, depth, source=None):
        kwargs = {'filter': {'source': source}} if source is not None else {}
        docs = self.store.similarity_search(query, k=depth, **kwargs)
        ids = [doc.metadata['id'] for doc in docs]
        if len(ids) > depth or len(set(ids)) != len(ids):
            raise ValueError('Retriever exceeded its candidate limit or returned duplicate IDs')
        if source is not None and any(doc.metadata.get('source') != source for doc in docs):
            raise ValueError('Corrective lookup returned a passage outside the requested source')
        return docs

    def _pack(self, docs, papers):
        return pack_context(source_first(docs, papers), self.count_tokens,
                            passages=self.policy.context_passages, tokens=self.policy.context_tokens)

    def _gap(self, request, terms, selected):
        observed = {doc.metadata.get('paper_id') for doc in selected}
        missing_paper = next((paper for paper in request.paper_ids if paper not in observed), None)
        if self.policy.source_correction and missing_paper:
            return Gap('missing_named_source', missing_paper)
        seen = word_set(' '.join(doc.page_content for doc in selected))
        missing = tuple(word for word in terms if word not in seen)
        if self.policy.lexical_correction and (not selected or (len(missing) >= 2 and 2 * len(missing) >= len(terms))):
            paper = request.paper_ids[0] if len(request.paper_ids) == 1 else None
            return Gap('missing_query_terms' if selected else 'no_initial_evidence', paper, missing)
        return Gap('no_gap_detected')

    def retrieve(self, question, *, mode='adaptive', request=None):
        if mode not in ('adaptive', 'source_only', 'unconditional'):
            raise ValueError(f'Unknown evidence selection mode: {mode}')
        policy = self.policy
        request = request or requested_sources(question, self.registry)
        if getattr(request, 'question', question) != question:
            raise ValueError('Question and scope differ')
        terms = query_terms(question, request.explicit_matches)
        first = self._search(question, policy.candidates - policy.repair_depth)
        initial, context = self._pack(first, request.paper_ids)
        chosen = initial
        gap = self._gap(request, terms, initial)
        repair, query, source = [], None, None
        if (mode == 'unconditional'
                or (mode == 'adaptive' and gap.reason != 'no_gap_detected')
                or (mode == 'source_only' and gap.reason == 'missing_named_source')):
            focus = ' '.join((gap.missing_terms or terms)[:5])
            query = f'{focus} — {question}' if focus else question
            source = self._source_path(gap.paper_id) if gap.paper_id else None
            repair = self._search(query, policy.repair_depth, source)
            first_ids = {doc.metadata['id'] for doc in first}
            fresh = [doc for doc in repair if doc.metadata['id'] not in first_ids]
            if gap.reason == 'missing_named_source':
                promoted = [doc for doc in repair if doc.metadata.get('paper_id') == gap.paper_id]
            elif gap.missing_terms:
                promoted = [doc for doc in repair if word_set(doc.page_content).keys() & set(gap.missing_terms)]
            else:
                promoted = fresh
            promoted = promoted[:policy.promoted_passages]
            promoted_ids = {doc.metadata['id'] for doc in promoted}
            combined = [doc for doc in first if doc.metadata['id'] not in promoted_ids]
            position = max(0, policy.context_passages - len(promoted))
            ranked = combined[:position] + promoted + combined[position:]
            ranked.extend(doc for doc in fresh if doc.metadata['id'] not in promoted_ids)
            chosen, context = self._pack(ranked, request.paper_ids)

        first_ids = [doc.metadata['id'] for doc in first]
        repair_ids = [doc.metadata['id'] for doc in repair]
        chosen_ids = [doc.metadata['id'] for doc in chosen]
        return Selection(chosen, context, {
            'version': VERSION, 'mode': mode, 'policy': asdict(policy),
            'requested_papers': list(request.paper_ids), 'unresolved_source_scope': request.unresolved_scope,
            'gap': asdict(gap), 'repair_query': query, 'repair_source': source,
            'lookup_calls': 1 + int(query is not None),
            'initial_candidates': first_ids, 'repair_candidates': repair_ids,
            'candidate_ids': list(dict.fromkeys(first_ids + repair_ids)),
            'initial_context_ids': [doc.metadata['id'] for doc in initial],
            'context_ids': chosen_ids, 'context_tokens': self.count_tokens(context),
            'missing_requested_papers': [paper for paper in request.paper_ids
                                         if paper not in {doc.metadata.get('paper_id') for doc in chosen}],
        })
