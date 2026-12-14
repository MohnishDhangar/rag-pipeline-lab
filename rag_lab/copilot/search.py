"""One offline, authorization-first search path for the UI, CLI and evaluation."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
import re
from threading import Lock
from time import perf_counter
from typing import Literal

from langchain_core.documents import Document

from rag_lab.copilot import WINDOW_BACKENDS
from rag_lab.copilot.bundles import BGE_SHA, CORPUS, LEXICAL, PAPERS, TOKENIZER, read, verify_search_bundle
from rag_lab.copilot.scope import Query, Request, control_request, needs, permitted_registry, resolve
from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.knowledge.citations import format_context
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.backend_factory import search_backend
from rag_lab.retrieval.bounded_repair import Selection, query_terms, word_set
from rag_lab.retrieval.comparison_evidence import ComparisonEvidenceRetriever
from rag_lab.retrieval.context_selection import select_context


def sha(text):
    return sha256(text.encode()).hexdigest()


def packing_counter(count, tokenizer_sha256):
    """Count each serialized passage once per search, including its header.

    The pinned BERT tokenizer discards separating whitespace and cannot
    form a wordpiece across it. Other tokenizers need the original count.
    This is only for packing. Search.finish always encodes the entire result.
    """
    if tokenizer_sha256 != BGE_SHA:
        return count
    costs = {}

    def measure(text):
        if not text:
            return 0
        total = 0
        for block in re.split(r'\n\n(?=\[SOURCE )', text):
            if block not in costs:
                costs[block] = count(block)
            total += costs[block]
        return total

    return measure


@dataclass(frozen=True)
class Passage:
    id: str
    paper_id: str
    title: str
    edition: str
    page: int
    start: int
    end: int
    text: str
    quotation_edges: tuple[bool, bool]

    def label(self):
        return dict(id=self.id, paper_id=self.paper_id, pdf_page_number=self.page)


@dataclass(frozen=True)
class Cell:
    paper_id: str
    property: str
    status: Literal['located', 'incomplete', 'conflicting', 'ambiguous']
    passage_ids: tuple[str, ...]


@dataclass(frozen=True)
class SearchResult:
    request: Request
    passages: tuple[Passage, ...]
    cells: tuple[Cell, ...]
    missing: tuple[str, ...]
    context: str
    trace: dict

    @property
    def notice(self):
        """Shared wording for an ineligible local answer and the reviewer view."""
        if self.request.unresolved_scope:
            return 'Select the intended titles and ask again. The names or current selection leave the scope unclear.'
        if self.missing:
            return 'Search did not find a passage for every required paper. This leaves the question open.'
        if not self.passages:
            return 'Try another phrase or adjust the selected papers. A search miss leaves the question open.'
        return None

    def __post_init__(self):
        ids = tuple(p.id for p in self.passages)
        if (len(ids) != len(set(ids)) or len(ids) > 6 or list(ids) != self.trace['context_ids']
                or self.trace['context_sha256'] != sha(self.context) or self.trace['context_wordpieces'] > 4000
                or sum(c['requested'] for c in self.trace['lookups']) > 20
                or any(not 0 < c['requested'] or len(c['returned_ids']) > c['requested'] for c in self.trace['lookups'])
                or not set(ids) <= set(self.trace['candidate_ids'])
                or self.missing != self.request.missing(p.paper_id for p in self.passages)
                or any(not set(c.passage_ids) <= {p.id for p in self.passages if p.paper_id == c.paper_id}
                       for c in self.cells)):
            raise ValueError('Inconsistent search result')

    def public(self):
        """Local operator view. The web boundary replaces keys with session references."""
        return dict(clarification=self.request.ambiguity, papers=self.request.paper_ids,
                    comparison=self.request.comparison, missing=self.missing,
                    passages=[asdict(p) for p in self.passages], cells=[asdict(c) for c in self.cells],
                    backend=self.trace['backend'], answers='disabled',
                    context_sha256=self.trace['context_sha256'], context_wordpieces=self.trace['context_wordpieces'])


def property_match(field, text, aliases=(), *, clause=''):
    """Lexical leads only. A match never establishes scientific support."""
    words = set(word_set(text))
    terms = set(query_terms(field, aliases))
    from rag_lab.copilot.quotations import count_field, located_value
    if count_field(terms, field) or field.casefold().removesuffix('s') in ('time step', 'learning rate'):
        return located_value(field, terms, clause, text)
    if 'boundary' in terms and not words.intersection({'boundary', 'dirichlet', 'neumann', 'periodic'}):
        return False
    return bool(terms) and len(terms & words) >= min(2, len(terms))


def matrix(request, passages):
    from rag_lab.copilot.quotations import conflict
    papers = request.paper_ids or tuple(dict.fromkeys(p.paper_id for p in passages))
    wanted = request.needs or needs(request.question, papers, request.explicit_matches)
    result = []
    for need in wanted:
        links = tuple(p.id for p in passages if p.paper_id == need.paper_id
                      and property_match(need.property, p.text, request.explicit_matches, clause=need.clause))
        status = 'ambiguous' if request.unresolved_scope else 'located' if links else 'incomplete'
        if status == 'located' and conflict(need, passages, request.explicit_matches):
            status = 'conflicting'
        result.append(Cell(need.paper_id, need.property, status, links))
    return tuple(result)


class Search:
    def __init__(self, root, backend='bm25', *, expected=None):
        from tokenizers import Tokenizer
        self.root = Path(root).resolve()
        self._edges = {}
        self.record = verify_search_bundle(self.root, expected, edges=self._edges)
        self.policy = {'windows': 'sections', 'focused': 'sections', 'evidence': 'sections',
                       'bm25-windows': 'bm25'}.get(backend, backend)
        base = 'colbert' if self.policy in ('comparison', 'adjacent', 'sections') else self.policy
        if base not in self.record['capabilities']:
            raise ValueError(f'{backend} is unavailable in this bundle')
        self.backend = backend
        self.registry = PaperRegistry(read(self.root / PAPERS))
        self.titles = {p['short_id']: p['title'] for p in self.registry.papers}
        self.docs = {r['metadata']['id']: Document(page_content=r['text'], metadata=r['metadata'])
                     for r in read_jsonl(self.root / CORPUS)}
        self.tokenizer = Tokenizer.from_file(str(self.root / TOKENIZER))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.store = search_backend(base, self.root)
        self._neural = None
        self._lock = Lock()
        if base == 'colbert':
            self._neural = ComparisonEvidenceRetriever(self.store, self.registry, self.count)
        if self.policy in ('adjacent', 'sections'):
            from rag_lab.retrieval.adjacent import PageIndex
            self.pages = PageIndex(self.docs)
            self.methods = None
            if self.policy == 'sections':
                from rag_lab.retrieval.method_sections import MethodIndex
                self.methods = MethodIndex(self.docs)
        self._index = (self.root / LEXICAL).stat() if base == 'bm25' else None
        self.windows = self.structure = None
        if backend in WINDOW_BACKENDS:
            from rag_lab.retrieval.scientific_evidence import Evidence
            from rag_lab.retrieval.scientific_focus import Focus
            from rag_lab.retrieval.scientific_structure import Structure
            from rag_lab.retrieval.windows import WindowIndex
            self.windows = WindowIndex(self.docs, self.count)
            selector = {'focused': Focus, 'evidence': Evidence}.get(backend, Structure)
            self.structure = selector(self.windows, self.docs)
            self.docs.update(self.windows.documents)
            for wid, members in self.windows.members.items():
                self._edges[wid] = (self._edges[members[0]][0], self._edges[members[-1]][1])

    def count(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False).ids)

    def passage(self, pid):
        doc = self.docs[pid]
        m = doc.metadata
        return Passage(pid, m['paper_id'], self.titles[m['paper_id']], m['pdf_sha256'],
                       m['pdf_page_number'], m['char_start'], m['char_end'], doc.page_content, self._edges[pid])

    def _lexical(self, request, allowed, registry, count):
        # Detect substitution of an active SQLite file between startup and lookup.
        stat = (self.root / LEXICAL).stat()
        if (stat.st_ino, stat.st_mtime_ns, stat.st_size) != (
                self._index.st_ino, self._index.st_mtime_ns, self._index.st_size):
            raise ValueError('Active lexical index changed')
        ids, calls = self.store.lookup(request.question, request=request, permitted=allowed)
        docs = [self.docs[i] for i in ids]
        chosen, context = select_context(request.question, docs, registry, count,
                                          passages=6, tokens=4000, request=request)
        return Selection(chosen, context, dict(version=self.store.version, lookups=calls, candidate_ids=ids))

    def search(self, query: Query, *, allowed, previous=()):
        return self._run(query, allowed, previous, compatibility=False)

    def replay(self, question: str):
        """Operator-only frozen controls. No session state, labels, answers or user route."""
        return self._run(Query(question=question), self.titles, (), compatibility=True)

    def _run(self, query, allowed, previous, *, compatibility):
        if not isinstance(query, Query):
            raise TypeError('Expected a validated Query')
        start = perf_counter()
        allowed = frozenset(allowed) & self.titles.keys()
        registry = permitted_registry(self.registry, allowed)
        request = resolve(query, registry, previous=previous, compatibility=compatibility)
        count = packing_counter(self.count, self.record['tokenizer_sha256'])
        if request.unresolved_scope and not compatibility:
            selected = Selection([], '', dict(version='clarify-v1', lookups=[], candidate_ids=[]))
        elif self.policy == 'bm25':
            selected = self._lexical(request, allowed, registry, count)
        else:
            permitted = None
            scope = allowed
            if self.policy in ('adjacent', 'sections') and request.paper_ids and not request.unresolved_scope:
                # Keep the full query for attributed claims and method names, but
                # apply the resolved source restriction before the costly ranking.
                scope = allowed.intersection(request.paper_ids)
            if scope != self.titles.keys():
                permitted = {source for key in scope for source in self._neural.paths[key]}
            from rag_lab.retrieval.adjacent import SEED_DEPTH
            from rag_lab.retrieval.comparison_evidence import ATTRIBUTED_CLAIM
            from rag_lab.retrieval.scientific_structure import LOCATOR, PRIMARY
            adjacent = (self.policy in ('adjacent', 'sections') and len(request.paper_ids) > 1
                        and not request.unresolved_scope
                        and (bool(request.selected) or not ATTRIBUTED_CLAIM.search(query.question)))
            extend = (self.structure and len(request.paper_ids) == 1 and not request.unresolved_scope
                      and not LOCATOR.search(query.question))
            with self._lock:
                selected = self._neural.retrieve(query.question, permitted_sources=permitted,
                                                 count_tokens=count,
                                                 depth=SEED_DEPTH if adjacent else PRIMARY if extend else 20,
                                                 focused=self.backend in ('focused', 'evidence'),
                                                 request=None if compatibility else request)
            if extend:
                selected = self.structure.extend(selected, request)
            if adjacent:
                selected = self.pages.extend(selected, request, self.docs, count, methods=self.methods,
                                             structure=self.structure)
            elif (self.policy == 'sections' and len(request.paper_ids) == 1
                  and not request.unresolved_scope and not selected.trace.get('attributed_claim')):
                from rag_lab.retrieval.context_selection import with_preceding_context
                pool = [self.docs[i] for i in selected.trace['candidate_ids']]
                chosen, context = with_preceding_context(selected.documents, pool, count,
                                                         question=query.question)
                selected = Selection(chosen, context, dict(selected.trace, version='preceding-context-v1'))
            elif self.policy in ('comparison', 'adjacent', 'sections') and len(request.paper_ids) > 1 and not request.unresolved_scope:
                from rag_lab.retrieval.property_evidence import MEASURED, complementary
                docs = [self.docs[i] for i in selected.trace['candidate_ids']]
                chosen, context = complementary(control_request(request), docs, count, measured=True)
                selected = Selection(chosen, context, dict(selected.trace, version=MEASURED))
        if self.windows is not None:
            selected = self.windows.select(selected, count, structure=self.structure, request=request)
        return self.finish(request, selected, allowed, start, compatibility=compatibility)

    def finish(self, request, selected, allowed, start, *, compatibility=False):
        trace = selected.trace.copy()
        candidates = trace['candidate_ids']
        ids = [doc.metadata['id'] for doc in selected.documents]
        if (len(set(candidates)) != len(candidates) or len(candidates) > 20
                or set(candidates) != {i for call in trace['lookups'] for i in call['returned_ids']}
                or any(self.docs[i].metadata['paper_id'] not in allowed for i in candidates)
                or any(self.docs[i].metadata['paper_id'] not in allowed
                       for call in trace['lookups'] for i in call['returned_ids'])
                or (request.selected and any(self.docs[i].metadata['paper_id'] not in request.selected
                                             for i in candidates))):
            raise ValueError('Unauthorized or invalid backend result')
        context = '\n\n'.join(format_context(self.docs[i]) for i in ids)
        if context != selected.prompt_context:
            raise ValueError('Selected passage text differs from verified bundle')
        passages = tuple(self.passage(i) for i in ids)
        missing = request.missing(p.paper_id for p in passages)
        cells = matrix(request, passages)
        trace.update(backend=self.backend, bundle=self.record['identity'], request=asdict(request),
                     compatibility=compatibility, permitted=sorted(allowed), missing=list(missing),
                     context_ids=ids, context_sha256=sha(context), context_wordpieces=self.count(context),
                     text_sha256={i: sha(self.docs[i].page_content) for i in candidates},
                     elapsed_ms=(perf_counter() - start) * 1000)
        return SearchResult(request, passages, cells, missing, context, trace)

    def pdf_path(self, edition):
        if edition not in self.record['editions'].values():
            raise ValueError('Unknown edition')
        path = self.root / 'pdf' / (edition + '.pdf')
        if path.is_symlink() or file_digest(path) != edition:
            raise ValueError('PDF integrity failure')
        return path

    def page(self, passage):
        name = 'pages/' + passage.edition + '.json'
        path = self.root / name
        if path.is_symlink() or file_digest(path) != self.record['files'][name]:
            raise ValueError('Page integrity failure')
        page = read(path)[passage.page - 1]
        if page[passage.start:passage.end] != passage.text:
            raise ValueError('Excerpt identity failure')
        return page
