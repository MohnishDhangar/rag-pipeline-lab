"""Small, authorization-first CPU retrieval under the existing page-window budget.

One pass scores each authorized key, combining continuous similarity with
lexical matches before selecting the requested k hits. No auxiliary top-k,
generated answers, or cross-request query caching.
"""
from __future__ import annotations

from collections import Counter, defaultdict
from math import log, sqrt
import re
import unicodedata

from rag_lab.copilot.search import Search
from rag_lab.copilot.vectors import _bindings, checked
from rag_lab.evaluation.experiment import digest
from rag_lab.retrieval.adjacent import PageIndex
from rag_lab.retrieval.bounded_repair import STOP_WORDS
from rag_lab.retrieval.comparison_evidence import ComparisonEvidenceRetriever
from rag_lab.retrieval.method_sections import MethodIndex
from rag_lab.retrieval.scientific_evidence import Evidence


def terms(text):
    for word in re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).casefold()):
        if word not in STOP_WORDS:
            yield word.removesuffix('s') if len(word) >= 5 else word


def _standardize(scores):
    mean = sum(scores) / len(scores)
    sigma = sqrt(sum((v - mean)**2 for v in scores) / len(scores))
    if sigma < 1e-6:
        return [0.] * len(scores)
    return [(v - mean) / sigma for v in scores]


class Primary:
    """Score only granted source rows, including in the lexical normalization."""

    def __init__(self, docs, *, bank=None, encoder=None, semantic_weight=0.7):
        if ((bank is None) != (encoder is None) or not 0 < semantic_weight <= 1
                or (bank is not None and (bank.encoder != digest(encoder.spec)
                                          or (bank.keys, bank.texts) != _bindings(docs)))):
            raise ValueError('Incompatible retrieval index.')
        self.bank, self.encoder, self.weight = bank, encoder, semantic_weight
        self.id_to_metadata = {k: d.metadata for k, d in docs.items()}
        self.docs = list(docs.values())
        self.groups = defaultdict(list)
        self.lengths, self.postings = [], defaultdict(dict)
        for i, doc in enumerate(self.docs):
            self.groups[doc.metadata['source']].append(i)
            counts = Counter(terms(doc.page_content))
            self.lengths.append(sum(counts.values()))
            for word, freq in counts.items():
                self.postings[word][i] = freq

    def _lexical(self, query, ids):
        # Okapi BM25 with k1=1.2, b=.75. Compute df over this exact source set.
        n = len(ids)
        mean = sum(self.lengths[i] for i in ids) / n or 1.
        matches = defaultdict(float)
        for word in dict.fromkeys(terms(query)):
            posting = self.postings.get(word)
            if not posting:
                continue
            hits = [i for i in ids if i in posting]
            idf = log((n + 1.) / (len(hits) + .5))
            for i in hits:
                tf = posting[i]
                matches[i] += idf * (2.2 * tf) / (tf + 1.2 * (.25 + .75 * self.lengths[i] / mean))
        return [matches.get(i, 0.) for i in ids]

    def _rank(self, query, k, source, permitted, encoded):
        if type(k) is not int or not 1 <= k <= 20:
            raise ValueError('Invalid retrieval depth.')
        paths = [source] if source is not None else self.groups
        ids = [i for path in paths if permitted is None or path in permitted for i in self.groups.get(path, ())]
        if not ids:
            return []
        scores = self._lexical(query, ids)
        if self.bank is not None:
            import numpy as np
            if query not in encoded:
                encoded[query] = checked([self.encoder.embed_query(query)], 1, self.bank.vectors.shape[1])[0]
            cosine = np.einsum('ij,j->i', self.bank.vectors[ids], encoded[query]).tolist()
            scores = [self.weight * d + (1 - self.weight) * b for d, b in
                      zip(_standardize(cosine), _standardize(scores), strict=True)]
        ranking = [(v, i) for v, i in zip(scores, ids, strict=True) if self.bank is not None or v > 0.]
        ranking.sort(key=lambda z: (-z[0], z[1]))
        return [self.docs[i] for _, i in ranking[:k]]

    def similarity_search(self, query, k, *, filter=None, permitted_sources=None):
        if filter is not None and (not isinstance(filter, dict) or set(filter) != {'source'}
                                   or not isinstance(filter['source'], str) or not filter['source']):
            raise ValueError('Expected one exact source filter.')
        return self._rank(query, k, filter['source'] if filter else None, permitted_sources, {})

    def similarity_search_pair(self, requests, *, k, permitted_sources=None):
        if (len(requests) != 2 or type(k) is not int or not 1 <= k <= 10
                or not all(isinstance(p, str) and p for p, _ in requests)):
            raise ValueError('Invalid paired retrieval.')
        encoded = {}
        batch = getattr(self.encoder, 'embed_queries', None)
        if callable(batch):
            allowed = tuple(dict.fromkeys(q for source, q in requests if self.groups.get(source)
                                          and (permitted_sources is None or source in permitted_sources)))
            if allowed:
                rows = checked(batch(allowed), len(allowed), self.bank.vectors.shape[1])
                encoded = dict(zip(allowed, rows, strict=True))
        return [self._rank(query, k, p, permitted_sources, encoded) for p, query in requests]


class _PrimaryRetriever(ComparisonEvidenceRetriever):
    def retrieve(self, *args, **kwargs):
        # Preserve the same per-paper clauses and comparison budget as evidence.
        return super().retrieve(*args, **dict(kwargs, focused=True))


class CompactSearch(Search):
    """Offline experiment using the same edition checks, scope, reserves and final selector."""

    def __init__(self, root, *, expected, index=None, encoder=None, semantic_weight=.7):
        super().__init__(root, 'bm25-windows', expected=expected)
        original = {k: d for k, d in self.docs.items() if k in self.windows.by_key}
        bank = None
        if index is not None:
            if encoder is None:
                raise ValueError('Provide the query encoder bound to this index.')
            from rag_lab.copilot.vectors import read_index
            folder, identity = index
            bank = read_index(folder, identity, original, expected, encoder.spec)
        primary = Primary(original, bank=bank, encoder=encoder, semantic_weight=semantic_weight)
        self.store = primary
        self._neural = _PrimaryRetriever(primary, self.registry, self.count)
        self.methods = MethodIndex(original)
        self.pages = PageIndex(original)
        self.structure = Evidence(self.windows, original)
        self.policy = 'sections'
        self.backend = ('terms' if bank is None else 'compact' if semantic_weight != 1 else 'vectors')

    def finish(self, *args, **kwargs):
        result = super().finish(*args, **kwargs)
        result.trace['primary'] = dict(policy='cpu-primary-v1',
                                       index=self.store.bank.identity if self.store.bank else None,
                                       semantic_weight=self.store.weight if self.store.bank else 0)
        return result
