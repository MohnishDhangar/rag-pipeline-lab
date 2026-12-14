"""Use ColBERT's indexed source filters to retrieve from named papers."""
from collections import defaultdict
from itertools import zip_longest
import re
import unicodedata

from rag_lab.retrieval.bounded_repair import query_terms
from rag_lab.retrieval.source_aware import requested_sources

VERSION = 'scoped-colbert-v1'


def remove_source_mentions(question, aliases):
    query = ' '.join(question.split())
    for alias in sorted(aliases, key=len, reverse=True):
        pattern = r'(?<!\w)' + re.escape(unicodedata.normalize('NFKC', alias)) + r"(?:['’]s)?(?!\w)"
        query = re.sub(pattern, ' ', query, flags=re.IGNORECASE)
    return ' '.join(query.split())


class ScopedColBERT:
    """Return canonical passage IDs from a ColBERT shim and its source registry."""

    def __init__(self, store, registry):
        self.store = store
        self.registry = registry
        self._sources = defaultdict(set)
        for meta in store.id_to_metadata.values():
            path = meta.get('source')
            paper = registry.resolve(path) or meta.get('paper_id')
            if path and paper:
                self._sources[paper].add(path)

    def _passage_id(self, document):
        original = document.metadata['original_id']
        return self.store.id_to_metadata.get(original, {}).get('id', original)

    def search(self, question, depth):
        if depth < 1:
            raise ValueError('Candidate depth must be positive')
        request = requested_sources(unicodedata.normalize('NFKC', question), self.registry)
        if request.paper_ids and not request.unresolved_scope:
            query = remove_source_mentions(unicodedata.normalize('NFKC', question), request.explicit_matches)
            if not query_terms(query):
                query = question
            rankings = []
            for paper in request.paper_ids:
                hits = [
                    doc for path in sorted(self._sources.get(paper, ()))
                    for doc in self.store.similarity_search(query, k=depth, filter={'source': path})
                ]
                if len(self._sources.get(paper, ())) > 1:
                    hits.sort(key=lambda doc: -doc.metadata['score'])
                rankings.append([self._passage_id(doc) for doc in hits])
            # Give each named paper a turn before allocating it another slot.
            ranked = dict.fromkeys(pid for group in zip_longest(*rankings) for pid in group if pid is not None)
            if ranked:
                return list(ranked)[:depth]
        return [self._passage_id(doc) for doc in self.store.similarity_search(question, k=depth)]
