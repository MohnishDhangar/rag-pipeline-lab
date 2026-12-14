"""Offline lexical retrieval with question-only paper scoping."""
import re
import sqlite3
import unicodedata
from itertools import zip_longest

from rag_lab.retrieval.bounded_repair import STOP_WORDS
from rag_lab.retrieval.source_aware import requested_sources

VERSION = 'scoped-bm25-v1'


def normalized_words(text):
    text = unicodedata.normalize('NFKC', text).casefold()
    return list(dict.fromkeys(re.findall(r'[^\W_]+', text)))


def search_terms(question, aliases):
    question = ' '.join(unicodedata.normalize('NFKC', question).split())
    for alias in sorted(aliases, key=len, reverse=True):
        pattern = r'(?<!\w)' + re.escape(unicodedata.normalize('NFKC', alias)) + r"(?:['’]s)?(?!\w)"
        question = re.sub(pattern, ' ', question, flags=re.IGNORECASE)
    return [word for word in normalized_words(question) if word not in STOP_WORDS]


class ScopedBM25:
    """Index canonical corpus passages once and return stable, budgeted candidate IDs."""

    def __init__(self, corpus, registry):
        self.registry = registry
        self._db = sqlite3.connect(':memory:')
        try:
            self._db.execute(
                'CREATE VIRTUAL TABLE scoped_passages USING fts5('
                'id UNINDEXED, paper UNINDEXED, body, tokenize=unicode61)'
            )
            self._db.executemany('INSERT INTO scoped_passages VALUES (?, ?, ?)', self._records(corpus))
        except Exception:
            self.close()
            raise

    def _records(self, corpus):
        seen = set()
        for row in corpus:
            meta = row['metadata']
            passage_id = meta['id']
            if passage_id in seen:
                raise ValueError('Scoped BM25 requires unique passage IDs')
            seen.add(passage_id)
            paper = meta.get('paper_id') or self.registry.resolve(meta.get('source'))
            yield passage_id, paper, unicodedata.normalize('NFKC', row['text']).casefold()

    def close(self):
        self._db.close()

    def _rank(self, match, depth, paper=None):
        query = 'SELECT id FROM scoped_passages WHERE scoped_passages MATCH ?'
        parameters = [match]
        if paper is not None:
            query += ' AND paper = ?'
            parameters.append(paper)
        return [row[0] for row in self._db.execute(query + ' ORDER BY rank, id LIMIT ?', (*parameters, depth))]

    def search(self, question, depth):
        if depth < 1:
            raise ValueError('Candidate depth must be positive')
        question = unicodedata.normalize('NFKC', question)
        request = requested_sources(question, self.registry)
        terms = search_terms(question, request.explicit_matches) or normalized_words(question)
        if not terms:
            return []
        match = ' OR '.join(f'"{word}"' for word in terms)
        if not request.paper_ids or request.unresolved_scope:
            return self._rank(match, depth)

        # Interleave equal ranks so one named source cannot monopolize a comparison.
        rankings = [self._rank(match, depth, paper) for paper in request.paper_ids]
        ranked = [pid for group in zip_longest(*rankings) for pid in group if pid is not None][:depth]
        return ranked or self._rank(match, depth)


class BudgetedBM25Control(ScopedBM25):
    """The exposed comparison control, with one hit budget across named papers."""
    version = 'budgeted-scoped-bm25-v1'

    def lookup(self, question, depth=20, *, request=None, permitted=None):
        from time import perf_counter_ns
        from rag_lab.retrieval.comparison_evidence import divide_budget, interleave

        if not 1 <= depth <= 20:
            raise ValueError('Invalid total depth')
        request = request or requested_sources(question, self.registry)
        if getattr(request, 'question', question) != question:
            raise ValueError('Question and scope differ')
        papers = request.paper_ids if not request.unresolved_scope else ()
        terms = search_terms(question, request.explicit_matches) or normalized_words(question)
        match = ' OR '.join(f'"{term}"' for term in terms)
        calls, groups = [], []
        for paper, k in divide_budget(depth, papers or [None]):
            start = perf_counter_ns()
            ids = self._lookup(match, k, paper, permitted) if match else []
            calls.append(dict(paper=paper, query=match, requested=k, returned_ids=ids,
                              latency_ms=(perf_counter_ns() - start) / 1e6))
            groups.append(ids)
        return interleave(groups), calls

    def _lookup(self, match, k, paper, permitted):
        if permitted is not None and paper not in permitted:
            raise ValueError('In-memory control does not support a restricted global lookup')
        return self._rank(match, k, paper)


class ReadOnlyBM25(BudgetedBM25Control):
    """One immutable SQLite connection per lookup, safe across serving threads."""

    def __init__(self, path, registry):
        from pathlib import Path
        self.registry = registry
        self.uri = Path(path).resolve(strict=True).as_uri() + '?mode=ro&immutable=1'

    def connect(self):
        db = sqlite3.connect(self.uri, uri=True)
        db.execute('PRAGMA query_only=ON')
        db.execute('PRAGMA trusted_schema=OFF')
        return db

    def close(self):
        pass  # Connections belong to lookups, never to the long-lived backend.

    def _rank(self, match, depth, paper=None):
        return self._lookup(match, depth, paper, None)

    def _lookup(self, match, k, paper, permitted):
        from contextlib import closing
        params = [match]
        where = 'scoped_passages MATCH ?'
        if permitted is not None:
            if not permitted or (paper is not None and paper not in permitted):
                return []
            where += ' AND paper IN (' + ','.join('?' for _ in permitted) + ')'
            params.extend(sorted(permitted))
        if paper is not None:
            where += ' AND paper = ?'
            params.append(paper)
        with closing(self.connect()) as db:
            query = 'SELECT id FROM scoped_passages WHERE ' + where + ' ORDER BY rank, id LIMIT ?'
            return [row[0] for row in db.execute(query, (*params, k))]

    @classmethod
    def build(cls, path, corpus, registry):
        from contextlib import closing
        with path.open('xb'):
            pass
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE VIRTUAL TABLE scoped_passages USING fts5('
                       'id UNINDEXED, paper UNINDEXED, body, tokenize=unicode61)')
            db.executemany('INSERT INTO scoped_passages VALUES (?, ?, ?)', cls(path, registry)._records(corpus))
            db.execute("INSERT INTO scoped_passages(scoped_passages) VALUES ('integrity-check')")
        return cls(path, registry)

    def verify(self, corpus):
        from contextlib import closing
        with closing(self.connect()) as db:
            if db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]:
                raise ValueError('FTS database integrity failure')
            actual = db.execute('SELECT id, paper, body FROM scoped_passages ORDER BY rowid')
            if any(a != b for a, b in zip_longest(actual, self._records(corpus))):
                raise ValueError('FTS entries differ from the canonical corpus')
