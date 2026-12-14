"""Budgeted navigation and presentation for windowed scientific passages.

The small posting lists and physical neighbors are built at load time.
At query time only metadata from the requested papers can supply extra keys.
The display order operates solely on returned results.
"""
from collections import Counter, defaultdict
import re
from time import perf_counter

from rag_lab.retrieval.bounded_repair import Selection, query_terms
from rag_lab.retrieval.comparison_evidence import ATTRIBUTED_CLAIM, interleave
from rag_lab.retrieval.method_sections import OBJECTIVE

PRIMARY = 18
LOCATOR = re.compile(r'\b(?:fig(?:ure)?s?|tables?|eq(?:uation)?s?|sections?|pages?)\.?\s*\(?\d', re.I)
MECHANISM = re.compile(r'\b(?:operations?|predict(?:s|ed)?|architectures?|input representations?|'
                       r'(?:model|network) outputs?)\b', re.I)
PROCESS = re.compile(r'\b(?:inputs?|outputs?|processors?|networks?|representations?)\b', re.I)
TIMING = re.compile(r'\b(?:devices?|hardware|tim(?:ing|ed|es?)|cost|runtime)\b', re.I)
HARDWARE = re.compile(r'\b(?:gpus?|cpus?|wall[- ]clock|timed)\b', re.I)
LOSS = re.compile(r'\b(?:\d+(?:\.\d+)*\.? (?:\w+[- ]+){0,3}(?:objective|loss)(?: function)?s?|'
                  r'loss (?:consists|combines|is composed|function of))\b', re.I)
DIAGRAM = re.compile(r'\b(?:overview|schematic|illustration|pipeline|summary|framework|architecture) '
                     r'of (?:the |our )?(?:\w+[- ]){0,3}(?:proposed|model|network|approach|framework|'
                     r'method|architecture|algorithm)\b', re.I)
YEAR = re.compile(r'\b(?:19|20)\d\d[a-z]?[.,)\s]')
TABLE = re.compile(r'\bTable\s+(\d+)[.:]\s+(.{1,180})', re.I)
SCOPE = re.compile(r'(?:^|\n)\s*\d+(?:\.\d+)*\.?\s+(?:(?:experimental|problem|model|research)\s+)?'
                   r'(?:scope|limitations?|assumptions?|contributions?|setup|settings?|approach|formulation)\b', re.I)


def role(request):
    question = request.question
    if LOCATOR.search(question):
        return None
    if len(request.paper_ids) == 2:
        return 'mechanism' if MECHANISM.search(question) else None
    if len(request.paper_ids) == 1:
        if TIMING.search(question):
            return 'timing'
        if OBJECTIVE.search(question):
            return 'objective'
        if MECHANISM.search(question) or PROCESS.search(question):
            return 'mechanism'
    return None


def unique(items):
    return list(dict.fromkeys(items))


class Structure:
    def __init__(self, windows, docs):
        self.windows = windows
        groups = defaultdict(list)
        self.source, self.page, self.position = {}, {}, {}
        self.starts, self.figures = defaultdict(list), defaultdict(list)
        signals, citations = {}, set()
        for key in windows.by_key:
            doc = docs[key]
            m = doc.metadata
            paper, page = m['paper_id'], m['pdf_page_number']
            groups[paper].append((page, m['char_start'], key))
            self.source[key], self.page[key] = paper, page
            text = ' '.join(doc.page_content.split())
            abstract = int(page == 1 and bool(re.search(r'\babstract\b', text, re.I)))
            diagrams = len(DIAGRAM.findall(text))
            if abstract:
                self.starts[paper].append((m['char_start'], key))
            if diagrams:
                self.figures[paper].append((-diagrams, page, m['char_start'], key))
            signals[key] = Counter(mechanism=abstract + diagrams, timing=len(HARDWARE.findall(text)),
                                   objective=len(LOSS.findall(text)))
            if len(YEAR.findall(text)) >= 3:
                citations.add(key)
        self.keys = {p: [k for _, _, k in sorted(group)] for p, group in groups.items()}
        for keys in self.keys.values():
            self.position.update((key, i) for i, key in enumerate(keys))
        self.scores, self.citations = {}, set()
        for wid, members in windows.members.items():
            self.scores[wid] = sum((signals[k] for k in members), Counter())
            if len(citations.intersection(members)) * 2 > len(members):
                self.citations.add(wid)

    def overview(self, paper, request, seeds, depth):
        if role(request) != 'mechanism':
            return []
        postings = sorted(self.figures.get(paper, ())) + sorted(self.starts.get(paper, ()))
        return unique(k for *_, k in postings if k not in seeds)[:depth]

    def reserve(self, paper, request, seeds, depth):
        """The original window policy spends its reserve on physical neighbors."""
        return []

    def neighbors(self, keys, paper, depth):
        """One continuation per leading window before a second on the same page."""
        if any(self.source[k] != paper for k in keys):
            raise ValueError('Out-of-scope structural seed')
        groups = []
        sequence = self.keys[paper]
        for key in keys[:3]:
            members = self.windows.members[self.windows.by_key[key]]
            a, b = self.position[members[0]], self.position[members[-1]]
            neighbors = sequence[b + 1:b + 2] + (sequence[a - 1:a] if a else [])
            neighbors.sort(key=lambda k: self.page[k] != self.page[key])
            groups.append(neighbors)
        return unique(interleave(groups))[:depth]

    def extend(self, seed, request):
        """Spend two reserved single-source positions, even when no neighbor is found."""
        calls = list(seed.trace['lookups'])
        if (len(request.paper_ids) != 1 or request.unresolved_scope
                or sum(c['requested'] for c in calls) != PRIMARY):
            raise ValueError('Expected a resolved paper and a bounded primary lookup')
        start = perf_counter()
        paper, = request.paper_ids
        keys = seed.trace['candidate_ids']
        seen = {self.windows.by_key[k] for k in keys}
        extra = []
        focused = self.reserve(paper, request, keys, 1)
        for key in focused + self.neighbors(keys, paper, 6):
            wid = self.windows.by_key[key]
            if wid not in seen:
                extra.append(key)
                seen.add(wid)
                if len(extra) == 20 - PRIMARY:
                    break
        calls.append(dict(kind='field' if focused else 'continuation', paper=paper, seed_ids=keys, query=request.question,
                          requested=20 - PRIMARY, returned_ids=extra, latency_ms=(perf_counter() - start) * 1000))
        return Selection(seed.documents, seed.prompt_context, dict(
            seed.trace, lookups=calls, candidate_ids=keys + extra))

    def supporting(self, order, request):
        """Keep parallel experiments or replace a bibliography lead with its setup."""
        terms = {w for w in query_terms(request.question, request.explicit_matches)
                 if len(w) > 2 and w.isalpha()}
        tables, scope = defaultdict(dict), []
        replace = bool(self.citations.intersection(order[:6]))
        for wid in order:
            text = self.windows.documents[wid].page_content
            for match in TABLE.finditer(' '.join(text.split())):
                title = query_terms(match[2])[:6]
                if len(title) >= 4 and len(terms.intersection(title)) >= 3:
                    tables[tuple(title[:4])].setdefault(match[1], wid)
            if replace:
                for match in SCOPE.finditer(text):
                    paragraph = text[match.start():match.end() + 345]
                    overlap = len(terms.intersection(query_terms(paragraph)))
                    if overlap >= 2:
                        scope.append((overlap, wid))
        for group in tables.values():
            pair = unique(group.values())
            if len(pair) >= 2:
                return pair[:2]
        return [max(scope, key=lambda item: item[0])[1]] if scope else []

    def order(self, request, keys, leads):
        """Hold the leaders and use remaining space for complementary evidence."""
        def windows(items):
            return unique(self.windows.by_key[k] for k in items)

        papers, question = request.paper_ids, request.question
        order = windows(leads + keys)
        if not order or LOCATOR.search(question):
            return order
        first = windows(keys)
        if not papers:
            # A concentrated global ranking can lose its own problem statement
            # to lexical novelty. This does not assign or report a paper scope.
            if sum(self.source[k] == self.source[keys[0]] for k in keys[:5]) >= 4:
                order = unique(first[:5] + order)
        near = []
        if len(papers) == 1 and not ATTRIBUTED_CLAIM.search(question):
            near = windows(k for k in self.neighbors(keys, papers[0], 6) if k in keys)
            collapsed = windows(leads)
            if len(collapsed) < 5:
                order = unique(collapsed + near[:5 - len(collapsed)] + order)
        field = role(request)
        if field:
            slots = 2 if field == 'timing' else len(papers)
            preferred = []
            for paper in papers:
                matches = [wid for wid in order if self.source[self.windows.members[wid][0]] == paper
                           and self.scores[wid][field]]
                matches.sort(key=lambda wid: -min(3, self.scores[wid][field]))
                preferred.extend(matches[:2 if field == 'timing' else 1])
            order = unique(order[:6 - slots] + preferred + order)
            if field == 'objective' and self.scores[first[0]][field]:
                continuation = [wid for wid in near if self.page[self.windows.members[wid][0]] == self.page[keys[0]]]
                order = unique(order[:5] + continuation[:1] + order)
        elif len(papers) == 1 and not ATTRIBUTED_CLAIM.search(question):
            related = self.supporting(order, request)
            order = unique(order[:6 - len(related)] + related + order)
        # Repeated citation years are common in bibliography fragments.
        return sorted(order, key=self.citations.__contains__)

