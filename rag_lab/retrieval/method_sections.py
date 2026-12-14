"""A local section index for locating method definitions in scientific comparisons."""
from collections import Counter, defaultdict
import re


# Only numbered headings. No body tokens from off-budget passages enter selection.
HEADING = re.compile(r'^\s*\d+(?:\.\d+)*\.?[ \t]+([A-Za-z][^\n]{2,80})$', re.M)
OBJECTIVE = re.compile(r'\b(?:loss(?:es)?|objectives?|supervis\w*|label(?:l)?ed|penalt\w*|'
                       r'penaliz\w*|penalis\w*|regulari[sz]ation)\b', re.I)
RESIDUAL = re.compile(r'\b(?:residuals?|equilibrium|discreti[sz]\w*)\b', re.I)
FORMULATION = re.compile(r'\b(?:discreti[sz]\w*|formulation|computation|residuals?)\b', re.I)


class MethodIndex:
    """Index each heading at its physical start, with the next two fragments on that page."""

    def __init__(self, docs):
        pages = defaultdict(list)
        for pid, doc in docs.items():
            m = doc.metadata
            pages[m['paper_id'], m['pdf_sha256'], m['pdf_page_number']].append((m['char_start'], pid))
        self.postings = defaultdict(list)
        for (paper, _, page), records in pages.items():
            ordered = sorted(records)
            headings = {}
            for i, (start, pid) in enumerate(ordered):
                for match in HEADING.finditer(docs[pid].page_content):
                    title = match[1].strip()
                    if OBJECTIVE.search(title) or FORMULATION.search(title):
                        # Last copy has more of the section after a duplicated heading.
                        headings[start + match.start(1)] = (title, i)
            for offset, (title, pos) in sorted(headings.items()):
                self.postings[paper].append((title, page, offset, tuple(k for _, k in ordered[pos:pos+3])))

    def lookup(self, paper, question, seeds, depth):
        """Take section starts before continuations and favor headings matching the requested role."""
        residual = RESIDUAL.search(question)
        if not (residual or OBJECTIVE.search(question)):
            return []
        # Multiple related headings on a page can introduce one connected argument.
        # Preserve the local continuation of a strongly matched section before
        # moving to an isolated heading on another page.
        options = []
        density = Counter(page for title, page, *_ in self.postings.get(paper, ())
                          if OBJECTIVE.search(title) or residual and FORMULATION.search(title))
        for title, page, offset, ids in self.postings.get(paper, ()):
            if not (OBJECTIVE.search(title) or residual and FORMULATION.search(title)):
                continue
            for distance, pid in enumerate(ids):
                if pid not in seeds:
                    options.append((-density[page], distance, page, offset, pid))
        return list(dict.fromkeys(i for *_, i in sorted(options)))[:depth]

    def pair(self, paper, group, question):
        """Select an objective and a calculation or a non-overlapping continuation."""
        from rag_lab.retrieval.bounded_repair import query_terms

        by_id = {doc.metadata['id']: doc for doc in group[1:]}
        objectives, methods = [], []
        for title, _, _, ids in self.postings.get(paper, ()):
            if ids[0] in by_id:
                target = objectives if OBJECTIVE.search(title) else methods
                target.append((title, ids))
        if not objectives:
            return ()

        def terms(d):
            return {w for w in query_terms(d.page_content) if len(w) >= 4 and w.isalpha()}

        if RESIDUAL.search(question) and methods:
            # Choose the closest mathematical description by shared vocabulary.
            pairs = [(by_id[a[0]], by_id[b[0]]) for _, a in objectives for _, b in methods
                     if a[0] != b[0]]
            if pairs:
                requested = {w.casefold() for w in RESIDUAL.findall(question)}

                def relevance(pair):
                    matches = {w.casefold() for w in RESIDUAL.findall(pair[0].page_content)}
                    return bool(requested & matches), len(terms(pair[0]) & terms(pair[1]))

                return max(pairs, key=relevance)
        # Favor a section that explicitly names the requested learning setting.
        label = re.search(r'\b(?:label\w*|supervis\w*)\b', question, re.I)
        _, ids = max(objectives, key=lambda row: (
            bool(label and re.search(r'supervis|label', row[0], re.I)),
            len(terms(by_id[row[1][0]]) & set(query_terms(question)))))
        opening = by_id[ids[0]]
        following = [by_id[i] for i in ids[1:] if i in by_id]
        if not following:
            return (opening,)
        return opening, min(following, key=lambda d: max(
            0, opening.metadata['char_end'] - d.metadata['char_start']))
