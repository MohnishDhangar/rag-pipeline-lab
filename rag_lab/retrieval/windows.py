"""A fixed, larger display passage for each indexed retrieval key.

Build once from verified overlapping text before accepting a question. No
neighbor expansion or additional source read occurs while choosing results.
"""
from collections import defaultdict

from langchain_core.documents import Document

from rag_lab.evaluation.experiment import digest
from rag_lab.knowledge.citations import format_context
from rag_lab.knowledge.paper_registry import passage_id
from rag_lab.retrieval.bounded_repair import Selection

VERSION = 'page-windows-v1'
# Leave room for six headers and serialization. Always recount the complete string.
MAX_WINDOW = 656


def _combine(group):
    if len(group) == 1:
        return group[0]
    first = group[0]
    text, end = first.page_content, first.metadata['char_end']
    for tail in group[1:]:
        m = tail.metadata
        overlap = end - m['char_start']
        if overlap < 0 or m['char_end'] <= end:
            return None
        if overlap and text[-overlap:] != tail.page_content[:overlap]:
            raise ValueError('Conflicting text in a page overlap')
        text += tail.page_content[overlap:]
        end = m['char_end']
    meta = dict(first.metadata, char_end=end)
    if len(text) != end - meta['char_start']:
        raise ValueError('Invalid physical offsets')
    meta['id'] = passage_id(meta['paper_id'], meta['source'], meta['page'], text)
    return Document(page_content=text, metadata=meta)


class WindowIndex:
    """Each search key points to one same-page passage, independently of queries."""

    def __init__(self, docs, count):
        self.by_key, self.documents, self.members = {}, {}, {}
        pages = defaultdict(list)
        for doc in docs.values():
            m = doc.metadata
            pages[m['paper_id'], m['pdf_sha256'], m['source'], m['page'], m['pdf_page_number']].append(doc)
        for group in pages.values():
            ordered = sorted(group, key=lambda d: (d.metadata['char_start'], d.metadata['id']))
            options = defaultdict(list)
            for start in range(len(ordered)):
                for end in range(start, min(len(ordered), start + 3)):
                    part = ordered[start:end+1]
                    window = _combine(part)
                    if window is None:
                        break
                    cost = count(format_context(window)) if end > start else 0
                    if cost > MAX_WINDOW:
                        continue
                    members = tuple(d.metadata['id'] for d in part)
                    for i in range(start, end+1):
                        # Prefer the fullest, most central window. Break ties with
                        # the shorter serialized context, then physical order.
                        priority = (end-start, -abs(start+end-2*i), -cost, -start)
                        options[i].append((priority, window, members))
            for i, doc in enumerate(ordered):
                _, window, members = max(options[i], key=lambda r: r[0])
                wid = window.metadata['id']
                if self.members.setdefault(wid, members) != members or (wid in docs and window != docs[wid]):
                    raise ValueError('Window identifier collision')
                self.by_key[doc.metadata['id']] = wid
                self.documents[wid] = window
        self.identity = digest([VERSION, self.by_key, self.members])

    def select(self, selection, count, *, structure=None, request=None):
        trace = selection.trace
        keys = trace['candidate_ids']
        leads = [d.metadata['id'] for d in selection.documents]
        if (not set(leads) <= set(keys) or set(keys) != {
                key for call in trace['lookups'] for key in call['returned_ids']}):
            raise ValueError('Unbound window key')
        # A duplicate result still consumes a position in its original lookup.
        calls = [dict(c, key_ids=c['returned_ids'],
                      returned_ids=[self.by_key[key] for key in c['returned_ids']]) for c in trace['lookups']]
        candidates = list(dict.fromkeys(self.by_key[key] for key in keys))
        order = (structure.order(request, keys, leads) if structure else
                 list(dict.fromkeys(self.by_key[k] for k in leads + keys)))
        if set(order) != set(candidates) or len(order) != len(candidates):
            raise ValueError('Only returned windows may be ranked')
        chosen, covered, context = [], set(), ''
        for wid in order:
            if covered.issuperset(self.members[wid]):
                continue
            doc = self.documents[wid]
            joined = '\n\n'.join(filter(None, (context, format_context(doc))))
            if count(joined) <= 4000:
                context = joined
                chosen.append(doc)
                covered.update(self.members[wid])
                if len(chosen) == 6:
                    break
        return Selection(chosen, context, dict(trace, version=VERSION, key_policy=trace['version'],
                         window_index=self.identity, key_ids=keys, key_leads=leads, lookups=calls,
                         structure=bool(structure), display_order=order,
                         candidate_ids=candidates))

