"""Offline sensitivity test for grouped source labels in archived claim assessments.

Never reindex a judge's marker numbers or infer new claim assignments. An
expanded label identifies a visible passage, independent of its grounding.
"""
from __future__ import annotations

import re

from rag_lab.knowledge.citations import citation_label


def resolve_group(label, allowed):
    """Accept an entire list of exact labels, including the physical page numbers."""
    parts = [p.strip() for p in re.split(r'[,;]\s*(?:SOURCE\s+)?', label)]
    if len(parts) < 2 or not all(p and p in allowed for p in parts):
        return None
    return [(p, allowed[p]) for p in parts]


def _ratio(n, d):
    return n / d if d else None


def links(case, claims, *, expand):
    """Repeat precision and completeness with the same evidence requirements.

    A physical marker may be used by several claims. Credit a given label at
    most once per claim, and charge every unassigned marker to precision.
    """
    allowed = {citation_label(p.model_dump()): p.id for p in case.evidence}
    if len(allowed) != len(case.evidence):
        raise ValueError('Duplicate evidence label')
    ids = set(allowed.values())
    markers = {}
    expanded = labels = 0
    for number, given in case.citations().items():
        label, pid = given['label'], given['passage_id']
        if pid != allowed.get(label):
            raise ValueError('Citation and archived context differ')
        group = resolve_group(label, allowed) if expand and not pid else None
        if group:
            expanded += 1
            labels += len(group)
        markers[number] = group or [(label, pid)]
    assigned = set()
    linked = valid = supported = complete = worthy = 0
    details = []
    for claim in claims:
        numbers, required = set(claim['citations']), set(claim['evidence_ids'])
        if not numbers <= markers.keys() or not required <= ids:
            raise ValueError('Assessment points outside the answer or supplied context')
        assigned.update(numbers)
        refs = dict(pair for n in numbers for pair in markers[n])
        cited = {p for p in refs.values() if p}
        grounded = claim['grounding'] == 'supported'
        full = grounded and bool(required) and required <= cited
        linked += len(refs)
        valid += sum(bool(pid) for pid in refs.values())
        if grounded:
            supported += sum(pid in required for pid in refs.values())
        worthy += claim['citation_worthy']
        complete += claim['citation_worthy'] and full
        details.append(dict(quote=claim['quote'], grounding=claim['grounding'], worthy=claim['citation_worthy'],
                            markers=sorted(numbers), cited=sorted(cited), required=sorted(required),
                            missing=sorted(required - cited), outside=sorted(cited - required),
                            unresolved=sum(pid is None for pid in refs.values()), full_group=full))
    total = sum(len(group) for group in markers.values())
    matches = sum(bool(pid) for group in markers.values() for _, pid in group)
    unused = sum(len(markers[n]) for n in markers.keys() - assigned)
    return dict(expanded_groups=expanded, expanded_labels=labels,
                emitted_citations=total, resolved=matches, linked_citations=linked, supporting_links=supported,
                citation_identity=_ratio(matches, total), claim_citation_identity=_ratio(valid, linked),
                citation_precision=_ratio(supported, linked + unused), citation_worthy_claims=worthy,
                citation_completeness=_ratio(complete, worthy), unassigned_citation_markers=unused,
                claims=details)
