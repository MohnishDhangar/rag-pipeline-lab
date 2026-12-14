"""Owner-side, independently labeled claim and passage checks. No model or retrieval."""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Literal

from pydantic import Field

from rag_lab.copilot.quotations import literal_reason
from rag_lab.copilot.scope import Query, resolve
from rag_lab.evaluation.copilot_review import require
from rag_lab.evaluation.experiment import digest, snapshot
from rag_lab.evaluation.judge_v2 import StrictModel, Text
from rag_lab.evaluation.m5 import normalized, seal, unique, verify

LABELS = ('supported', 'unsupported', 'contradicted', 'uncertain')


class Pair(StrictModel):
    id: Text
    question: Text
    paper: Text
    property: Text
    passage_id: Text
    claim: Text
    excerpt: Text


class Intake(StrictModel):
    version: Literal['copilot-claim-pairs-v1']
    author: Text
    bundle: Text
    pairs: list[Pair] = Field(min_length=1)


def blank():
    return dict(version='copilot-claim-pairs-v1', author='', bundle='',
                pairs=[dict.fromkeys(Pair.model_fields, '')])


def _inputs(engine, row):
    result = resolve(Query(question=row.question), engine.registry)
    needs = [n for n in result.needs if n.paper_id == row.paper and n.property == row.property]
    require(not result.unresolved_scope and len(needs) == 1 and row.passage_id in engine.docs,
            'Unknown or ambiguous requested field or source')
    passage = engine.passage(row.passage_id)
    require(engine.page(passage)[passage.start:passage.end] == passage.text and engine.pdf_path(passage.edition),
            'Invalid passage, page or edition')
    return needs[0], passage, result.explicit_matches


def prepare(engine, draft, *, simulation=False):
    data = Intake.model_validate(draft)
    require(engine.record['fixture'] == simulation and engine.record['identity'] == data.bundle,
            'Mismatched source collection')
    require(normalized(data.author) and len(unique(data.model_dump()['pairs'], 'id')) == len(data.pairs),
            'Unknown author or duplicate pair')
    seen, rows = set(), []
    for item in data.pairs:
        _, passage, _ = _inputs(engine, item)
        key = digest(item.model_dump(exclude={'id'}))
        require(key not in seen and all(v.strip() for v in item.model_dump().values()), 'Blank or repeated pair')
        seen.add(key)
        rows.append(dict(**item.model_dump(), source=asdict(passage), requested_title=engine.titles[item.paper]))
    packet = seal('copilot-support-review-v1', dict(draft=digest(draft), bundle=data.bundle,
        simulation=simulation, rows=rows, software=snapshot(Path(__file__).parents[1])))
    form = dict(packet=packet['identity'], reviewer='', reviewed_at='',
                rows=[dict(id=p.id, label='', notes='') for p in data.pairs])
    return packet, form


def score(engine, draft, packet, forms, *, simulation=False):
    verify(packet, 'copilot-support-review-v1')
    require(packet == prepare(engine, draft, simulation=simulation)[0], 'Review packet no longer current')
    data = Intake.model_validate(draft)
    require(len(forms) >= 2, 'Need independent labels')
    decisions, used = [], {normalized(data.author)}
    for form in forms:
        reviewer = normalized(form['reviewer'])
        require(reviewer and reviewer not in used and (simulation or not reviewer.startswith('synthetic-'))
                and form['packet'] == packet['identity'], 'Unbound or dependent reviews')
        require(datetime.fromisoformat(form['reviewed_at']).tzinfo is not None, 'Supply a UTC offset')
        used.add(reviewer)
        labels = unique(form['rows'], 'id')
        require(set(labels) == {r.id for r in data.pairs}
                and all(r['label'] in LABELS for r in labels.values()), 'Missing label')
        decisions.append(labels)
    rows, totals = [], Counter()
    for item in data.pairs:
        need, passage, aliases = _inputs(engine, item)
        reason = literal_reason(need, passage, item.claim, item.excerpt, aliases)
        labels = [review[item.id]['label'] for review in decisions]
        agreed = len(set(labels)) == 1
        if not agreed or labels[0] == 'uncertain':
            bucket = 'pending'
        elif labels[0] == 'supported':
            bucket = 'false_rejection' if reason else 'accepted_supported'
        else:
            bucket = 'withheld_unsupported' if reason else 'false_acceptance'
        rows.append(dict(id=item.id, decisions=labels, reason=reason, category=bucket))
        totals[bucket] += 1
        totals['disagreements'] += int(not agreed)
    return seal('copilot-support-score-v1', dict(packet=packet['identity'], simulation=simulation,
        totals=dict(totals), n=len(rows), rows=rows, review_hashes=[digest(f) for f in forms],
        semantic_qualification=False, policy='literal quotations only'))
