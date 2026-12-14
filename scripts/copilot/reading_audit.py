"""Test verifiable reading cues on existing development traces. No additional retrieval."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from rag_lab.copilot.bundles import read
from rag_lab.copilot.reading import guide
from rag_lab.copilot.records import make_record
from rag_lab.copilot.scope import Query, resolve
from rag_lab.copilot.search import Search, SearchResult, matrix, sha
from rag_lab.evaluation.experiment import digest, file_digest
from rag_lab.evaluation.m5 import unique, verify
from rag_lab.knowledge.citations import format_context
from scripts.copilot.audit import check
from scripts.copilot.runs import CORPORA, fresh, write
from scripts.copilot.window_study import audit, check_pairing, located, serving_probes


def restore(engine, trace):
    request = resolve(Query(question=trace['request']['question']), engine.registry)
    check(trace['bundle'] == engine.record['identity'] and trace['backend'] in ('focused', 'evidence')
          and digest(asdict(request)) == digest(trace['request'])
          and set(trace['permitted']) == set(engine.titles)
          and all(trace['text_sha256'][i] == sha(engine.docs[i].page_content) for i in trace['candidate_ids']),
          'Invalid source, request or access scope')
    ids = trace['context_ids']
    context = '\n\n'.join(format_context(engine.docs[i]) for i in ids)
    passages = tuple(engine.passage(key) for key in ids)
    result = SearchResult(request, passages, matrix(request, passages), tuple(trace['missing']), context, trace)
    audit(engine, result)
    return result


def relation(anchor, lead, passage):
    if (anchor['paper'], anchor['edition'], anchor['page']) != (passage.paper_id, passage.edition, passage.page):
        return 'elsewhere'
    if anchor['start'] >= lead.start and anchor['end'] <= lead.end:
        check(lead.text[anchor['start']-lead.start:anchor['end']-lead.start] == anchor['text'],
              'Changed anchor at highlighted offsets')
        return 'contained'
    if max(lead.start, anchor['start']) < min(lead.end, anchor['end']):
        return 'overlap'
    return 'elsewhere'


def inspect(engine, row, policy, ref):
    record = row['diagnostics'][policy]
    trace = record['trace']
    check_pairing(policy, dict(row, **record, metrics=row[policy]))
    result = restore(engine, trace)
    check(record['cells'] == [c.status for c in result.cells], 'Changed lexical diagnostics')
    passages = {p.id: p for p in result.passages}
    items = guide(result)
    highlights = list(dict.fromkeys(h for item in items for h in item.leads))
    if passages:
        exported = make_record(engine, result)
        check(exported['highlights'] == [asdict(h) for h in highlights], 'Export differs from reader')
    else:
        check(not highlights, 'Cannot highlight outside a result')
    item = dict(question_id=row['question_id'], cohort=row.get('cohort'), policy=policy,
                stratum=row['stratum'], clarification=row['clarify'], fields=[asdict(r) for r in items],
                context=trace['context_sha256'], passages=len(passages), highlights=len(highlights),
                lexical=record['cells'], anchors={}, facts=record['facts'])
    if ref is not None:
        direct = set()
        check(trace['request']['question'] == ref['question'] and row['papers'] == ref['papers']
              and row['cluster'] == ref['cluster'] and row['stratum'] == ref['stratum']
              and set(record['facts']) == set(unique(ref['anchors'], 'id')), 'Unpaired probe')
        for anchor in ref['anchors']:
            key = anchor['id']
            flags = record['facts'][key]
            check(all(flags[step] == any(located(engine.docs[i], anchor) for i in trace[field])
                      for step, field in [('final', 'context_ids'), ('candidate', 'candidate_ids')]),
                  'Anchor and trace disagree')
            relations = [relation(anchor, h, passages[h.passage_id]) for h in highlights]
            direct.update(i for i, match in enumerate(relations) if match == 'contained')
            item['anchors'][key] = ('outside_display' if not flags['final'] else
                                    'contained' if 'contained' in relations else
                                    'overlap' if 'overlap' in relations else 'elsewhere')
        item['highlights_with_anchor'] = len(direct)
    return item


def summary(items):
    negatives = [r for r in items if r['stratum'] == 'negative']
    positives = [r for r in items if r['stratum'] != 'negative']
    incomplete = [r for r in positives if not all(f['final'] for f in r['facts'].values())]
    return dict(turns=len(items), records=sum(bool(r['passages']) for r in items),
                passages=sum(r['passages'] for r in items), highlights=sum(r['highlights'] for r in items),
                states=Counter(f['status'] for r in positives for f in r['fields']),
                no_highlight=sum(bool(r['passages']) and not r['highlights'] for r in positives),
                anchors=Counter(v for r in positives for v in r['anchors'].values()),
                highlights_with_anchor=(sum(r['highlights_with_anchor'] for r in positives)
                                        if positives and 'highlights_with_anchor' in positives[0] else None),
                incomplete=len(incomplete),
                incomplete_all_lexical_located=sum(set(r['lexical']) == {'located'} for r in incomplete),
                incomplete_only_quantity_leads=sum({f['status'] for f in r['fields']} == {'value'} for r in incomplete),
                negative_highlights=sum(r['highlights'] for r in negatives),
                negative_clarifications=sum(r['clarification'] for r in negatives))


def run(pairs, output, store=None, bundle=None, probes=None):
    if not ((store and not bundle and not probes) or (bundle and probes and not store)):
        raise ValueError('Supply the historical store or a research bundle with exposed probes')
    inputs = dict(pairs=file_digest(pairs))
    if probes:
        inputs['probes'] = file_digest(probes)
    fresh(output, policy='development reading cues', inputs=inputs)
    batches = defaultdict(list)
    for row in read(pairs):
        batches[row.get('cohort')].append(row)
    check(set(batches) == ({None} if probes else set(CORPORA)), 'Unexpected collections')
    all_rows = {}
    for name, batch in batches.items():
        engine = Search(bundle if probes else store / 'versions' / name, 'bm25-windows')
        references = {}
        if probes:
            data = read(probes)
            verify(data, 'literature-probes-v1')
            serving_probes(engine.record, data)
            references = unique(data['rows'], 'question_id')
            check(unique(batch, 'question_id').keys() == references.keys(), 'Unpaired probes')
        for policy in ('focused', 'evidence'):
            all_rows.setdefault(policy, []).extend(inspect(engine, row, policy, references.get(row['question_id']))
                                                   for row in batch)
    write(output / 'rows.private.json', all_rows)
    stats = {k: summary(rows) for k, rows in all_rows.items()}
    write(output / 'summary.json', stats)
    print(stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('pairs', 'output', 'store', 'bundle', 'probes'):
        parser.add_argument('--' + arg, required=arg in ('pairs', 'output'), type=Path)
    run(**vars(parser.parse_args()))
