"""Measure wording sensitivity on exposed, pinned development probes. No search."""
import argparse
from collections import defaultdict
from pathlib import Path

from rag_lab.copilot.bundles import read
from rag_lab.evaluation.experiment import digest, file_digest
from rag_lab.evaluation.m5 import normalized, unique, verify
from rag_lab.evaluation.m5_analysis import connected_clusters
from scripts.copilot.audit import check
from scripts.copilot.runs import fresh, write
from scripts.copilot.sections_report import paired
from scripts.copilot.window_study import POLICIES, check_pairing

ARMS = (*POLICIES, 'focused')


def match_variants(original, variant):
    """Join by every source and fact field. Never assume matching row order."""
    def index(rows):
        unique(rows, 'question_id')
        result = {digest({k: v for k, v in row.items() if k not in ('question_id', 'question')}): row
                  for row in rows}
        check(len(result) == len(rows), 'Ambiguous correspondence between forms')
        return result

    old, new = index(original), index(variant)
    texts = {normalized(r['question']) for r in original + variant}
    check(old and old.keys() == new.keys() and len(texts) == len(original) + len(variant)
          and len(unique(original + variant, 'question_id')) == len(texts),
          'Requires distinct wordings with identical anchors, scopes, strata and groups')
    return [(old[k], new[k]) for k in old]


def warnings(rows):
    """A search lead can be present even when one or more required excerpts are absent."""
    flags = dict(complete_all_located=0, complete_other=0, incomplete_all_located=0,
                 incomplete_other=0, conflict_flags=0)
    for row in rows:
        cells = row['diagnostics']['focused']['cells']
        state = 'complete' if row['focused']['final'] == 1 else 'incomplete'
        suffix = 'all_located' if cells and set(cells) == {'located'} else 'other'
        flags[f'{state}_{suffix}'] += 1
        flags['conflict_flags'] += int('conflicting' in cells)
    return flags


def read_pairs(source, paired_file, *, arms=ARMS):
    probes = read(source)
    verify(probes, 'literature-probes-v1')
    rows = unique(read(paired_file), 'question_id')
    check(rows.keys() == unique(probes['rows'], 'question_id').keys(), 'Missing scored variants')
    for question in probes['rows']:
        row = rows[question['question_id']]
        check(all(row[k] == question[k] for k in ('stratum', 'papers', 'cluster')),
              'Unpaired group or scope')
        binding = None
        for arm in arms:
            result = dict(row['diagnostics'][arm], metrics=row[arm], clarify=row['clarify'], stratum=row['stratum'])
            binding = check_pairing(arm, result, binding)
            bundle, request, facts = binding
            check(bundle == probes['bundle'] and request['question'] == question['question']
                  and set(facts) == unique(question['anchors'], 'id').keys()
                  and row['exact'] == (set(question['papers']) == set(request['paper_ids'])),
                  'Changed bundle, question, facts or scope')
    return probes, rows


def author_groups(rows, catalog):
    """Sensitivity analysis grouping papers sharing a full author name."""
    papers = {r['paper']['short_id']: r['paper'] for r in catalog['records'] if r['cohort'] == 'research'}
    connections = []
    for row in rows:
        authors = {normalized(a) for p in row['papers'] for a in papers[p]['authors'].split(';') if a.strip()}
        connections.append(dict(question_id=row['question_id'], paper_ids=[
            'cluster/' + row['cluster'], *('author/' + a for a in sorted(authors))]))
    clusters = connected_clusters(connections)
    return [dict(row, cluster=clusters[row['question_id']]) for row in rows]


def compare(rows, others, expanded):
    summary = dict(n=len(rows), groups=len({r['cluster'] for r in rows}), arms={})
    for arm in ARMS:
        item = {}
        for stage in ('candidate', 'final'):
            first = [r[arm][stage] for r in rows]
            second = [r[arm][stage] for r in others]
            f = [v == 1 for v in first]
            s = [v == 1 for v in second]
            item[stage] = dict(first=sum(f), second=sum(s), both=sum(a and b for a, b in zip(f, s, strict=True)),
                               second_vs_first=paired(rows, s, f), fact_delta=paired(rows, second, first))
        summary['arms'][arm] = item
    summary['original_flags'] = warnings(rows)
    summary['reworded_flags'] = warnings(others)
    summary['with_shared_authors'] = {}
    for name, group in [('original', rows), ('reworded', others)]:
        summary['with_shared_authors'][name] = {
            control: paired(expanded, [r['focused']['final'] == 1 for r in group],
                            [r[control]['final'] == 1 for r in group])
            for control in ('adjacent', 'sections', 'windows')}
    return summary


def breakdown(row, question):
    """Attribute each missed fact to retrieval or selection, with a protected source pointer."""
    state = row['diagnostics']['focused']
    failures = []
    for a in question['anchors']:
        fact = state['facts'][a['id']]
        if not fact['final']:
            failures.append(dict(anchor=a, stage='selection' if fact['candidate'] else 'retrieval'))
    return dict(question=question['question'], question_id=row['question_id'], exact=row['exact'],
                cells=state['cells'], failed=failures, context=state['trace']['context_ids'])


def run(original, variant, first, second, library, output):
    fresh(output, inputs={key: file_digest(file) for key, file in [
        ('original', original), ('variant', variant), ('first', first), ('second', second), ('catalog', library)]},
          policy='wording sensitivity', prompt=None)
    a, left = read_pairs(original, first)
    b, right = read_pairs(variant, second)
    catalog = read(library)
    verify(catalog, 'copilot-local-papers-v1')
    check(all(a[k] == b[k] for k in ('corpus', 'bundle', 'scoring')), 'Incompatible probes')
    research = {r['paper']['short_id']: r['paper']['sha256'] for r in catalog['records']
                if r['cohort'] == 'research'}
    check(all(set(q['papers']) == {anchor['paper'] for anchor in q['anchors']}
              and all(research.get(anchor['paper']) == anchor['edition'] for anchor in q['anchors'])
              for q in a['rows']), 'Unknown research paper or edition')
    pairs = match_variants(a['rows'], b['rows'])
    rows, others, details = [], [], []
    for x, y in pairs:
        lrow = left[x['question_id']]
        rrow = right[y['question_id']]
        rows.append(lrow)
        others.append(rrow)
        details.append(dict(cluster=lrow['cluster'], stratum=lrow['stratum'],
                            original=breakdown(lrow, x), reworded=breakdown(rrow, y)))
    write(output / 'diagnostics.private.json', details)
    expanded = author_groups(rows, catalog)
    subsets = defaultdict(list)
    for i, r in enumerate(rows):
        subsets['all'].append(i)
        subsets[r['stratum']].append(i)
    stats = {name: compare(*([group[i] for i in indices] for group in (rows, others, expanded)))
             for name, indices in subsets.items()}
    write(output / 'summary.json', stats)
    print({k: v['arms']['focused']['final']['both'] for k, v in stats.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('original', 'variant', 'first', 'second', 'library', 'output'):
        parser.add_argument('--' + key, required=True, type=Path)
    run(**vars(parser.parse_args()))
