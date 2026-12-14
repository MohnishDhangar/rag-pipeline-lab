"""Coverage under all wordings of a question, holding its sources and anchors fixed."""
import argparse
from collections import Counter
from pathlib import Path

from rag_lab.copilot.bundles import read
from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.m5 import normalized, unique
from scripts.copilot.audit import check
from scripts.copilot.runs import fresh, write
from scripts.copilot.sections_report import paired
from scripts.copilot.wording import ARMS, author_groups, match_variants, read_pairs


def align(forms):
    """One independent unit per topic. Never count paraphrases as new topics."""
    check(len(forms) >= 2, 'Supply at least two forms')
    all_rows = [r for form in forms for r in form]
    unique(all_rows, 'question_id')
    check(len({normalized(r['question']) for r in all_rows}) == len(all_rows), 'Repeated question text')
    first, *rest = forms
    variants = [{a['question_id']: b for a, b in match_variants(first, other)} for other in rest]
    return [(r, *(v[r['question_id']] for v in variants)) for r in first]


def robust(groups, arms=(*ARMS, 'evidence'), *, expanded=None):
    base = [group[0] for group in groups]
    check(bool(base) and all(len(g) == len(groups[0]) for g in groups), 'No complete question series')
    report = dict(n=len(groups), forms=len(groups[0]), families=len({r['cluster'] for r in base}), arms={})
    if expanded:
        check([r['question_id'] for r in expanded] == [r['question_id'] for r in base], 'Changed families')
        report['with_shared_authors'] = len({r['cluster'] for r in expanded})
    for arm in arms:
        report['arms'][arm] = dict(exact_complete_all=sum(
            all(r['exact'] and r[arm]['final'] == 1 for r in group) for group in groups))
    for stage in ('candidate', 'final'):
        indicators = {a: [all(r[a][stage] == 1 for r in group) for group in groups] for a in arms}
        for arm in arms:
            counts = [sum(r[arm][stage] == 1 for r in group) for group in groups]
            entry = dict(all=sum(indicators[arm]), never=counts.count(0), histogram=Counter(counts))
            if arm != arms[-1]:
                entry['challenger_vs_arm'] = paired(base, indicators[arms[-1]], indicators[arm])
                if expanded and arm in ('focused', 'adjacent'):
                    entry['shared_authors'] = paired(expanded, indicators[arms[-1]], indicators[arm])
            report['arms'][arm][stage] = entry
    return report


def run(sources, pairs, library, output):
    arms = (*ARMS, 'evidence')
    check(len(sources) == len(pairs) >= 2, 'Supply one pair report per form')
    files = [*sources, *pairs, library]
    fresh(output, inputs={str(p): file_digest(p) for p in files}, policy='complete under all phrasings')
    loaded = [read_pairs(s, p, arms=arms) for s, p in zip(sources, pairs, strict=True)]
    check(len({(spec['bundle'], spec['corpus']) for spec, _ in loaded}) == 1, 'Mixed bundles')
    aligned = align([spec['rows'] for spec, _ in loaded])
    groups = [[rows[u['question_id']] for u, (_, rows) in zip(group, loaded, strict=True)] for group in aligned]
    categories = ('all', 'single', 'comparison')
    shared = author_groups([g[0] for g in groups], read(library))
    summary = {}
    for kind in categories:
        indices = [i for i, g in enumerate(groups) if kind == 'all' or g[0]['stratum'] == kind]
        summary[kind] = robust([groups[i] for i in indices], arms, expanded=[shared[i] for i in indices])
    private = [dict(ids=[r['question_id'] for r in group], stratum=group[0]['stratum'],
                    coverage={a: [r[a] for r in group] for a in arms})
               for group in groups]
    write(output / 'topics.private.json', private)
    write(output / 'summary.json', summary)
    for kind in categories:
        print(kind, {a: entry['final']['all'] for a, entry in summary[kind]['arms'].items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('sources', 'pairs'):
        parser.add_argument('--' + name, required=True, nargs='+', type=Path)
    parser.add_argument('--library', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    run(**vars(parser.parse_args()))
