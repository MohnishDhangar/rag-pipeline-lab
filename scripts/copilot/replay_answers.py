"""Replay sealed answer checks. A format rejection is not an entailment diagnosis."""
import argparse
from collections import Counter
from hashlib import sha256
from pathlib import Path
import re
from types import SimpleNamespace

from rag_lab.copilot.answers import VERSION, parse_proposals
from rag_lab.copilot.quotations import NUMBERS, sentences
from rag_lab.copilot.scope import Query, resolve
from rag_lab.core.pipeline import EvidenceAwarePipeline
from rag_lab.core.trace import RAGResult
from rag_lab.evaluation.m5 import parse, unique
from rag_lab.knowledge.citations import citation_label
from rag_lab.knowledge.paper_registry import PaperRegistry
from scripts.copilot.audit import AUDIT, check, inputs, recorded
from scripts.copilot.runs import CORPORA, fresh, inventory, write

LABELS = re.compile(r'(?:\[SOURCE\s+[^\]]+\](?:[ \t,;]*))+')
QUOTES = re.compile(r'["“]([^"“”]{10,})["”]')


def screen(case):
    """Necessary literal checks on unstructured answers, without assigning new gold links.

    Compare each adjacent number to the entire printed citation group. A missing literal
    could be an equivalent expression or conversion. Detection is descriptive only.
    """
    answer = case['answer']
    evidence = {citation_label(p): p['text'] for p in case['evidence']}
    prior = 0
    counts = Counter()
    for group in LABELS.finditer(answer):
        labels = [label.strip() for field in re.findall(r'\[SOURCE\s+([^\]]+)\]', group[0])
                  for label in re.split(r',\s*SOURCE\s+', field)]
        if not set(labels) <= evidence.keys():
            counts['unresolved_label'] += 1
            continue
        texts = [evidence[label] for label in labels]
        fragment = answer[prior:group.start()].strip().rsplit('\n', 1)[-1]
        prior = group.end()
        if not fragment:
            counts['unassigned_fragment'] += 1
            continue
        clause = re.split(r'(?<=[.!?])\s+', fragment)[-1]
        numbers = set(NUMBERS.findall(clause))
        if numbers:
            counts['numeric_groups'] += 1
            if numbers - set(NUMBERS.findall(' '.join(texts))):
                counts['numeric_mismatch'] += 1
        for quote in QUOTES.findall(clause):
            counts['quoted_fragments'] += 1
            if not any(quote in text for text in texts):
                counts['inexact_quote'] += 1
        if len(labels) == 1 and clause.strip('"“”') in sentences(texts[0]):
            counts['literal_sentence'] += 1
    return dict(counts)


def replay(name, versions, output):
    archived, rows = recorded(name, parse(AUDIT)['measurements'][name], versions)
    cohort, mapping, report, _ = inputs(name)
    registry = PaperRegistry(parse(CORPORA[name] / 'config/papers.json'))
    questions = unique(cohort['rows'], 'query_id')
    sources = {}
    for qid, q in questions.items():
        request = resolve(Query(question=q['reference']['question']), registry)
        cross = len(q['paper_ids']) > 1
        exact = set(request.paper_ids) == set(q['paper_ids']) and not request.unresolved_scope
        check(not cross or exact or request.unresolved_scope, 'Silent substitution on exposed comparison')
        sources[qid] = dict(comparison_expected=cross, comparison=request.comparison,
                            resolved=exact, clarify=request.unresolved_scope)
    for row, link in zip(rows, mapping['rows'], strict=True):
        case = link['case']
        evidence = case['evidence']
        runner = SimpleNamespace(registry=registry, run_with_trace=lambda q:
            RAGResult(q, case['answer'], 'recorded', [p['text'] for p in evidence], evidence, 0))
        current = EvidenceAwarePipeline(runner).run_with_trace(case['reference']['question'])
        try:
            parse_proposals(case['answer'])
            schema = 'parseable_requires_revalidation'
        except ValueError:
            schema = 'no_structured_claim_mapping'
        diag = screen(case)
        gap = current.trace['missing_required_papers']
        row.update(scope_action=current.trace['reliability']['action'], scope_gap=gap,
                   clarify=current.trace['scope_clarification'], schema=schema, screening=diag,
                   answer_digest=sha256(case['answer'].encode()).hexdigest(),
                   literal_flag=bool(set(diag) & {'numeric_mismatch', 'unresolved_label', 'inexact_quote'}))
        if row['accepted'] and row['missing']:
            check(row['scope_action'] == 'abstain' and set(row['missing']) <= set(gap),
                  'New scope policy failed to expose missing required paper')
    write(output / f'{name}.private.json', rows)

    def group(subset):
        return dict(n=len(subset), scope_withheld=sum(r['scope_action'] == 'abstain' for r in subset),
                    literal_flags=sum(r['literal_flag'] for r in subset),
                    union_flags=sum(r['literal_flag'] or r['scope_action'] == 'abstain' for r in subset),
                    schema_unavailable=sum(r['schema'] == 'no_structured_claim_mapping' for r in subset),
                    literal_sentences=sum(bool(r['screening'].get('literal_sentence')) for r in subset),
                    numeric_flags=sum(bool(r['screening'].get('numeric_mismatch')) for r in subset),
                    inexact_quote_flags=sum(bool(r['screening'].get('inexact_quote')) for r in subset))

    accepted = [r for r in rows if r['accepted']]
    missing = [r for r in accepted if r['missing']]
    scope = list(sources.values())
    multi = [s for s in scope if s['comparison_expected']]
    return dict(report=report['identity'], legacy=archived['counts'], all_rows=group(rows),
                accepted=group(accepted), imperfect=group([r for r in accepted if r['bad']]),
                other_accepted=group([r for r in accepted if not r['bad']]),
                gaps_exposed=sorted(r['distinct_papers'] for r in missing),
                scope=dict(comparisons=len(multi), exact=sum(s['resolved'] for s in multi),
                           clarify=sum(s['clarify'] for s in multi), other=len(scope)-len(multi),
                           false_comparisons=sum(s['comparison'] and not s['comparison_expected'] for s in scope)))


def run(output):
    versions = {name: inventory(CORPORA[name]) for name in ('m5', 'pilot')}
    fresh(output, inputs=versions, policy=VERSION, prompt='recorded, no generation')
    summary = {name: replay(name, version, output) for name, version in versions.items()}
    check(sum(s['scope']['exact'] for s in summary.values()) >= 10
          and not any(s['scope']['false_comparisons'] for s in summary.values()), 'Scope regression')
    write(output / 'summary.json', summary)
    print(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
