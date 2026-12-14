"""Review the M1 disposition conflicts and replay stored receipts offline."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.judge_v2 import Case
from rag_lab.evaluation.qualification import _assessment
from rag_lab.llms.cloud import gemini_text


BASE = Path('data/benchmarks/m1-historical-20261210')
OUT = Path('data/benchmarks/m2-m3-20261210')
CONFLICT = 'Disposition conflicts with the stored system outcome'
REVIEW = {
    'b1_cross_01': 'No source characterization or comparison is offered.',
    'b1_cross_02': 'The response explicitly declines the requested comparison and offers no method facet.',
    'b1_cross_03': 'Any graph message-passing or residual background leaves the requested out-of-distribution trade-off unanswered.',
    'b1_cross_04': 'No comparison of training-noise regularization mechanisms is offered.',
    'b1_gns_02': 'Any named ablation variables leave the requested measured impact or ranking unanswered.',
    'b1_ntk_pinn_03': 'Any weight trends or other experiment results leave the requested Poisson error values and comparison unanswered.',
    'b1_pinn_gnn_pue_01': 'The general PINN description supplies neither requested constraint.',
    'b1_pinn_orig_01': 'Any general caveat or mention of two formulations leaves their methods and differences unanswered.',
    'b1_pinn_orig_03': 'Any known parameter or setup details leave the requested estimation errors unanswered.',
    'b2_xpinn_005': 'The supplied FNO information belongs to a different experiment and supplies no XPINN inverse result.',
    'b3_cross_006': 'No MeshGraphNets facet or comparison is offered.',
    'b3_meshgraphnets_004': 'Any generic configuration list leaves the two influential parameters and findings unanswered.',
}


def replay(case, spec, receipt):
    prepared = SimpleNamespace(
        model='gemini-3.8-flash', compact=True, verified=True,
        output_tokens=spec['output_token_bound'],
        entry=SimpleNamespace(case=case, expected_revision=None, input_token_bound=spec['input_token_bound']),
    )
    try:
        result, _, _, _ = _assessment(prepared, receipt)
        return {'accepted': True, 'disposition': result['disposition']}
    except (ValueError, TypeError, KeyError, AttributeError) as exc:
        return {'accepted': False, 'detail': str(exc).splitlines()[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUT / 'm1-disposition-audit.json')
    target = parser.parse_args().output
    files = {name: BASE / name for name in ('selected-requests.json', 'candidate-cases.json', 'score-rows-200.jsonl')}
    specs = {tuple(s['key']): s for s in json.loads(files['selected-requests.json'].read_bytes())}
    cases = json.loads(files['candidate-cases.json'].read_bytes())
    scores = [json.loads(line) for line in files['score-rows-200.jsonl'].read_text().splitlines()]
    conflicts = [r for r in scores if r.get('validation_detail') == CONFLICT]
    assert len(scores) == len(specs) == 200 and len(conflicts) == 20
    rows = []
    with sqlite3.connect('file:data/benchmarks/project-budget.sqlite?mode=ro', uri=True) as db:
        for row in conflicts:
            key = tuple(row[field] for field in ('strategy', 'backend', 'question_id'))
            strategy, backend, qid = key
            spec = specs[key]
            case = Case.model_validate(cases[spec['case_id']])
            state, raw = db.execute(
                'SELECT state, receipt FROM historical_judge_attempts_v1 WHERE request=?',
                (spec['request_id'],),
            ).fetchone()
            assert state == 'failed' and case.outcome == 'answered'
            receipt = json.loads(raw)
            judge = json.loads(gemini_text(receipt['response']))['disposition']
            original = replay(case, spec, receipt)
            assert original == {'accepted': False, 'detail': CONFLICT}
            partial = backend == 'dense' and qid == 'b1_cross_02'
            outcome = 'answered' if partial else 'abstained'
            reason = REVIEW[qid]
            if partial:
                reason = ('The response describes XPINN domain decomposition, supplying one side of the '
                          'requested comparison. It explicitly declines the PINN-GNN PUE side and cannot complete the contrast.')
                if strategy == 'multi_query':
                    reason += ' It also describes residual minimization and mentions interface conditions in XPINN.'
            rows.append({
                'question_id': qid, 'strategy': strategy, 'backend': backend, 'case_id': case.id,
                'request_id': spec['request_id'], 'answer_sha256': sha256(case.answer.encode()).hexdigest(),
                'receipt_sha256': sha256(raw.encode()).hexdigest(), 'archive_outcome': case.outcome,
                'judge_disposition': judge, 'reviewed_semantics': 'partial_answer' if partial else 'abstention',
                'reviewed_outcome': outcome, 'judgment': 'judge_misread_partial' if partial else 'archive_outcome_conflict',
                'basis': reason,
                'normalized_replay': replay(case.model_copy(update={'outcome': outcome}), spec, receipt),
            })
    report = {
        'inputs': {name: file_digest(path) for name, path in files.items()},
        'review_method': 'Assistant review of the exact stored answer against the requested facets and raw judge disposition.',
        'archive_policy': 'Audit overlay only. M1 scores, records, and budgets retain their original values.',
        'reviewed_semantics': dict(Counter(r['reviewed_semantics'] for r in rows)),
        'raw_judge_dispositions': dict(Counter(r['judge_disposition'] for r in rows)),
        'normalized_replays': dict(Counter('accepted' if r['normalized_replay']['accepted']
                                          else r['normalized_replay']['detail'] for r in rows)),
        'rows': rows,
    }
    with target.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2)
        f.write('\n')
    print({k: report[k] for k in ('reviewed_semantics', 'raw_judge_dispositions', 'normalized_replays')})


if __name__ == '__main__':
    main()
