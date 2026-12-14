"""Owner-side intake, independent review and single-use blind search. No inference."""
import argparse
from pathlib import Path

from rag_lab.copilot.bundles import active_root, read
from rag_lab.copilot.search import Search
from rag_lab.evaluation.copilot_review import (Draft, exposure, freeze, packet, review_form, rules,
                                             search_once, validate)
from rag_lab.evaluation.experiment import digest, file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from scripts.copilot.controls import cohort
from scripts.copilot.runs import BASE, CORPORA, fresh, write


def development():
    papers, editions, texts, sources = [], {}, [], {}
    for name, root in CORPORA.items():
        papers.extend(read(root / 'config/papers.json'))
        for row in read_jsonl(root / 'data/corpus.jsonl'):
            m = row['metadata']
            editions[m['paper_id']] = m['pdf_sha256']
        texts.extend(ref.question for ref, *_ in cohort(name))
        sources[name] = file_digest(root / 'data/corpus.jsonl')
    papers.extend(read(Path('config/papers.json')))
    for name in ('eval_set', 'heldout_eval_set', 'new_papers_reviewed_pages_v2',
                 'heldout_robustness_candidate_30', 'robustness_unsupported_challenges_8'):
        path = Path('eval') / f'{name}.json'
        if not path.is_file():
            continue
        data = read(path)
        sources[name] = file_digest(path)
        rows = data if isinstance(data, list) else data.get('questions', [])
        texts.extend(row['question'] for row in rows if isinstance(row, dict) and row.get('question'))
    return exposure(papers, editions, texts, phases={'development': digest(sources)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='stage', required=True)
    for stage in ('packet', 'validate', 'freeze', 'search'):
        p = sub.add_parser(stage)
        p.add_argument('--output', required=True, type=Path)
        if stage == 'packet':
            p.add_argument('--purpose', choices=['search', 'pilot', 'confirmation'], required=True)
            p.add_argument('--size', type=int)
            continue
        p.add_argument('--store', type=Path, required=True)
        if stage == 'search':
            p.add_argument('--freeze', type=Path, required=True)
            continue
        p.add_argument('--draft', type=Path, required=True)
        p.add_argument('--history', type=Path, required=True)
        if stage == 'freeze':
            p.add_argument('--reviews', required=True, type=Path, nargs='+')
    args = parser.parse_args()
    out = args.output
    if args.stage == 'packet':
        draft, _ = packet(args.purpose, size=args.size)
        fresh(out, inputs='empty intake', policy=args.purpose, prompt=None)
        write(out / 'draft.private.json', draft)
        write(out / 'draft.schema.json', Draft.model_json_schema())
        write(out / 'review.private.json', review_form(draft))
        write(out / 'development.private.json', development())
        write(out / 'rules.json', rules(args.purpose, len(draft['questions'])))
        print(f'Prepared {len(draft["questions"])} empty slots. Independent review pending.')
        return

    root, identity = active_root(args.store)
    if args.stage == 'search':
        frozen = read(args.freeze / 'cohort.private.json')
        runtime = read(args.freeze / 'queries.json')
        fresh(out, inputs=frozen['identity'], policy=frozen['policy'], prompt=None)
        engine = Search(root, frozen['policy'], expected=identity)
        result = search_once(engine, frozen, runtime, BASE / 'copilot-blind-runs')
        write(out / 'report.private.json', result)
        print('Evidence gates met:', result['quality_met'])
        return

    draft = Draft.model_validate(read(args.draft))
    history = read(args.history)
    baseline = development()
    if (history['phases'].get('development') != baseline['phases']['development']
            or any(not set(baseline[k]) <= set(history[k]) for k in ('sources', 'questions'))):
        raise ValueError('Incomplete or different development exclusions')
    engine = Search(root, draft.policy, expected=identity)
    fresh(out, inputs=digest(draft.model_dump()), policy=draft.policy, prompt=None)
    if args.stage == 'validate':
        groups = validate(draft, engine, history)
        write(out / 'review.private.json', review_form(draft.model_dump()))
        print(len(set(groups.values())), 'connected groups. Independent sign-off pending.')
        return
    frozen, runtime, history = freeze(draft.model_dump(), [read(p) for p in args.reviews], engine, history)
    write(out / 'cohort.private.json', frozen)
    write(out / 'queries.json', runtime)
    write(out / 'history.private.json', history)
    print('Review bindings verified. No blind run or model request was made.')


if __name__ == '__main__':
    main()
