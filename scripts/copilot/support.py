"""Prepare, independently label and score private claim/passage pairs offline."""
import argparse
from pathlib import Path

from rag_lab.copilot.bundles import active_root, read
from rag_lab.copilot.search import Search
from rag_lab.evaluation.copilot_support import Intake, LABELS, blank, prepare, score
from scripts.copilot.runs import fresh, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest='stage', required=True)
    for name in ('blank', 'prepare', 'score'):
        stage = stages.add_parser(name)
        stage.add_argument('--output', type=Path, required=True)
        if name != 'blank':
            stage.add_argument('--draft', type=Path, required=True)
            stage.add_argument('--store', type=Path, required=True)
        if name == 'score':
            stage.add_argument('--packet', type=Path, required=True)
            stage.add_argument('--reviews', type=Path, nargs='+', required=True)
    args = parser.parse_args()
    out = args.output
    if args.stage == 'blank':
        fresh(out, inputs='unlabeled claim intake', policy='literal quotations only', prompt=None)
        write(out / 'draft.private.json', blank())
        write(out / 'schema.json', Intake.model_json_schema())
        write(out / 'labels.json', LABELS)
        return
    root, identity = active_root(args.store)
    search = Search(root, expected=identity)
    draft = read(args.draft)
    fresh(out, inputs=identity, policy='literal quotations only', prompt=None)
    if args.stage == 'prepare':
        packet, form = prepare(search, draft)
        write(out / 'packet.private.json', packet)
        write(out / 'form.private.json', form)
        write(out / 'labels.json', LABELS)
    else:
        result = score(search, draft, read(args.packet), [read(p) for p in args.reviews])
        write(out / 'scores.private.json', result)
        print(result['totals'])


if __name__ == '__main__':
    main()
