"""Rebuild exposed development bundles in a fresh store from separately frozen inputs."""
import argparse
from pathlib import Path
from time import perf_counter

from rag_lab.copilot.bundles import read, stage, switch
from scripts.copilot.runs import BASE, CORPORA, TOKENIZER, fresh, inventory, write


def run(output, pins):
    inputs = read(pins)['inputs']
    if inputs != {name: inventory(path) for name, path in CORPORA.items()}:
        raise ValueError('A development input differs from the baseline')
    fresh(output, inputs=inputs, policy='offline-exposed-v1', prompt=None)
    dirs = [Path('data/papers'), BASE / 'm2-m3-20261210/papers',
            *(root / 'papers' for root in CORPORA.values())]
    for name, root in CORPORA.items():
        start = perf_counter()
        record = stage(output, name, root, dirs, TOKENIZER, colbert_index=inputs[name]['colbert_index_sha256'])
        report = dict(identity=record['identity'], editions=len(record['editions']),
                      chunks=record['chunks'], seconds=perf_counter()-start)
        write(output / (name + '.json'), report)
        print(name, report, flush=True)
    # This pointer is local to the new store and never switches the source store.
    switch(output, 'm5')
    switch(output, 'pilot')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pins', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.pins)
