"""Build a local BGE index once, then measure vector, lexical and hybrid search offline."""
from __future__ import annotations

from argparse import ArgumentParser
import os
from pathlib import Path
from resource import RUSAGE_SELF, getrusage
from statistics import median
from time import perf_counter

from rag_lab.copilot.bundles import MANIFEST, read
from rag_lab.copilot.compact import CompactSearch
from rag_lab.copilot.search import Search
from rag_lab.copilot.vectors import build_index, local_encoder, read_index
from rag_lab.evaluation.experiment import file_digest
from scripts.copilot.runs import CORPORA, fresh, write
from scripts.copilot.window_study import exposed, probes


def offline_encoder(model):
    for key in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE'):
        if os.environ.get(key) != '1':
            raise ValueError('Run with local offline weights only.')
    return local_encoder(model)


def build(bundles, output, model):
    fresh(output, policy='local-bge-passage-index', inputs=[file_digest(p / MANIFEST) for p in bundles])
    encoder = offline_encoder(model)
    parent, indexes = None, {}
    for root in bundles:
        start = perf_counter()
        engine = Search(root, 'bm25')
        bundle = engine.record['identity']
        path = output / bundle
        identity = build_index(path, engine.docs, bundle, encoder, reuse=parent,
                               progress=lambda i, n: print(f'{i}/{n}', flush=True))
        bank = read_index(path, identity, engine.docs, bundle, encoder.spec)
        indexes[bundle] = dict(identity=identity, rows=len(bank.keys), dimensions=bank.vectors.shape[1],
                               bytes=bank.vectors.nbytes, reused=parent is not None, seconds=perf_counter()-start)
        if not parent:
            parent = bank
        print(indexes[bundle], flush=True)
    write(output / 'indexes.json', indexes)


def measure(args):
    if len(args.bundles) != 1 or not args.source or not args.policy:
        raise ValueError('Use one bundle, a policy and a development source.')
    if bool(args.name) == bool(args.probes):
        raise ValueError('Choose a named cohort or development probes.')
    root = args.bundles[0]
    bundle = read(root / MANIFEST)['identity']
    index = None
    if args.policy != 'terms':
        if not args.indexes or not args.manifest_sha256 or file_digest(
                args.indexes / 'indexes.json') != args.manifest_sha256:
            raise ValueError('Provide the pinned CPU vector indexes.')
        index = (args.indexes / bundle, read(args.indexes / 'indexes.json')[bundle]['identity'])
    fresh(args.output, policy=args.policy, inputs=[file_digest(p) for p in args.source],
          index=index[1] if index else None, bundle=bundle)
    start = perf_counter()
    engine = CompactSearch(root, expected=bundle, index=index, encoder=offline_encoder(args.model) if index else None,
                           semantic_weight=1 if args.policy == 'vectors' else .7)
    cold = perf_counter() - start
    if engine.backend != args.policy:
        raise ValueError('Wrong search policy.')
    for i, source in enumerate(args.source):
        rows = exposed(engine, args.name, source) if args.name else probes(engine, source)
        positive = [r for r in rows if r['stratum'] != 'negative']
        elapsed = sorted(r['trace']['elapsed_ms'] for r in positive if not r['clarify'])
        summary = {stage: sum(r['metrics'][stage] == 1 for r in positive) for stage in ('candidate', 'final')}
        summary.update(cases=len(positive), cold_seconds=cold, peak_rss_kib=getrusage(RUSAGE_SELF).ru_maxrss,
                       median_ms=median(elapsed), p95_ms=elapsed[(len(elapsed)*95-1)//100])
        out = args.output / str(i)
        out.mkdir()
        write(out / 'rows.private.json', rows)
        write(out / 'summary.json', summary)
        print(args.name or i, args.policy, summary, flush=True)


def main():
    parser = ArgumentParser()
    parser.add_argument('action', choices=('build', 'measure'))
    parser.add_argument('--bundle', dest='bundles', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('data/models/bge-small-en-v1.5'))
    parser.add_argument('--source', type=Path, action='append')
    parser.add_argument('--policy', choices=('terms', 'vectors', 'compact'))
    parser.add_argument('--name', choices=tuple(CORPORA))
    parser.add_argument('--probes', action='store_true')
    parser.add_argument('--indexes', type=Path)
    parser.add_argument('--manifest-sha256')
    args = parser.parse_args()
    if args.action == 'build':
        build(args.bundles, args.output, args.model)
    else:
        measure(args)


if __name__ == '__main__':
    main()
