"""Build and verify offline ColBERT shards, then fit PLAID in a fresh process."""
import argparse
from functools import partial
from importlib import import_module
import os
from pathlib import Path
import resource
from time import monotonic

from rag_lab.copilot.bundles import COLBERT_REVISION, CORPUS, PAPERS, read
from rag_lab.evaluation.experiment import digest, file_digest, snapshot
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.retrieval.colbert_manifest import validate_manifest, write_manifest
from scripts.copilot.runs import BASE, write

MODEL = 'lightonai/colbertv2.0'
BLOCK = 128


def check(test, reason):
    if not test:
        raise ValueError(reason)


def dataset(source):
    record = read(source / 'summary.json')
    check(record['registry'] == file_digest(source / PAPERS)
          and record['corpus'] == file_digest(source / CORPUS), 'Unpinned data')
    rows = read_jsonl(source / CORPUS)
    check(len(rows) == record['passages'] == len({r['metadata']['id'] for r in rows}), 'Invalid corpus')
    return rows, record['corpus']


def load_block(path, corpus, rows, offset):
    import numpy as np
    f = path / f'{offset:05d}.npy'
    m = read(f.with_suffix('.json'))
    lengths = m['lengths']
    texts = [r['text'] for r in rows[offset:offset + BLOCK]]
    check(not f.is_symlink() and m['block_sha256'] == file_digest(f) and m['revision'] == COLBERT_REVISION
          and m['start'] == offset and m['corpus'] == corpus and m['texts_sha256'] == digest(texts)
          and len(lengths) == len(texts) and all(type(i) is int and i > 0 for i in lengths), 'Invalid embedding shard')
    x = np.load(f, mmap_mode='c', allow_pickle=False)
    check(x.shape == (sum(lengths), 128) and x.dtype == np.float32 and np.isfinite(x).all(),
          'Unexpected token vectors')
    return np.split(x, np.cumsum(lengths)[:-1])


def cache_key(r):
    return r['metadata']['id'], r['metadata']['pdf_sha256'], digest(r['text'])


def reuse(source, directory):
    rows, identity = dataset(source)
    pin = read(source / 'neural.json')
    check(pin['corpus'] == identity and pin['embeddings'] == snapshot(directory)
          and pin['revision'] == COLBERT_REVISION, 'Stale or unverified vector cache')
    return {cache_key(rows[start + i]): part for start in range(0, len(rows), BLOCK)
            for i, part in enumerate(load_block(directory, identity, rows, start))}


def encode(source, path, prior):
    import numpy as np
    from pylate import models
    rows, identity = dataset(source)
    cache = reuse(*prior) if prior else {}
    path.mkdir(mode=0o700, exist_ok=True)
    model = None
    for start in range(0, len(rows), BLOCK):
        block = rows[start:start + BLOCK]
        f = path / f'{start:05d}.npy'
        header = f.with_suffix('.json')
        if not header.exists():
            vectors = [cache.get(cache_key(r)) for r in block]
            missing = [i for i, v in enumerate(vectors) if v is None]
            if missing:
                if model is None:
                    model = models.ColBERT(model_name_or_path=MODEL, revision=COLBERT_REVISION, device='cpu')
                new = model.encode([block[i]['text'] for i in missing], batch_size=6, is_query=False,
                                   show_progress_bar=False)
                for i, value in zip(missing, new, strict=True):
                    vectors[i] = value
            check(not f.exists(), 'Unpaired file, use a fresh shard directory')
            with f.open('xb') as dest:
                np.save(dest, np.concatenate(vectors).astype(np.float32), allow_pickle=False)
            write(header, dict(corpus=identity, revision=COLBERT_REVISION, start=start, lengths=list(map(len, vectors)),
                               encoded=len(missing), block_sha256=file_digest(f),
                               texts_sha256=digest([r['text'] for r in block])))
        load_block(path, identity, rows, start)
        print(start + len(block), 'of', len(rows), 'encoded', read(header)['encoded'], flush=True)
    print('Verified shards', snapshot(path), flush=True)


def fit(source, directory):
    import numpy as np
    import torch
    from pylate import indexes
    rows, identity = dataset(source)
    parts = [v for i in range(0, len(rows), BLOCK) for v in load_block(directory, identity, rows, i)]
    ids = [f'chunk_{i}' for i in range(len(rows))]
    data = source / 'data'
    folder = data / 'colbert_index'
    check(not any((data / name).exists() for name in ('colbert_index', 'id_to_text.json', 'id_to_metadata.json',
                                                        'colbert_manifest.json')), 'Do not overwrite an index')
    np.random.seed(42)
    torch.manual_seed(42)
    index = indexes.PLAID(index_folder=str(folder), override=False, device='cpu', num_threads=4, seed=42,
                          use_triton=False, show_progress=False, batch_size=16384)
    # In this PyLate release, the constructor's batch size only applies to search.
    # Limit the two distance matrices during fitting without subsampling documents.
    # These overrides exist only in the builder process, never in the serving path.
    impl = import_module('fast_plaid.search.fast_plaid')
    original = impl.FastKMeans
    impl.FastKMeans = partial(original, chunk_size_data=2048, chunk_size_centroids=4096)
    try:
        backend = index._index.fast_plaid
        backend.create = partial(backend.create, batch_size=2048)
        index.add_documents(documents_ids=ids, documents_embeddings=parts)
    finally:
        impl.FastKMeans = original
    inner = folder / 'colbert/fast_plaid_index'
    plan = read(inner / 'metadata.json')
    lengths = [n for i in range(plan['num_chunks']) for n in read(inner / f'doclens.{i}.json')]
    check(len(rows) == plan['num_documents'] and lengths == list(map(len, parts))
          and sum(lengths) == plan['num_embeddings'], 'Index sequence or count mismatch')
    docs = dict(zip(ids, (r['text'] for r in rows), strict=True))
    meta = dict(zip(ids, (r['metadata'] for r in rows), strict=True))
    write(data / 'id_to_text.json', docs)
    write(data / 'id_to_metadata.json', meta)
    write_manifest(source, docs, meta, model_name=MODEL, corpus_sha256=identity, revision=COLBERT_REVISION)
    validate_manifest(source, docs, meta, strict=True)
    record = dict(index=snapshot(folder), corpus=identity, embeddings=snapshot(directory),
                  revision=COLBERT_REVISION, model=MODEL, passages=len(parts), tokens=sum(lengths))
    write(source / 'neural.json', record)
    print(record, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('encode', 'fit'))
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--parts', type=Path, required=True)
    parser.add_argument('--reuse', type=Path, nargs=2, metavar=('SOURCE', 'PARTS'))
    args = parser.parse_args()
    os.umask(0o077)
    paths = [args.source, args.parts, *(args.reuse or [])]
    check(all(p.resolve().is_relative_to(BASE.resolve()) for p in paths), 'Use restricted experimental directories')
    check(not (args.source / 'neural.json').exists(), 'Already built')
    check(not args.reuse or args.action == 'encode', 'Reuse is for encoding only')
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false',
                      HF_HUB_DISABLE_TELEMETRY='1')
    import torch
    torch.set_num_threads(min(6, len(os.sched_getaffinity(0))))
    torch.set_num_interop_threads(1)
    start = monotonic()
    if args.action == 'encode':
        encode(args.source, args.parts, args.reuse)
    else:
        fit(args.source, args.parts)
    print('Done in', round(monotonic() - start, 2), 'seconds. Peak MiB',
          resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)


if __name__ == '__main__':
    main()

