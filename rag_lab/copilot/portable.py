"""Prepare and verify a private compact index using one local CPU encoder."""
from __future__ import annotations

from rag_lab.copilot.bundles import active_root, read, write
from rag_lab.copilot.search import Search
from rag_lab.copilot.vectors import build_index, checked, local_encoder, read_index
from rag_lab.evaluation.experiment import digest, require_sha256
from rag_lab.retrieval.local_embeddings import MODEL, QUERY_PREFIX as PREFIX

MODEL_SPEC = '5e84d0d4b2516b5b670a43b3eff7694d117d69a228c595581aac1876f5b8d709'
SCHEMA = 'rag-local-reader-vectors-v1'
PROBES = ('Which observations were reserved for testing?', 'How does the boundary affect mass conservation?')
WIDTH = 384


def prepare(store, folder, model, *, reuse=None):
    """Encode every authorized local passage once. The printed identity pins the whole package."""
    root, bundle = active_root(store)
    if folder.resolve().is_relative_to(store.resolve()):
        raise ValueError('Choose a new directory outside the versioned store.')
    engine = Search(root, 'bm25', expected=bundle)
    encoder = local_encoder(model)
    if digest(encoder.spec) != MODEL_SPEC:
        raise ValueError('Unexpected local model or encoding recipe.')
    bank = read_index(*reuse, engine.docs, bundle, encoder.spec) if reuse else None
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    path = folder / 'passages'
    identity = build_index(path, engine.docs, bundle, encoder, reuse=bank)
    matrix = read_index(path, identity, engine.docs, bundle, encoder.spec)
    reference = checked([encoder.embed_query(p) for p in PROBES], len(PROBES), WIDTH)
    if matrix.vectors.shape[1] != WIDTH or active_root(store) != (root, bundle):
        raise ValueError('The collection or vector dimensions changed.')
    metadata = dict(schema=SCHEMA, spec=encoder.spec, bundle=bundle, index=identity,
                    calibration=digest([PREFIX, PROBES]), reference=reference.tolist())
    write(folder / 'reader.json', metadata)
    tag = digest(metadata)
    profile(folder, tag, bundle)
    return dict(identity=tag, passages=len(matrix.keys), model=MODEL, width=WIDTH, provider_calls=0)


def profile(folder, expected, bundle):
    """The caller must pin a separately obtained identity. No endpoints come from the index."""
    path = folder / 'reader.json'
    try:
        if (folder.is_symlink() or path.is_symlink() or not path.is_file() or path.stat().st_size > 100_000):
            raise ValueError()
        item = read(path)
        if (digest(item) != require_sha256(expected)
                or set(item) != {'schema', 'spec', 'bundle', 'index', 'calibration', 'reference'}
                or item['schema'] != SCHEMA or item['bundle'] != require_sha256(bundle)
                or digest(item['spec']) != MODEL_SPEC or item['calibration'] != digest([PREFIX, PROBES])):
            raise ValueError()
        require_sha256(item['index'])
        checked(item['reference'], len(PROBES), WIDTH)
    except (KeyError, TypeError, ValueError, OSError, RecursionError):
        raise ValueError('The compact index does not match this model, collection or identity.') from None
    return item


def open_cpu(root, bundle, folder, expected, model):
    from rag_lab.copilot.compact import CompactSearch
    item = profile(folder, expected, bundle)
    return CompactSearch(root, expected=bundle, index=(folder / 'passages', item['index']),
                         encoder=local_encoder(model))
