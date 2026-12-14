"""Offline, version-bound passage vectors for the compact retrieval experiment.

The expected identity comes from outside the index. Never unpickle weights or
arrays from the index directory. Only use normalized, finite float32 vectors.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Any

from rag_lab.copilot.bundles import read, write
from rag_lab.evaluation.experiment import digest, require_sha256

SCHEMA = 'rag-passage-vectors-v1'
MAX_WIDTH = 4096
BGE_FILES = '92aa207eba31cb050d95b792e771660bc4bfb0410e3f8a9b36319fa005e8c841'


def local_encoder(model_path):
    """Load only the provisioned local BGE snapshot. No provider discovery."""
    from rag_lab.retrieval.local_embeddings import LocalEmbeddings, specification
    path = model_path.resolve()
    spec = specification(path, path)
    if digest(spec['files']) != BGE_FILES:
        raise ValueError('Expected the verified local BGE snapshot.')
    return LocalEmbeddings(spec, root=path)


@dataclass(frozen=True)
class VectorBank:
    identity: str
    encoder: str
    keys: tuple[str, ...]
    texts: tuple[str, ...]
    vectors: Any


def _bindings(docs):
    if not docs or any(k != d.metadata['id'] for k, d in docs.items()):
        raise ValueError('Expected ordered, nonempty canonical passages.')
    return tuple(docs), tuple(sha256(d.page_content.encode()).hexdigest() for d in docs.values())


def checked(rows, size, width=None):
    import numpy as np
    try:
        if not isinstance(rows, np.ndarray) and any(
                isinstance(v, bool) or not isinstance(v, (float, int)) for row in rows for v in row):
            raise ValueError()
        data = np.asarray(rows, dtype='<f4')
        if (data.ndim != 2 or data.shape[0] != size or not 1 <= data.shape[1] <= MAX_WIDTH
                or (width is not None and data.shape[1] != width)
                or not np.isfinite(data).all() or not np.allclose(np.linalg.norm(data, axis=1), 1., atol=1e-4)):
            raise ValueError()
        return data
    except (OverflowError, TypeError, ValueError):
        raise ValueError('Expected finite unit vectors of the pinned dimension.') from None


def build_index(folder, docs, bundle, encoder, *, reuse=None, progress=None):
    """Write the completion receipt last. Reuse only exact rows from a verified parent."""
    import numpy as np
    require_sha256(bundle)
    keys, texts = _bindings(docs)
    spec = digest(encoder.spec)
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    if reuse is not None:
        rows = dict(zip(reuse.keys, range(len(reuse.keys)), strict=True))
        if reuse.encoder != spec or any(k not in rows or reuse.texts[rows[k]] != h
                                       for k, h in zip(keys, texts, strict=True)):
            raise ValueError('Cannot reuse vectors from a different model or passage.')
        data = checked(reuse.vectors[[rows[k] for k in keys]], len(keys))
    else:
        batches = []
        for i in range(0, len(keys), 128):
            block = [docs[k].page_content for k in keys[i:i+128]]
            vectors = encoder.embed_documents(block)
            batches.append(checked(vectors, len(block), batches[0].shape[1] if batches else None))
            if progress:
                progress(i + len(block), len(keys))
        data = np.concatenate(batches)
    raw = data.astype('<f4', copy=False).tobytes()
    manifest = dict(schema=SCHEMA, bundle=bundle, encoder=spec, passages=digest([keys, texts]),
                    count=len(keys), dimensions=data.shape[1], payload=sha256(raw).hexdigest())
    with (folder / 'vectors.f32').open('xb') as f:
        f.write(raw)
    identity = digest(manifest)
    write(folder / 'index.json', dict(manifest, identity=identity))
    return identity


def read_index(folder, identity, docs, bundle, spec):
    import numpy as np
    keys, texts = _bindings(docs)
    require_sha256(identity)
    require_sha256(bundle)
    meta, payload = folder / 'index.json', folder / 'vectors.f32'
    try:
        if (folder.is_symlink() or any(p.is_symlink() or not p.is_file() for p in (meta, payload))
                or meta.stat().st_size > 4096):
            raise ValueError()
        manifest = read(meta)
        width = manifest['dimensions']
        if (type(width) is not int or not 1 <= width <= MAX_WIDTH
                or payload.stat().st_size != 4 * width * len(keys)
                or manifest.pop('identity') != identity or digest(manifest) != identity):
            raise ValueError()
        # Hash and use the same bytes, including on a concurrent file replacement.
        raw = payload.read_bytes()
        if manifest != dict(schema=SCHEMA, bundle=bundle, encoder=digest(spec), passages=digest([keys, texts]),
                            count=len(keys), dimensions=width, payload=sha256(raw).hexdigest()):
            raise ValueError()
        data = checked(np.frombuffer(raw, dtype='<f4').reshape(len(keys), width), len(keys), width)
    except (OSError, AttributeError, KeyError, TypeError, ValueError, RecursionError):
        raise ValueError('Index, model or passage identity mismatch.') from None
    return VectorBank(identity, digest(spec), keys, texts, data)
