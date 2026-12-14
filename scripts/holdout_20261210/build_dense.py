"""Extend validated BGE vectors without opening the released Chroma store."""
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import chromadb
import numpy as np

from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.retrieval.bundle import verify_bundle
from rag_lab.retrieval.local_embeddings import LocalEmbeddings

ROOT = Path('data/benchmarks/m2-m3-20261210/data')
BASE = Path('data/releases/corpus-v3')


def main():
    bundle = verify_bundle(BASE)
    index_path = BASE / bundle['dense_snapshot']['path']
    index = json.loads((index_path / 'index_manifest.json').read_bytes())
    assert index['corpus_sha256'] == bundle['corpus_sha256']
    with TemporaryDirectory() as temporary:
        copy = Path(temporary) / 'dense'
        shutil.copytree(index_path, copy)
        client = chromadb.PersistentClient(path=str(copy))
        stored = client.get_collection(index['collection']).get(include=['embeddings', 'documents', 'metadatas'])
        old = dict(zip(stored['ids'], zip(stored['documents'], stored['metadatas'], stored['embeddings'])))
    rows = read_jsonl(ROOT / 'corpus.jsonl')
    base = read_jsonl(BASE / 'data/corpus.jsonl')
    assert rows[:len(base)] == base and set(old) == {r['metadata']['id'] for r in base}
    old_vectors = []
    for row in base:
        text, meta, vector = old[row['metadata']['id']]
        assert row == {'text': text, 'metadata': meta}
        old_vectors.append(vector)
    embed = LocalEmbeddings(index['embedding_spec'], BASE)
    new_vectors = embed.embed_documents([r['text'] for r in rows[len(base):]])
    vectors = np.asarray([*old_vectors, *new_vectors], dtype=np.float32)
    assert vectors.shape == (len(rows), index['dimensions'])
    assert np.isfinite(vectors).all() and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-5)
    result = ROOT / 'bge_vectors.npy'
    with result.open('xb') as file:
        np.save(file, vectors, allow_pickle=False)
    proof = {
        'corpus_sha256': file_digest(ROOT / 'corpus.jsonl'), 'vectors_sha256': file_digest(result),
        'base_dense_snapshot_sha256': bundle['dense_snapshot']['sha256'],
        'embedding_spec': index['embedding_spec'], 'vectors_reused': len(old_vectors),
        'vectors_added': len(new_vectors), 'new_documents_split': embed.split_documents,
    }
    with (ROOT / 'bge_vectors.manifest.json').open('x', encoding='utf-8') as out:
        json.dump(proof, out, indent=2)
        out.write('\n')
    print({key: proof[key] for key in ('vectors_reused', 'vectors_added', 'new_documents_split')}, flush=True)


if __name__ == '__main__':
    main()
