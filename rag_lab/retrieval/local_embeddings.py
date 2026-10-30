"""Offline BGE embeddings with bounded CPU work and explicit long-text handling."""
from pathlib import Path
from langchain_core.embeddings import Embeddings
from rag_lab.evaluation.experiment import file_digest

MODEL = 'BAAI/bge-small-en-v1.5'
REVISION = '5c38ec7c405ec4b44b94cc5a9bb96e735b38267a'
QUERY_PREFIX = 'Represent this sentence for searching relevant passages: '


def model_files(path):
    path = Path(path)
    required = ('model.safetensors', 'config.json', 'tokenizer.json', 'modules.json',
                '1_Pooling/config.json')
    if any(not (path / name).is_file() for name in required):
        raise ValueError(f'Incomplete local embedding model: {path}')
    return {str(p.relative_to(path)): file_digest(p) for p in sorted(path.rglob('*'))
            if p.is_file() and '.cache' not in p.parts
            and (p.suffix in ('.json', '.txt', '.safetensors'))}


def specification(model_path, root=Path('.')):
    root = Path(root).resolve()
    path = Path(model_path).resolve()
    return {'provider': 'sentence_transformers', 'model': MODEL, 'revision': REVISION,
            'model_path': str(path.relative_to(root)), 'files': model_files(path),
            'query_prefix': QUERY_PREFIX, 'normalize': True,
            'long_text_policy': 'recursive_char_split_token_weighted_mean_l2_v1'}


class LocalEmbeddings(Embeddings):
    def __init__(self, spec, root=Path('.'), *, threads=2, batch_size=16):
        if threads < 1 or threads > 2 or batch_size < 1:
            raise ValueError('Local encoding requires 1–2 CPU threads and positive batch size')
        path = Path(root) / spec['model_path']
        expected = specification(path, root)
        if spec != expected:
            raise ValueError('Local embedding weights or encoding settings differ from index specification')
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError('Local dense retrieval needs pip install -e ".[local_dense]"') from exc
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass  # Another encoder may have initialized the shared interop pool.
        self.model = SentenceTransformer(str(path), device='cpu', local_files_only=True,
                                         trust_remote_code=False)
        self.spec, self.batch_size = spec, batch_size
        self.split_documents = 0

    def _parts(self, text, prefix):
        # Split original characters rather than decode/re-tokenize token windows.
        # This retains all text while ensuring the actual encoder input fits.
        tokens = self.model.tokenizer.encode(prefix + text, add_special_tokens=True,
                                              truncation=False)
        if len(tokens) <= self.model.max_seq_length:
            return [(prefix + text, max(1, len(tokens)))]
        if len(text) < 2:
            raise ValueError('Embedding query prefix exceeds encoder context')
        middle = len(text) // 2
        return self._parts(text[:middle], prefix) + self._parts(text[middle:], prefix)

    def _encode(self, texts, prefix):
        import numpy as np
        if not texts:
            return []
        groups = [self._parts(text, prefix) for text in texts]
        self.split_documents += sum(len(parts) > 1 for parts in groups)
        vectors = self.model.encode([text for parts in groups for text, _ in parts],
                                    batch_size=self.batch_size, normalize_embeddings=True,
                                    show_progress_bar=False, convert_to_numpy=True)
        output, offset = [], 0
        for parts in groups:
            vector = np.average(vectors[offset:offset + len(parts)], axis=0,
                                weights=[weight for _, weight in parts])
            norm = np.linalg.norm(vector)
            if not np.isfinite(norm) or norm <= 0:
                raise ValueError('Invalid local embedding')
            output.append((vector / norm).tolist())
            offset += len(parts)
        return output

    def embed_documents(self, texts):
        return self._encode(texts, '')

    def embed_query(self, text):
        return self._encode([text], self.spec['query_prefix'])[0]
