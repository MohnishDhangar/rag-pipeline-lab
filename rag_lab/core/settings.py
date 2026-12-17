"""Local runtime paths and explicitly scoped credential loading."""
import json
import os
from pathlib import Path


def load_embedding_credentials(root=Path('.')):
    path=Path(root)/'.env'
    if path.exists():
        from dotenv import dotenv_values
        values=dotenv_values(path)
        for key in ('GOOGLE_API_KEY','GEMINI_API_KEY'):
            if values.get(key) and not os.environ.get(key):
                os.environ[key]=values[key]
    if not os.environ.get('GOOGLE_API_KEY') and os.environ.get('GEMINI_API_KEY'):
        os.environ['GOOGLE_API_KEY']=os.environ['GEMINI_API_KEY']
    if not os.environ.get('GOOGLE_API_KEY'):
        raise ValueError('Set GOOGLE_API_KEY in the environment or ignored project .env before embedding')


def index_locations(root, chroma_path=None):
    root=Path(root)
    config_path=root/'config/runtime.json'
    config=json.loads(config_path.read_text()) if config_path.exists() else {}
    def resolve(value, fallback):
        if not value:
            return fallback.resolve()
        path=Path(value).expanduser()
        return (path if path.is_absolute() else root/path).resolve()
    dense=resolve(chroma_path or os.environ.get('RAG_CHROMA_PATH') or config.get('chroma_path'),
                  root/'data/chroma_naive_gemini')
    colbert_root=resolve(os.environ.get('RAG_COLBERT_ROOT') or config.get('colbert_root'),root)
    return dense,colbert_root


def require_aligned_indexes(root,chroma_path=None):
    dense,colbert=index_locations(root,chroma_path)
    hashes=[]
    for path in (dense/'index_manifest.json',colbert/'data/colbert_manifest.json'):
        data=json.loads(path.read_text()) if path.exists() else {}
        hashes.append(data.get('corpus_sha256'))
    if any(hashes) and hashes[0]!=hashes[1]:
        raise ValueError('Dense and ColBERT indexes do not certify the same corpus; build both before comparing')
    return hashes[0]
