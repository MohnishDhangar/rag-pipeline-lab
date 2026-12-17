"""Create local RAG retrieval backends without loading GPT/OAuth dependencies.

Dense Chroma selects its offline or Gemini encoder from the index manifest.
ColBERT/PyLate imports only its local backend when selected.
Importing this module alone never requires a GPT access token or PyJWT.
"""
import json
import logging
import os
from pathlib import Path


def create_backend(name, root, chroma_path=None, chroma_collection=None):
    from rag_lab.core.settings import index_locations,load_embedding_credentials
    dense_path,colbert_root=index_locations(root,chroma_path)
    if name=="dense":
        from langchain_chroma import Chroma
        from rag_lab.retrieval.chroma_health import require_populated_index
        path = dense_path
        collection = chroma_collection or os.environ.get("RAG_CHROMA_COLLECTION", "langchain")
        count = require_populated_index(path, collection)
        logging.getLogger(__name__).info("Using Chroma: %s, collection=%s, chunks=%d", path, collection, count)
        manifest_path=path/"index_manifest.json"
        if (path/'build_manifest.json').exists() and not manifest_path.exists():
            raise ValueError('Dense index build is incomplete; resume ingestion before retrieval')
        index_manifest=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if index_manifest and (index_manifest.get('schema')!='dense-index-v1'
                               or index_manifest.get('collection')!=collection
                               or index_manifest.get('chunks')!=count):
            raise ValueError('Dense index manifest does not match selected collection')
        spec=index_manifest.get('embedding_spec')
        if spec is not None:
            if spec.get('provider')!='sentence_transformers' or spec.get('model')!=index_manifest.get('model'):
                raise ValueError('Unsupported or inconsistent dense embedding specification')
            from rag_lab.retrieval.local_embeddings import LocalEmbeddings
            embeddings=LocalEmbeddings(spec,root)
        else:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
            load_embedding_credentials(root)
            embeddings=GoogleGenerativeAIEmbeddings(model=index_manifest.get('model','models/gemini-embedding-001'))
        store=Chroma(embedding_function=embeddings,
                      persist_directory=str(path), collection_name=collection)
        store.corpus_sha256=index_manifest.get('corpus_sha256')
        return store
    if name!='colbert':
        raise ValueError(f'Unknown retrieval backend: {name}')
    from rag_lab.retrieval.colbert_backend import ColBERTVectorStoreShim
    with (colbert_root/"data"/"id_to_text.json").open() as f: mapping=json.load(f)
    metadata_path=colbert_root/"data"/"id_to_metadata.json"
    metadata=json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    from rag_lab.retrieval.colbert_manifest import validate_manifest
    manifest=validate_manifest(colbert_root,mapping,metadata)
    store=ColBERTVectorStoreShim(index_folder=str(colbert_root/"data"/"colbert_index"),
                                  id_to_text=mapping, id_to_metadata=metadata,
                                  model_name=manifest.get('model','lightonai/colbertv2.0'))
    store.corpus_sha256=manifest.get('corpus_sha256')
    return store
