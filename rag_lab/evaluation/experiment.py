"""Immutable experiment identity, checked before any inference or checkpoint reuse."""
import hashlib
import json
import os
import re
import sqlite3
import sys
from importlib.metadata import distributions
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def require_sha256(value):
    if not isinstance(value, str) or not re.fullmatch(r'[a-f0-9]{64}', value):
        raise ValueError('Expected a SHA-256 digest')
    return value


def file_digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def snapshot(path):
    path = Path(path)
    if not path.exists():
        return {'missing': True}
    if path.is_file():
        return file_digest(path)
    records = {}
    for f in sorted(path.rglob('*')):
        if not f.is_file() or any(p in ('__pycache__', '.ipynb_checkpoints') for p in f.parts):
            continue
        if f.name.endswith(('-shm', '-wal', '.lock')):
            continue
        if f.name == 'chroma.sqlite3':
            # Query-only snapshot includes committed WAL data and excludes mutable telemetry/migrations.
            with sqlite3.connect(f.resolve().as_uri() + '?mode=ro', uri=True) as conn:
                tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                logical = {}
                for table in ('collections', 'collection_metadata', 'embeddings', 'embedding_metadata', 'embeddings_queue'):
                    if table in tables:
                        rows = conn.execute('SELECT * FROM ' + table).fetchall()
                        logical[table] = sorted(json.dumps(r, default=lambda v: v.hex() if isinstance(v, bytes) else str(v)) for r in rows)
                records[str(f.relative_to(path))] = digest(logical)
        else:
            records[str(f.relative_to(path))] = file_digest(f)
    return digest(records)


def manifest(root, dataset, config):
    root = Path(root)
    package = Path(__file__).resolve().parents[1]
    code = {str(p.relative_to(package)): file_digest(p) for p in sorted(package.rglob('*.py'))}
    artifacts = {}
    from rag_lab.core.settings import index_locations
    dense_path,colbert_root=index_locations(root,config.get('chroma_path'))
    backends = config['backends']
    if 'dense' in backends:
        artifacts['dense'] = snapshot(dense_path)
    if 'colbert' in backends or any(n in ('heuristic_controller', 'adaptive_v2') for n in config['strategies']):
        for name in ('colbert_index', 'id_to_text.json', 'id_to_metadata.json', 'colbert_manifest.json'):
            artifacts[name] = snapshot(colbert_root/'data'/name)
    if {'bounded_repair', 'comparison_evidence'}.intersection(config['strategies']):
        from rag_lab.strategies.bounded_repair import TOKENIZER_PATH
        for strategy in ('bounded_repair', 'comparison_evidence'):
            if strategy in config['strategies']:
                artifacts[strategy + '_tokenizer'] = file_digest(root / TOKENIZER_PATH)
    for key in ('graph_path', 'router_model'):
        if config.get(key):
            artifacts[key] = snapshot(config[key])
    value = {'schema': 'rag-experiment-v1', 'dataset_sha256': digest(dataset),
             'config': config, 'code_sha256': digest(code), 'artifacts': artifacts,
             'python':sys.version.split()[0],
             'packages':{d.metadata['Name']:d.version for d in distributions() if d.metadata['Name']}}
    return {**value, 'experiment_id': digest(value)}


def bind(output, value):
    output = Path(output)
    sidecar = output.with_suffix(output.suffix + '.manifest.json')
    if sidecar.exists():
        if json.loads(sidecar.read_text()) != value:
            raise ValueError('Experiment manifest mismatch; use a new output filename')
    else:
        if output.exists() and output.stat().st_size:
            raise ValueError('Legacy output has no experiment manifest; use a new output filename')
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        with sidecar.open('x', encoding='utf-8') as f:
            json.dump(value, f, indent=2)
            f.write('\n')
    return value['experiment_id']
