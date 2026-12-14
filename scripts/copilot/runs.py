"""Sensitive offline runs live in fresh directories. Never log prompts or environment dumps."""
import json
import os
import platform
import sqlite3
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import distributions
from pathlib import Path

from rag_lab.evaluation.experiment import file_digest, snapshot

BASE = Path('data/benchmarks')
M5 = BASE / 'm5-live-20261210'
SIX = BASE / 'context-selection-20261211'
PILOT = BASE / 'pre-m6-review/owner-verified'
CORPORA = {'m5': BASE / 'm5-corpus-20261210', 'six': SIX, 'pilot': PILOT.parent}
TOKENIZER = Path('data/models/bge-small-en-v1.5/tokenizer.json')
CHECKPOINT = '0b9b1e380096a3b72b6b4877f68d59effb62e0f2'


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


def fresh(path, *, seed=20261210, **metadata):
    os.umask(0o077)
    if not path.resolve().is_relative_to(BASE.resolve()):
        raise ValueError('Private outputs must stay under data/benchmarks')
    path.mkdir(mode=0o700, parents=True)
    files = [p for folder in ('rag_lab', 'scripts/copilot', 'tests') for p in Path(folder).rglob('*')
             if p.is_file() and not set(p.parts) & {'__pycache__', '.ipynb_checkpoints'}]
    write(path / 'run.json', dict(
        time=datetime.now(timezone.utc).isoformat(), command=[sys.executable, *sys.argv],
        head=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        branch=subprocess.check_output(['git', 'branch', '--show-current'], text=True).strip(),
        sources={str(p): file_digest(p) for p in sorted(files)}, seed=seed,
        threads={k: int(os.environ[k]) for k in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS')
                 if os.getenv(k, '').isdigit()},
        python=platform.python_version(), sqlite=sqlite3.sqlite_version,
        packages={d.name: d.version for d in distributions()},
        hardware=dict(platform=platform.platform(), cpus=len(os.sched_getaffinity(0)),
                      cpu=next(l for l in Path('/proc/cpuinfo').read_text().splitlines() if 'model name' in l),
                      memory=Path('/proc/meminfo').read_text().splitlines()[0]),
        offline=True, provider_calls=0, spend_micro_usd=0, **metadata))
    return path


def inventory(root):
    data = root / 'data'
    spec = json.loads((data / 'colbert_manifest.json').read_bytes())
    if spec['revision'] != CHECKPOINT:
        raise ValueError('Unexpected local checkpoint')
    return dict(corpus_sha256=file_digest(data / 'corpus.jsonl'),
                registry_sha256=file_digest(root / 'config/papers.json'),
                colbert_manifest_sha256=file_digest(data / 'colbert_manifest.json'),
                colbert_index_sha256=snapshot(data / 'colbert_index'),
                tokenizer_sha256=file_digest(TOKENIZER), model=spec['model'], checkpoint=CHECKPOINT)
