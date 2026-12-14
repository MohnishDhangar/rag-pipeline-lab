"""Installed command line interface for local RAG and evaluation."""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys


def artifact_root(path):
    return Path(path or os.getenv('RAG_ARTIFACT_ROOT') or '.').expanduser().resolve()


def load_registry(root):
    from rag_lab.knowledge.paper_registry import PaperRegistry

    path = root / 'config/papers.json'
    papers = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(papers, list) or not papers:
        raise ValueError(f'Expected a nonempty paper registry at {path}')
    return PaperRegistry(papers)


def doctor(root, backend):
    from rag_lab.core.settings import index_locations, require_aligned_indexes

    if backend == 'bm25':
        from rag_lab.copilot.bundles import verify_search_bundle
        record = verify_search_bundle(root)
        return {key: record[key] for key in ('bundle', 'identity', 'capabilities', 'chunks', 'corpus_sha256')}
    if (root / 'bundle.manifest.json').exists():
        from rag_lab.retrieval.bundle import verify_bundle
        verify_bundle(root)
    load_registry(root)
    dense, colbert = index_locations(root)
    report = {'artifact_root': str(root)}
    if backend in ('dense', 'both'):
        from rag_lab.retrieval.chroma_health import require_populated_index, require_sqlite_integrity

        require_sqlite_integrity(dense)
        manifest = json.loads((dense / 'index_manifest.json').read_text(encoding='utf-8'))
        collection = os.getenv('RAG_CHROMA_COLLECTION', 'langchain')
        count = require_populated_index(dense, collection)
        if (manifest.get('schema') != 'dense-index-v1' or manifest.get('chunks') != count
                or manifest.get('collection') != collection or not manifest.get('corpus_sha256')):
            raise ValueError('Dense manifest does not certify the selected collection')
        spec = manifest.get('embedding_spec')
        if spec:
            from rag_lab.retrieval.local_embeddings import specification
            if specification(root / spec['model_path'], root) != spec:
                raise ValueError('Dense encoder files do not match the index specification')
        report['dense'] = {'path': str(dense), 'chunks': count, 'model': manifest['model'],
                           'corpus_sha256': manifest['corpus_sha256']}
    if backend in ('colbert', 'both'):
        from rag_lab.retrieval.colbert_health import check

        report['colbert'] = check(colbert, strict_manifest=True, registry_path=root / 'config/papers.json')
        if not report['colbert']['manifest'].get('corpus_sha256'):
            raise ValueError('ColBERT manifest does not certify a corpus')
    if backend == 'both':
        report['corpus_sha256'] = require_aligned_indexes(root)
    return report


def ask(args):
    from rag_lab.core.factory import build_pipeline
    from rag_lab.llms.factory import build_chat_model, resolve_provider
    from rag_lab.retrieval.backend_factory import create_backend
    from rag_lab.retrieval.chroma_health import require_sqlite_integrity
    from rag_lab.core.settings import index_locations

    root = artifact_root(args.artifact_root)
    provider = resolve_provider(args.provider)
    registry = load_registry(root)
    if not args.question.strip():
        raise ValueError('Question must contain text')
    if args.backend == 'dense':
        require_sqlite_integrity(index_locations(root)[0])
    store = create_backend(args.backend, root)
    model = build_chat_model(model=args.model, provider=provider)
    pipeline = build_pipeline(args.strategy, store, model, registry, root=root, backend=args.backend)
    result = pipeline.run_with_trace(args.question).to_dict()
    result.update(provider=provider, model=model.model_name, backend=args.backend,
                  artifact_root=str(root), corpus_sha256=getattr(store, 'corpus_sha256', None))
    return result


def main(argv=None):
    from rag_lab.copilot.commands import COMMANDS, configure, execute
    parser = argparse.ArgumentParser(prog='rag-lab', description=__doc__)
    parser.add_argument('--version', action='version', version=version('rag_lab'))
    commands = parser.add_subparsers(dest='command', required=True)
    configure(commands)
    check = commands.add_parser('doctor', help='Validate local artifacts without inference')
    question = commands.add_parser('ask', help='Answer from a local corpus with citations')
    ui = commands.add_parser('dashboard', help='Start the optional local Streamlit demo')
    for command in (check, question, ui):
        command.add_argument('--artifact-root', type=Path, help='Bundle root, or set RAG_ARTIFACT_ROOT')
    check.add_argument('--backend', choices=('dense', 'colbert', 'both', 'bm25'), default='dense')
    question.add_argument('--backend', choices=('dense', 'colbert'), default='dense')
    question.add_argument('--strategy', default='naive')
    question.add_argument('--provider')
    question.add_argument('--model')
    question.add_argument('question')
    evaluation = commands.add_parser('benchmark', help='Generate and judge benchmark rows')
    evaluation.add_argument('action', choices=('generate', 'judge', 'batch', 'report'))
    evaluation.add_argument('arguments', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == 'dashboard':
        from importlib.util import find_spec

        if find_spec('streamlit') is None:
            parser.exit(1, 'Install the dashboard extra to start the Streamlit demo.\n')
        app = Path(__file__).with_name('application') / 'dashboard.py'
        environment = {**os.environ, 'RAG_ARTIFACT_ROOT': str(artifact_root(args.artifact_root))}
        return subprocess.call([sys.executable, '-m', 'streamlit', 'run', str(app)], env=environment)
    if args.command == 'benchmark':
        if args.action == 'generate':
            from rag_lab.evaluation.generate import main as run
        elif args.action == 'judge':
            from rag_lab.evaluation.provider_judge import main as run
        elif args.action == 'report':
            from rag_lab.evaluation.package_report import main as run
        else:
            from rag_lab.evaluation.batch_judge import main as run
        return run(args.arguments)
    try:
        if args.command in COMMANDS:
            result = execute(args)
        else:
            result = doctor(artifact_root(args.artifact_root), args.backend) if args.command == 'doctor' else ask(args)
    except (OSError, ValueError, RuntimeError, ImportError, sqlite3.Error) as exc:
        parser.exit(1, f'{parser.prog}: {exc}\n')
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
