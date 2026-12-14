"""Offline operator commands and a separately selected personal terminal mode."""
from pathlib import Path
from .local_modes import LOCAL_BACKENDS, index_options

COMMANDS = ('demo', 'fixture', 'stage', 'activate', 'rollback', 'search', 'explore', 'serve',
            'verify-record', 'reader', 'prepare-vectors', 'personal')


def configure(commands):
    for name, help_text in zip(COMMANDS, (
            'Run a temporary offline demo on loopback with invented papers',
            'Build and activate a synthetic, local-only demo',
            'Stage and verify a new read-only lexical bundle',
            'Atomically switch to a verified version',
            'Return to the previous verified version',
            'Find passages offline, without generation',
            'Explore a verified local collection in a private terminal session',
            'Serve the private researcher interface',
            'Check a saved record against local PDFs, pages and offsets',
            'Open a temporary single-operator reader on 127.0.0.1',
            'Prepare private compact retrieval vectors offline with local BGE weights',
            'Opt in to personal hosted embeddings in a private terminal (experimental)'), strict=True):
        parser = commands.add_parser(name, help=help_text)
        if name == 'demo':
            parser.add_argument('--port', type=int, default=8877)
            continue
        if name in ('search', 'explore', 'reader'):
            parser.add_argument('--backend', choices=LOCAL_BACKENDS, default='bm25')
            parser.add_argument('--vector-index', type=Path, help='Prepared compact retrieval directory')
            parser.add_argument('--index-id', help='Independent identity from prepare-vectors')
            parser.add_argument('--model-dir', type=Path, help='Local BGE snapshot for compact search')
        if name == 'explore':
            parser.add_argument('--store', required=True, type=Path)
            continue
        if name == 'search':
            source = parser.add_mutually_exclusive_group(required=True)
            source.add_argument('--store', type=Path)
            source.add_argument('--artifact-root', type=Path)
            parser.add_argument('--paper', action='append', default=[], help='Required paper ID, repeatable')
            parser.add_argument('question')
            continue
        parser.add_argument('--store', required=True, type=Path)
        if name == 'prepare-vectors':
            parser.add_argument('--model-dir', type=Path, required=True)
            parser.add_argument('--output', type=Path, required=True)
        if name == 'personal':
            parser.add_argument('--vector-index', type=Path, required=True)
            parser.add_argument('--index-id', required=True)
            parser.add_argument('--endpoint', required=True, help='HTTPS embedding URL without a key')
        if name == 'verify-record':
            parser.add_argument('--record', required=True, type=Path)
        if name == 'reader':
            parser.add_argument('--port', type=int, default=0, help='Loopback port, default automatic')
            parser.add_argument('--neural-threads', type=int)
        if name in ('activate', 'stage', 'fixture'):
            parser.add_argument('--version', required=name != 'fixture', default='demo-1')
        if name == 'stage':
            parser.add_argument('--source', type=Path, required=True, help='Root with config/papers.json and data/corpus.jsonl')
            parser.add_argument('--papers', action='append', type=Path, required=True)
            parser.add_argument('--tokenizer', type=Path, required=True)
            parser.add_argument('--colbert-index-sha256', help='Independently verified PLAID snapshot SHA-256')
        if name == 'serve':
            auth = parser.add_mutually_exclusive_group(required=True)
            auth.add_argument('--fixture', action='store_true')
            auth.add_argument('--settings', type=Path)
            parser.add_argument('--port', type=int, default=8877)


def search(engine, question, selected=()):
    from .scope import Query
    return engine.search(Query(question=question, selected=tuple(selected)), allowed=engine.titles)


def execute(args):
    from .bundles import active_root, stage, switch

    if args.command == 'demo':
        from tempfile import TemporaryDirectory
        from rag_lab.application.research import serve
        from .fixture import install_fixture
        with TemporaryDirectory(prefix='rag-search-demo-') as store:
            install_fixture(store)
            serve(Path(store), None, True, args.port)
        return {'stopped': True}
    if args.command in ('search', 'explore', 'reader'):
        options = index_options(args.backend, args.vector_index, args.index_id, args.model_dir)
    if args.command == 'prepare-vectors':
        from .portable import prepare
        return prepare(args.store, args.output, args.model_dir)
    if args.command == 'personal':
        from .personal import open_personal
        from .terminal import session
        engine = open_personal(args.store, args.vector_index, args.index_id, args.endpoint)
        print('Personal hosted search · Verify the endpoint before entering your own key.')
        print('Each send needs confirmation. Close this terminal session to discard the key.')
        return session(args.store, engine, hosted=True)
    if args.command == 'explore':
        from .terminal import explore
        return explore(args.store, args.backend, options=options)
    if args.command == 'verify-record':
        from .records import verify_file
        return verify_file(args.store, args.record)
    if args.command == 'reader':
        from rag_lab.application.local_reader import serve_local
        return serve_local(args.store, args.backend, args.port, neural_threads=args.neural_threads, options=options)
    if args.command == 'search':
        from .reading import public_result
        from .local_modes import open_local
        root, expected = active_root(args.store) if args.store else (args.artifact_root, None)
        engine = open_local(root, args.backend, expected, options)
        return public_result(search(engine, args.question, args.paper))
    if args.command == 'serve':
        from rag_lab.application.research import serve
        serve(args.store, args.settings, args.fixture, args.port)
        return {'stopped': True}
    if args.command == 'fixture':
        from .fixture import install_fixture
        record = install_fixture(args.store, args.version)
    elif args.command == 'stage':
        record = stage(args.store, args.version, args.source, args.papers, args.tokenizer,
                       colbert_index=args.colbert_index_sha256)
    else:
        return switch(args.store, getattr(args, 'version', None))
    return {k: record[k] for k in ('bundle', 'identity', 'chunks', 'capabilities', 'fixture')}
