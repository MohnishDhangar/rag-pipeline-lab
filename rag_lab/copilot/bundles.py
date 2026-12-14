"""Offline staging and read-only verification of immutable scientific search bundles."""
from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import re
import shutil
import tempfile

from rag_lab.evaluation.experiment import digest, file_digest, require_sha256, snapshot
from rag_lab.evaluation.jsonl_io import _invalid_constant, _unique_object, read_jsonl
from rag_lab.knowledge.paper_registry import PaperRegistry, passage_id
from rag_lab.retrieval.scoped_bm25 import ReadOnlyBM25

SCHEMA = 'rag-search-bundle-v1'
BGE_SHA = 'd241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66'
COLBERT_REVISION = '0b9b1e380096a3b72b6b4877f68d59effb62e0f2'
VERSION = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,63}')
MANIFEST = 'bundle.manifest.json'
LEXICAL = 'data/scoped.sqlite'
TOKENIZER = 'data/tokenizer.json'
CORPUS = 'data/corpus.jsonl'
PAPERS = 'config/papers.json'
LAYOUT = 'pdftotext-layout-utf8-physical-nul-to-space-v1'
PER_EDITION = 'pdftotext-per-edition-utf8-physical-nul-to-space-v2'


def _text_orders(registry):
    orders = {}
    for paper in registry.papers:
        order = paper.get('text_order', 'layout')
        if order not in ('layout', 'reading', 'columns', 'columns-v2'):
            raise ValueError('Invalid registry text order')
        if order != 'layout':
            orders[require_sha256(paper.get('sha256'))] = order
    return orders


def read(path):
    return json.loads(path.read_bytes(), object_pairs_hook=_unique_object, parse_constant=_invalid_constant)


def write(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def _validate(root, rows, registry, *, edges=None):
    if not rows or not registry.papers:
        raise ValueError('Empty corpus')
    keys = {p['short_id']: p for p in registry.papers}
    if len(keys) != len(registry.papers) or any(not VERSION.fullmatch(k) or not p.get('title')
                                                for k, p in keys.items()):
        raise ValueError('Invalid paper registry')
    by_edition, ids, papers = defaultdict(list), set(), {}
    for row in rows:
        m, text = row['metadata'], row['text']
        page, start, end = m['page'], m['char_start'], m['char_end']
        edition, key = require_sha256(m['pdf_sha256']), m['paper_id']
        if (any(type(i) is not int for i in (page, start, end, m['pdf_page_number'], m['pdf_page_index']))
                or not text.strip() or '\x00' in text or m['id'] in ids or key not in keys
                or registry.resolve(m['source']) != key or m['pdf_page_number'] != page + 1
                or m['pdf_page_index'] != page or m['id'] != passage_id(key, m['source'], page, text)
                or papers.setdefault(key, edition) != edition or keys[key].get('sha256', edition) != edition):
            raise ValueError('Invalid provenance, duplicate passage or mismatched paper')
        ids.add(m['id'])
        by_edition[edition].append(row)
    if set(keys) != set(papers) or len(by_edition) != len(keys):
        raise ValueError('Registry and corpus membership differ')
    for edition, group in by_edition.items():
        if file_digest(root / 'pdf' / (edition + '.pdf')) != edition:
            raise ValueError('Wrong PDF edition')
        pages = read(root / 'pages' / (edition + '.json'))
        for row in group:
            m = row['metadata']
            page, start, end = m['page'], m['char_start'], m['char_end']
            if not (0 <= page < len(pages) and 0 <= start < end <= len(pages[page])
                    and pages[page][start:end] == row['text']):
                raise ValueError('Passage does not match physical PDF page and offsets')
            if edges is not None:
                edges[m['id']] = quotation_edges(pages[page], start, end, first_page=page == 0)
    return papers


def quotation_edges(page, start, end, *, first_page):
    """Check whether the chunk cuts through a sentence or a decimal on the page."""
    before = page[:start]
    prefix = before.rstrip()
    gap = before[len(prefix):]
    left = ((first_page and not prefix) or gap.count('\n') >= 2
            or (bool(gap) and prefix.endswith(('.', '!', '?'))))
    right = end == len(page) or page[end].isspace() or page[end-1].isspace()
    return left, right


def _colbert(root, rows, sha, index):
    from rag_lab.retrieval.colbert_manifest import validate_manifest
    texts = read(root / 'data/id_to_text.json')
    meta = read(root / 'data/id_to_metadata.json')
    spec = validate_manifest(root, texts, meta, strict=True)
    expected = {r['metadata']['id']: r for r in rows}
    if (spec.get('corpus_sha256') != sha or spec.get('revision') != COLBERT_REVISION
            or spec['model'] != 'lightonai/colbertv2.0'
            or len(meta) != len(expected) or texts.keys() != meta.keys()
            or {m['id'] for m in meta.values()} != expected.keys()
            or any(expected[m['id']] != {'text': texts[i], 'metadata': m} for i, m in meta.items())
            or snapshot(root / 'data/colbert_index') != require_sha256(index)):
        raise ValueError('Pinned ColBERT index or mapping mismatch')


def _files(root):
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_symlink():
            raise ValueError('External or mutable bundle link')
        if path.is_file() and path != root / MANIFEST and path.name != 'plaid.lock':
            files[str(path.relative_to(root))] = file_digest(path)
    return files


def verify_search_bundle(root, expected=None, *, edges=None):
    """Verify every sealed byte and all one-to-one relationships before serving."""
    root = Path(root).resolve()
    if (root / MANIFEST).is_symlink():
        raise ValueError('Unsafe manifest')
    record = read(root / MANIFEST)
    identity = digest({k: v for k, v in record.items() if k != 'identity'})
    if (record.get('schema') != SCHEMA or record.get('identity') != identity
            or (expected is not None and identity != expected) or record.get('files') != _files(root)
            or record.get('capabilities') not in (['bm25'], ['bm25', 'colbert'])
            or type(record.get('fixture')) is not bool or not VERSION.fullmatch(record['bundle'])):
        raise ValueError('Partial, altered or unrecognized search bundle')
    files = record['files']
    if (files[CORPUS] != record['corpus_sha256'] or files[PAPERS] != record['registry_sha256']
            or files[TOKENIZER] != record['tokenizer_sha256']
            or (not record['fixture'] and files[TOKENIZER] != BGE_SHA)):
        raise ValueError('Invalid bundle inputs')
    registry, rows = PaperRegistry(read(root / PAPERS)), read_jsonl(root / CORPUS)
    if record.get('extraction') != (PER_EDITION if _text_orders(registry) else LAYOUT):
        raise ValueError('Inconsistent PDF text order')
    if len(rows) != record['chunks'] or _validate(root, rows, registry, edges=edges) != record['editions']:
        raise ValueError('Incomplete search bundle')
    ReadOnlyBM25(root / LEXICAL, registry).verify(rows)
    if 'colbert' in record['capabilities']:
        _colbert(root, rows, files[CORPUS], record['colbert_index_sha256'])
    return record


def _sync(folder):
    fd = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def stage(store, version, source, pdf_dirs, tokenizer, *, colbert_index=None, fixture=False):
    """Build beside the active version. Failure leaves active and previous untouched."""
    from rag_lab.copilot.pages import MAX_FILE, physical_pages
    if not VERSION.fullmatch(version):
        raise ValueError('Invalid version')
    versions = Path(store).resolve() / 'versions'
    versions.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = versions / version
    if target.exists():
        raise FileExistsError(target)
    root = Path(tempfile.mkdtemp(prefix='.building-', dir=versions))
    for name in ('data', 'config', 'pdf', 'pages'):
        (root / name).mkdir(mode=0o700)
    for name in (CORPUS, PAPERS):
        shutil.copyfile(source / name, root / name)
    shutil.copyfile(tokenizer, root / TOKENIZER)
    registry, rows = PaperRegistry(read(root / PAPERS)), read_jsonl(root / CORPUS)
    wanted = {require_sha256(r['metadata']['pdf_sha256']) for r in rows}
    available = {}
    for directory in pdf_dirs:
        for pdf in sorted(directory.glob('*.pdf')):
            if not pdf.is_symlink() and pdf.is_file() and pdf.stat().st_size <= MAX_FILE:
                available[file_digest(pdf)] = pdf
    if wanted - available.keys():
        raise ValueError('Missing pinned PDF edition')
    orders = _text_orders(registry)
    for edition in sorted(wanted):
        pdf = root / 'pdf' / (edition + '.pdf')
        shutil.copyfile(available[edition], pdf)
        order = orders.get(edition, 'layout')
        write(root / 'pages' / (edition + '.json'), physical_pages(pdf, order=order))
    editions = _validate(root, rows, registry)
    ReadOnlyBM25.build(root / LEXICAL, rows, registry)
    capabilities = ['bm25']
    if colbert_index:
        # Copy only a separately pinned administrator-provisioned PLAID index.
        for name in ('colbert_manifest.json', 'id_to_metadata.json', 'id_to_text.json'):
            shutil.copyfile(source / 'data' / name, root / 'data' / name)
        shutil.copytree(source / 'data/colbert_index', root / 'data/colbert_index', symlinks=True)
        capabilities.append('colbert')
    files = _files(root)
    record = dict(schema=SCHEMA, bundle=version, files=files, editions=editions, fixture=fixture,
                  chunks=len(rows), capabilities=capabilities, colbert_index_sha256=colbert_index,
                  corpus_sha256=files[CORPUS], registry_sha256=files[PAPERS], tokenizer_sha256=files[TOKENIZER],
                  extraction=PER_EDITION if orders else LAYOUT)
    record['identity'] = digest(record)
    write(root / MANIFEST, record)
    verify_search_bundle(root)
    for path in root.rglob('*'):
        if path.is_file():
            path.chmod(0o400)
            _sync_file(path)
    for folder in reversed([p for p in root.rglob('*') if p.is_dir()]):
        _sync(folder)
    _sync(root)
    root.rename(target)
    _sync(versions)
    return record


def _sync_file(path):
    with path.open('rb') as stream:
        os.fsync(stream.fileno())


def locate(store, ref):
    if not VERSION.fullmatch(ref['version']):
        raise ValueError('Invalid active version')
    root = Path(store).resolve() / 'versions' / ref['version']
    if root.resolve() != root or not root.is_dir():
        raise ValueError('Missing or external version')
    return root


def switch(store, version=None):
    """A single fsynced rename publishes the active and rollback references together."""
    import fcntl
    store = Path(store).resolve()
    pointer = store / 'active.json'
    with (store / 'switch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        current = read(pointer) if pointer.exists() else {}
        ref = {'version': version} if version is not None else current.get('previous')
        if not ref:
            raise ValueError('No verified previous version')
        record = verify_search_bundle(locate(store, ref), ref.get('identity'))
        if record['bundle'] != ref['version']:
            raise ValueError('Wrong bundle version')
        active = {'version': ref['version'], 'identity': record['identity']}
        if current.get('active') != active:
            with tempfile.NamedTemporaryFile('w', dir=store, delete=False) as stream:
                json.dump(dict(active=active, previous=current.get('active')), stream)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(stream.name, pointer)
            _sync(store)
        return active


def active_root(store):
    ref = read(Path(store) / 'active.json')['active']
    return locate(store, ref), require_sha256(ref['identity'])
