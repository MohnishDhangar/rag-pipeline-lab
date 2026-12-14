"""Seal and verify a local release corpus and index directory."""
import argparse
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path

from rag_lab.evaluation.experiment import file_digest, snapshot
from rag_lab.evaluation.spend import atomic_json


def _file(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Missing or external artifact file: {relative}')
    return path


def verify_bundle(root):
    root = Path(root).resolve()
    record = json.loads((root / 'bundle.manifest.json').read_text(encoding='utf-8'))
    if record.get('schema') == 'rag-search-bundle-v1':
        from rag_lab.copilot.bundles import verify_search_bundle
        return verify_search_bundle(root)
    if record.get('schema') != 'rag-artifact-bundle-v1' or not record.get('files'):
        raise ValueError('Invalid artifact bundle manifest')
    for entry, checksum in record['files'].items():
        if file_digest(_file(root, entry)) != checksum:
            raise ValueError(f'Artifact checksum mismatch: {entry}')
    dense = record['dense_snapshot']
    database = _file(root, Path(dense['path']) / 'chroma.sqlite3')
    from rag_lab.retrieval.chroma_health import require_sqlite_integrity
    require_sqlite_integrity(database.parent)
    if snapshot(database.parent) != dense['sha256']:
        raise ValueError(f"Dense index content differs from the sealed bundle: {dense['path']}")
    return record


def seal_bundle(root, validation):
    root = Path(root).resolve()
    target = root / 'bundle.manifest.json'
    if target.exists():
        raise FileExistsError(target)
    from rag_lab.cli import doctor

    checks = doctor(root, 'both')
    proof = json.loads(Path(validation).read_text(encoding='utf-8'))
    if (proof.get('corpus_sha256') != checks['corpus_sha256']
            or not proof.get('exact_text_metadata_match') or not proof.get('physical_pdf_provenance_verified')
            or not proof.get('finite_unit_dense_vectors')):
        raise ValueError('Require matching offline validation before sealing an artifact bundle')
    dense = Path(checks['dense']['path'])
    index = Path(checks['colbert']['index_path'])
    files = [root / 'config/papers.json', root / 'config/runtime.json', root / 'data/corpus.jsonl',
             root / 'data/corpus.jsonl.manifest.json', index.parent / 'colbert_manifest.json',
             index.parent / 'id_to_text.json', index.parent / 'id_to_metadata.json']
    manifest = json.loads((dense / 'index_manifest.json').read_text(encoding='utf-8'))
    model = manifest['embedding_spec']
    files.extend(root / model['model_path'] / name for name in model['files'])
    for folder in (dense, index):
        files.extend(path for path in folder.rglob('*') if path.is_file()
                     and path.name != 'chroma.sqlite3'
                     and not path.name.endswith(('-shm', '-wal', '.lock')))
    checksums = {str(path.relative_to(root)): file_digest(_file(root, path.relative_to(root)))
                 for path in sorted(files)}
    versions = {}
    for package in ('chromadb', 'torch', 'pylate', 'sentence-transformers', 'fast-plaid'):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            continue
    record = {'schema': 'rag-artifact-bundle-v1', 'bundle': root.name,
              'corpus_sha256': checks['corpus_sha256'], 'registry_sha256': checksums['config/papers.json'],
              # Opening Chroma can mutate internal SQLite pages. Seal logical
              # retrieval contents and test on-disk integrity separately.
              'dense_snapshot': {'path': str(dense.relative_to(root)), 'sha256': snapshot(dense)},
              'validation_sha256': file_digest(validation), 'packages': versions, 'files': checksums}
    atomic_json(target, record)
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, type=Path)
    parser.add_argument('--seal', type=Path, metavar='VALIDATION_JSON', help='Seal an offline-validated bundle')
    args = parser.parse_args(argv)
    result = seal_bundle(args.root, args.seal) if args.seal else verify_bundle(args.root)
    print(json.dumps({'bundle': result['bundle'], 'corpus_sha256': result['corpus_sha256'],
                      'verified_files': len(result['files'])}, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
