"""Prepare a clean source copy and check both distributions against an allowlist."""
from __future__ import annotations

import argparse
from base64 import urlsafe_b64encode
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import tarfile
import tomllib
from zipfile import ZipFile

from packaging.metadata import Metadata
from packaging.utils import canonicalize_name

META = {'README.md', 'MANIFEST.in', 'pyproject.toml', 'docs/package_runbook.md',
        'docs/copilot_runbook.md', 'dashboard/app.py'}
INFO = {'dependency_links.txt', 'entry_points.txt', 'PKG-INFO', 'requires.txt',
        'SOURCES.txt', 'top_level.txt'}
WHL_INFO = {'RECORD', 'WHEEL', 'METADATA', 'entry_points.txt', 'top_level.txt'}
SECRETS = re.compile(rb'-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|AIza[\w-]{35}|\bgh[pousr]_[A-Za-z0-9]{36,}|'
                     rb'\b(?:AKIA|ASIA)[A-Z0-9]{16}\b')


def sources():
    files = {'rag_lab/' + p.relative_to('rag_lab').as_posix() for p in Path('rag_lab').rglob('*.py')
             if p.is_file() and all(s.isidentifier() for s in p.with_suffix('').parts)}
    files.update(str(p) for p in Path('rag_lab/application/research_ui').iterdir() if p.suffix in ('.css', '.html', '.js'))
    return files


def prepare(directory):
    directory.mkdir(mode=0o700, parents=True)
    for name in sorted(sources() | META):
        p = Path(name)
        if p.is_symlink() or not p.is_file() or not p.resolve().is_relative_to(Path.cwd().resolve()):
            raise ValueError(f'Invalid source {p}')
        (directory / p).parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(p, directory / p)


def inspect_archive(path):
    wheel = path.suffix == '.whl'
    expected = sources() if wheel else sources() | META
    names = set()
    project = tomllib.loads(Path('pyproject.toml').read_text())['project']
    info = path.name.split('-py')[0] + '.dist-info/'
    metadata = info + 'METADATA' if wheel else 'PKG-INFO'
    records = {}

    def check(name, data):
        if (not name or name in names or '..' in PurePosixPath(name).parts or name.startswith('/')
                or '\\' in name or SECRETS.search(data)):
            raise ValueError(f'Unsafe file or duplicate {name}')
        if name in expected:
            if data != Path(name).read_bytes():
                raise ValueError(f'Archive differs from source {name}')
        elif wheel:
            if not name.startswith(info) or name[len(info):] not in WHL_INFO:
                raise ValueError(f'Unexpected wheel member {name}')
        elif name not in {'PKG-INFO', 'setup.cfg'} | {'rag_lab.egg-info/' + k for k in INFO}:
            raise ValueError(f'Unexpected source member {name}')
        if name == metadata:
            parsed = Metadata.from_email(data)
            if (canonicalize_name(parsed.name) != canonicalize_name(project['name'])
                    or str(parsed.version) != project['version']
                    or str(parsed.requires_python) != project['requires-python']
                    or 'search' not in parsed.provides_extra):
                raise ValueError('Incorrect package metadata')
        if wheel:
            signature = urlsafe_b64encode(sha256(data).digest()).decode().rstrip('=')
            records[name] = ('sha256=' + signature, str(len(data)))
        names.add(name)

    if wheel:
        with ZipFile(path) as archive:
            for member in archive.infolist():
                if member.external_attr >> 16 & 0o170000 == 0o120000:
                    raise ValueError('Unexpected link')
                check(member.filename, archive.read(member))
            record = info + 'RECORD'
            if not {info + k for k in WHL_INFO} <= names:
                raise ValueError('Incomplete wheel metadata')
            records[record] = ('', '')
            rows = list(csv.reader(StringIO(archive.read(record).decode('utf-8'))))
            if len(rows) != len(names) or records != {n: (h, size) for n, h, size in rows}:
                raise ValueError('Installed-file record mismatch')
    else:
        with tarfile.open(path, 'r:gz') as archive:
            prefix = path.name.removesuffix('.tar.gz')
            for member in archive:
                if not member.name.startswith(prefix + '/') and member.name != prefix:
                    raise ValueError('Unknown sdist root')
                if member.isdir() and '..' not in PurePosixPath(member.name).parts:
                    continue
                if not member.isfile():
                    raise ValueError('Unexpected link or device')
                check(member.name[len(prefix)+1:], archive.extractfile(member).read())
    missing = (expected | {metadata}) - names
    if missing:
        raise ValueError(f'Missing source files {sorted(missing)}')
    return dict(archive=path.name, sha256=sha256(path.read_bytes()).hexdigest(), members=len(names),
                package_files=len(sources()), matches_current_source=True, metadata_checked=True,
                record_checked=wheel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'inspect'])
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    if args.action == 'prepare':
        prepare(args.directory)
        return
    items = [p for p in args.directory.iterdir() if p.is_file()]
    if not (len(items) == 2 and sum(p.name.endswith('.tar.gz') for p in items) == 1
            and sum(p.suffix == '.whl' for p in items) == 1):
        raise ValueError('Expect exactly one wheel and one source archive')
    print(json.dumps([inspect_archive(p) for p in sorted(items)], indent=2))


if __name__ == '__main__':
    main()
