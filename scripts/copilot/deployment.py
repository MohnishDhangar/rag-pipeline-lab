"""Rehearse a versioned, network-isolated Linux deployment with synthetic PDFs."""
import argparse
import json
import os
from pathlib import Path
from secrets import token_urlsafe
from select import select
import subprocess
from tempfile import TemporaryDirectory

from rag_lab.application.research_access import token_digest
from rag_lab.copilot.bundles import active_root, read, switch
from rag_lab.copilot.fixture import make_source
from rag_lab.evaluation.experiment import file_digest
from scripts.copilot.runs import TOKENIZER, fresh, write


def container(venv, store, policy):
    """Mount the installed environment, test documents and settings read-only."""
    args = ['bwrap', '--die-with-parent', '--new-session', '--unshare-all', '--clearenv',
            '--setenv', 'PATH', '/app/bin:/usr/bin', '--setenv', 'HOME', '/tmp',
            '--setenv', 'HF_HUB_OFFLINE', '1', '--setenv', 'TRANSFORMERS_OFFLINE', '1',
            '--setenv', 'TOKENIZERS_PARALLELISM', 'false', '--dev', '/dev', '--proc', '/proc',
            '--tmpfs', '/tmp', '--chdir', '/tmp']
    for item in ('/usr', '/lib', '/lib64', '/etc/ld.so.cache', '/etc/fonts', '/var/cache/fontconfig'):
        if Path(item).exists():
            args.extend(['--ro-bind', item, item])
    for name, target in [(venv, '/app'), (store, '/store'), (policy, '/policy'),
                         (Path(__file__).with_name('container_probe.py'), '/probe.py')]:
        args.extend(['--ro-bind', str(name.resolve()), target])
    return args + ['/app/bin/python', '-I', '-B', '/probe.py']


def stage(out, venv):
    fresh(out, inputs='synthetic editions only', policy='private-search-v1', prompt=None,
          tokenizer=file_digest(TOKENIZER), implementation='installed Python environment in Bubblewrap')
    venv = venv.resolve()
    root = out.resolve()
    if not (venv / 'pyvenv.cfg').is_file():
        raise ValueError('Use a disposable virtual environment with the installed wheel')
    store, policy = root / 'store', root / 'policy'
    policy.mkdir(mode=0o700)
    env = dict(PATH='/usr/bin', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    with TemporaryDirectory(dir=out) as folder:
        docs = Path(folder).resolve()
        make_source(docs)
        for name in ('blue', 'green'):
            subprocess.run([venv / 'bin/python', '-I', '-B', '-m', 'rag_lab.cli', 'stage',
                           '--store', store, '--source', docs, '--version', name, '--papers', docs / 'papers',
                           '--tokenizer', TOKENIZER.resolve()], env=env, cwd=docs, check=True,
                           stdout=subprocess.DEVNULL, timeout=90)
    versions = [switch(store, v)['identity'] for v in ('blue', 'green')]
    editions = read(active_root(store)[0] / 'bundle.manifest.json')['editions']
    tokens = [token_urlsafe(32) for _ in range(5)]
    settings = dict(schema_version='private-search-v1', origin='https://local.invalid', bundles=versions,
                    users={f'p{i}': dict(token_sha256=token_digest(t), editions=editions.copy())
                           for i, t in enumerate(tokens)})
    settings_path = policy / 'access.json'
    write(settings_path, settings)
    with subprocess.Popen(container(venv, store, policy), text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, env=env) as process:
        try:
            print(json.dumps(tokens), file=process.stdin, flush=True)
            if not select([process.stdout], [], [], 90)[0] or process.stdout.readline().strip() != 'ready-for-rollback':
                raise RuntimeError('Staging process did not become ready')
            for user in settings['users'].values():
                user['editions'].pop('alder')
            write(policy / 'replacement', settings)
            os.replace(policy / 'replacement', settings_path)
            if switch(store)['identity'] != versions[0]:
                raise RuntimeError('Wrong rollback identity')
            result, _ = process.communicate('changed\n', timeout=90)
            if process.returncode:
                raise RuntimeError('Staged checks failed')
        finally:
            if process.poll() is None:
                process.kill()
    report = dict(json.loads(result), bundles=versions, installation=venv.name)
    write(out / 'checks.json', report)
    print(report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--venv', type=Path, required=True)
    options = parser.parse_args()
    stage(options.output, options.venv)
