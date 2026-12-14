"""Run outside the repository in a fresh wheel environment with the search extra."""
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from rag_lab.application import research
from rag_lab.copilot.bundles import active_root, verify_search_bundle
from rag_lab.copilot.commands import search
from rag_lab.copilot.records import make_record, save_record

if __name__ == '__main__':
    os.umask(0o077)
    checkout = Path(__file__).resolve().parents[2]
    assert all(not Path(m.__file__).resolve().is_relative_to(checkout / 'rag_lab')
               and Path(m.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
               for m in (research, sys.modules[search.__module__]))
    command = Path(sys.executable).parent / 'rag-lab'
    env = dict(PATH=os.environ['PATH'], HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
               PYTHONDONTWRITEBYTECODE='1', TOKENIZERS_PARALLELISM='false')
    assert subprocess.check_output([command, '--version'], env=env, text=True).strip() == version('rag_lab')
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / 'store'

        def run(*args):
            return json.loads(subprocess.check_output([command, *args], text=True, cwd=tmp, env=env))

        a, b = [run('fixture', '--store', root, '--version', v) for v in ('demo-a', 'demo-b')]
        assert a['identity'] != b['identity']
        assert run('doctor', '--backend', 'bm25', '--artifact-root', active_root(root)[0])['identity'] == b['identity']
        assert run('rollback', '--store', root)['identity'] == a['identity']
        assert verify_search_bundle(active_root(root)[0])['identity'] == a['identity']
        question = 'Compare sampling points and boundary conditions in Alder and Birch.'
        cli = run('search', '--store', root, question)
        assert cli['answers'] == 'disabled' and cli['comparison'] and len(cli['cells']) == 4
        assert all(p['page'] >= 1 and p['edition'] for p in cli['passages'])
        if subprocess.run([command, 'search', '--store', root, '--backend', 'colbert', question],
                          capture_output=True, env=env, cwd=tmp).returncode != 1:
            raise AssertionError('Unavailable backend must remain closed')
        service = research.create_app(root, fixture=True).state.research
        sid = service.login('Ada')
        response = research.protected(service, sid, 'search', {},
                                      dict(csrf=[service.session(sid).csrf], question=[question]))
        assert b'Where to look' in response.body and b'Different values or units' in response.body
        assert b'Find exact quotations' not in response.body
        result = service.session(sid).history[0].result
        assert result.trace['context_sha256'] == cli['context_sha256']
        assert cli['reading'] and b'class="focus"' in response.body
        saved = Path(tmp) / 'sources.json'
        save_record(saved, make_record(service.engine, result))
        assert run('verify-record', '--store', root, '--record', saved)['verified_highlights'] == 5
        assert b'#filter' in (research.ASSETS / 'reader.js').read_bytes()
        assert b'.matrix' in (research.ASSETS / 'site.css').read_bytes()
        assert not {'torch', 'chromadb', 'google.auth', 'pylate', 'jwt'}.intersection(sys.modules)
        service.close()
        print(f"Python {sys.version.split()[0]}, rag_lab {version('rag_lab')}. "
              "Passed fixture, doctor, rollback, BM25 parity, UI assets and unavailable-backend checks.")
