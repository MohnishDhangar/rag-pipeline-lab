"""Synthetic deployment test inside the read-only offline staging namespace."""
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
import json
import os
from pathlib import Path
import socket
from threading import Barrier, Event

from rag_lab.application.research import create_app, protected
from rag_lab.application.research_access import Denied


def main():
    store, policy = Path('/store'), Path('/policy/access.json')
    assert os.statvfs(store).f_flag & os.ST_RDONLY
    assert os.statvfs(policy).f_flag & os.ST_RDONLY
    assert os.statvfs('/app').f_flag & os.ST_RDONLY
    assert not set(name for _, name in socket.if_nameindex()) - {'lo'}
    assert version('rag_lab') == '0.3.0rc3'
    app = create_app(store, policy)
    service = app.state.research
    assert service.engine.record['bundle'] == 'green' and not service.fixture and not service.answers
    tokens = json.loads(input())
    sessions = [service.login(t) for t in tokens]
    assert len(set(sessions)) == 5
    ready, changed = Barrier(6, timeout=60), Event()

    def reader(sid):
        with service.session(sid).lock:
            before = service.authorize(sid)
            turn = service.search(sid, before, 'How many sampling points did Alder use?', [])
            passage = turn.result.passages[0]
            ref = before.session.passage_ref(turn.trace_id, passage.id)
            assert passage.paper_id == 'alder'
            assert before.passage(turn.trace_id, ref) == passage
            ready.wait()
            assert changed.wait(60)
            try:
                service.recheck(sid, before)
            except Denied:
                pass
            else:
                raise RuntimeError('Stale turn survived rollback')
            current = service.authorize(sid)
            assert current.engine.record['bundle'] == 'blue'
            assert 'alder' not in current.allowed and not current.session.history
            try:
                current.passage(turn.trace_id, ref)
            except Denied:
                pass
            else:
                raise RuntimeError('Old reference remained readable')
            home = protected(service, sid, 'search', {}, dict(csrf=[current.session.csrf],
                question=['What time step did Birch Basin use?'], replace=['1']))
            assert home.status_code == 200 and b'0.5 s' in home.body and b'Alder' not in home.body
            selected = current.session.history[0].result.passages[0]
            assert selected.paper_id == 'birch'
            return current.session.history[0].trace_id

    with ThreadPoolExecutor(max_workers=5) as pool:
        running = [pool.submit(reader, sid) for sid in sessions]
        ready.wait()
        print('ready-for-rollback', flush=True)
        assert input() == 'changed'
        changed.set()
        traces = [future.result(timeout=30) for future in running]
        assert len(set(traces)) == 5
    print(json.dumps(dict(version=version('rag_lab'), isolated_network=True, read_only=True, users=5,
                          revoked_links_denied=5, allowed_searches=5, restored='blue', switched_from='green',
                          provider_calls=0)), flush=True)


if __name__ == '__main__':
    main()
