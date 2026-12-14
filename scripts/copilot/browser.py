"""Local-only rendered rehearsal. A separate Node Playwright installation is required."""
import argparse
import os
from pathlib import Path
import socket
import subprocess
import threading
import time

import uvicorn
from rag_lab.application.research import create_app
from rag_lab.application.research_access import Research
from rag_lab.copilot.fixture import install_fixture
from scripts.copilot.runs import fresh, write


class Outage:
    attempts = 0

    def answer(self, result, *, authorize, attempt):
        assert authorize().engine.record['fixture']
        self.attempts += 1
        raise TimeoutError('Simulated offline transport')


class Rehearsal(Research):
    """Changes in the test ACL are injected by the harness, never by web routes."""
    def state(self):
        engine, settings = super().state()
        if (self.store / 'revoke').is_file():
            settings.users['Ada'].editions.pop('alder', None)
        return engine, settings

    def can_quote(self, access, turn):
        # This harness can only display a local timeout. The production fixture
        # handler never allows quotation processing or a real transport.
        return (self.fixture and type(self.answers) is Outage and bool(turn.result.passages)
                and (self.store / 'outage').is_file())


def main(output):
    fresh(output, inputs='synthetic only', policy='bm25', prompt=None)
    store = output / 'demo'
    record = install_fixture(store, 'browser-demo')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
        outage = Outage()
        app = create_app(store, service=Rehearsal(store, fixture=True, port=port, answers=outage))
        server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port, proxy_headers=False,
                                               access_log=False, log_level='warning'))
        worker = threading.Thread(target=server.run, kwargs={'sockets': [sock]}, daemon=True)
        worker.start()
        try:
            deadline = time.monotonic() + 10
            while not server.started and worker.is_alive() and time.monotonic() < deadline:
                time.sleep(.02)
            if not server.started:
                raise RuntimeError('Loopback startup failed')
            env = {k: os.environ[k] for k in ('PATH', 'HOME', 'NODE_PATH', 'PLAYWRIGHT_BROWSERS_PATH', 'CHROMIUM_EXECUTABLE')
                   if k in os.environ}
            subprocess.run(['node', str(Path(__file__).with_suffix('.cjs')), f'http://127.0.0.1:{port}',
                            str(output.resolve())], env=env, check=True, timeout=150)
        finally:
            server.should_exit = True
            worker.join(10)
    if worker.is_alive() or outage.attempts != 1:
        raise RuntimeError('Loopback shutdown or one-attempt check failed')
    write(output / 'rehearsal.json', dict(bundle=record['identity'], browser='Chromium', passed=True,
                                           server_stopped=True, mock_outages=outage.attempts, provider_calls=0))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    main(parser.parse_args().output)
