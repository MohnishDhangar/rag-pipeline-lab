"""Single-operator loopback reader. No proxy, persistent grants, cookies or external API."""
from __future__ import annotations

from base64 import b64encode
from contextlib import contextmanager
from hashlib import sha256
import hmac
import os
from pathlib import Path
import secrets
import socket
import sys
from tempfile import TemporaryDirectory

from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse

from rag_lab.application.research import SECURITY, create_app
from rag_lab.application.research_access import Denied, Research, Settings, Unavailable, User, token_digest
from rag_lab.copilot.bundles import MANIFEST, active_root, read
from rag_lab.copilot.local_modes import LocalBackend, open_local


class _OfflineSettings(Settings):
    backend: LocalBackend = 'bm25'


class OfflineResearch(Research):
    """Local experiments can use a pinned CPU index. No hosted query mode."""
    settings_type = _OfflineSettings

    def __init__(self, *args, options=None, **kwargs):
        self.options = options
        super().__init__(*args, **kwargs)

    def load_engine(self, root, backend, identity):
        return open_local(root, backend, identity, self.options)


class Operator(OfflineResearch):
    """Only constructed by local_app. Keep the shared listener's HTTPS contract intact."""
    local_operator = True

    def origin(self, policy):
        return f'http://127.0.0.1:{self.port}'


class LocalGate:
    """Authenticate every request, including assets, before it reaches the service.

    Browser HTTP credentials are scoped to the origin (including port). Never
    give a local browser a cookie that it would send to other loopback ports.
    """
    def __init__(self, app, service, password):
        self.app = app
        self.service = service
        self.sid = service.login(password)
        self.host = f'127.0.0.1:{service.port}'
        self.origin = 'http://' + self.host
        self.expected = sha256(b'Basic ' + b64encode(('reader:' + password).encode())).digest()

    async def __call__(self, scope, receive, send):
        if scope['type'] == 'lifespan':
            return await self.app(scope, receive, send)
        if scope['type'] != 'http':
            return await send({'type': 'websocket.close', 'code': 1008})
        headers = Headers(scope=scope)
        origins = headers.getlist('origin')
        if (not scope.get('client') or scope['client'][0] != '127.0.0.1'
                or headers.getlist('host') != [self.host] or scope['scheme'] != 'http'
                or any(h.startswith(('forwarded', 'x-forwarded-', 'x-real-ip')) for h in headers)
                or headers.getlist('sec-fetch-site') not in ([], ['none'], ['same-origin'])
                or ((origins or scope['method'] == 'POST') and origins != [self.origin])
                or scope['path'].rstrip('/') == '/login'):
            response = PlainTextResponse('Unavailable', status_code=404, headers=SECURITY)
        else:
            values = headers.getlist('authorization')
            if len(values) != 1 or not hmac.compare_digest(
                    sha256(values[0].encode('latin1')).digest(), self.expected):
                response = PlainTextResponse('Use the password printed by the local reader.', status_code=401,
                                             headers={**SECURITY, 'WWW-Authenticate': 'Basic realm="RAG Lab"',
                                                      'Vary': 'Authorization'})
            else:
                try:
                    self.service.session(self.sid)
                except Denied:
                    response = PlainTextResponse('Session ended. Restart the reader in your terminal.',
                                                 status_code=410, headers=SECURITY)
                else:
                    clean = [(k, v) for k, v in scope['headers'] if k.lower() not in (b'authorization', b'cookie')]
                    return await self.app({**scope, 'headers': clean, 'rag.operator': self.sid}, receive, send)
        return await response(scope, receive, send)


@contextmanager
def local_app(store, backend, port, *, neural_threads=None, options=None):
    root, identity = active_root(store)
    manifest = read(root / MANIFEST)
    if manifest['fixture']:
        raise ValueError('Use demo for invented papers.')
    password = secrets.token_urlsafe(32)
    # Only the hash is used in the temporary grant. Search re-verifies the
    # entire manifest and pins this one identity before accepting any reads.
    policy = _OfflineSettings(schema_version='private-search-v1', origin=f'https://127.0.0.1:{port}',
                      bundles=[identity], backend=backend, neural_threads=neural_threads,
                      users={'reader': User(token_sha256=token_digest(password), editions=manifest['editions'])})
    with TemporaryDirectory(prefix='rag-reader-') as temp:
        grant = Path(temp) / 'session.json'
        with open(grant, 'x', encoding='utf-8', opener=lambda path, flags: os.open(path, flags, 0o600)) as f:
            f.write(policy.model_dump_json())
        try:
            service = Operator(store, grant, port=port, options=options)
        except Unavailable:
            raise ValueError('Cannot verify this collection or load the requested backend.') from None
        try:
            yield LocalGate(create_app(store, service=service), service, password), password
        finally:
            service.close()


def serve_local(store, backend, port, *, neural_threads=None, options=None):
    if not sys.stdout.isatty():
        raise ValueError('Start the reader in a private terminal. Its password cannot be redirected.')
    if not 0 <= port <= 65535:
        raise ValueError('Choose an available port, or zero for automatic selection.')
    import uvicorn
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', port))
        port = sock.getsockname()[1]
        with local_app(store, backend, port, neural_threads=neural_threads, options=options) as (app, password):
            server = uvicorn.Server(uvicorn.Config(app, host='127.0.0.1', port=port, proxy_headers=False,
                                      access_log=False, server_header=False, log_level='warning', ws='none',
                                      limit_concurrency=16, timeout_keep_alive=5))
            print(f'Local {backend} reader · {len(app.service.engine.titles)} papers · answers disabled')
            print(f'Open http://127.0.0.1:{port}/ in a private window on this computer.')
            print('User     reader')
            print('Password ' + password)
            print('One operator session for 30 minutes. Do not save the password. Ctrl+C stops the reader.',
                  flush=True)
            server.run(sockets=[sock])
