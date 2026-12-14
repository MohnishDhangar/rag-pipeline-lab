"""An explicit personal-terminal adapter for compatible hosted query embeddings.

No project credentials, automatic fallback or document upload. This module is
never loaded by the private service or by the regular offline search commands.
"""
from __future__ import annotations

import getpass
from http.client import HTTPSConnection
import json
import re
import ssl
import sys
from threading import Lock
import warnings

from rag_lab.copilot.bundles import active_root
from rag_lab.copilot.compact import CompactSearch
from rag_lab.copilot.portable import MODEL, PREFIX, PROBES, WIDTH, profile
from rag_lab.copilot.scope import permitted_registry, resolve
from rag_lab.copilot.vectors import checked
from rag_lab.evaluation.jsonl_io import _invalid_constant, _unique_object

PATH = '/v1/embeddings'
MAX_REPLY = 160_000
MAX_BODY = 40_000
_REFUSAL = 'No verified ranking. The provider may have received a request. No retry was made.'


class Refused(ValueError):
    """Safe to print. No provider or credential details."""


def endpoint(url):
    # Accept only an explicit operator-supplied HTTPS origin and this exact route.
    label = r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?'
    match = re.fullmatch(r'https://((?:' + label + r'\.)+[a-z]{2,63})' + PATH, url, flags=re.ASCII)
    if not match or len(match[1]) > 253:
        raise ValueError('Use an HTTPS domain ending in /v1/embeddings with no key or extra parameters.')
    return match[1]


def _post(host, body, key):
    """One POST. No proxy discovery, redirects, retries or error-body logging."""
    if (not isinstance(key, str) or not re.fullmatch(r'[\x21-\x7e]{8,1024}', key)
            or endpoint('https://' + host + PATH) != host or len(body) > MAX_BODY):
        raise ValueError()
    client = HTTPSConnection(host, timeout=20, context=ssl.create_default_context())
    try:
        client.request('POST', PATH, body=body, headers={
            'Content-Type': 'application/json', 'Accept': 'application/json', 'Accept-Encoding': 'identity',
            'Authorization': 'Bearer ' + key, 'Connection': 'close'})
        reply = client.getresponse()
        if (reply.status != 200 or reply.getheader('Content-Type', '').split(';')[0].strip() != 'application/json'
                or reply.getheader('Content-Encoding', 'identity') != 'identity'):
            raise ValueError()
        return reply.read(MAX_REPLY + 1)
    finally:
        client.close()


def terminal_exchange(*, current=lambda: True):
    """Get one masked personal key after consent. Refuse getpass's echoing fallback."""
    if not all(s.isatty() for s in (sys.stdin, sys.stdout, sys.stderr)):
        raise ValueError('Use a private interactive terminal. Do not pipe or redirect this session.')
    key = None

    def exchange(host, body):
        nonlocal key
        if key is None:
            with warnings.catch_warnings():
                warnings.simplefilter('error', getpass.GetPassWarning)
                key = getpass.getpass('Personal key for ' + host + ' (hidden, this session only) › ')
        if not current():
            raise ValueError()
        return _post(host, body, key)
    return exchange


def approve_once(host, body):
    print(f'One request to https://{host}{PATH}. Your provider may charge for all inputs.')
    print('The first two are fixed model checks. The remaining text comes from your question.')
    print(body.decode('ascii'))
    return input('Type SEND to share this exact body. Press Enter to cancel › ') == 'SEND'


def _decode(raw, expected, reference):
    import numpy as np
    if type(raw) is not bytes or not 1 <= len(raw) <= MAX_REPLY:
        raise ValueError()
    data = json.loads(raw.decode('utf-8'), object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
    rows = data['data']
    if data['model'] != MODEL or not isinstance(rows, list) or len(rows) != expected:
        raise ValueError()
    vectors = [None] * expected
    for entry in rows:
        i = entry['index']
        if type(i) is not int or not 0 <= i < expected or vectors[i] is not None:
            raise ValueError()
        vectors[i] = entry['embedding']
    matrix = checked(vectors, expected, WIDTH)
    # Dimension alone is insufficient. Reject incompatible pooling,
    # tokenization and model revisions even if the endpoint echoes the ID.
    agreement = np.sum(matrix[:len(PROBES)] * reference, axis=1)
    if (agreement < .999).any():
        raise ValueError()
    return matrix[len(PROBES):].tolist()


class _Hosted:
    def __init__(self, item, host, approve, exchange, current):
        self.spec, self.host = item['spec'], host
        self.reference = checked(item['reference'], len(PROBES), WIDTH)
        self.approve, self.exchange, self.current = approve, exchange, current
        self.armed = False

    def embed_query(self, query):
        return self.embed_queries((query,))[0]

    def embed_queries(self, queries):
        if not self.armed:
            raise Refused('Only one approved request is allowed per turn.')
        self.armed = False
        if not 1 <= len(queries) <= 2 or not self.current():
            raise Refused('Check the active collection and select up to two papers.')
        items = [PREFIX + q for q in (*PROBES, *queries)]
        body = json.dumps(dict(model=MODEL, input=items, encoding_format='float'),
                          separators=(',', ':'), ensure_ascii=True).encode('ascii')
        if len(body) > MAX_BODY:
            raise Refused('Shorten the question. Nothing was sent.')
        if self.approve(self.host, body) is not True:
            raise Refused('Canceled. Nothing was sent.')
        if not self.current():
            raise Refused('The active collection changed. Nothing was sent.')
        try:
            raw = self.exchange(self.host, body)
            return _decode(raw, len(items), self.reference)
        except Exception:
            # Provider errors, input-validation errors and client exceptions can
            # contain secrets. Discard them at the transport boundary.
            pass
        raise Refused(_REFUSAL)


class _PersonalSearch(CompactSearch):
    def search(self, query, *, allowed, previous=()):
        with self._one_turn:
            if not self.current():
                raise Refused('Collection changed. Restart with the matching index.')
            allowed = frozenset(allowed) & self.titles.keys()
            request = resolve(query, permitted_registry(self.registry, allowed), previous=previous)
            if len(request.paper_ids) > 2:
                raise Refused('Select at most two papers for a personal search. Nothing was sent.')
            self.store.encoder.armed = True
            try:
                result = super().search(query, allowed=allowed, previous=previous)
            finally:
                self.store.encoder.armed = False
            if not self.current():
                raise Refused('Collection changed. No ranking was returned.')
            return result

    def replay(self, question):
        raise Refused('Personal search cannot run an evaluation or replay.')


def open_personal(store, folder, tag, url, *, approve=approve_once, exchange=None):
    host = endpoint(url)
    root, bundle = active_root(store)
    item = profile(folder, tag, bundle)

    def current():
        try:
            return active_root(store) == (root, bundle)
        except (OSError, ValueError, TypeError, KeyError):
            return False

    if exchange is None:
        exchange = terminal_exchange(current=current)
    encoder = _Hosted(item, host, approve, exchange, current)
    engine = _PersonalSearch(root, expected=bundle, index=(folder / 'passages', item['index']), encoder=encoder)
    engine._one_turn, engine.current, engine.backend = Lock(), current, 'personal'
    return engine
