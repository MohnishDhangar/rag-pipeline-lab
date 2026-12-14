"""Authorization and per-session state for the private search UI. No dashboard imports."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace as replace_turn
from hashlib import sha256
import hmac
import os
from pathlib import Path
import re
from secrets import token_urlsafe
from threading import Condition, Lock, RLock
import time
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, model_validator

from rag_lab.copilot import SearchBackend
from rag_lab.copilot.bundles import active_root, read
from rag_lab.copilot.scope import Query
from rag_lab.copilot.search import Search, SearchResult
from rag_lab.evaluation.experiment import digest, require_sha256


class Denied(Exception):
    """Uniform response for missing and inaccessible objects."""


class Unavailable(Exception):
    """No access or index can be established."""


class SearchBusy(Exception):
    """The search did not start. No histories, lookups or grants were changed."""


class CpuQueue:
    """Reserve a FIFO slot before submitting work. Expired tickets leave no queued task."""
    def __init__(self, waiting=8):
        self.line = deque()
        self.condition = Condition()
        self.capacity = waiting + 1

    @contextmanager
    def slot(self, wait_ms):
        started = time.monotonic()
        ticket = object()
        with self.condition:
            if len(self.line) >= self.capacity:
                raise SearchBusy()
            self.line.append(ticket)
            self.condition.notify_all()
            try:
                if not self.condition.wait_for(lambda: self.line[0] is ticket, timeout=wait_ms / 1000):
                    raise SearchBusy()
            except BaseException:
                self.line.remove(ticket)
                self.condition.notify_all()
                raise
        try:
            yield (time.monotonic() - started) * 1000
        finally:
            with self.condition:
                self.line.popleft()
                self.condition.notify_all()


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)


class User(Strict):
    token_sha256: str
    editions: dict[str, str]
    cloud_editions: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode='after')
    def validate_grants(self):
        require_sha256(self.token_sha256)
        for edition in self.editions.values():
            require_sha256(edition)
        if not self.cloud_editions.items() <= self.editions.items():
            raise ValueError('External processing must be a subset of reading rights')
        return self


class Settings(Strict):
    schema_version: Literal['private-search-v1']
    origin: str
    bundles: list[str] = Field(min_length=1)
    users: dict[str, User] = Field(min_length=1)
    backend: SearchBackend = 'bm25'
    neural_threads: int | None = Field(default=None, ge=1)
    queue_wait_ms: int = Field(default=3000, ge=1, le=120_000)
    search: bool = True
    comparisons: bool = True
    generation: bool = False
    judging: bool = False
    ttl_seconds: int = Field(default=1800, ge=60, le=28800)

    @model_validator(mode='after')
    def validate_policy(self):
        if self.neural_threads is not None and (self.backend in ('bm25', 'bm25-windows', 'terms')
                                                or self.neural_threads > len(os.sched_getaffinity(0))):
            raise ValueError('Choose a neural backend and an available CPU thread count')
        origin = urlsplit(self.origin)
        if (origin.scheme != 'https' or not origin.hostname or origin.username or origin.password
                or not re.fullmatch(r'https://[a-z0-9.-]+(?::\d+)?', self.origin)):
            raise ValueError('Private access requires a single HTTPS origin')
        if len({u.token_sha256 for u in self.users.values()}) != len(self.users):
            raise ValueError('Each principal needs a distinct credential')
        for key in self.bundles:
            require_sha256(key)
        return self


def secret_file(path):
    if path.is_symlink() or not path.is_file():
        raise Unavailable()
    st = path.stat()
    if st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise Unavailable()
    return path


def token_digest(value):
    return sha256(value.encode()).hexdigest()


def opaque(secret, value):
    return hmac.new(secret.encode(), value.encode(), sha256).hexdigest()[:32]


@dataclass(frozen=True)
class Turn:
    trace_id: str
    question: str
    result: SearchResult
    answer: object = None
    requested_answer: bool = False


@dataclass
class Session:
    principal: str
    credential: str
    expires: float
    csrf: str = field(default_factory=lambda: token_urlsafe(32))
    secret: str = field(default_factory=lambda: token_urlsafe(32))
    selected: tuple = ()
    version: str = ''
    history: deque = field(default_factory=lambda: deque(maxlen=12))
    feedback: dict = field(default_factory=dict)
    lock: RLock = field(default_factory=RLock)

    def ref(self, edition):
        return opaque(self.secret, 'paper/' + edition)

    def passage_ref(self, trace, pid):
        return opaque(self.secret, 'passage/' + trace + '/' + pid)


@dataclass(frozen=True)
class Access:
    engine: Search
    session: Session
    policy: Settings
    allowed: frozenset[str]
    fingerprint: str

    def picker(self):
        return {self.session.ref(self.engine.record['editions'][k]): k
                for k in self.engine.titles if k in self.allowed}

    def turn(self, trace):
        for turn in self.session.history:
            if turn.trace_id == trace and turn.result.trace['bundle'] == self.engine.record['identity']:
                if (all(p.paper_id in self.allowed for p in turn.result.passages)
                        and set(turn.result.request.paper_ids) <= self.allowed):
                    return turn
        raise Denied()

    def passage(self, trace, ref):
        if not re.fullmatch('[a-f0-9]{32}', ref):
            raise Denied()
        for p in self.turn(trace).result.passages:
            if hmac.compare_digest(self.session.passage_ref(trace, p.id), ref) and p.paper_id in self.allowed:
                return p
        raise Denied()


class Research:
    """Single group, single serving process. The ACL is outside the rollback store."""
    local_operator = False
    settings_type = Settings

    def __init__(self, store, settings=None, *, fixture=False, port=8877, clock=time.monotonic, answers=None):
        if fixture == (settings is not None) or not 1 <= port <= 65535:
            raise ValueError('Choose either private settings or local synthetic fixtures')
        self.store = Path(store).resolve()
        self.settings = Path(settings) if settings else None
        if self.settings and self.settings.resolve().is_relative_to(self.store / 'versions'):
            raise ValueError('Keep live access policy outside versions')
        self.fixture = fixture
        self.port = port
        self.clock = clock
        self.answers = answers
        self.lock = Lock()
        self.sessions = {}
        self.failures = deque(maxlen=32)
        self.engine = None
        self.faults = set()
        # The executor starts no threads until an operator enables the neural
        # worker. Keep a single FIFO across version changes and user sessions.
        self._queue = CpuQueue()
        self._ranking = ThreadPoolExecutor(max_workers=1, thread_name_prefix='rag-ranking')
        self.state()

    def close(self):
        self._ranking.shutdown(wait=True, cancel_futures=True)

    def _rank(self, sid, access, query, previous):
        import torch
        threads = access.policy.neural_threads
        if torch.get_num_threads() != threads:
            torch.set_num_threads(threads)
        # The job may have waited behind a long lookup. Recheck the same
        # session, bundle and grants now, before any model or index read.
        self.recheck(sid, access)
        with torch.inference_mode():
            return access.engine.search(query, allowed=access.allowed, previous=previous)

    def suspend(self, engine):
        with self.lock:
            self.faults.add(engine.record['identity'])

    def load_engine(self, root, backend, identity):
        return Search(root, backend, expected=identity)

    def state(self):
        with self.lock:
            try:
                root, identity = active_root(self.store)
                if self.fixture:
                    policy = None
                    backend = 'bm25'
                else:
                    policy = self.settings_type.model_validate(read(secret_file(self.settings)))
                    if identity not in policy.bundles:
                        raise Unavailable()
                    backend = policy.backend
                if identity in self.faults:
                    raise Unavailable()
                if not self.engine or self.engine.record['identity'] != identity or self.engine.backend != backend:
                    engine = self.load_engine(root, backend, identity)
                    if self.fixture != engine.record['fixture']:
                        raise Unavailable()
                    if self.fixture:
                        from rag_lab.copilot.fixture import synthetic_editions
                        if engine.record['editions'] != synthetic_editions():
                            raise Unavailable()
                    self.engine = engine
                if self.fixture:
                    versions = self.engine.record['editions']
                    policy = Settings(schema_version='private-search-v1', origin='https://localhost',
                                      bundles=[identity], users={
                                          'Ada': User(token_sha256=token_digest('Ada'), editions=versions),
                                          'Ben': User(token_sha256=token_digest('Ben'),
                                                      editions={'birch': versions['birch']})})
                if not policy.search or not any(
                    user.editions.items() & self.engine.record['editions'].items()
                    for user in policy.users.values()
                ):
                    raise Unavailable()
                return self.engine, policy
            except Exception:
                raise Unavailable() from None

    def origin(self, policy):
        return f'http://127.0.0.1:{self.port}' if self.fixture else policy.origin

    def login(self, value):
        _, policy = self.state()
        value_hash = token_digest(value)
        now = self.clock()
        with self.lock:
            if len(self.failures) == 32 and self.failures[0] > now - 60:
                raise Denied()
            principal = next((p for p, u in policy.users.items()
                              if hmac.compare_digest(u.token_sha256, value_hash)), None)
            if not principal or (not self.fixture and len(value) < 40):
                self.failures.append(now)
                raise Denied()
            self.sessions = {k: v for k, v in self.sessions.items() if v.expires > now}
            if len(self.sessions) >= 128:
                raise Unavailable()
            sid = token_urlsafe(32)
            self.sessions[sid] = Session(principal, value_hash, now + policy.ttl_seconds)
            return sid

    def logout(self, sid):
        with self.lock:
            self.sessions.pop(sid, None)

    def session(self, sid):
        with self.lock:
            session = self.sessions.get(sid)
            if not session or session.expires <= self.clock():
                self.sessions.pop(sid, None)
                raise Denied()
            return session

    def authorize(self, sid):
        """Caller holds the session lock, including through any subsequent rank and read."""
        session = self.session(sid)
        engine, policy = self.state()
        user = policy.users.get(session.principal)
        if not user or not hmac.compare_digest(session.credential, user.token_sha256):
            self.logout(sid)
            raise Denied()
        editions = engine.record['editions']
        allowed = frozenset(k for k, v in user.editions.items() if editions.get(k) == v)
        signature = digest([engine.record['identity'], policy.backend, policy.neural_threads,
                            policy.comparisons, policy.origin,
                            user.model_dump(), policy.generation])
        if session.version != signature:
            changed = bool(session.version)
            session.history.clear()
            session.feedback.clear()
            session.selected = ()
            session.version = signature
            session.secret = token_urlsafe(32)
            if changed:
                session.csrf = token_urlsafe(32)
                raise Denied()
        if not allowed:
            raise Denied()
        return Access(engine, session, policy, allowed, signature)

    def recheck(self, sid, access):
        current = self.authorize(sid)
        if current.fingerprint != access.fingerprint or current.session is not access.session:
            raise Denied()
        return current

    def search(self, sid, access, question, references, *, replace=False):
        access = self.recheck(sid, access)
        session, engine = access.session, access.engine
        picker = access.picker()
        if not set(references) <= picker.keys():
            raise Denied()
        selected = tuple(picker[r] for r in references)
        query = Query(question=question, selected=selected, reset=replace)
        if not access.policy.comparisons:
            from rag_lab.copilot.scope import resolve, permitted_registry
            req = resolve(query, permitted_registry(engine.registry, access.allowed), previous=session.selected)
            if req.comparison or len(req.paper_ids) != 1:
                raise Denied()
            # A single-paper release must never use the global premise guard.
            query = Query(question=query.question, selected=req.paper_ids, reset=True)
        if access.policy.backend in ('bm25', 'bm25-windows', 'terms'):
            result = engine.search(query, allowed=access.allowed, previous=session.selected)
        else:
            with self._queue.slot(access.policy.queue_wait_ms) as waited:
                if access.policy.neural_threads is None:
                    self.recheck(sid, access)
                    result = engine.search(query, allowed=access.allowed, previous=session.selected)
                else:
                    result = self._ranking.submit(self._rank, sid, access, query, session.selected).result()
                result.trace['queue_ms'] = waited
        self.recheck(sid, access)
        turn = Turn(token_urlsafe(16), question, result)
        if not result.request.unresolved_scope:
            session.selected = result.request.paper_ids
        session.history.appendleft(turn)
        session.feedback = {t.trace_id: session.feedback[t.trace_id] for t in session.history
                            if t.trace_id in session.feedback}
        return turn

    def can_quote(self, access, turn):
        result = turn.result
        grants = access.policy.users[access.session.principal].cloud_editions
        return bool(self.answers and access.policy.generation and not self.fixture and result.passages
                    and not result.request.unresolved_scope and not result.missing
                    and all(grants.get(p.paper_id) == p.edition for p in result.passages))

    def request_quotes(self, sid, access, trace):
        """Explicit opt-in after local search. Consume this turn even if a provider fails."""
        with access.session.lock:
            current = self.recheck(sid, access)
            turn = current.turn(trace)
            if not self.can_quote(current, turn):
                raise Denied()
            if turn.requested_answer:
                return turn
            history = current.session.history
            index = history.index(turn)
            history[index] = turn = replace_turn(turn, requested_answer=True)
            attempt = opaque(current.session.secret, 'quote/' + trace)
            try:
                answer = self.answers.answer(turn.result, attempt=attempt,
                                             authorize=lambda: self.recheck(sid, current))
            except Exception:
                # Local evidence remains readable through an outage or blocked ledger.
                answer = None
            self.recheck(sid, current)
            history[index] = turn = replace_turn(turn, answer=answer)
            return turn
