"""Project-wide admission journal for future authorized Cloud workloads.

This module makes no network calls. Legacy benchmark estimates cannot admit work.
"""
from contextlib import contextmanager
from pathlib import Path
import sqlite3

from .experiment import digest, require_sha256
from .spend import _nonnegative_integer


PLANNED_LIMIT = 30_000_000  # micro-USD. Protected contingency is excluded.
_SCHEMA = """
CREATE TABLE budget (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    project TEXT NOT NULL,
    ceiling INTEGER NOT NULL,
    carried_settled INTEGER NOT NULL,
    carried_reserved INTEGER NOT NULL,
    reconciliation TEXT NOT NULL,
    halted INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE activities (
    name TEXT PRIMARY KEY,
    ceiling INTEGER NOT NULL
);
CREATE TABLE workloads (
    identity TEXT PRIMARY KEY,
    activity TEXT NOT NULL REFERENCES activities(name),
    approval TEXT NOT NULL
);
CREATE TABLE attempts (
    request TEXT PRIMARY KEY,
    workload TEXT NOT NULL REFERENCES workloads(identity),
    ceiling INTEGER NOT NULL,
    reserved INTEGER NOT NULL DEFAULT 0,
    settled INTEGER,
    evidence TEXT
);
PRAGMA user_version = 1;
"""


def _amount(value):
    if not _nonnegative_integer(value) or value > PLANNED_LIMIT:
        raise ValueError('Expected an integer amount in micro-USD within the planned ceiling')
    return value


class ProjectBudget:
    """Open an existing reconciled ledger. Use one canonical path for the project."""

    def __init__(self, path, project):
        self.path = Path(path).resolve()
        self.project = project

    @classmethod
    def initialize(cls, path, project, *, ceiling, activities, carried_settled,
                   carried_reserved, reconciliation):
        """Create once, using authoritative carryover amounts and their record digest."""
        activities = dict(activities)
        if not isinstance(project, str) or not project.strip():
            raise ValueError('A project identity is required')
        for amount in (ceiling, carried_settled, carried_reserved, *activities.values()):
            _amount(amount)
        require_sha256(reconciliation)
        if not activities or carried_settled + carried_reserved > ceiling:
            raise ValueError('Activities and a ceiling covering reconciled liabilities are required')
        if any(not isinstance(name, str) or not name.strip() for name in activities):
            raise ValueError('Activity names must be nonempty strings')
        if sum(activities.values()) > ceiling:
            raise ValueError('Activity allocations exceed the project ceiling')
        ledger = cls(path, project)
        # Exclusive creation prevents accidental reset. Interrupted initialization
        # leaves a file that fails closed on reopen until an operator investigates.
        ledger.path.touch(mode=0o600, exist_ok=False)
        with ledger._connect() as conn:
            conn.executescript('BEGIN IMMEDIATE;\n' + _SCHEMA)
            conn.execute('INSERT INTO budget VALUES (1, ?, ?, ?, ?, ?, 0)',
                         (project, ceiling, carried_settled, carried_reserved, reconciliation))
            conn.executemany('INSERT INTO activities VALUES (?, ?)', activities.items())
            conn.commit()
        return ledger

    @contextmanager
    def _connect(self):
        # mode=rw is essential: a missing ledger must never reset available funds.
        conn = sqlite3.connect(self.path.as_uri() + '?mode=rw', uri=True, timeout=5)
        try:
            conn.execute('PRAGMA foreign_keys = ON')
            conn.execute('PRAGMA synchronous = FULL')
            yield conn
        finally:
            conn.close()

    @contextmanager
    def _transaction(self, *, write=False):
        with self._connect() as conn, conn:
            conn.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            if conn.execute('PRAGMA user_version').fetchone() != (1,):
                raise ValueError('Missing or unsupported project budget schema')
            row = conn.execute('SELECT * FROM budget WHERE id = 1').fetchone()
            if row is None or row[1] != self.project:
                raise ValueError('Budget does not belong to this Cloud project')
            yield conn, row

    def register_workload(self, activity, limits, *, approval):
        """Bind an explicit approval to the frozen map of request IDs and upper bounds."""
        limits = dict(limits)
        require_sha256(approval)
        if not limits:
            raise ValueError('Cannot authorize an empty workload')
        for request, amount in limits.items():
            require_sha256(request)
            if not _amount(amount):
                raise ValueError('Each attempt needs a positive reservation')
        identity = digest({'project': self.project, 'activity': activity, 'limits': limits})
        with self._transaction(write=True) as (conn, _):
            activity_limit = conn.execute('SELECT ceiling FROM activities WHERE name = ?', (activity,)).fetchone()
            if activity_limit is None or sum(limits.values()) > activity_limit[0]:
                raise ValueError('Workload exceeds its activity allocation')
            conn.execute('INSERT INTO workloads VALUES (?, ?, ?)', (identity, activity, approval))
            conn.executemany('INSERT INTO attempts (request, workload, ceiling) VALUES (?, ?, ?)', (
                (request, identity, amount) for request, amount in limits.items()
            ))
        return identity

    def allocate_from_holdback(self, activity, amount, *, approval, expected_holdback, extend=False):
        """Allocate planning capacity while retaining outstanding request reserves."""
        require_sha256(approval)
        _amount(expected_holdback)
        if not isinstance(activity, str) or not activity or not _amount(amount):
            raise ValueError('A named activity and positive allocation are required')
        with self._transaction(write=True) as (conn, budget):
            _, _, ceiling, settled, holdback, prior, halted = budget
            if halted or holdback != expected_holdback or amount > holdback:
                raise ValueError('Project holdback changed or admission is halted')
            allocated, = conn.execute('SELECT coalesce(sum(ceiling), 0) FROM activities').fetchone()
            if allocated + amount > ceiling or settled + holdback + sum(self._totals(conn)) > ceiling:
                raise ValueError('Activity allocation exceeds the project ceiling')
            if extend:
                changed = conn.execute('UPDATE activities SET ceiling=ceiling+? WHERE name=?',
                                       (amount, activity)).rowcount
                if changed != 1:
                    raise ValueError('Cannot extend an activity that has no approved allocation')
            else:
                conn.execute('INSERT INTO activities VALUES (?, ?)', (activity, amount))
            conn.execute('UPDATE budget SET carried_reserved = ?, reconciliation = ? WHERE id = 1',
                         (holdback - amount, digest([prior, activity, amount, approval])))

    @staticmethod
    def _totals(conn, activity=None):
        sql = """SELECT COALESCE(SUM(a.settled), 0),
                        COALESCE(SUM(CASE WHEN a.settled IS NULL AND a.reserved = 1
                                          THEN a.ceiling ELSE 0 END), 0)
                 FROM attempts a JOIN workloads w ON a.workload = w.identity"""
        if activity is None:
            return conn.execute(sql).fetchone()
        return conn.execute(sql + ' WHERE w.activity = ?', (activity,)).fetchone()

    def reserve(self, workload, request):
        """Reserve exactly once before dispatch. A crash conservatively holds the funds."""
        with self._transaction(write=True) as (conn, budget):
            amount = self._reserve(conn, budget, workload, request)
        return amount

    def _reserve(self, conn, budget, workload, request, *, activity_required=None, expected_ceiling=None):
        """Reserve within the caller's write transaction, alongside any attempt state."""
        _, _, ceiling, carried_settled, carried_reserved, _, halted = budget
        row = conn.execute(
            """SELECT a.ceiling, a.reserved, w.activity, act.ceiling
               FROM attempts a JOIN workloads w ON a.workload = w.identity
               JOIN activities act ON w.activity = act.name
               WHERE a.request = ? AND a.workload = ?""", (request, workload)
        ).fetchone()
        if row is None:
            raise ValueError('Request is outside the approved workload')
        amount, reserved, activity, activity_ceiling = row
        if ((activity_required is not None and activity != activity_required)
                or (expected_ceiling is not None and amount != expected_ceiling)):
            raise ValueError('Approved activity or reservation differs from the request manifest')
        if reserved:
            raise ValueError('Request already reserved or reconciled')
        if halted:
            raise ValueError('Project admission is halted after a reservation overrun')
        if (sum(self._totals(conn)) + carried_settled + carried_reserved + amount > ceiling
                or sum(self._totals(conn, activity)) + amount > activity_ceiling):
            raise ValueError('Reservation would exceed the authorized project or activity budget')
        conn.execute('UPDATE attempts SET reserved = 1 WHERE request = ?', (request,))
        return amount

    def reconcile(self, request, settled, *, evidence):
        """Record a confirmed gross charge, or zero with affirmative billing evidence."""
        if not _nonnegative_integer(settled) or settled >= 2**63:
            raise ValueError('Expected a nonnegative integer settlement in micro-USD')
        require_sha256(evidence)
        with self._transaction(write=True) as (conn, _):
            row = conn.execute('SELECT ceiling, settled, evidence FROM attempts WHERE request = ? AND reserved = 1',
                               (request,)).fetchone()
            if row is None:
                raise ValueError('Request has no project reservation')
            ceiling, existing, prior_evidence = row
            if existing is not None:
                if (existing, prior_evidence) != (settled, evidence):
                    raise ValueError('Request already reconciled with different billing evidence')
                return
            conn.execute('UPDATE attempts SET settled = ?, evidence = ? WHERE request = ?',
                         (settled, evidence, request))
            if settled > ceiling:
                conn.execute('UPDATE budget SET halted = 1 WHERE id = 1')

    def totals(self):
        with self._transaction() as (conn, budget):
            _, _, ceiling, carried_settled, carried_reserved, _, halted = budget
            settled, reserved = self._totals(conn)
            return {'settled': settled + carried_settled, 'reserved': reserved + carried_reserved,
                    'ceiling': ceiling, 'halted': bool(halted)}
