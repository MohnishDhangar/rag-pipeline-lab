"""One durable admission authority, sharing the project's existing budget transaction."""
from __future__ import annotations

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import replace
import json
import math
import random
import sqlite3
import time

from rag_lab.evaluation.experiment import digest, require_sha256
from rag_lab.evaluation.project_budget import ProjectBudget

from .contracts import ACTIVITY, Approval, FrozenCall, Policy, quote
from .receipts import Receipt

# Never run DDL implicitly on an existing ledger. An operator must enroll each
# activity through ProjectBudget and explicitly install this extension once.
SCHEMA = (
    """CREATE TABLE cp_policy_v1 (
        id INTEGER PRIMARY KEY CHECK (id=1), identity TEXT NOT NULL, enabled INTEGER NOT NULL,
        last_time REAL NOT NULL)""",
    """CREATE TABLE cp_models_v1 (
        model TEXT PRIMARY KEY, interval REAL NOT NULL, earliest REAL NOT NULL DEFAULT 0,
        streak INTEGER NOT NULL DEFAULT 0, successes INTEGER NOT NULL DEFAULT 0,
        review INTEGER NOT NULL DEFAULT 0, quota TEXT, metric TEXT)""",
    """CREATE TABLE cp_jobs_v1 (
        seq INTEGER PRIMARY KEY, attempt TEXT UNIQUE NOT NULL, request TEXT UNIQUE NOT NULL
        REFERENCES attempts(request), phase TEXT NOT NULL, model TEXT REFERENCES cp_models_v1(model),
        principal TEXT NOT NULL, submitted REAL NOT NULL, expires REAL NOT NULL,
        state TEXT NOT NULL, adjusted INTEGER NOT NULL, started REAL, finished REAL, receipt TEXT,
        response_id TEXT UNIQUE, last_review TEXT)""",
    'CREATE INDEX cp_waiting_v1 ON cp_jobs_v1(model,state,seq)',
    'CREATE INDEX cp_time_v1 ON cp_jobs_v1(model,started)',
    """CREATE TABLE cp_reviews_v1 (
        seq INTEGER PRIMARY KEY, at REAL NOT NULL, model TEXT, action TEXT, evidence TEXT NOT NULL)""",
)


class Blocked(RuntimeError):
    """No dispatch authorized. The caller can immediately return local evidence."""


class Authority:
    def __init__(self, ledger: ProjectBudget, policy: Policy, *, clock=time.time, jitter=random.random):
        if ledger.project != policy.project:
            raise ValueError('Project mismatch')
        self.ledger, self.policy = ledger, policy
        self.clock, self.jitter = clock, jitter

    def install(self):
        now = self.clock()
        if not self.policy.valid_at(now):
            raise Blocked('Stale billing verification or expired allowance')
        with self.ledger._transaction(write=True) as (db, budget):
            allocations = dict(db.execute('SELECT name,ceiling FROM activities'))
            if budget[-1] or not all(allocations.get(ACTIVITY[p]) for p in self.policy.phases):
                raise Blocked('Activity is not funded')
            for statement in SCHEMA:
                db.execute(statement)
            db.execute('INSERT INTO cp_policy_v1 VALUES(1,?,1,?)', (self.policy.identity, now))
            db.executemany('INSERT INTO cp_models_v1(model,interval) VALUES(?,?)',
                           [(item.model, item.interval) for item in self.policy.models])

    @contextmanager
    def _tx(self, *, admit=False, write=True):
        with self.ledger._transaction(write=write) as (db, budget):
            db.row_factory = sqlite3.Row
            row = db.execute('SELECT * FROM cp_policy_v1 WHERE id=1').fetchone()
            now = self.clock()
            if not row or row['identity'] != self.policy.identity:
                raise Blocked('Stale or unknown authority')
            if admit and (budget[-1] or not row['enabled'] or now < row['last_time']
                          or not self.policy.valid_at(now)):
                raise Blocked('Suspended, stale verification or expired allowance')
            if write:
                db.execute('UPDATE cp_policy_v1 SET last_time=max(last_time,?)', (now,))
            yield db, budget, now

    def disable(self, evidence):
        """Stop new admissions everywhere. Continue recording in-flight receipts."""
        with self._tx() as (db, _, now):
            db.execute('UPDATE cp_policy_v1 SET enabled=0')
            db.execute("UPDATE cp_jobs_v1 SET state='cancelled' WHERE state='queued'")
            db.execute("INSERT INTO cp_reviews_v1(at,action,evidence) VALUES(?,'disable',?)",
                       (now, require_sha256(evidence)))

    def renew(self, policy, evidence):
        """Explicit rotation only. Invalidate old workers and retain prior liabilities and pacing."""
        require_sha256(evidence)
        if policy.project != self.policy.project or policy.mode != self.policy.mode or policy == self.policy:
            raise ValueError('Expected a new approval on this project and operating mode')
        with self._tx() as (db, budget, now):
            if (budget[-1] or not policy.valid_at(now) or
                    db.execute("SELECT 1 FROM cp_jobs_v1 WHERE state='in_flight'").fetchone()):
                raise Blocked('Cannot rotate while halted, expired or dispatching')
            db.execute("UPDATE cp_jobs_v1 SET state='cancelled' WHERE state='queued'")
            for model in policy.models:
                db.execute("""INSERT INTO cp_models_v1(model,interval) VALUES(?,?)
                    ON CONFLICT(model) DO UPDATE SET interval=max(interval,excluded.interval)""",
                           (model.model, model.interval))
                db.execute("""UPDATE cp_models_v1 SET earliest=max(earliest, coalesce(
                    (SELECT max(started) FROM cp_jobs_v1 WHERE model=?),0)+interval) WHERE model=?""",
                           (model.model, model.model))
            shared = db.execute("SELECT metric FROM cp_models_v1 WHERE quota='shared'").fetchone()
            if shared:
                db.execute("UPDATE cp_models_v1 SET quota='shared',metric=?,review=1", (shared[0],))
            db.execute('UPDATE cp_policy_v1 SET identity=?,enabled=1', (policy.identity,))
            db.execute("INSERT INTO cp_reviews_v1(at,action,evidence) VALUES(?,'renew',?)", (now, evidence))
        return Authority(self.ledger, policy, clock=self.clock, jitter=self.jitter)

    def enqueue(self, calls, approval: Approval):
        """Bind an exact quote. A queue record alone has no spending authority."""
        calls = tuple(calls)
        manifest = quote(self.policy, calls)
        phase, model = calls[0].phase, self.policy.capacity(calls[0].phase)
        if (not isinstance(approval, Approval) or approval.mode != self.policy.mode
                or approval.quote_sha256 != digest(manifest) or not math.isfinite(approval.expires)
                or (phase == 'interactive' and (len(calls) != 1
                    or approval.evidence_sha256 != self.policy.interactive_approval))):
            raise Blocked('Missing or mismatched approval')
        require_sha256(approval.evidence_sha256)
        with self._tx(admit=True) as (db, _, now):
            if approval.expires <= now:
                raise Blocked('Expired quote')
            activity = ACTIVITY[phase]
            allocated = db.execute('SELECT ceiling FROM activities WHERE name=?', (activity,)).fetchone()
            if (not allocated or manifest['gross_micro_usd'] > allocated[0]
                    or any(c.ceiling > self.policy.per_request or c.adjusted > model.adjusted_per_minute
                           for c in calls)):
                raise Blocked('Request exceeds available allowance')
            workload = approval.quote_sha256
            db.execute('INSERT INTO workloads VALUES(?,?,?)', (workload, activity, approval.evidence_sha256))
            for call in calls:
                db.execute('INSERT INTO attempts(request,workload,ceiling) VALUES(?,?,?)',
                           (call.identity, workload, call.ceiling))
                expires = min(approval.expires, now + 30) if phase == 'interactive' else approval.expires
                db.execute("""INSERT INTO cp_jobs_v1(attempt,request,phase,model,principal,submitted,
                           expires,state,adjusted) VALUES(?,?,?,?,?,?,?,'queued',?)""",
                           (call.attempt, call.identity, phase, model.model, call.principal_hash,
                            now, expires, call.adjusted))
        return workload

    def cancel(self, call):
        with self._tx() as (db, _, _):
            return bool(db.execute("UPDATE cp_jobs_v1 SET state='cancelled' WHERE request=? AND state='queued'",
                                   (call.identity,)).rowcount)

    def check_window(self, phase, *, in_flight=None):
        """Recheck suspension before counting or sending. This never grants admission."""
        model = self.policy.capacity(phase).model
        with self._tx(admit=True, write=False) as (db, _, now):
            row = db.execute('SELECT * FROM cp_models_v1 WHERE model=?', (model,)).fetchone()
            if not row or row['quota'] or row['review']:
                raise Blocked('Model suspended')
            if in_flight is not None:
                job = db.execute("""SELECT expires FROM cp_jobs_v1
                    WHERE request=? AND model=? AND phase=? AND state='in_flight'""",
                    (in_flight, model, phase)).fetchone()
                if not job or now >= job['expires']:
                    raise Blocked('Intent missing or expired')
            elif row['earliest'] > now or db.execute("""SELECT 1 FROM cp_jobs_v1 j
                    JOIN attempts a ON a.request=j.request WHERE j.model=? AND
                    (j.state='in_flight' OR (j.state='uncertain' AND a.settled IS NULL))""", (model,)).fetchone():
                raise Blocked('Model unavailable')

    def _limits(self, db, call, capacity, now):
        phase, model = call.phase, capacity.model
        posts = db.execute('SELECT count(*) FROM cp_jobs_v1 WHERE phase=? AND started IS NOT NULL',
                           (phase,)).fetchone()[0]
        if posts >= self.policy.posts(phase):
            raise Blocked('POST limit reached')
        previous = db.execute("""SELECT coalesce(sum(adjusted),0) FROM cp_jobs_v1
                               WHERE model=? AND started>?""", (model, now - 60)).fetchone()[0]
        if previous + call.adjusted > capacity.adjusted_per_minute:
            raise Blocked('Rolling capacity exhausted')
        for column, target, limit in (
            ('principal=?', call.principal_hash, self.policy.per_user),
            ('started>=?', (now // 86400) * 86400, self.policy.per_day),
        ):
            amount = db.execute(f"""SELECT coalesce(sum(coalesce(a.settled,a.ceiling)),0)
                FROM cp_jobs_v1 j JOIN attempts a ON j.request=a.request
                WHERE started IS NOT NULL AND {column}""", (target,)).fetchone()[0]
            if amount + call.ceiling > limit:
                raise Blocked('User or UTC daily allowance exhausted')

    def start(self, call: FrozenCall, authorize):
        """Commit reservation and dispatch intent together, before any transport I/O."""
        call.check(self.policy)
        capacity = self.policy.capacity(call.phase)
        with self._tx(admit=True) as (db, budget, now):
            db.execute("UPDATE cp_jobs_v1 SET state='cancelled' WHERE state='queued' AND expires<=?", (now,))
            job = db.execute("""SELECT j.*,a.workload FROM cp_jobs_v1 j JOIN attempts a ON j.request=a.request
                              WHERE j.request=?""", (call.identity,)).fetchone()
            if not job or job['state'] != 'queued' or job['model'] != capacity.model:
                raise Blocked('Unavailable, expired or already attempted')
            model = db.execute('SELECT * FROM cp_models_v1 WHERE model=?', (capacity.model,)).fetchone()
            if model['quota'] or model['review'] or model['earliest'] > now:
                raise Blocked('Model suspended or cooling down')
            if db.execute("""SELECT 1 FROM cp_jobs_v1 j JOIN attempts a ON a.request=j.request
                WHERE j.model=? AND (j.state='in_flight' OR (j.state='uncertain' AND a.settled IS NULL))""",
                          (capacity.model,)).fetchone():
                raise Blocked('Model busy or unresolved dispatch')
            first = db.execute("""SELECT request FROM cp_jobs_v1 WHERE model=? AND state='queued'
                ORDER BY (phase='interactive') DESC,seq LIMIT 1""", (capacity.model,)).fetchone()
            if first[0] != call.identity:
                raise Blocked('Another request has priority')
            self._limits(db, call, capacity, now)
            if authorize() is not True:
                raise Blocked('Permission changed')
            started = self.clock()
            if (started < now or started >= job['expires'] or not self.policy.valid_at(started)
                    or (started // 86400 != now // 86400)):
                raise Blocked('Recheck the admission window')
            self.ledger._reserve(db, budget, job['workload'], call.identity, activity_required=ACTIVITY[call.phase],
                                 expected_ceiling=call.ceiling)
            db.execute("UPDATE cp_jobs_v1 SET state='in_flight',started=? WHERE request=?",
                       (started, call.identity))
            db.execute('UPDATE cp_models_v1 SET earliest=? WHERE model=?',
                       (started + model['interval'], capacity.model))
            db.execute('UPDATE cp_policy_v1 SET last_time=?', (started,))
            return started

    def finish(self, call: FrozenCall, receipt: Receipt):
        """Persist sanitized operational data. Financial settlement is always separate."""
        capacity = self.policy.capacity(call.phase)
        model = capacity.model
        if receipt.state not in ('received', 'truncated', 'rejected', 'uncertain'):
            raise ValueError('Invalid attempt outcome')
        with self._tx() as (db, _, now):
            job = db.execute("SELECT * FROM cp_jobs_v1 WHERE request=? AND state='in_flight'",
                             (call.identity,)).fetchone()
            if not job:
                raise Blocked('No open dispatch intent')
            if receipt.response_id_sha256 and db.execute('SELECT 1 FROM cp_jobs_v1 WHERE response_id=?',
                                                         (receipt.response_id_sha256,)).fetchone():
                receipt = Receipt('uncertain', 'duplicate_response_id')
            receipt = replace(receipt, request=call.identity)
            db.execute("""UPDATE cp_jobs_v1 SET state=?,finished=?,receipt=?,response_id=?,
                          adjusted=coalesce(?,adjusted) WHERE request=?""",
                       (receipt.state, now, json.dumps(receipt.sanitized()), receipt.response_id_sha256,
                        receipt.adjusted, call.identity))
            rate = db.execute('SELECT * FROM cp_models_v1 WHERE model=?', (model,)).fetchone()
            if receipt.reason == 'quota':
                db.execute("""UPDATE cp_models_v1 SET quota=?,metric=?,review=1,successes=0,
                              earliest=max(earliest,?) WHERE model=? OR ?='shared'""",
                           (receipt.quota_scope, receipt.quota_digest, now + receipt.retry_seconds,
                            model, receipt.quota_scope))
            elif receipt.status == 429:
                streak = rate['streak'] + 1
                interval = rate['interval'] * 2
                delay = min(60., 5 * 2 ** min(streak - 1, 4) + max(0., min(1., self.jitter())))
                delay = max(delay, receipt.retry_seconds, 300 if streak >= 3 else 0)
                db.execute("""UPDATE cp_models_v1 SET interval=?,earliest=max(earliest,?),review=1,
                           streak=?,successes=0 WHERE model=?""",
                           (interval, max(job['started'] + interval, now + delay), streak, model))
            elif receipt.state in ('received', 'truncated'):
                successes = rate['successes'] + 1
                interval = rate['interval']
                if successes >= 3:
                    interval = max(capacity.interval, interval * .9)
                    successes = 0
                db.execute('UPDATE cp_models_v1 SET interval=?,successes=?,streak=0 WHERE model=?',
                           (interval, successes, model))
            else:
                db.execute('UPDATE cp_models_v1 SET review=1,successes=0 WHERE model=?', (model,))
            return receipt

    def interrupt(self, call, evidence):
        """Operator recovery only, after confirming a worker died. Never requeue this call."""
        require_sha256(evidence)
        self.finish(call, Receipt('uncertain', 'interrupted'))
        with self._tx() as (db, _, now):
            db.execute('UPDATE cp_jobs_v1 SET last_review=? WHERE request=?', (evidence, call.identity))
            db.execute("INSERT INTO cp_reviews_v1(at,model,action,evidence) VALUES(?,?,'interrupt',?)",
                       (now, self.policy.capacity(call.phase).model, evidence))

    def review(self, model, *, evidence, quota_change=None):
        """Review permits future, previously unsent jobs. Cooldowns are never shortened."""
        require_sha256(evidence)
        with self._tx() as (db, _, now):
            row = db.execute('SELECT * FROM cp_models_v1 WHERE model=?', (model,)).fetchone()
            if not row or not row['review']:
                raise Blocked('No suspended model')
            if row['quota']:
                require_sha256(quota_change)
            if db.execute("""SELECT 1 FROM cp_jobs_v1 j JOIN attempts a ON j.request=a.request
                  WHERE model=? AND state='uncertain' AND a.settled IS NULL""", (model,)).fetchone():
                raise Blocked('Reconcile ambiguous attempts before review')
            db.execute('UPDATE cp_models_v1 SET review=0,quota=NULL,metric=NULL WHERE model=?', (model,))
            db.execute('INSERT INTO cp_reviews_v1(at,model,action,evidence) VALUES(?,?,?,?)',
                       (now, model, 'review', evidence))
            if row['quota']:
                db.execute('INSERT INTO cp_reviews_v1(at,model,action,evidence) VALUES(?,?,?,?)',
                           (now, model, 'verified_reset_or_change', quota_change))

    def status(self, call):
        with self._tx(write=False) as (db, _, now):
            job = db.execute("""SELECT state,started,finished,expires,receipt,settled,reserved,ceiling
                FROM cp_jobs_v1 j JOIN attempts a ON j.request=a.request WHERE j.request=?""",
                             (call.identity,)).fetchone()
            if not job:
                raise Blocked('Unknown request')
            state = job['state']
            if state == 'queued' and now >= job['expires']:
                state = 'cancelled'
            return dict(state=state, reconciled=job['settled'] is not None, settled=job['settled'],
                        reserved=job['ceiling'] if job['reserved'] and job['settled'] is None else 0,
                        receipt=json.loads(job['receipt']) if job['receipt'] else None)

    def metrics(self):
        with self._tx(write=False) as (db, _, now):
            models = [dict(r) for r in db.execute('SELECT * FROM cp_models_v1 ORDER BY model')]
            grouped = defaultdict(list)
            for item in db.execute('SELECT * FROM cp_jobs_v1 j JOIN attempts a ON a.request=j.request'):
                grouped[(item['model'], item['phase'])].append(item)

        def summary(model, phase, rows):
            started = [r for r in rows if r['started'] is not None]
            recent = [r for r in started if r['started'] > now - 60]
            waits = sorted(r['started'] - r['submitted'] for r in started)
            elapsed = sorted(r['finished'] - r['started'] for r in started if r['finished'] is not None)
            return dict(model=model, phase=phase, posts=len(started), posts_last_minute=len(recent),
                        queued=sum(r['state'] == 'queued' and r['expires'] > now for r in rows),
                        queue_p95_s=waits[math.ceil(len(waits)*.95)-1] if waits else None,
                        latency_p95_s=elapsed[math.ceil(len(elapsed)*.95)-1] if elapsed else None,
                        adjusted_last_minute=sum(r['adjusted'] for r in recent),
                        rate_limited=sum(json.loads(r['receipt'] or '{}').get('status') == 429 for r in rows),
                        missing=sum(r['state'] in ('truncated', 'rejected', 'uncertain', 'cancelled')
                                    or (r['state'] == 'queued' and r['expires'] <= now) for r in rows),
                        in_flight=sum(r['state'] == 'in_flight' for r in rows),
                        reserved=sum(r['ceiling'] for r in started if r['settled'] is None),
                        settled=sum(r['settled'] or 0 for r in started))
        return dict(models=models, activities=[summary(*k, v) for k, v in sorted(grouped.items())])
