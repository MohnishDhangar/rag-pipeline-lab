"""Single-attempt Gemini dispatch. No automatic retry loop or default sender."""
from __future__ import annotations

import json
import sqlite3
from threading import Event, Thread
import time

from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.m5 import cloud_environment

from .admission import Authority, Blocked
from .contracts import Approval, preflight, quote
from .receipts import Receipt, classify


class StandardCloud:
    """Operator-only ADC transport. No public application or CLI creates this object."""
    mode = 'approved'

    def __init__(self, authority: Authority, *, permits):
        if not isinstance(authority, Authority) or authority.policy.mode != self.mode:
            raise Blocked('An approved authority is required')
        self.authority = authority
        self.project, self.permits = authority.policy.project, permits

    def count(self, call):
        call.check(self.authority.policy)
        capacity = self.authority.policy.capacity(call.phase)
        model, revision = capacity.model, capacity.revision
        self.authority.check_window(call.phase)
        if self.permits('count', model, revision, call.body_sha256) is not True:
            raise Blocked('No token-count authorization')
        from rag_lab.llms.cloud import cloud_session
        env = cloud_environment(self.project, model, revision)
        endpoint = env['endpoint'].removesuffix(':generateContent') + ':countTokens'
        body = json.loads(call.body)
        prompt = {k: body[k] for k in ('contents', 'systemInstruction')}
        with cloud_session(self.project) as session:
            self.authority.check_window(call.phase)
            response = session.post(endpoint, json=prompt, timeout=(5, 15), allow_redirects=False)
            if response.status_code != 200:
                raise Blocked('Token count unavailable')
            self.authority.check_window(call.phase)
            return dict(model=model, revision=revision, mode=self.mode, sha256=call.body_sha256,
                        tokens=response.json()['totalTokens'])

    def send(self, env, call, timeout):
        call.check(self.authority.policy)
        self.authority.check_window(call.phase, in_flight=call.identity)
        if (env['project'] != self.project or digest(env) != call.environment
                or self.permits(call.phase, env['model'], env['expected_revision'], call.identity) is not True):
            raise Blocked('No permission for this exact call')
        from rag_lab.llms.cloud import cloud_session
        with cloud_session(self.project) as session:
            self.authority.check_window(call.phase, in_flight=call.identity)
            return session.post(env['endpoint'], data=call.body, headers=env['headers'],
                                timeout=(min(timeout, 10), timeout), allow_redirects=False)


class Dispatcher:
    def __init__(self, authority: Authority, transport, *, monotonic=time.monotonic, archive=None):
        self.authority = authority
        self.policy = authority.policy
        self.monotonic = monotonic
        self.transport = transport
        self.archive = archive
        if (transport.mode != self.policy.mode
                or (self.policy.mode == 'approved' and
                    (type(transport) is not StandardCloud or transport.authority is not authority))):
            raise Blocked('Transport and authorization differ')

    def send(self, call, *, authorize, timeout=120):
        """Admission always runs in the caller. A worker cannot spend after queue cancellation."""
        if not 0 < timeout <= 120:
            raise Blocked('Invalid deadline')
        if call.phase == 'interactive':
            timeout = min(timeout, 30)
        deadline = self.monotonic() + timeout
        capacity = self.policy.capacity(call.phase)
        env = cloud_environment(self.policy.project, capacity.model, capacity.revision)
        self.authority.start(call, lambda: self.monotonic() < deadline and authorize() is True)
        ready, result = Event(), []

        def deliver():
            try:
                self.authority.check_window(call.phase, in_flight=call.identity)
                remaining = deadline - self.monotonic()
                if remaining <= 0 or not self.policy.valid_at(self.authority.clock()) or authorize() is not True:
                    raise Blocked('Dispatch permission or deadline changed')
                response = self.transport.send(env, call, remaining)
                receipt = classify(response, call, self.policy, self.authority.clock())
                if self.archive and call.phase != 'interactive' and receipt.response_sha256:
                    # A private, write-once archive is separate from redacted operational metrics.
                    self.archive(call, response.content, receipt.response_sha256)
            except Exception:
                receipt = Receipt('uncertain', 'transport_or_receipt')
            result.append(receipt)
            ready.set()

        if call.phase == 'interactive':
            Thread(target=deliver, name='copilot-oneshot', daemon=True).start()
            ready.wait(max(0., deadline - self.monotonic()))
        else:
            deliver()
        if not ready.is_set() or self.monotonic() > deadline:
            outcome = Receipt('uncertain', 'deadline')
        else:
            outcome, = result
        return self.authority.finish(call, outcome)

    def generate_once(self, body, *, principal, attempt, authorize, timeout=30):
        """Bound the entire operation, including token counting and ledger waits."""
        if not 0 < timeout <= 30 or 'interactive' not in self.policy.phases:
            return None
        deadline = self.monotonic() + timeout
        ready, result = Event(), []

        def permitted():
            return self.monotonic() < deadline and authorize() is True and self.monotonic() < deadline

        def run():
            try:
                result.append(self._interactive(body, principal, attempt, permitted, deadline))
            except Exception:
                # A permission, ledger or transport failure yields only local search.
                result.append(None)
            finally:
                ready.set()

        Thread(target=run, name='copilot-interactive', daemon=True).start()
        if ready.wait(max(0., deadline - self.monotonic())) and self.monotonic() < deadline:
            return result[0]
        return None

    def _interactive(self, body, principal, attempt, authorize, deadline):
        queued = False
        try:
            self.authority.check_window('interactive')
            if authorize() is not True:
                return None
            counter = self.transport if self.policy.mode == 'approved' else self.transport.count
            call = preflight(self.policy, 'interactive', attempt, body, principal=principal,
                             authorization=self.policy.authorization_sha256, counter=counter)
            if authorize() is not True:
                return None
            manifest = quote(self.policy, [call])
            approval = Approval(digest(manifest), self.policy.interactive_approval,
                                self.policy.allowance_expires_at, self.policy.mode)
            self.authority.enqueue([call], approval)
            queued = True
            receipt = self.send(call, authorize=authorize, timeout=deadline - self.monotonic())
            if receipt.state == 'received' and authorize() is True:
                return receipt.text
        except Exception:
            if queued:
                try:
                    self.authority.cancel(call)
                except (Blocked, sqlite3.Error, ValueError, OSError):
                    pass
        return None
