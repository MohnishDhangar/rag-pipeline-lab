from concurrent.futures import ThreadPoolExecutor
import sqlite3
import subprocess
import sys
from threading import Barrier

import pytest

from rag_lab.evaluation.experiment import digest
from rag_lab.evaluation.project_budget import ProjectBudget


def _ledger(path):
    return ProjectBudget.initialize(path, 'example', ceiling=100, activities={'judge': 70, 'storage': 30},
                                    carried_settled=10, carried_reserved=20, reconciliation=digest('billing'))


def test_shared_ceiling_is_atomic_across_activities(tmp_path):
    ledger = _ledger(tmp_path / 'ledger.sqlite')
    first, second = digest('judge'), digest('storage')
    judge = ledger.register_workload('judge', {first: 60}, approval=digest('judge approval'))
    storage = ledger.register_workload('storage', {second: 20}, approval=digest('storage approval'))
    gate = Barrier(2)

    def run(workload, request):
        worker = ProjectBudget(ledger.path, 'example')
        gate.wait(timeout=5)
        try:
            return worker.reserve(workload, request)
        except ValueError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=2) as workers:
        outcomes = [workers.submit(run, workload, request)
                    for workload, request in [(judge, first), (storage, second)]]
        values = [outcome.result(timeout=10) for outcome in outcomes]
    assert sum(type(value) is int for value in values) == 1
    assert any('would exceed' in str(value) for value in values)
    assert ledger.totals()['reserved'] in (40, 80)


def test_interrupted_reservation_is_retained_and_reconciled_once(tmp_path):
    ledger = _ledger(tmp_path / 'ledger.sqlite')
    request = digest('one')
    workload = ledger.register_workload('judge', {request: 50}, approval=digest('approval'))
    child = subprocess.run(
        [sys.executable, '-c',
         'import os, sys; from rag_lab.evaluation.project_budget import ProjectBudget; '
         'ProjectBudget(sys.argv[1], "example").reserve(*sys.argv[2:]); os._exit(17)',
         str(ledger.path), workload, request], check=False, timeout=10)
    assert child.returncode == 17
    assert ledger.totals()['reserved'] == 70
    with pytest.raises(ValueError, match='already reserved'):
        ledger.reserve(workload, request)
    with pytest.raises(ValueError, match='outside'):
        ledger.reserve(workload, digest('unapproved retry'))
    evidence = digest('confirmed charge')
    ledger.reconcile(request, 15, evidence=evidence)
    ledger.reconcile(request, 15, evidence=evidence)
    with pytest.raises(ValueError, match='different billing evidence'):
        ledger.reconcile(request, 0, evidence=digest('conflicting record'))
    assert ledger.totals() == {'reserved': 20, 'settled': 25, 'ceiling': 100, 'halted': False}


def test_missing_ledger_and_unknown_carryover_fail_closed(tmp_path):
    path = tmp_path / 'ledger.sqlite'
    with pytest.raises(sqlite3.OperationalError):
        ProjectBudget(path, 'example').totals()
    assert not path.exists()
    with pytest.raises(ValueError, match='micro-USD'):
        ProjectBudget.initialize(path, 'example', ceiling=100, activities={'judge': 60},
                                 carried_settled=0, carried_reserved=None, reconciliation=digest('unknown'))
    assert not path.exists()
    ledger = _ledger(path)
    with pytest.raises(FileExistsError):
        _ledger(path)
    with pytest.raises(ValueError, match='does not belong'):
        ProjectBudget(ledger.path, 'other').totals()


def test_activity_cap_and_overrun(tmp_path):
    ledger = ProjectBudget.initialize(tmp_path / 'ledger.sqlite', 'example', ceiling=100,
                                      activities={'judge': 60}, carried_settled=0, carried_reserved=0,
                                      reconciliation=digest('billing'))
    r1, r2, r3 = (digest(i) for i in range(3))
    w1 = ledger.register_workload('judge', {r1: 40}, approval=digest('approval 1'))
    w2 = ledger.register_workload('judge', {r2: 30}, approval=digest('approval 2'))
    w3 = ledger.register_workload('judge', {r3: 10}, approval=digest('approval 3'))
    ledger.reserve(w1, r1)
    with pytest.raises(ValueError, match='activity budget'):
        ledger.reserve(w2, r2)
    ledger.reconcile(r1, 41, evidence=digest('gross billing record'))
    assert ledger.totals()['settled'] == 41
    with pytest.raises(ValueError, match='halted'):
        ledger.reserve(w3, r3)
