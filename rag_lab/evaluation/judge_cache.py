"""Immutable validated judge results, separate from v1 judgment files."""
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sqlite3

from .experiment import digest, require_sha256


@dataclass(frozen=True)
class JudgeContract:
    generation_sha256: str
    evidence_view_sha256: str
    reference_version: str
    reference_sha256: str
    rubric: str
    prompt_sha256: str
    output_schema_sha256: str
    provider: str
    model: str
    model_revision: str | None
    tier: str
    location: str
    reasoning_sha256: str
    request_sha256: str  # Material decoding, endpoint, and request parameters.

    def __post_init__(self):
        if any(not isinstance(value, str) or not value.strip()
               for key, value in asdict(self).items() if key != 'model_revision'):
            raise ValueError('Incomplete judge contract')
        for key, value in asdict(self).items():
            if key.endswith('_sha256'):
                require_sha256(value)
        if self.model_revision is not None and (
                not isinstance(self.model_revision, str) or not self.model_revision.strip()):
            raise ValueError('Expected an observed model revision or None')

    @property
    def key(self):
        return digest({'identity_schema': 'judge-contract-v1', **asdict(self)})


class JudgeCache:
    """Archive schema-validated provider results in a private SQLite file."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._transaction() as conn:
            conn.execute('''CREATE TABLE IF NOT EXISTS validated_judgments_v1
                            (key TEXT PRIMARY KEY, record TEXT NOT NULL)''')

    @contextmanager
    def _transaction(self):
        os.close(os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600))
        with closing(sqlite3.connect(self.path)) as conn, conn:
            conn.execute('PRAGMA synchronous = FULL')
            yield conn

    def get(self, contract):
        if contract.model_revision is None:
            return None
        return self.read_archive(contract.key)

    def read_archive(self, key):
        """Read a known result identity for reporting, including alias-only records."""
        require_sha256(key)
        with self._transaction() as conn:
            row = conn.execute('SELECT record FROM validated_judgments_v1 WHERE key = ?',
                               (key,)).fetchone()
        return json.loads(row[0]) if row else None

    def archive(self, contract, *, response_model, response, scores, usage, request_id, observed_revision):
        if contract.model_revision != observed_revision:
            raise ValueError('Provider model revision differs from the judge contract')
        if digest(response_model.model_json_schema()) != contract.output_schema_sha256:
            raise ValueError('Validator schema differs from the judge contract')
        if not isinstance(request_id, str) or not request_id.strip():
            raise ValueError('A durable request identity is required')
        if not all(isinstance(value, dict) for value in (response, scores, usage)):
            raise ValueError('Response, derived scores and provider usage must be objects')
        response_model.model_validate(response, strict=True)
        record = json.dumps({'contract': asdict(contract), 'request_id': request_id, 'response': response,
                             'scores': scores, 'usage': usage}, sort_keys=True, ensure_ascii=False, allow_nan=False)
        # Keep alias-only results for audit by request. They are never cache hits.
        key = contract.key if observed_revision is not None else digest([contract.key, request_id])
        with self._transaction() as conn:
            conn.execute('INSERT INTO validated_judgments_v1 VALUES (?, ?) ON CONFLICT(key) DO NOTHING',
                         (key, record))
            existing, = conn.execute('SELECT record FROM validated_judgments_v1 WHERE key = ?', (key,)).fetchone()
            if existing != record:
                raise ValueError('Conflicting validated result already exists for this judge identity')
        return key
