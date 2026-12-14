"""Local experimental search choices. None of these entry points loads a key."""
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, get_args

from rag_lab.copilot import SearchBackend, WINDOW_BACKENDS
from rag_lab.evaluation.experiment import require_sha256

LocalBackend = Literal[SearchBackend, 'terms', 'compact']
LOCAL_BACKENDS = get_args(LocalBackend)
RECORD_BACKENDS = (*LOCAL_BACKENDS, 'personal')
RECORD_WINDOWS = (*WINDOW_BACKENDS, 'terms', 'compact', 'personal')


@dataclass(frozen=True)
class IndexOptions:
    directory: Path
    identity: str
    model: Path

    def __post_init__(self):
        require_sha256(self.identity)


def index_options(backend, directory, identity, model):
    if backend == 'compact':
        if not directory or not identity or not model:
            raise ValueError('Compact search needs --vector-index, --index-id and --model-dir.')
        return IndexOptions(directory, identity, model)
    if directory or identity or model:
        raise ValueError('These index options are only used for compact search.')
    return None


def open_local(root, backend, expected, options=None):
    if backend not in LOCAL_BACKENDS:
        raise ValueError('Choose a local search mode.')
    if backend == 'compact':
        from rag_lab.copilot.portable import open_cpu
        if not isinstance(options, IndexOptions) or not expected:
            raise ValueError('Compact search requires an active version and pinned vector index.')
        return open_cpu(root, expected, options.directory, options.identity, options.model)
    if options is not None:
        raise ValueError('Unexpected vector options.')
    if backend == 'terms':
        from rag_lab.copilot.compact import CompactSearch
        return CompactSearch(root, expected=expected)
    from rag_lab.copilot.search import Search
    return Search(root, backend, expected=expected)
