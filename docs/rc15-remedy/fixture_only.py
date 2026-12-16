"""Optional pytest adapter for generated _pdf output only. Never load in the application."""
import subprocess
from pathlib import Path

from rag_lab.copilot import fixture, pages

_original_pdf = fixture._pdf
_original_poppler = pages.poppler
_generated = set()


def make_fixture(title, texts):
    data = _original_pdf(title, texts)
    _generated.add(data)
    return data


def extract(path, command, *, timeout=15):
    data = Path(path).read_bytes()
    if data not in _generated or command[0] not in ('/usr/bin/pdfinfo','/usr/bin/pdftotext') or command[-1]!='-':
        return _original_poppler(path,command,timeout=timeout)
    return subprocess.run(command, input=data, capture_output=True, timeout=timeout,
                          env={'LC_ALL':'C','PATH':'/usr/bin'},check=True).stdout


def pytest_configure(config):
    fixture._pdf = make_fixture
    pages.poppler = extract


def pytest_unconfigure(config):
    fixture._pdf = _original_pdf
    pages.poppler = _original_poppler
