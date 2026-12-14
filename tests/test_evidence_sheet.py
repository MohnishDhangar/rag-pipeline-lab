"""The offline reader must keep review decisions independent of the operator files."""
from copy import deepcopy
import json
import re

import pytest

from rag_lab.evaluation.m5 import seal
from scripts.copilot.evidence_sheet import render, write_sheet


def example(**extra):
    packet = dict(case='0123456789abcdef', question='How does the solver converge?',
                  facts=[dict(key='f0', source='s0', claim='Error decreases with resolution.')],
                  passages=[dict(key='p0', source='s0', text='Δt < 2\n</script><img src=x onerror=alert(1)>')])
    return seal('copilot-evidence-packets-v1', dict(packets=[packet], **extra))


def test_review_sheet_is_blind_and_escapes_untrusted_excerpts():
    packet = example()
    html = render(packet)
    assert '<img src=x' not in html
    payload = re.search(r'<script type="application/json" id="packet">(.*?)</script>', html).group(1)
    assert json.loads(payload) == packet
    assert "default-src 'none'" in html
    assert 'innerHTML' not in html and 'localStorage' not in html
    assert 'fetch(' not in html and 'XMLHttpRequest' not in html


def test_no_operator_fields_or_unverified_bindings():
    with pytest.raises(ValueError):
        render(example(historical='prior grades'))
    altered = example()
    altered['packets'][0]['facts'][0]['claim'] = 'Changed'
    with pytest.raises(ValueError):
        render(altered)
    for invalid in [[], example()['packets'] * 2]:
        with pytest.raises(ValueError):
            render(seal('copilot-evidence-packets-v1', dict(packets=invalid)))
    item = deepcopy(example()['packets'][0])
    item.update(rank=1)
    with pytest.raises(ValueError):
        render(seal('copilot-evidence-packets-v1', dict(packets=[item])))


def test_private_output_is_fresh_and_never_reads_a_key(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    packet = tmp_path / 'packet.json'
    packet.write_text(json.dumps(example()))
    with pytest.raises(ValueError):
        write_sheet(packet, tmp_path / 'outside')
    folder = tmp_path / 'data/benchmarks/reviewer'
    write_sheet(packet, folder)
    html, = folder.iterdir()
    assert html.read_text() == render(example())
    assert not (folder.stat().st_mode & 0o077 or html.stat().st_mode & 0o077)
    with pytest.raises(FileExistsError):
        write_sheet(packet, folder)
    packet.write_text('{"schema":"duplicate","schema":"copilot-evidence-packets-v1"}')
    with pytest.raises(ValueError):
        write_sheet(packet, folder.parent / 'tampered')
