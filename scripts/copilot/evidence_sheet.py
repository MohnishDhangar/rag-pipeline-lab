"""Create one local reader from a sealed, blinded evidence packet."""
import argparse
from base64 import b64encode
from hashlib import sha256
import json
import os
from pathlib import Path

from rag_lab.evaluation.evidence_review import Packet
from rag_lab.evaluation.m5 import parse, unique, verify
from scripts.copilot.runs import BASE


def render(blind):
    """Only the blinded schema can reach the self-contained, offline document."""
    if not isinstance(blind, dict) or set(blind) != {'schema', 'packets', 'identity'}:
        raise ValueError('Supply only the sealed blind packet')
    verify(blind, 'copilot-evidence-packets-v1')
    if not isinstance(blind['packets'], list) or not blind['packets']:
        raise ValueError('Missing blinded cases')
    unique([Packet.model_validate(row).model_dump() for row in blind['packets']], 'case')
    # A literal end tag in a PDF can end even a non-executable script element.
    text = json.dumps(blind, ensure_ascii=True, allow_nan=False).replace('<', r'\u003c')
    template = Path(__file__).with_suffix('.html').read_text(encoding='utf-8')
    script = template.split('<script>')[1].split('</script>')[0]
    allowed = b64encode(sha256(script.encode()).digest()).decode('ascii')
    return template.replace('__SCRIPT_HASH__', allowed).replace('__PACKETS__', text)


def write_sheet(packet, directory):
    if not directory.resolve().is_relative_to(BASE.resolve()):
        raise ValueError('Keep private materials under data/benchmarks')
    body = render(parse(packet))
    old = os.umask(0o077)
    try:
        directory.mkdir(mode=0o700, parents=True)
        with (directory / 'evidence.private.html').open('x', encoding='utf-8', newline='\n') as file:
            file.write(body)
    finally:
        os.umask(old)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--packet', required=True, type=Path, help='The sealed blind.private.json')
    parser.add_argument('--output', required=True, type=Path, help='A new, restricted directory')
    args = parser.parse_args()
    write_sheet(args.packet, args.output)
