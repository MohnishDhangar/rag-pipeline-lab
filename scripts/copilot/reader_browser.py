"""Launch the real one-operator CLI on invented papers and exercise it from Chromium."""
import argparse
import json
from contextlib import contextmanager
import os
from pathlib import Path
import pty
import re
import select
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from rag_lab.copilot.bundles import stage, switch
from rag_lab.copilot.fixture import make_source
from rag_lab.copilot.records import verify_file
from scripts.copilot.runs import fresh, write, TOKENIZER


@contextmanager
def launch(store, backend, *, python=sys.executable, options=()):
    # stdout is a private terminal. Never log its contents or write the
    # one-use server credential to a command line, artifact or environment.
    master, slave = pty.openpty()
    args = [python, '-B', '-m', 'rag_lab.cli', 'reader', '--store', str(store), '--backend', backend, *options]
    try:
        with subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=slave, stderr=slave) as cli:
            try:
                startup = b''
                until = time.monotonic() + 60
                while cli.poll() is None and time.monotonic() < until:
                    if select.select([master], [], [], 0.25)[0]:
                        startup += os.read(master, 4096)
                        address = re.search(rb'Open (http://127\.0\.0\.1:[0-9]+)/', startup)
                        code = re.search(rb'Password ([a-zA-Z0-9_-]{43})\s', startup)
                        if code and address:
                            yield address[1].decode(), code[1]
                            return
                raise RuntimeError('The local reader did not start')
            finally:
                if cli.poll() is None:
                    cli.terminate()
                try:
                    cli.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    cli.kill()
    finally:
        os.close(master)
        os.close(slave)


def run(output, backend):
    fresh(output, backend=backend, fixture='invented articles with pinned tokenizer')
    with TemporaryDirectory(dir=output) as work:
        docs = Path(work) / 'source'
        docs.mkdir()
        store = Path(work) / 'local'
        make_source(docs)
        stage(store, 'lab', docs, [docs / 'papers'], TOKENIZER)
        switch(store, 'lab')
        options = []
        if backend == 'compact':
            # Build out of process so document inference is unloaded before the reader starts.
            folder = Path(work) / 'private-index'
            model = TOKENIZER.parent
            output_bytes = subprocess.check_output(
                [sys.executable, '-B', '-m', 'rag_lab.cli', 'prepare-vectors', '--store', str(store),
                 '--model-dir', str(model), '--output', str(folder)], timeout=120)
            pin = json.loads(output_bytes)
            assert pin['provider_calls'] == 0
            options = ['--vector-index', str(folder), '--index-id', pin['identity'], '--model-dir', str(model)]
        with launch(store, backend, options=options) as (origin, password):
            subprocess.run(['node', str(Path(__file__).with_suffix('.cjs')), origin, str(output)],
                           check=True, input=password, timeout=100)
        assert not (store / 'feedback.jsonl').exists()
        saved = output / 'sources.json'
        if password in saved.read_bytes():
            raise ValueError('Unexpected credential in export')
        summary = verify_file(store, saved)
        assert summary['verified_editions'] == 2 and summary['verified_highlights'] >= 3
        write(output / 'verified.json', summary)
        print('Browser export matches both original PDFs and highlighted text.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--backend', choices=('bm25', 'bm25-windows', 'terms', 'compact'), default='bm25')
    options = parser.parse_args()
    run(options.output, options.backend)
