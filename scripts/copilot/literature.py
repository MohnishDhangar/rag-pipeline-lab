"""Prepare a local, version-pinned literature intake for offline staging."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import shutil

from rag_lab.copilot.bundles import CORPUS, PAPERS, read, verify_search_bundle
from rag_lab.copilot.pages import multicolumn, physical_pages
from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.m5 import normalized, verify
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.ingest import page_chunks
from scripts.copilot.runs import fresh, write


def unique_papers(papers):
    seen = set()
    for p in papers:
        keys = {('title', normalized(p['title'])), ('key', p['short_id'])}
        if p.get('arxiv_id'):
            keys.add(('arxiv', p['arxiv_id'].split('v')[0]))
        if p.get('doi'):
            keys.add(('doi', p['doi'].casefold()))
        if p.get('sha256'):
            keys.add(('pdf', p['sha256']))
        if keys & seen:
            raise ValueError('Repeated paper, title, source or edition')
        seen.update(keys)
    return PaperRegistry(papers)


def verified_library(library):
    record = read(library / 'catalog.json')
    verify(record, 'copilot-local-papers-v1')
    unique_papers([r['paper'] for r in record['records']])
    for item in record['records']:
        p, group = item['paper'], item['cohort']
        if group not in ('research', 'review') or not re.fullmatch(r'\d{4}\.\d{5}v[1-9]\d*', p['arxiv_id']):
            raise ValueError('Expected a versioned local edition')
        filename = p['short_id'] + '-' + p['arxiv_id'] + '.pdf'
        pdf = library / group / filename
        if (not re.fullmatch(r'[a-z][a-z0-9_]*', p['short_id']) or p['file'] != filename
                or p['pdf_url'] != 'https://arxiv.org/pdf/' + p['arxiv_id']
                or p['source_url'] != 'https://arxiv.org/abs/' + p['arxiv_id']
                or pdf.is_symlink() or pdf.parent.is_symlink() or pdf.stat().st_size != p['bytes']
                or file_digest(pdf) != p['sha256']):
            raise ValueError('Invalid paper path, version or fingerprint')
    for group in ('research', 'review'):
        members = [r['paper'] for r in record['records'] if r['cohort'] == group]
        if not members or read(library / group / 'papers.json') != members:
            raise ValueError('Incorrect local group')
    return record


def retained_characters(a, b):
    """Check for dropped symbols when changing reading order, independently per page."""
    left, right = (Counter(c for c in text if not c.isspace()) for text in (a, b))
    return (left & right).total() / max(1, left.total(), right.total())


def extract(pdf, *, columns):
    layout = physical_pages(pdf)
    if not all(t.strip() for t in layout):
        raise ValueError('Inspect blank or unextractable PDF page')
    if columns != 'layout' and multicolumn(layout):
        pages = physical_pages(pdf, order=columns)
        ratios = [retained_characters(a, b) for a, b in zip(layout, pages, strict=True)]
        if min(ratios) < .95 or any('\ufffd' in pg for pg in pages):
            raise ValueError('Reading-order change lost text, inspect manually')
        return pages, columns, min(ratios)
    return layout, 'layout', 1.


def prepare(library, group, output, *, prior=None, columns='columns-v2'):
    catalog = verified_library(library)
    if group not in ('research', 'review') or (group == 'review' and prior):
        raise ValueError('The reserved collection stays separate')
    old = []
    if prior:
        verified = verify_search_bundle(prior, expected=catalog['prior'])
        if verified['fixture']:
            raise ValueError('Cannot extend a synthetic edition')
        old = read(prior / PAPERS)
    papers = [dict(item['paper']) for item in catalog['records'] if item['cohort'] == group]
    registry = unique_papers(old + papers)
    fresh(output, inputs=catalog['identity'], prior=catalog['prior'] if prior else None,
          policy=group, prompt=None, columns=columns)
    (output / 'data').mkdir()
    (output / 'config').mkdir()
    corpus = output / CORPUS
    changes = {}
    with corpus.open('x', encoding='utf8') as dest:
        if prior:
            with (prior / CORPUS).open(encoding='utf8') as source:
                shutil.copyfileobj(source, dest)
            with (prior / CORPUS).open('rb') as previous:
                previous.seek(-1, 2)
                if previous.read() != b'\n':
                    dest.write('\n')
        for p in papers:
            pdf = library / group / p['file']
            pages, order, least = extract(pdf, columns=columns)
            if len(pages) != p['pages'] or file_digest(pdf) != p['sha256']:
                raise ValueError('Changed edition or physical page count')
            if order != 'layout':
                p['text_order'] = order
                changes[p['short_id']] = dict(pages=len(pages), minimum_character_overlap=least)
            for i, page in enumerate(pages):
                for a, b, text in page_chunks(page):
                    if text.strip():
                        meta = registry.enrich(dict(source=p['file'], page=i, pdf_sha256=p['sha256'],
                                                    char_start=a, char_end=b), text)
                        if meta['paper_id'] != p['short_id']:
                            raise ValueError('Mismatched registration')
                        print(json.dumps(dict(metadata=meta, text=text), ensure_ascii=False), file=dest)
            print(p['short_id'], order, len(pages), flush=True)
    write(output / PAPERS, registry.papers)
    rows = read_jsonl(corpus)
    counts = Counter(r['metadata']['paper_id'] for r in rows)
    if (len(rows) != len({r['metadata']['id'] for r in rows})
            or counts.keys() != {p['short_id'] for p in registry.papers}):
        raise ValueError('Incomplete or duplicate corpus')
    summary = dict(catalog=catalog['identity'], registry=file_digest(output / PAPERS),
                   corpus=file_digest(corpus), reading=changes, size=1200, overlap=200,
                   passages=len(rows), papers=len(registry.papers), by_paper=dict(counts))
    write(output / 'summary.json', summary)
    print('Papers', summary['papers'], 'passages', len(rows), 'reading order', len(changes), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--library', required=True, type=Path)
    parser.add_argument('--group', required=True, choices=('research', 'review'))
    parser.add_argument('--prior', type=Path)
    parser.add_argument('--columns', choices=('layout', 'columns', 'columns-v2'), default='columns-v2',
                        help='Use layout for all PDFs, the initial column policy or its mixed-page revision')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    prepare(args.library, args.group, args.output, prior=args.prior, columns=args.columns)

