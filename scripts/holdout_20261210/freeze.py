"""Verify paper-page evidence and freeze the first holdout retrieval run."""
from collections import Counter
import argparse
import json
from pathlib import Path
import unicodedata

from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.retrieval.ingest import physical_pdf_pages
from rag_lab.retrieval.local_embeddings import MODEL, REVISION

ROOT = Path('data/benchmarks/m2-m3-20261210')
BASE = Path('data/releases/corpus-v3')

PROTOCOL = {
    'candidate_budget_per_query': 20, 'rrf_depth_per_component': 10, 'rrf_k': 60,
    'max_context_passages': 6, 'max_context_wordpieces': 4000,
    'packing': 'Rank order with full formatted passages; skip passages over the remaining budget.',
    'tokenizer': f'{MODEL}@{REVISION}',
    'bge': 'Exact cosine over row-aligned BGE vectors from the matched pinned encoder.',
    'colbert_revision': '0b9b1e380096a3b72b6b4877f68d59effb62e0f2',
    'bm25': 'SQLite FTS5 unicode61; OR of distinct NFKC/casefolded Unicode letter or number sequences.',
    'rrf': 'BGE and BM25 top ten with canonical passage identity. BGE encountered first on exact ties.',
    'primary_metric': 'Macro mean per-question fraction of required facets evidenced in final context.',
    'secondary_metrics': ['Candidate facet recall', 'All facets in context', 'Per-family and paired results', 'Warm lookup p50 and p95'],
    'input_visibility': 'Raw question text only, without family filters, annotations, or generation.',
}


def normalized(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'holdout.frozen.json')
    target = parser.parse_args().output
    data = ROOT / 'data'
    corpus_manifest = json.loads((data / 'corpus.manifest.json').read_bytes())
    added = {row['short_id']: row for row in corpus_manifest['sources']}
    base = json.loads((BASE / 'config/papers.json').read_bytes())
    if set(added) & {row['short_id'] for row in base}:
        raise ValueError('Holdout families overlap the original corpus registry')
    source_pages = {}
    for paper, row in added.items():
        path = ROOT / 'papers' / row['file']
        if file_digest(path) != row['pdf_sha256']:
            raise ValueError(f'PDF changed: {path}')
        source_pages[paper] = physical_pdf_pages(path)
    new_file = data / 'new-corpus.jsonl'
    if file_digest(new_file) != corpus_manifest['new_corpus_sha256']:
        raise ValueError('New corpus changed')
    spans = {}
    for row in read_jsonl(new_file):
        meta = row['metadata']
        paper, page = meta['paper_id'], meta['pdf_page_number']
        source = source_pages[paper][page - 1]
        if (page != meta['pdf_page_index'] + 1 or meta['pdf_sha256'] != added[paper]['pdf_sha256']
                or source[meta['char_start']:meta['char_end']] != row['text']):
            raise ValueError(f'Passage provenance mismatch: {meta["id"]}')
        spans.setdefault((paper, page), []).append((meta['id'], normalized(row['text'])))

    # Keep the benchmark prompts and evidence cues in the local benchmark workspace.
    authored = json.loads((ROOT / 'authoring.json').read_bytes())
    questions = []
    for qid, question, specs in authored:
        facets = []
        for i, (answer, cues) in enumerate(specs, start=1):
            anchors = []
            for paper, page, cue in cues:
                cue = normalized(cue)
                pg = normalized(source_pages[paper][page - 1])
                ids = [pid for pid, passage in spans[paper, page] if cue in passage]
                if not ids or cue not in pg:
                    raise ValueError(f'{qid} facet {i}: source cue unavailable in one passage at {paper} PDF page {page}: {cue}')
                if pg.count(cue) != 1:
                    raise ValueError(f'{qid} facet {i}: ambiguous source cue at {paper} PDF page {page}: {cue}')
                anchors.append({'paper_id': paper, 'pdf_page_number': page, 'cue': cue, 'passage_ids': sorted(ids)})
            facets.append({'id': f'{qid}.{i}', 'answer': answer, 'anchors': anchors})
        group = sorted({anchor['paper_id'] for facet in facets for anchor in facet['anchors']})
        questions.append({'id': qid, 'question': question, 'paper_families': group, 'facets': facets})
    family_counts = Counter(tuple(q['paper_families']) for q in questions)
    assert len(questions) == len({q['id'] for q in questions}) == 24
    assert {family: family_counts[(family,)] for family in added} == dict.fromkeys(added, 5)
    assert sum(len(q['paper_families']) > 1 for q in questions) == 4
    corpus_sha = file_digest(data / 'corpus.jsonl')
    assert corpus_sha == corpus_manifest['corpus_sha256']
    record = {
        'schema': 'rag-retrieval-holdout-v1',
        'partition': 'heldout', 'grouping': 'All four families held together, including their cross-paper questions.',
        'review': 'Assistant source verification of reviewed facets against pinned arXiv v1 pages and exact corpus offsets.',
        'corpus_sha256': corpus_sha, 'base_bundle_sha256': file_digest(BASE / 'bundle.manifest.json'),
        'sources': corpus_manifest['sources'], 'protocol': PROTOCOL, 'questions': questions,
    }
    with target.open('x', encoding='utf-8') as f:
        json.dump(record, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(f'{len(questions)} questions, {sum(len(q["facets"]) for q in questions)} facets, SHA-256 {file_digest(target)}')


if __name__ == '__main__':
    main()
