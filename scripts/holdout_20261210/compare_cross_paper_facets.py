"""Offline candidate retrieval and fixed-list packing experiments on exposed M5 comparisons."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from langchain_core.documents import Document
from tokenizers import Tokenizer

from compare_context_selection import (
    BASE, COLBERT_REVISION, M5_CORPUS, TOKENIZER_PATH, development_inputs, digest_inputs, load_colbert,
)
from m5_study import output_file
from rag_lab.evaluation.experiment import file_digest, snapshot
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.m5 import coverage, parse, seal, verify
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.bounded_repair import pack_context
from rag_lab.retrieval.comparison_evidence import comparison_queries, interleave
from rag_lab.retrieval.context_selection import select_context
from rag_lab.retrieval.provenance import ProvenanceStore
from rag_lab.retrieval.scoped_bm25 import search_terms
from rag_lab.retrieval.source_aware import requested_sources


def focus_query(query, frequency):
    # Keep up to six distinct terms that occur in this paper, retaining question order.
    terms = list(dict.fromkeys(t for t in search_terms(query, ()) if frequency[t]))
    chosen = set(sorted(terms, key=frequency.__getitem__)[:6])
    return ' '.join(t for t in terms if t in chosen) or query


def run(control_path):
    prior = parse(control_path)
    verify(prior, 'rag-comparison-evidence-replay-v1')
    refs, _, _, identity = development_inputs()
    by_id = {r.question_id: r for r in refs.values()}
    tokenizer_path = BASE / TOKENIZER_PATH
    if (prior['phase'] != 'development' or prior['input_identity'] != identity
            or digest_inputs(M5_CORPUS) != (prior['corpus_sha256'], prior['registry_sha256'])
            or snapshot(M5_CORPUS / 'data/colbert_index') != prior['index_sha256']
            or file_digest(tokenizer_path) != prior['tokenizer_sha256']):
        raise ValueError('Frozen development inputs differ from the control')
    corpus = read_jsonl(M5_CORPUS / 'data/corpus.jsonl')
    registry = PaperRegistry(parse(M5_CORPUS / 'config/papers.json'))
    docs, frequency = {}, defaultdict(Counter)
    for record in corpus:
        doc = Document(page_content=record['text'], metadata=record['metadata'])
        docs[doc.metadata['id']] = doc
        frequency[doc.metadata['source']].update(set(search_terms(doc.page_content, ())))
    engine, _ = load_colbert(M5_CORPUS, corpus, prior['corpus_sha256'], COLBERT_REVISION)
    store = ProvenanceStore(engine, registry)
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    def lookup(query, call):
        return [d.metadata['id'] for d in store.similarity_search(
            query, k=call['requested'], filter={'source': call['source']})]

    rows = []
    for row in prior['rows']:
        if row['stratum'] != 'cross':
            continue
        ref = by_id[row['question_id']]
        question = ref.question
        request = requested_sources(question, registry)
        dense = row['arms']['comparison']['trace']
        sparse = row['arms']['budgeted_bm25']['trace']
        active = len(request.paper_ids) >= 2 and not dense['unresolved_scope'] and not dense['attributed_claim']
        arms = {}
        calls = []
        for arm, trace in [('colbert', dense), ('bm25', sparse)]:
            arms[arm] = (trace['candidate_ids'], trace['context_ids'])
        arms['focused_colbert'] = arms['colbert']
        arms['per_paper_bm25'] = arms['bm25']
        if active:
            if sum(c['requested'] for c in dense['lookups']) != 20:
                raise ValueError('Unexpected control budget')
            for call in dense['lookups']:
                if lookup(call['query'], call) != call['returned_ids']:
                    raise ValueError('Live ColBERT control ranking differs')
                query = focus_query(call['query'], frequency[call['source']])
                ids = lookup(query, call)
                if len(ids) > call['requested'] or any(docs[i].metadata['source'] != call['source'] for i in ids):
                    raise ValueError('ColBERT source or depth mismatch')
                calls.append(dict(source=call['source'], query=query, requested=call['requested'], ids=ids))
            ids = list(dict.fromkeys(interleave([c['ids'] for c in calls])))
            paper_groups = [[docs[i] for i in ids if docs[i].metadata['paper_id'] == paper]
                            for paper in request.paper_ids]
            selected, _ = pack_context(interleave(paper_groups), count, passages=6, tokens=4000)
            arms['focused_colbert'] = (ids, [d.metadata['id'] for d in selected])

            ids = sparse['candidate_ids']
            candidates = [docs[i] for i in ids]
            control, _ = select_context(question, candidates, registry, count, passages=6, tokens=4000)
            if [d.metadata['id'] for d in control] != sparse['context_ids']:
                raise ValueError('Fixed-list BM25 control differs')
            queries = comparison_queries(question, request)
            groups = []
            for paper in request.paper_ids:
                group = [d for d in candidates if d.metadata['paper_id'] == paper]
                ranked, _ = select_context(queries[paper], group, registry, count, passages=6, tokens=4000)
                groups.append(ranked)
            selected, _ = pack_context(interleave(groups), count, passages=6, tokens=4000)
            arms['per_paper_bm25'] = (ids, [d.metadata['id'] for d in selected])
        results = {}
        for arm, (ids, packed) in arms.items():
            results[arm] = dict(candidate_ids=ids, context_ids=packed, candidate=coverage(ref, set(ids)),
                                context=coverage(ref, set(packed)))
        rows.append(dict(question_id=ref.question_id, active=active, lookups=calls, arms=results))
    summary = {arm: {stage: mean(r['arms'][arm][stage] for r in rows) for stage in ('candidate', 'context')}
               for arm in rows[0]['arms']}
    return seal('rag-cross-paper-facets-v1', dict(control=prior['identity'], rows=rows, summary=summary,
                runner=file_digest(Path(__file__)), code_sha256=snapshot('rag_lab')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control', type=Path, default=Path(
        'data/benchmarks/context-selection-20261211/development-comparison-evidence-final.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output_file(args.output, run(args.control))
