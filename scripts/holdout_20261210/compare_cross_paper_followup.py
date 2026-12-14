"""Matched-depth retrieval and page-diversity ablation for explicitly named comparisons."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
from math import log
from pathlib import Path
from statistics import mean

from langchain_core.documents import Document
from tokenizers import Tokenizer

from compare_budgeted_evidence import BudgetedBM25Control
from compare_context_selection import (
    BASE, M5_CORPUS, COLBERT_REVISION, TOKENIZER_PATH, confirmation_inputs, development_inputs,
    digest_inputs, load_colbert,
)
from m5_study import output_file
from rag_lab.evaluation.experiment import file_digest, snapshot
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.m5 import coverage, parse, seal, verify
from rag_lab.evaluation.m5_analysis import cluster_interval
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.bounded_repair import pack_context
from rag_lab.retrieval.comparison_evidence import ComparisonEvidenceRetriever, interleave
from rag_lab.retrieval.scoped_bm25 import search_terms
from rag_lab.retrieval.source_aware import requested_sources


def ordered(ids, papers, documents, distinct_pages):
    groups = []
    for paper in papers:
        group = [i for i in ids if documents[i].metadata['paper_id'] == paper]
        if distinct_pages:
            pages, first, repeated = set(), [], []
            for i in group:
                page = documents[i].metadata['pdf_page_number']
                (repeated if page in pages else first).append(i)
                pages.add(page)
            group = first + repeated
        groups.append(group)
    return interleave(groups)


def run(root, phase):
    prior = parse(root / f'{phase}-comparison-evidence-final.json')
    verify(prior, 'rag-comparison-evidence-replay-v1')
    dev = phase == 'development'
    location = M5_CORPUS if dev else root
    refs, _, *inputs = development_inputs() if dev else confirmation_inputs(
        root, parse(root / 'data/corpus.manifest.json'), root / 'policy.json')
    if (inputs[-1] != prior['input_identity'] or digest_inputs(location) !=
            (prior['corpus_sha256'], prior['registry_sha256']) or snapshot('rag_lab') != prior['code_sha256']
            or file_digest(BASE / TOKENIZER_PATH) != prior['tokenizer_sha256']
            or snapshot(location / 'data/colbert_index') != prior['index_sha256']):
        raise ValueError('Inputs differ from the sealed control')
    by_id = {r.question_id: r for r in refs.values()}
    corpus = read_jsonl(location / 'data/corpus.jsonl')
    docs = {r['metadata']['id']: Document(page_content=r['text'], metadata=r['metadata']) for r in corpus}
    registry = PaperRegistry(parse(location / 'config/papers.json'))
    tokenizer = Tokenizer.from_file(str(BASE / TOKENIZER_PATH))

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    frequencies = Counter(term for doc in docs.values() for term in set(search_terms(doc.page_content, ())))
    dense = None
    rows = []
    with closing(BudgetedBM25Control(corpus, registry)) as sparse:
        for row in prior['rows']:
            ref = by_id[row['question_id']]
            request = requested_sources(ref.question, registry)
            control = row['arms']['comparison']
            trace = control['trace']
            active = (len(request.paper_ids) >= 2 and not request.unresolved_scope and
                      not trace['unresolved_scope'] and not trace['attributed_claim'])
            variants = {}
            lookups = []
            if active:
                if dense is None:
                    store, _ = load_colbert(location, corpus, prior['corpus_sha256'], COLBERT_REVISION)
                    dense = ComparisonEvidenceRetriever(store, registry, count)
                selected = dense.retrieve(ref.question, depth=10)
                sparse_ids, sparse_calls = sparse.lookup(ref.question, 10)
                lookups = selected.trace['lookups'] + sparse_calls
                if sum(call['requested'] for call in lookups) != 20:
                    raise ValueError('Incorrect combined lookup allocation')
                hybrid = list(dict.fromkeys(interleave([selected.trace['candidate_ids'], sparse_ids])))
                # Keep the first 10 dense hits, then spend the other 10 on local expansion.
                expanded_groups = []
                feedback_calls = list(selected.trace['lookups'])
                for call in selected.trace['lookups']:
                    first_ids = call['returned_ids']
                    query = call['query']
                    if first_ids:
                        words = search_terms(docs[first_ids[0]].page_content, ())
                        known = set(search_terms(query, ()))
                        novel = [w for w in words if w.isalpha() and len(w) >= 4 and w not in known]
                        terms = sorted(novel, key=lambda w: -log((len(docs) + 1) / (1 + frequencies[w])))[:3]
                        query = ' '.join([query, *terms])
                    hits = dense.store.similarity_search(query, k=call['requested'], filter={'source': call['source']})
                    extra = [d.metadata['id'] for d in hits]
                    feedback_calls.append(dict(query=query, source=call['source'], requested=call['requested'],
                                               returned_ids=extra))
                    expanded_groups.append(interleave([first_ids, extra]))
                if sum(c['requested'] for c in feedback_calls) != 20:
                    raise ValueError('Incorrect feedback allocation')
                feedback = list(dict.fromkeys(interleave(expanded_groups)))
                lookups = dict(hybrid=lookups, feedback=feedback_calls)
                for name, ids in [('colbert', trace['candidate_ids']), ('hybrid', hybrid), ('feedback', feedback)]:
                    for diverse in (False, True):
                        order = ordered(ids, request.paper_ids, docs, diverse)
                        packed, context = pack_context([docs[i] for i in order], count, passages=6, tokens=4000)
                        final = [d.metadata['id'] for d in packed]
                        if name == 'colbert' and not diverse and final != trace['context_ids']:
                            raise ValueError('Fixed-list packing failed exact control replay')
                        variants[name + ('_pages' if diverse else '')] = dict(
                            candidate_ids=ids, context_ids=final, wordpieces=count(context),
                            candidate=coverage(ref, set(ids)), final=coverage(ref, set(final)))
            else:
                for name in ('colbert', 'colbert_pages', 'hybrid', 'hybrid_pages', 'feedback', 'feedback_pages'):
                    variants[name] = dict(candidate=control['candidate_coverage'], final=control['coverage'])
            rows.append(dict(question_id=ref.question_id, family=row['family'], stratum=row['stratum'],
                             active=active, lookups=lookups, variants=variants))
    summary = {}
    for scope, cases in [('all', rows), ('cross', [r for r in rows if r['stratum'] == 'cross'])]:
        if not cases:
            continue
        summary[scope] = {}
        for name in rows[0]['variants']:
            groups = defaultdict(list)
            for r in cases:
                groups[r['family']].append(r['variants'][name]['final'] - r['variants']['colbert']['final'])
            diffs = [v for group in groups.values() for v in group]
            summary[scope][name] = dict(candidate=mean(r['variants'][name]['candidate'] for r in cases),
                                        final=mean(r['variants'][name]['final'] for r in cases),
                                        wins=sum(v > 0 for v in diffs), ties=diffs.count(0),
                                        losses=sum(v < 0 for v in diffs), interval=cluster_interval(groups))
    return seal('rag-cross-paper-ablation-v1', dict(control=prior['identity'], runner=file_digest(Path(__file__)),
                phase=phase, changed_branch_questions=sum(r['active'] for r in rows), summary=summary, rows=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['development', 'confirmation'])
    parser.add_argument('--root', type=Path, default=Path('data/benchmarks/context-selection-20261211'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    output_file(args.output, run(args.root, args.phase))
