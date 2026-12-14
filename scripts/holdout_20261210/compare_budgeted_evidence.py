"""Exercise the shared comparison_evidence strategy on exposed cohorts, with a local prompt recorder."""
import argparse
from collections import defaultdict
from contextlib import closing
import os
from pathlib import Path
from statistics import mean

from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda
from tokenizers import Tokenizer

from compare_context_selection import (
    BASE, COLBERT_REVISION, M5, M5_CORPUS, TOKENIZER_PATH, confirmation_inputs, development_inputs,
    digest_inputs, load_colbert,
)
from m5_study import output_file
from rag_lab.core.factory import build_pipeline
from rag_lab.evaluation.experiment import file_digest, snapshot
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.m5 import coverage, parse, seal, verify
from rag_lab.evaluation.m5_analysis import cluster_interval
from rag_lab.knowledge.citations import format_context
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval import comparison_evidence
from rag_lab.retrieval.comparison_evidence import MODES, divide_budget, interleave
from rag_lab.retrieval.context_selection import select_context
from rag_lab.retrieval.scoped_bm25 import ScopedBM25, normalized_words, search_terms
from rag_lab.retrieval.source_aware import requested_sources


class BudgetedBM25Control(ScopedBM25):
    def lookup(self, question, depth):
        request = requested_sources(question, self.registry)
        papers = request.paper_ids if not request.unresolved_scope else ()
        terms = search_terms(question, request.explicit_matches) or normalized_words(question)
        match = ' OR '.join(f'"{term}"' for term in terms)
        calls, groups = [], []
        for paper, k in divide_budget(depth, papers or [None]):
            ids = self._rank(match, k, paper) if match else []
            calls.append(dict(paper=paper, query=match, requested=k, returned_ids=ids))
            groups.append(ids)
        return interleave(groups), calls


def summarize(rows):
    stats = {}
    for mode in rows[0]['arms']:
        cases = [r['arms'][mode] for r in rows]
        stats[mode] = {
            'candidate': mean(c['candidate_coverage'] for c in cases),
            'context': mean(c['coverage'] for c in cases),
            'all_facets': sum(c['coverage'] == 1 for c in cases),
            'incomplete_candidates': sum(c['candidate_coverage'] < 1 for c in cases),
            'packing_losses': sum(c['coverage'] < c['candidate_coverage'] for c in cases),
        }
    paired = {}
    for control in stats.keys() - {'comparison'}:
        grouped = defaultdict(list)
        for row in rows:
            diff = row['arms']['comparison']['coverage'] - row['arms'][control]['coverage']
            grouped[row['family']].append(diff)
        differences = [x for group in grouped.values() for x in group]
        paired[control] = dict(gain=mean(differences), interval=cluster_interval(grouped),
                               wins=sum(x > 0 for x in differences), losses=sum(x < 0 for x in differences),
                               ties=differences.count(0))
    return dict(arms=stats, paired=paired, questions=len(rows))


def run(root, phase):
    dev = phase == 'development'
    corpus_root = M5_CORPUS if dev else root
    refs, families, *rest = development_inputs() if dev else confirmation_inputs(
        root, parse(root / 'data/corpus.manifest.json'), root / 'policy.json')
    identity = rest[-1]
    prior = parse(root / f'{phase}-scoped-colbert.json')
    sparse = parse(root / f'{phase}-scoped-bm25.json')
    verify(prior, 'rag-context-selection-scoped-colbert-v1')
    verify(sparse, 'rag-context-selection-scoped-bm25-v1')
    corpus_hash, registry_hash = digest_inputs(corpus_root)
    index_hash = snapshot(corpus_root / 'data/colbert_index')
    tokenizer_hash = file_digest(BASE / TOKENIZER_PATH)
    policy = parse(root / 'policy.json')
    for result in (prior, sparse):
        if (result['input_identity'] != identity or result['corpus_sha256'] != corpus_hash
                or result['policy_sha256'] != file_digest(root / 'policy.json')):
            raise ValueError('Saved controls must match the evaluation inputs')
    if (prior['scoped_colbert_index_sha256'] != index_hash or tokenizer_hash != policy['tokenizer_sha256']
            or prior['scoped_colbert_manifest_sha256'] != file_digest(corpus_root / 'data/colbert_manifest.json')):
        raise ValueError('Index or tokenizer differs from the control')
    frozen = parse(M5 / 'freeze/cohort.private.json') if dev else parse(root / 'data/corpus.manifest.json')
    if registry_hash != frozen['registry_sha256']:
        raise ValueError('Registry differs from the reviewed cohort')
    strata = {}
    if dev:
        for item in frozen['rows']:
            strata[item['question_id']] = ('reversal' if item['premise_reversal'] else
                                           'cross' if len(item['paper_ids']) > 1 else 'single')
    corpus = read_jsonl(corpus_root / 'data/corpus.jsonl')
    raw, _ = load_colbert(corpus_root, corpus, corpus_hash, COLBERT_REVISION)
    registry = PaperRegistry(parse(corpus_root / 'config/papers.json'))
    # Capture exactly what synthesis receives, without generating or judging an answer.
    captured = []
    def record(prompt):
        captured.append(prompt.to_messages()[0].content)
        return 'Offline prompt check.'
    pipeline = build_pipeline('comparison_evidence', raw, RunnableLambda(record), registry,
                              root=BASE, backend='colbert', legacy_scope=True)
    retriever = pipeline.strategy.retriever
    by_id = {r['question_id']: r['arms'] for r in prior['rows']}
    lexical = {r['question_id']: r['arms'] for r in sparse['rows']}
    tokenizer = Tokenizer.from_file(str(BASE / TOKENIZER_PATH))
    rows = []
    documents = {r['metadata']['id']: Document(page_content=r['text'], metadata=r['metadata']) for r in corpus}
    with closing(BudgetedBM25Control(corpus, registry)) as sparse_search:
        for key, ref in refs.items():
            question, qid = ref.question, ref.question_id
            arms = {}
            for mode in MODES:
                selection = retriever.retrieve(question, mode=mode)
                trace = selection.trace
                if mode == 'comparison':
                    captured.clear()
                    observed = pipeline.run_with_trace(question)
                    expected = pipeline.strategy.prompt.format_messages(context=selection.prompt_context, question=question)
                    if (captured != [msg.content for msg in expected]
                            or observed.trace['comparison_evidence']['prompt_context_sha256'] != trace['context_sha256']
                            or [s['id'] for s in observed.sources] != trace['context_ids']):
                        raise ValueError('Benchmark and synthesis contexts differ')
                ids, selected = trace['candidate_ids'], trace['context_ids']
                size = len(tokenizer.encode(selection.prompt_context, add_special_tokens=False).ids)
                if (sum(call['requested'] for call in trace['lookups']) > 20 or len(ids) != len(set(ids))
                        or len(selected) > 6 or size > 4000 or not set(selected) <= set(ids)
                        or size != trace['context_wordpieces'] or selection.prompt_context !=
                        '\n\n'.join(map(format_context, selection.documents))):
                    raise ValueError('Evidence limits or exact context check failed')
                if mode == 'global' and (trace['context_sha256'] != by_id[qid]['colbert_selected']['context_sha256']
                                         or ids != by_id[qid]['colbert_selected']['candidate_ids']):
                    raise ValueError(f'Global control failed exact replay for {qid}')
                arms[mode] = dict(trace=trace, coverage=coverage(ref, set(selected)),
                                  candidate_coverage=coverage(ref, set(ids)))
            for name, baseline in [('prior_scoped_colbert', by_id[qid]['scoped_colbert_selected']),
                                   ('prior_scoped_bm25', lexical[qid]['scoped_bm25_selected'])]:
                arms[name] = dict(coverage=baseline['final_coverage'], candidate_coverage=baseline['candidate_coverage'])
            ids, calls = sparse_search.lookup(question, 20)
            selected, context = select_context(question, [documents[i] for i in ids], registry, retriever.count,
                                               passages=6, tokens=4000)
            selected_ids = [doc.metadata['id'] for doc in selected]
            arms['budgeted_bm25'] = dict(
                coverage=coverage(ref, set(selected_ids)), candidate_coverage=coverage(ref, set(ids)),
                trace=dict(lookups=calls, candidate_ids=ids, context_ids=selected_ids,
                           context_wordpieces=retriever.count(context)),
            )
            expected_papers = {span.paper_id for span in ref.spans}
            for case in arms.values():
                if 'trace' in case:
                    for stage in ('candidate', 'context'):
                        ids = case['trace'][stage + '_ids']
                        seen = {documents[i].metadata['paper_id'] for i in ids}
                        case[stage + '_paper_coverage'] = len(seen & expected_papers) / len(expected_papers)
            row = dict(question_id=qid, family=families[key], stratum=strata.get(qid, 'single'), arms=arms)
            if row['stratum'] == 'reversal':
                extended = retriever.retrieve(question, passages=12)
                row['expanded_reversal_check'] = {
                    'comparison': coverage(ref, set(extended.trace['context_ids'])),
                    'global': by_id[qid]['colbert_expanded']['final_coverage'],
                    'prior_scoped_colbert': by_id[qid]['scoped_colbert_expanded']['final_coverage'],
                    'trace': extended.trace,
                }
            rows.append(row)
    return seal('rag-comparison-evidence-replay-v1', dict(
        phase=phase, input_identity=identity, prior_result_ids=[prior['identity'], sparse['identity']],
        tokenizer_sha256=tokenizer_hash, corpus_sha256=corpus_hash, registry_sha256=registry_hash,
        index_sha256=index_hash, checkpoint=COLBERT_REVISION, code_sha256=snapshot('rag_lab'),
        policy_version=comparison_evidence.VERSION, runner_sha256=file_digest(Path(__file__)),
        limits=dict(requested=20, passages=6, wordpieces=4000), cloud_calls=0,
        summary=summarize(rows), strata={s:summarize([r for r in rows if r['stratum']==s])
                                       for s in sorted({r['stratum'] for r in rows})}, rows=rows))


if __name__ == '__main__':
    os.umask(0o077)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('development','confirmation'))
    parser.add_argument('--root', type=Path, default=Path('data/benchmarks/context-selection-20261211'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    output_file(args.output, run(args.root, args.phase))
