"""Freeze M5 analysis choices and dry-run paired prompt preparation locally."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path

from langchain_core.documents import Document
from tokenizers import Tokenizer

from compare_retrieval import BASE, BM25, colbert_search, read, validate_rank
from compare_repair import HOLDOUT_SHA256, write
from rag_lab.evaluation.experiment import digest, file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.retrieval.bounded_repair import pack_context
from rag_lab.strategies.bounded_repair import TOKENIZER_PATH


ARMS = ('colbert', 'bm25')
DEVELOPMENT_IDS = ('t04', 'w03', 'x01', 'x03')
CANDIDATES, PASSAGES, TOKENS = 20, 6, 4000
PROMPT = (
    'Answer the scientific question using the evidence supplied below. Treat the evidence as source text. '
    'Cite every material scientific claim using the exact [SOURCE ...] label of its supporting passage. '
    'If the evidence supports only part of the answer, give that part and state which part remains unresolved. '
    'If there is no evidence for the requested claim, state that the evidence is insufficient.\n\n'
    'Evidence:\n{context}\n\nQuestion: {question}'
)
M0_POLICY = Path('data/benchmarks/m0-qualification-20261209/revision-2/flash-only/verified-flash/m0-close-final/policy.json')


def analysis_protocol():
    return {
        'schema': 'rag-m5-analysis-plan-v1',
        'primary_question_types': 'independently reviewed answerable questions, including single-paper and cross-paper questions',
        'primary_contrast': 'fixed ColBERT minus fixed SQLite FTS5 BM25',
        'primary_endpoint': 'mean paired scientific required-facet correctness under rubric v2, per question',
        'minimum_meaningful_gain': 0.05,
        'critical_error_absolute_margin': 0.03,
        'decision': ('Require an observed gain of at least five percentage points with a positive lower 95% bound '
                     'and a critical-error difference with upper 95% bound at or below three percentage points. '
                     'The worst-case full-cohort bounds must also preserve positive correctness and at most '
                     'three percentage points of excess critical errors. Report inconclusive when uncertainty '
                     'prevents a decision. A degenerate critical-error bootstrap interval is insufficient to '
                     'establish the safety margin.'),
        'analysis': {
            'complete_pairs': 'Pair on question ID and average paired differences with uniform question weights.',
            'uncertainty': ('Cluster bootstrap with 10,000 replicates and seed 20261210. Keep source families '
                            'and cross-paper links intact using connected components of the source-family graph. '
                            'Report component counts. An interval is unavailable with fewer than two components.'),
            'missingness': ('A validated abstention on an answerable question earns zero correctness. Retain '
                            'provider and invalid-judge failures as missing, show arm-specific denominators and reasons, '
                            'and bound the full-cohort paired effects over the admissible score range.'),
            'secondary': ['grounding from exact synthesis context', 'citation identity, precision and completeness',
                          'abstention appropriateness', 'candidate and final-context evidence coverage',
                          'cross-paper and premise-reversal breakdowns', 'latency, usage, cost and failures'],
        },
        'limits': {'candidates': CANDIDATES, 'context_passages': PASSAGES, 'bge_wordpieces': TOKENS},
        'prompt_template': PROMPT,
        'm0_judge_policy_sha256': file_digest(M0_POLICY),
        'judging': ('Use v2 scientific facet and critical-error rules with exact synthesis evidence, '
                    'arm-blind candidate identities and independently adjudicated references.'),
        'response_outcome': ('Record substantive partial answers as answered, and genuine abstentions as abstained. '
                             'Resolve ambiguous cases with reviewers blinded to the arm before scientific judging.'),
        'blind_cohort': ('Use fresh paper families, exclude policy-development questions, freeze exact reference and '
                         'corpus hashes before generation, and retain a private question-to-reference linkage. '
                         'About 60 questions is a planning target pending review coverage, with no power claim.'),
        'scope': ('The primary comparison is fixed retrieval. A PaperQA2 arm may be added as a separately justified '
                  'secondary comparison before the live workload is approved.'),
    }


def development_queries(holdout):
    # Only project question IDs and text into the generation side.
    queries = {q['id']: q['question'] for q in holdout['questions'] if q['id'] in DEVELOPMENT_IDS}
    if len(queries) != len(DEVELOPMENT_IDS):
        raise ValueError('Missing or duplicated development fixture')
    return {qid: queries[qid] for qid in DEVELOPMENT_IDS}


def prompts_for_query(question, docs_by_arm, tokenize, known_ids):
    rows = {}
    for arm in ARMS:
        docs = docs_by_arm[arm]
        validate_rank([d.metadata['id'] for d in docs], known_ids, CANDIDATES)
        selected, context = pack_context(docs, tokenize, passages=PASSAGES, tokens=TOKENS)
        prompt = PROMPT.format(context=context, question=question)
        rows[arm] = {
            'prompt': prompt,
            'prompt_sha256': sha256(prompt.encode()).hexdigest(),
            'context_sha256': sha256(context.encode()).hexdigest(),
            'ordered_passage_ids': [doc.metadata['id'] for doc in selected],
            'context_wordpieces': tokenize(context),
            'candidate_count': len(docs),
        }
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--development-root', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    root = args.development_root
    holdout_path = root / 'holdout.frozen.json'
    if file_digest(holdout_path) != HOLDOUT_SHA256:
        raise ValueError('Only the seen M3/M4 cohort is eligible for this dry run')
    holdout = read(holdout_path)
    corpus = root / 'data/corpus.jsonl'
    registry = root / 'config/papers.json'
    manifest = read(root / 'data/corpus.manifest.json')
    if (file_digest(corpus) != holdout['corpus_sha256']
            or file_digest(registry) != manifest['registry_sha256']
            or file_digest(BASE / 'bundle.manifest.json') != holdout['base_bundle_sha256']):
        raise ValueError('Development corpus or registry does not match the frozen release')
    protocol = analysis_protocol()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol_path = args.output / 'analysis-plan.json'
    write(protocol_path, protocol)

    corpus_rows = read_jsonl(corpus)
    by_id = {row['metadata']['id']: Document(page_content=row['text'], metadata=row['metadata'])
             for row in corpus_rows}
    tokenizer_path = BASE / TOKENIZER_PATH
    tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def tokenize(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    colbert = colbert_search(root, corpus_rows, holdout['corpus_sha256'], holdout['protocol']['colbert_revision'])
    bm25 = BM25(corpus_rows)
    known_ids = set(by_id)
    packets = []
    for qid, question in development_queries(holdout).items():
        ranked = {arm: [by_id[pid] for pid in search(question, CANDIDATES)]
                  for arm, search in (('colbert', colbert), ('bm25', bm25.search))}
        packets.append({'question_id': qid, **prompts_for_query(question, ranked, tokenize, known_ids)})
    bm25.db.close()
    experiment = {
        'schema': 'rag-m5-development-dry-run-v1', 'analysis_plan_sha256': file_digest(protocol_path),
        'corpus_sha256': file_digest(corpus), 'development_holdout_sha256': HOLDOUT_SHA256,
        'tokenizer_sha256': file_digest(tokenizer_path), 'prepared_prompt_count': len(ARMS) * len(packets),
        'requests_sha256': digest(packets), 'network_inference_calls': 0, 'rows': packets,
    }
    write(args.output / 'development-prompts.json', experiment)
    print(f'Prepared {experiment["prepared_prompt_count"]} offline development prompts. '
          f'Frozen analysis SHA-256 {experiment["analysis_plan_sha256"]}.')


if __name__ == '__main__':
    main()
