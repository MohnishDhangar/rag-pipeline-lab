"""Assemble blinded judge requests for a reviewed pilot using its own frozen analysis plan."""
import argparse
from pathlib import Path

from m5_study import corpus_rows, output_pair
from rag_lab.evaluation.experiment import digest, file_digest
from rag_lab.evaluation.m5 import JUDGE_MODEL, cloud_environment, judge_packets, parse, verify


def prepare(root, receipts, dispositions, output):
    plan = parse(root / 'plan.json')
    verify(plan, 'rag-comparison-feasibility-plan-v1')
    generation = root / 'generation'
    cohort = parse(generation / 'cohort.private.json')
    if (digest(plan) != cohort['analysis_plan_sha256']
            or file_digest(root / 'data/corpus.jsonl') != cohort['corpus_sha256']):
        raise ValueError('The pilot plan or corpus differs from the reviewed cohort')
    packet = parse(generation / 'requests.json')
    environment = cloud_environment(packet['environment']['project'], JUDGE_MODEL, JUDGE_MODEL)
    records = judge_packets(cohort, packet, parse(generation / 'mapping.private.json'), parse(receipts),
                            parse(dispositions), corpus_rows(root)[1], plan, environment)
    output_pair(output, ('requests.json', 'mapping.private.json'), records)


if __name__ == '__main__':
    import os
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['root', 'receipts', 'dispositions', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    prepare(args.root, args.receipts, args.dispositions, args.output)
