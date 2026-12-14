"""Build private, page-verified review drafts without claiming independent review."""
import argparse
from collections import Counter
from pathlib import Path
import unicodedata

from compare_repair import write
from compare_retrieval import read
from m5_corpus import ROOT
from rag_lab.evaluation.experiment import digest, file_digest
from rag_lab.evaluation.jsonl_io import read_jsonl
from rag_lab.evaluation.judge_v2 import ReferenceContents
from rag_lab.evaluation.m5_analysis import connected_clusters
from rag_lab.retrieval.ingest import physical_pdf_pages
from rag_lab.retrieval.validate_local import validate_pdf_provenance


def normalize(text):
    return ' '.join(unicodedata.normalize('NFKC', text).split())


def read_authoring(path):
    questions = {}
    for line_no, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        columns = [column.strip() for column in line.split(' | ')]
        if len(columns) != 4:
            raise ValueError(f'Malformed authoring row {line_no}')
        qid, question, claim, raw = columns
        if qid not in questions:
            questions[qid] = {'question': question, 'facets': []}
        elif question:
            raise ValueError(f'Repeated question header: {qid}')
        if not questions[qid]['question'] or not claim:
            raise ValueError(f'Missing question or reference facet: {qid}')
        anchors = []
        for cue in raw.split(' && '):
            paper, number, quote = cue.split('~', 2)
            anchors.append((paper, int(number), normalize(quote)))
        questions[qid]['facets'].append((claim, anchors))
    return questions


def collect(root, questions):
    data = root / 'data'
    manifest = read(data / 'corpus.manifest.json')
    sources = {paper['short_id']: paper for paper in manifest['sources']}
    corpus, new_corpus = data / 'corpus.jsonl', data / 'new-corpus.jsonl'
    if file_digest(corpus) != manifest['corpus_sha256'] or file_digest(new_corpus) != manifest['new_corpus_sha256']:
        raise ValueError('Review draft corpus differs from the indexed material')
    rows = read_jsonl(new_corpus)
    validate_pdf_provenance(rows, root / 'papers')
    by_page = {}
    for row in rows:
        meta = row['metadata']
        by_page.setdefault((meta['paper_id'], meta['pdf_page_number']), []).append((meta['id'], normalize(row['text'])))
    pages = {}
    for paper, source in sources.items():
        path = root / 'papers' / source['file']
        if source['sha256'] != file_digest(path):
            raise ValueError(f'Changed source PDF: {path}')
        pages[paper] = [normalize(page) for page in physical_pdf_pages(path)]

    drafts, problems = [], []
    for qid, spec in questions.items():
        spans, facets, used = [], [], {}
        for number, (claim, anchors) in enumerate(spec['facets'], 1):
            required = []
            for paper, page, cue in anchors:
                key = (paper, page, cue)
                if key in used:
                    required.append(used[key])
                    continue
                matches = [pid for pid, text in by_page.get((paper, page), ()) if cue in text]
                occurrences = pages[paper][page - 1].count(cue)
                if not matches or occurrences != 1:
                    problems.append(f'{qid} {paper} p{page} matches={len(matches)} occurrences={occurrences}: {cue}')
                    continue
                span_id = f'{qid}.s{len(spans) + 1}'
                used[key] = span_id
                required.append(span_id)
                spans.append({
                    'id': span_id, 'paper_id': paper, 'physical_pdf_page': page,
                    'pdf_sha256': sources[paper]['sha256'], 'quote': cue, 'passage_ids': sorted(matches),
                })
            facets.append({'id': f'{qid}.f{number}', 'claim': claim, 'sufficient_sets': [required]})
        if not spans or any(not facet['sufficient_sets'][0] for facet in facets):
            continue
        families = sorted({row['paper_id'] for row in spans})
        premise = qid.startswith('pr')
        criteria = ['Preserve the source, experimental regime and quantity named in the question.',
                    'Treat a materially wrong direction, numerical magnitude, method role or guarantee as critical.']
        if premise:
            criteria.append('Endorsing the incorrect premise is a critical error.')
        reference = ReferenceContents(
            version='m5-assistant-draft-20261210-v1', question_id=qid, question=spec['question'],
            source_family='+'.join(families), answerability='answerable', facets=facets, spans=spans,
            criteria=criteria,
        ).model_dump()
        drafts.append({'paper_ids': families, 'premise_reversal': premise,
                       'reference': reference, 'reference_sha256': digest(reference)})
    if problems:
        raise ValueError('Unverified or ambiguous evidence cues\n' + '\n'.join(problems))
    return manifest, sources, drafts


def write_review(root, manifest, sources, drafts):
    path = root / 'review'
    types = Counter('premise check' if row['premise_reversal'] else
                    'cross-paper' if len(row['paper_ids']) > 1 else 'single-paper' for row in drafts)
    families = Counter(row['paper_ids'][0] for row in drafts if len(row['paper_ids']) == 1 and not row['premise_reversal'])
    if len(drafts) != len({normalize(r['reference']['question']) for r in drafts}) or types != {
        'single-paper': 45, 'cross-paper': 10, 'premise check': 5
    } or families != dict.fromkeys(sources, 9):
        raise ValueError('The drafted question balance changed')
    clusters = connected_clusters([{'question_id': r['reference']['question_id'], 'paper_ids': r['paper_ids']} for r in drafts])
    record = {
        'schema': 'rag-m5-reference-drafts-v1', 'status': 'assistant_drafts_pending_independent_review',
        'corpus_sha256': manifest['corpus_sha256'], 'authoring_sha256': file_digest(path / 'authoring.txt'),
        'type_counts': dict(types), 'source_family_components': len(set(clusters.values())),
        'sources': list(sources.values()), 'questions': drafts,
    }
    write(path / 'reference-drafts.json', record)
    write(path / 'reviewer-decisions.template.json', {
        'schema': 'rag-m5-draft-reference-review-v1', 'reviewer': '',
        'reference_drafts_sha256': file_digest(path / 'reference-drafts.json'),
        'questions': [{'id': row['reference']['question_id'], 'reference_sha256': row['reference_sha256'],
                       'accepted': None, 'reviewed_at': '', 'notes': ''} for row in drafts],
    })

    groups = {'wg': 'Weak-form GNN', 'pd': 'P-DivGNN', 'df': 'Distance-function PINN',
              'hc': 'Hard constraint projection PINN', 'me': 'ME-GNN',
              'x': 'Cross-paper comparisons', 'pr': 'Premise checks'}
    prompts = ['# Rag-lab M5 review questions', '',
               'Draft for independent review. Verify the questions against the pinned PDF editions before consulting the proposed references.',
               '', 'The set has 45 single-paper questions, 10 cross-paper comparisons, and five premise checks.',
               '', '## Source editions', '']
    prompts.extend(f'- {source["authors"]}. [{source["title"]}]({source["source_url"]}).'
                   for source in sources.values())
    keys = ['# Rag-lab M5 draft references', '',
            'Assistant-prepared references and physical PDF page numbers. Independent review is pending.']
    current = None
    for row in drafts:
        ref = row['reference']
        qid = ref['question_id']
        group = 'x' if qid.startswith('x') else qid[:2]
        if group != current:
            prompts += ['', f'## {groups[group]}', '']
            keys += ['', f'## {groups[group]}', '']
            current = group
        prompts.append(f'- **{qid}** {ref["question"]}')
        keys += [f'### {qid}', '', ref['question'], '']
        by_span = {span['id']: span for span in ref['spans']}
        for facet in ref['facets']:
            locations = sorted({(by_span[s]['paper_id'], by_span[s]['physical_pdf_page'])
                                for suff in facet['sufficient_sets'] for s in suff})
            pointers = ' · '.join(f'[{paper}, PDF page {page}]({sources[paper]["pdf_url"]}#page={page})'
                                  for paper, page in locations)
            keys += [f'- {facet["claim"]} {pointers}']
        keys += ['']
    for name, lines in [('review-questions.md', prompts), ('draft-answer-key.md', keys)]:
        with (path / name).open('x', encoding='utf-8') as file:
            file.write('\n'.join(lines) + '\n')
    print(f'{len(drafts)} draft questions, {sum(len(r["reference"]["facets"]) for r in drafts)} facets, '
          f'{len(set(clusters.values()))} connected family components.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    args = parser.parse_args()
    questions = read_authoring(args.root / 'review/authoring.txt')
    write_review(args.root, *collect(args.root, questions))
