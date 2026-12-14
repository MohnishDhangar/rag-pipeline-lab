import json
from pathlib import Path

from langchain_core.documents import Document
from tokenizers import Tokenizer
from tokenizers.models import WordLevel

from rag_lab.evaluation.experiment import file_digest
from rag_lab.evaluation.m5 import digest, parse, seal, verify
from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.strategies.bounded_repair import SelectedEvidenceStrategy, TOKENIZER_PATH


def test_reviewed_pilot_emits_blinded_exact_paired_bodies(tmp_path, monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / 'scripts/holdout_20261210'
    monkeypatch.syspath_prepend(str(scripts))
    import prepare_comparison_pilot as pilot

    paper = {'short_id': 'alpha', 'file': 'alpha.pdf', 'title': 'Alpha'}
    question = 'What pressure does Alpha report?'
    passage = 'The measured pressure was 15 Pa.'
    meta = PaperRegistry([paper]).enrich({'source': 'alpha.pdf', 'page': 0, 'pdf_sha256': digest('pdf')}, passage)
    row = {'text': passage, 'metadata': meta}
    ref = dict(version='fixture', question_id='q', question=question, source_family='alpha', answerability='answerable',
               facets=[dict(id='f', claim='PRIVATE REFERENCE', sufficient_sets=[['s']])],
               spans=[dict(id='s', paper_id='alpha', physical_pdf_page=1, pdf_sha256=digest('pdf'),
                           quote='15 Pa', passage_ids=[meta['id']])], criteria=['Use the stated unit.'])
    for d in ('config', 'data', 'review'):
        (tmp_path / d).mkdir()
    (tmp_path / 'config/papers.json').write_text(json.dumps([paper]))
    corpus = tmp_path / 'data/corpus.jsonl'
    corpus.write_text(json.dumps(row) + '\n')
    drafts_path = tmp_path / 'review/reference-drafts.json'
    drafts_path.write_text(json.dumps(dict(schema='rag-m5-reference-drafts-v1', questions=[dict(
        reference=ref, reference_sha256=digest(ref), paper_ids=['alpha'], premise_reversal=False)])))
    tok = tmp_path / TOKENIZER_PATH
    tok.parent.mkdir(parents=True)
    Tokenizer(WordLevel({'[UNK]': 0}, unk_token='[UNK]')).save(str(tok))
    generator = dict(project='fixture', model='fixture', expected_revision='fixture', thinking_level='LOW',
                     max_output_tokens=512)
    plan = seal(pilot.SCHEMA, dict(reference_drafts_sha256=file_digest(drafts_path), generator=generator,
                                  input_bindings={'corpus_sha256': file_digest(corpus)},
                                  limits=dict(candidates=20, context_passages=6, bge_wordpieces=4000),
                                  prompt_template=SelectedEvidenceStrategy(None, None, 'test').prompt.messages[0].prompt.template))
    monkeypatch.setattr(pilot, 'BASE', tmp_path)
    monkeypatch.setattr(pilot, 'pilot_plan', lambda root: plan)
    monkeypatch.setattr(pilot, 'development', lambda: dict(papers=[], pdf_sha256s=set(), question_texts=set()))

    class FixtureIndex:
        id_to_metadata = {'doc': meta}

        def similarity_search(self, query, **options):
            return [Document(page_content=passage, metadata=meta)]

    monkeypatch.setattr(pilot, 'load_colbert', lambda *args: (FixtureIndex(), None))
    reviews = [dict(schema='rag-m5-draft-reference-review-v1', reviewer=name,
                    reference_drafts_sha256=file_digest(drafts_path), questions=[
                        dict(id='q', reference_sha256=digest(ref), accepted=True, reviewed_at='fixture time')])
               for name in ('fixture first reviewer', 'fixture second reviewer')]
    out = tmp_path / 'paired'
    pilot.prepare_reviewed(tmp_path, plan, reviews, out)
    packet, mapping = parse(out / 'requests.json'), parse(out / 'mapping.private.json')
    assert verify(packet, 'rag-m5-generation-requests-v1') == mapping['request_identity']
    assert {r['arm'] for r in mapping['rows']} == {'colbert', 'bm25'}
    assert len({r['id'] for r in packet['requests']}) == 2
    for request in packet['requests']:
        prompt = json.loads(request['body'])['contents'][0]['parts'][0]['text']
        assert passage in prompt and question in prompt and 'PRIVATE REFERENCE' not in prompt
        assert 'arm' not in request
    assert len({r['body'] for r in packet['requests']}) == 1
