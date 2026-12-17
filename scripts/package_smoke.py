"""Exercise an installed wheel with synthetic Chroma data and mocked inference."""
from argparse import ArgumentParser
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


def exercise(command):
    import chromadb
    from rag_lab.knowledge.paper_registry import PaperRegistry
    from rag_lab.llms.providers import ProviderChatModel

    class FixtureEmbeddings:
        def embed_query(self, query):
            return [1.0, 0.0]

    class FixtureTransport:
        def generate(self, messages, instructions=None):
            citation = re.search(r'\[SOURCE [^\]]+\]', messages[-1]['content'])
            return 'The fixture uses a unit vector. ' + citation.group(), {}

    with TemporaryDirectory(prefix='rag-package-smoke-') as directory:
        root = Path(directory)
        config = root / 'config'
        config.mkdir()
        papers = [{'short_id': 'fixture', 'file': 'fixture.pdf', 'title': 'Synthetic Vector Fixture'}]
        (config / 'papers.json').write_text(json.dumps(papers))
        dense = root / 'data' / 'dense'
        (config / 'runtime.json').write_text(json.dumps({'chroma_path': 'data/dense'}))
        text = 'The synthetic fixture uses a unit vector for retrieval in this smoke check.'
        meta = PaperRegistry(papers).enrich({'source': 'fixture.pdf', 'page': 1}, text)
        db = chromadb.PersistentClient(path=str(dense))
        db.get_or_create_collection('langchain').add(
            ids=[meta['id']], documents=[text], embeddings=[[1.0, 0.0]], metadatas=[meta])
        (dense / 'index_manifest.json').write_text(json.dumps({
            'schema': 'dense-index-v1', 'collection': 'langchain', 'chunks': 1,
            'corpus_sha256': 'fixture', 'model': 'fixture',
            'embedding_spec': {'provider': 'sentence_transformers', 'model': 'fixture', 'model_path': 'fixture'},
        }))
        subprocess.run([command, '--help'], cwd=root, check=True, capture_output=True)
        missing = subprocess.run([command, 'doctor', '--artifact-root', str(root / 'missing')],
                                 cwd=root, capture_output=True)
        assert missing.returncode == 1

        model = ProviderChatModel(provider='gemini', model_name='fixture', transport=FixtureTransport())
        spec = {'provider': 'sentence_transformers', 'model': 'fixture', 'model_path': 'fixture'}

        def mocked_console(*args):
            buffer = StringIO()
            with (patch.object(sys, 'argv', [command, *args]), redirect_stdout(buffer),
                  patch('rag_lab.llms.factory.build_chat_model', return_value=model),
                  patch('rag_lab.evaluation.generate.build_chat_model', return_value=model),
                  patch('rag_lab.retrieval.local_embeddings.LocalEmbeddings', return_value=FixtureEmbeddings()),
                  patch('rag_lab.retrieval.local_embeddings.specification', return_value=spec)):
                try:
                    runpy.run_path(command, run_name='__main__')
                except SystemExit as exc:
                    assert exc.code == 0
            return buffer.getvalue()

        readiness = mocked_console('doctor', '--artifact-root', str(root))
        assert json.loads(readiness)['dense']['chunks'] == 1
        question = 'What vector does the fixture use?'
        answer = json.loads(mocked_console('ask', '--artifact-root', str(root), '--provider', 'gemini',
                                           '--model', 'fixture', question))
        assert answer['generation_status'] == 'answered'
        assert answer['sources'][0]['id'] == meta['id']
        assert answer['sources'][0]['pdf_page_number'] == 2
        dataset = root / 'eval.json'
        dataset.write_text(json.dumps({'questions': [{'id': 'sample', 'question': question,
                                                       'source_documents': ['fixture']}]}))
        generation, scores, batch = (str(root / path) for path in ('generation.jsonl', 'scores.jsonl', 'batch'))
        assert 'Generated: 1' in mocked_console('benchmark', 'generate', '--root', str(root), '--eval-set', str(dataset),
                                                '--output', generation, '--strategies', 'naive', '--provider',
                                                'gemini', '--model', 'fixture')
        subprocess.run([command, 'benchmark', 'batch', 'prepare', '--generation', generation,
                        '--output', scores, '--directory', batch], cwd=root, check=True, capture_output=True)
        row_id, = json.loads((Path(batch) / 'prepared.json').read_text())['requests']
        fixture_scores = {'faithfulness': 1, 'answer_correctness': 1, 'answer_relevance': 1,
                          'citation_support': 1, 'reason': 'The synthetic passage supports the answer.'}
        fixture_response = {'candidates': [{'content': {'parts': [{'text': json.dumps(fixture_scores)}]},
                                            'finishReason': 'STOP'}]}
        results = root / 'batch-results.jsonl'
        results.write_text(json.dumps({'row_id': row_id, 'response': fixture_response}) + '\n')
        subprocess.run([command, 'benchmark', 'batch', 'import', '--results', str(results), '--directory', batch],
                       cwd=root, check=True, capture_output=True)
        summary = root / 'report.json'
        subprocess.run([command, 'benchmark', 'report', '--generation', generation, '--judgments', scores,
                        '--output', str(summary)], cwd=root, check=True, capture_output=True)
        assert json.loads(summary.read_text())['judged_rows'] == 1
        print('Installed wheel passed help, readiness, cited query, and offline benchmark checks.')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('command', type=lambda p: str(Path(p).resolve()))
    args = parser.parse_args()
    for name in ('RAG_CHROMA_PATH', 'RAG_CHROMA_COLLECTION', 'RAG_COLBERT_ROOT'):
        os.environ.pop(name, None)
    exercise(args.command)
