"""Local UI smoke test; generation is never triggered."""
import pytest
from pathlib import Path


def test_dashboard_exposes_current_policies():
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(Path(__file__).resolve().parents[1]/'dashboard/app.py').run(timeout=20)
    assert not app.exception
    strategies=next(x for x in app.selectbox if x.label=='Strategy')
    assert {'dense_mmr','heuristic_controller','learned_router','crag'}.issubset(strategies.options)
    strategies.select('heuristic_controller').run()
    assert not app.exception
    backend=next(x for x in app.selectbox if x.label=='Retrieval backend')
    assert backend.options==['dense']


def test_dashboard_submits_with_selected_api_model(monkeypatch):
    pytest.importorskip('streamlit')
    from streamlit.testing.v1 import AppTest

    monkeypatch.delenv('RAG_GPT_MODEL', raising=False)
    monkeypatch.setenv('RAG_LLM_PROVIDER', 'gemini')
    monkeypatch.setenv('RAG_GEMINI_MODEL', 'fixture-model')
    monkeypatch.setattr('rag_lab.core.factory.create_backend', lambda *args: object())
    models = []

    def model(**settings):
        models.append(settings)
        return object()

    class Result:
        def to_dict(self):
            return {'answer': 'Fixture answer', 'strategy': 'naive', 'contexts': [], 'sources': [],
                    'latency_ms': 1, 'generation_status': 'answered'}

    class Pipeline:
        def run_with_trace(self, question):
            assert question == 'What does the fixture measure?'
            return Result()

    monkeypatch.setattr('rag_lab.llms.factory.build_chat_model', model)
    monkeypatch.setattr('rag_lab.core.factory.build_pipeline', lambda *a, **kw: Pipeline())
    app = AppTest.from_file(Path(__file__).resolve().parents[1] / 'dashboard/app.py').run(timeout=20)
    app.text_area[0].set_value('What does the fixture measure?').run()
    app.button[0].click().run()
    assert not app.exception and not app.error
    assert models == [{'provider': 'gemini', 'model': 'fixture-model'}]
