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
