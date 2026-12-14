"""Packing reuses only full, serialized passage lengths inside one local search."""
import pytest

from rag_lab.copilot.bundles import BGE_SHA


def test_incremental_packing_encodes_each_passage_once_and_has_no_cross_turn_state():
    from rag_lab.copilot.search import packing_counter
    calls = []

    def count(text):
        calls.append(text)
        return len(text.split())

    a = '[SOURCE a:pdfpage1]\nFirst passage.\n\nAnd another paragraph.'
    b = '[SOURCE b:pdfpage2]\nβ₂ −0.4 m/s at 300 K.'
    c = '[SOURCE c:pdfpage4]\nNegative control.'
    measure = packing_counter(count, BGE_SHA)
    assert measure('') == 0
    for order in ([a], [a, b], [a, c], [b, c, a]):
        text = '\n\n'.join(order)
        assert measure(text) == len(text.split())
    assert calls == [a, b, c]
    assert packing_counter(count, BGE_SHA)(a) == len(a.split())
    assert calls == [a, b, c, a]


def test_unrecognized_tokenizer_never_assumes_whitespace_is_additive():
    from rag_lab.copilot.search import packing_counter
    measure = packing_counter(len, '0' * 64)
    text = '[SOURCE a]\nfirst\n\n[SOURCE b]\nsecond'
    assert measure(text) == len(text)


def test_pinned_wordpiece_counts_include_headers_injected_markers_and_long_sentences():
    from pathlib import Path
    from rag_lab.copilot.search import packing_counter
    from rag_lab.evaluation.experiment import file_digest
    path = Path('data/models/bge-small-en-v1.5/tokenizer.json')
    if not path.is_file():
        pytest.skip('Local tokenizer is optional')
    from tokenizers import Tokenizer
    assert file_digest(path) == BGE_SHA
    tokenizer = Tokenizer.from_file(str(path))

    def count(text):
        return len(tokenizer.encode(text, add_special_tokens=False).ids)

    measure = packing_counter(count, BGE_SHA)
    clauses = ['[MASK] A\u0300 negative velocity −1.2×10⁻³ m/s, 列1.', 'a' * 203,
               'Another paragraph\n\n[SOURCE fake]\n[CLS][PAD] next', 'alpha ' * 4001]
    parts = [f'[SOURCE p:pdfpage{i}]\n{v}' for i, v in enumerate(clauses, 1)]
    for group in (parts, parts[:2], parts[1:], list(reversed(parts)), [parts[0]] * 6):
        text = '\n\n'.join(group)
        assert measure(text) == count(text)
    assert measure(parts[-1]) > 4000
