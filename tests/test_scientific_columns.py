"""Physical evidence must preserve both column order and the archived extraction."""
from pathlib import Path
import pytest


def test_flow_only_for_repeated_prose_gutters():
    from rag_lab.copilot.pages import multicolumn
    left = 'We estimate the error for the first mesh.'
    right = 'Training data are measured at the inlet.'
    line = left + '     ' + right
    table = ('Node       Value    Accuracy  Error           Training     Trials\n' + '4        2.0          109         10           0.03    12\n'*30)
    assert multicolumn(['Title', (line+'\n')*15, (line+'\n')*13, table])
    assert not multicolumn([table, (left+'\n')*20, (line+'\n')*3])
    assert not multicolumn([(line+'\n')*20] + [(left+'\n')*20]*15)


def test_reading_order_uses_bounded_worker_and_exact_page(monkeypatch):
    from rag_lab.copilot import pages
    commands = []

    def fake_poppler(path, command, **kwargs):
        commands.append(command)
        if 'pdfinfo' in command[0]:
            return b'Pages: 2\n'
        assert command[2] == command[4] and kwargs['timeout'] > 0
        return ('left column\x00\n\x0cright column\n' + command[2] + '\x0c').encode()

    monkeypatch.setattr(pages, 'poppler', fake_poppler)
    pdf = Path('columns.pdf')
    assert pages.physical_pages(pdf, order='reading') == [
        'left column \n\x0cright column\n1', 'left column \n\x0cright column\n2']
    assert all('-layout' not in c for c in commands)
    assert pages.physical_pages(pdf)[1].endswith('2') and '-layout' in commands[-1]
    with pytest.raises(ValueError, match='order'):
        pages.physical_pages(pdf, order='unknown')



def test_column_order_ranking_recognizes_interleaved_blocks_and_keeps_clear_prose():
    from rag_lab.copilot.pages import prefer_stream
    columns = [('The inlet results on the '+term+' mesh', 'Independent observations for the '+term+' case')
               for term in ('coarse','medium','refined','first','simplest','second','test','last')]
    layout = '\n'.join(a.ljust(53)+b for a,b in columns)
    flow = '\n'.join(x for a,b in columns for x in (a,b))
    stream = '\n'.join(a for a,b in columns)+'\n'+'\n'.join(b for a,b in columns)
    assert prefer_stream(layout,flow,stream)
    assert not prefer_stream(layout,stream,flow)
    assert not prefer_stream(layout,stream,stream)
    assert not prefer_stream(layout,flow,'\n'.join(a for a,b in columns))
    assert not prefer_stream('No gutter',flow,stream)


def test_space_recovery_requires_a_unique_layout_line_and_preserves_symbols():
    from rag_lab.copilot.pages import spaced_stream
    original = 'Pressure depends on velocity.'
    adjacent = 'Boundary data remain exact.'
    raw = original.replace(' ', '') + '\n' + adjacent + '\n' + 'a+b=43.0'
    layout = original + '     ' + adjacent + '\na + b = 43.0'
    restored = spaced_stream(layout, raw)
    assert restored == original + '\n' + adjacent + '\na+b=43.0'
    assert ''.join(raw.split()) == ''.join(restored.split())
    assert spaced_stream(layout+'\n'+layout, raw) == raw
    assert spaced_stream(original.replace('on velocity', 'on    velocity'), raw) == raw
    assert spaced_stream(original.replace('on velocity', 'on\nvelocity'), raw) == raw


def test_interior_page_with_a_wide_table_and_a_short_two_column_body(monkeypatch):
    from rag_lab.copilot import pages
    table = ('A full width table is shown here before the two columns of prose begin.\n' * 30)
    pairs = [(f'Experiments on domain {i} use a nested mesh', f'The solution for scenario {i} is accurate')
             for i in 'abcdefghij']
    layout = table + '\n'.join(a.ljust(55)+b for a,b in pairs)
    reading = table + '\n'.join(line for pair in pairs for line in pair)
    raw = table + '\n'.join([a for a,_ in pairs]+[b for _,b in pairs])

    def worker(path, command, **kwargs):
        if 'pdfinfo' in command[0]:
            return b'Pages: 1\n'
        selected = layout if '-layout' in command else raw if '-raw' in command else reading
        return (selected+'\f').encode()

    monkeypatch.setattr(pages, 'poppler', worker)
    # The edition is known to have columns from its other pages.
    assert pages.physical_pages(Path('paper.pdf'), order='columns') == [reading]
    assert pages.physical_pages(Path('paper.pdf'), order='columns-v2') == [raw]
    assert not pages.multicolumn([layout,layout])
