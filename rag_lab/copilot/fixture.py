"""Deterministic, synthetic research cards. No pretrained model or private file needed."""
import json
from hashlib import sha256
from pathlib import Path
import tempfile
from textwrap import wrap

from rag_lab.copilot.bundles import CORPUS, PAPERS, stage, switch, write
from rag_lab.copilot.pages import physical_pages
from rag_lab.evaluation.experiment import file_digest
from rag_lab.knowledge.paper_registry import PaperRegistry

SAMPLES = (
    ('alder', 'Alder Flow', 'Alder', [
        'Training protocol. The cavity experiment used 50 sampling points. A no-slip boundary condition was imposed at the walls.',
        'Sensitivity study. The channel experiment used 120 sampling points. The temperature change was -5 K. '
        'No pressure observations were supplied.']),
    ('birch', 'Birch Basin', 'Birch', [
        'Setup. The cavity experiment used 80 sampling points. The test set had 30 additional points. '
        'The time step was 0.5 s.',
        'Boundary conditions. The cavity experiment used periodic boundary conditions. Training time was 42 s.']),
    ('cedar', 'Cedar Transport', 'Cedar', [
        'Transport study. The cavity experiment used 12 sampling points. '
        'We placed a sensor at the center of each of twelve equal regions and kept the sensor '
        'locations fixed as we refined the grid. We trained the model on the first half of each '
        'record and set aside the other half for validation. '
        'Grid sensitivity. On the coarsest grid, the model smoothed the peak near the outlet. '
        'Refining the grid reduced the error there but had little effect near the inlet. '
        'We repeated the fit with one sensor removed at a time. The largest change occurred '
        'when we removed the sensor closest to the outlet. '
        'The validation records came from the same cavity. A separate experiment would be '
        'needed to test whether these findings extend to other geometries.']),
)


def _pdf(title, texts):
    """Tiny, deterministic PDF 1.4 with standard embedded page content streams."""
    def literal(s):
        return s.replace('\\', '\\\\').replace('(', '\\(').replace(')', '\\)')

    kids = ' '.join(f'{4+2*i} 0 R' for i in range(len(texts)))
    bodies = ['<< /Type /Catalog /Pages 2 0 R >>',
              f'<< /Type /Pages /Count {len(texts)} /Kids [{kids}] >>',
              '<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>']
    for i, text in enumerate(texts):
        stream = ('0.09 0.23 0.26 rg BT /F 12 Tf 50 735 Td (FIELD NOTES   /   SYNTHETIC DATA) Tj '
                  f'/F 24 Tf 0 -55 Td ({literal(title)}) Tj /F 13 Tf 0 -26 Td ' +
                  ''.join('0 -22 Td (' + literal(line) + ') Tj ' for line in wrap(text, 73)) +
                  f'ET BT /F 10 Tf 50 40 Td (Research fixture     /     Page {i+1}) Tj ET\n')
        bodies.extend(['<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] '
                       f'/Resources << /Font << /F 3 0 R >> >> /Contents {5+2*i} 0 R >>',
                       f'<< /Length {len(stream)} >>\nstream\n{stream}endstream'])
    pdf = '%PDF-1.4\n'
    offsets = []
    for number, obj in enumerate(bodies, 1):
        offsets.append(len(pdf))
        pdf += f'{number} 0 obj\n{obj}\nendobj\n'
    xref = len(pdf)
    pdf += f'xref\n0 {len(bodies)+1}\n0000000000 65535 f \n'
    pdf += ''.join(f'{pos:010} 00000 n \n' for pos in offsets)
    pdf += f'trailer\n<< /Size {len(bodies)+1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n'
    return pdf.encode('ascii')


def make_source(root):
    from tokenizers import Tokenizer, models, pre_tokenizers
    for name in ('config', 'data', 'papers'):
        (root / name).mkdir(mode=0o700)
    papers = [dict(short_id=k, title=t, file=k + '.pdf', aliases=[a]) for k, t, a, _ in SAMPLES]
    registry = PaperRegistry(papers)
    write(root / PAPERS, papers)
    with (root / CORPUS).open('x') as stream:
        for key, title, _, texts in SAMPLES:
            pdf = root / 'papers' / (key + '.pdf')
            pdf.write_bytes(_pdf(title, texts))
            for index, page in enumerate(physical_pages(pdf)):
                start = page.index(texts[index].split()[0], page.index(title) + len(title))
                end = len(page[:page.rindex('Research fixture')].rstrip())
                excerpt = page[start:end]
                meta = registry.enrich(dict(source=pdf.name, page=index, pdf_sha256=file_digest(pdf),
                                            char_start=start, char_end=end), excerpt)
                stream.write(json.dumps(dict(text=excerpt, metadata=meta)) + '\n')
    # A deliberately tiny tokenizer for interface fixtures only. Never qualify on this.
    model = Tokenizer(models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
    model.pre_tokenizer = pre_tokenizers.Whitespace()
    model.save(str(root / 'fixture-tokenizer.json'))


def install_fixture(store, version='demo-1'):
    store = Path(store)
    store.mkdir(exist_ok=True, mode=0o700, parents=True)
    with tempfile.TemporaryDirectory(dir=store) as temp:
        source = Path(temp)
        make_source(source)
        record = stage(store, version, source, [source / 'papers'], source / 'fixture-tokenizer.json',
                       fixture=True)
    switch(store, version)
    return record


def synthetic_editions():
    """A manifest flag alone must never grant demo readers access to real PDFs."""
    return {k: sha256(_pdf(title, texts)).hexdigest() for k, title, _, texts in SAMPLES}
