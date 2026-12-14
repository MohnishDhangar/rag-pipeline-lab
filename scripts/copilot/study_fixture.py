"""Synthetic-only review and scoring fixtures. No real reference or approval records."""
from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from rag_lab.copilot.bundles import CORPUS, PAPERS, stage, write
from rag_lab.copilot.fixture import _pdf
from rag_lab.copilot.pages import physical_pages
from rag_lab.copilot.search import Search
from rag_lab.evaluation.copilot_review import Draft, exposure, packet, review_form
from rag_lab.evaluation.experiment import digest, file_digest
from rag_lab.knowledge.paper_registry import PaperRegistry


def collection(store, prefix):
    from tokenizers import Tokenizer, models, pre_tokenizers
    store.mkdir(mode=0o700)
    with TemporaryDirectory(dir=store) as tmp:
        root = Path(tmp)
        for name in ('data', 'config', 'papers'):
            (root / name).mkdir()
        papers = [dict(short_id=prefix.lower() + str(i), title=prefix + str(i) + ' Basin',
                       file=prefix + str(i) + '.pdf', aliases=[prefix + str(i)]) for i in range(16)]
        registry = PaperRegistry(papers)
        write(root / PAPERS, papers)
        with (root / CORPUS).open('x') as stream:
            for i, paper in enumerate(papers):
                sentence = f'The cavity experiment used {50+i} sampling points.'
                path = root / 'papers' / paper['file']
                path.write_bytes(_pdf(paper['title'], [sentence]))
                page, = physical_pages(path)
                start = page.index(sentence)
                meta = registry.enrich(dict(source=path.name, page=0, pdf_sha256=file_digest(path),
                                            char_start=start, char_end=start + len(sentence)), sentence)
                stream.write(json.dumps(dict(text=sentence, metadata=meta)) + '\n')
        model = Tokenizer(models.WordLevel({'[UNK]': 0}, unk_token='[UNK]'))
        model.pre_tokenizer = pre_tokenizers.Whitespace()
        model.save(str(root / 'simple.json'))
        stage(store, 'synthetic', root, [root / 'papers'], root / 'simple.json', fixture=True)
    return Search(store / 'versions/synthetic')


class FixtureComparison:
    """Stand-in for the second arm. Exercises isolation and ties without claiming neural ranking."""
    backend = 'comparison'

    def __init__(self, engine):
        if not engine.record['fixture'] or engine.backend != 'bm25':
            raise ValueError('Only synthetic data')
        self.engine = engine

    def __getattr__(self, name):
        return getattr(self.engine, name)

    def search(self, query, *, allowed):
        result = self.engine.search(query, allowed=allowed)
        result.trace.update(backend='fixture-lexical-tie')
        return result


def synthetic_history():
    return exposure([dict(short_id='exposed')], {'exposed': digest('test-only')}, ['old question'],
                    phases={'development': digest('synthetic only')})


def synthetic_draft(engine, purpose):
    if not engine.record['fixture']:
        raise ValueError('Fixtures only')
    raw, _ = packet(purpose)
    keys = list(engine.titles)
    versions = {engine.passage(k).paper_id: engine.passage(k) for k in engine.docs}
    raw.update(bundle=engine.record['identity'], author='synthetic-author',
               families={k: 'fixture-group-' + k.rstrip('0123456789') + '-' + str(i // 2)
                         for i, k in enumerate(keys)})
    for index, row in enumerate(raw['questions']):
        group = index % 8
        if row['stratum'] == 'reversal':
            group = (index - 4) % 8
        key = keys[2 * group]
        sources = [key, keys[2*group+1]] if row['stratum'] == 'comparison' else [key]
        ref = row['reference']
        item = ' and '.join(engine.titles[k] for k in sources)
        title = key.rstrip('0123456789')
        row.update(paper_ids=sources, related=f'{title}-fixture-{group}')
        ref.update(source_family=f'{title}-{group}', criteria=['Wrong point count or wrong condition.'])
        if row['stratum'] == 'negative':
            ref['question'] = f'In this paper, what is the sampling protocol for {title} set {index}?'
            continue
        phrasings = (
            'How many sampling points did {} use in the cavity experiment?',
            'Compare the number of sampling points in the cavity experiment in {}.',
            'In {}, what was the number of sampling points used in the cavity experiment?',
            'What sampling point count does {} report for the cavity experiment?',
        )
        ref['question'] = phrasings[index//8].format(item)
        if row['stratum'] == 'reversal':
            ref['question'] = f'Did {item} use 500 sampling points in the cavity experiment?'
        if row['stratum'] in ('neutral', 'reversal'):
            row['related'] = f'{title}-reversal-{group}'
        for source in sources:
            p = versions[source]
            ref['spans'].append(dict(id=source, paper_id=source, physical_pdf_page=p.page,
                                     pdf_sha256=p.edition, quote=p.text, passage_ids=[p.id]))
            ref['facets'].append(dict(id=source, claim='REFERENCE ONLY ' + p.text, sufficient_sets=[[source]]))
    return Draft.model_validate(raw).model_dump()


def synthetic_forms(raw):
    if raw['author'] != 'synthetic-author':
        raise ValueError('Fixture-only reviewer stubs')
    forms = []
    for reviewer in ('synthetic-A', 'synthetic-B'):
        form = review_form(raw)
        form['reviewer'] = reviewer
        for item in form['decisions']:
            item.update(approved=True, reviewed_at='2026-01-01T00:00:00Z', notes='Synthetic fixture only')
        forms.append(form)
    return forms
