"""Local operator session over a verified collection. Only explicit exports are saved."""
from textwrap import fill

from rag_lab.copilot.bundles import active_root
from rag_lab.copilot.reading import guide
from rag_lab.copilot.records import make_record, save_record
from rag_lab.copilot.scope import Query
from rag_lab.copilot.local_modes import open_local

CELL_LABELS = {'located': 'search match', 'incomplete': 'no clear match',
               'conflicting': 'possible conflict', 'ambiguous': 'ambiguous',
               'value': 'quantity search match', 'related': 'related wording · search match',
               'check': 'check the source', 'gap': 'no clear match'}


def printable(text):
    """PDF text and titles are untrusted, including terminal escape sequences."""
    return ''.join(c if c.isprintable() or c == '\n' else ' ' for c in text)


def explore(store, backend, *, options=None):
    root, identity = active_root(store)
    return session(store, open_local(root, backend, identity, options))


def session(store, engine, *, hosted=False):
    root, identity = active_root(store)
    if identity != engine.record['identity']:
        raise ValueError('The active collection changed. Restart the session.')
    if hosted:
        from rag_lab.copilot.personal import Refused
        recoverable = (Refused,)
    else:
        recoverable = ()
    selected, last, result = (), (), None
    kind = 'Hosted query' if hosted else 'Local'
    print(f'{kind} {engine.backend} search · {len(engine.titles)} papers · generated answers disabled')
    print('Ask a question or enter /papers [words], /use ID ID, /reset, /show N, /save FILE or /quit.')
    while True:
        try:
            line = input('[' + (', '.join(selected) or 'all papers') + '] › ').strip()
        except (KeyboardInterrupt, EOFError):
            print()
            return
        if line == '/quit':
            return
        if not line:
            continue
        if active_root(store) != (root, identity):
            raise ValueError('Collection changed. Restart the session to verify the new version.')
        command, *args = line.split()
        if command == '/papers':
            for key, title in sorted(engine.titles.items()):
                if all(q.casefold() in (key + ' ' + title).casefold() for q in args):
                    print(f'{key}  {printable(title)}')
        elif line == '/reset':
            selected, last, result = (), (), None
        elif command == '/use':
            if not 1 <= len(args) <= 6 or len(set(args)) != len(args) or not set(args) <= engine.titles.keys():
                print('Choose one to six distinct IDs from /papers. Selection unchanged.')
                continue
            selected, last = tuple(args), ()
        elif command == '/save':
            if not last:
                print('Search before saving a source record.')
                continue
            if not args:
                print('Use /save FILE to save the question and displayed passages privately.')
                continue
            record = make_record(engine, result)
            try:
                save_record(line.split(maxsplit=1)[1], record)
            except OSError:
                print('Choose a new file in a writable directory.')
                continue
            print('Saved a private source record. Use verify-record to recheck the pages.')
        elif command == '/show':
            if len(args) != 1 or args[0] not in {str(i) for i in range(1, len(last)+1)}:
                print('Choose a passage number from the latest result.')
                continue
            p = last[int(args[0])-1]
            page = engine.page(p)
            print(f'{printable(p.title)} · PDF page {p.page} · characters {p.start}–{p.end}')
            print(printable(page[p.start:p.end]))
        elif line.startswith('/'):
            print('Available commands are /papers [words], /use ID ID, /reset, /show N, /save FILE and /quit.')
        else:
            try:
                query = Query(question=line, selected=selected)
            except ValueError:
                print('Enter a visible question of up to 2,048 characters.')
                continue
            try:
                result = engine.search(query, allowed=engine.titles)
            except recoverable as error:
                last, result = (), None
                print(str(error))
                continue
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if active_root(store) != (root, identity):
                raise ValueError('Collection changed. Restart the session to verify the new version.')
            last = result.passages
            if result.notice:
                print(result.notice)
            if result.request.unresolved_scope:
                continue
            selected = result.request.paper_ids
            print('Search matches · Check the units and experimental conditions on the original page.')
            numbers = {p.id: i for i, p in enumerate(last, 1)}
            for row in guide(result):
                links = ' '.join(f'[{numbers[h.passage_id]}]' for h in row.leads)
                print(f'{row.paper_id} · {printable(row.property)} · {CELL_LABELS[row.status]} {links}')
                print(f'  {row.reason}')
                for lead in row.leads:
                    n = numbers[lead.passage_id]
                    print(f'  [{n}] PDF page {last[n-1].page} · {lead.start}–{lead.end}')
                    print('  ' + printable(lead.text))
            for i, p in enumerate(last, 1):
                engine.page(p)
                preview = ' '.join(printable(p.text).split())
                print(f'[{i}] {printable(p.title)} · PDF page {p.page}')
                print(fill(preview, width=90, max_lines=3, placeholder=' …'))
