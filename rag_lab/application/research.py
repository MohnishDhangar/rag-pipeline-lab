"""Loopback ASGI front end for the private research service. No administration routes."""
from __future__ import annotations

from base64 import b64encode
from contextlib import asynccontextmanager

from hashlib import sha256
import hmac
import json
import logging
import os
from pathlib import Path
import time
from urllib.parse import parse_qs, urlsplit

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from pydantic import ValidationError
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import HTMLResponse, PlainTextResponse, RedirectResponse, Response
from starlette.routing import Route
from starlette.concurrency import run_in_threadpool

from rag_lab.application.research_access import Denied, Research, SearchBusy, Unavailable
from rag_lab.copilot.bundles import verify_search_bundle
from rag_lab.copilot.pages import poppler
from rag_lab.copilot.reading import guide
from rag_lab.copilot.records import make_record

ASSETS = Path(__file__).with_name('research_ui')
CONTROLS = (ASSETS / 'reader.js').read_bytes()
INTEGRITY = 'sha256-' + b64encode(sha256(CONTROLS).digest()).decode()
TEMPLATES = Environment(loader=FileSystemLoader(ASSETS), autoescape=select_autoescape(),
                        undefined=StrictUndefined, trim_blocks=True, lstrip_blocks=True)
FEEDBACK = ('wrong_passage', 'missing_evidence', 'wrong_page', 'wrong_quotation', 'helpful')
LOG = logging.getLogger('rag_lab.research')
SECURITY = {
    'Cache-Control': 'no-store, private', 'Pragma': 'no-cache', 'Vary': 'Cookie',
    'X-Content-Type-Options': 'nosniff', 'Referrer-Policy': 'same-origin',
    'Cross-Origin-Resource-Policy': 'same-origin', 'X-Frame-Options': 'DENY',
    'Content-Security-Policy': "default-src 'none'; style-src 'self'; img-src 'self'; "
                               "base-uri 'none'; form-action 'self'; frame-ancestors 'none'",
}


def render(template, **context):
    return HTMLResponse(TEMPLATES.get_template(template + '.html').render(**context))


def marked(passage, rows):
    """Text runs for autoescaped templates. Keep all original whitespace and offsets."""
    spans = sorted({(lead.start - passage.start, lead.end - passage.start)
                    for item in rows for lead in item.leads if lead.passage_id == passage.id})
    pos = 0
    for start, end in spans:
        yield False, passage.text[pos:start]
        yield True, passage.text[start:end]
        pos = end
    yield False, passage.text[pos:]


def turn_view(access, turn):
    result = turn.result
    session = access.session
    rows = guide(result)
    papers = {row.paper_id: access.engine.titles[row.paper_id] for row in rows}
    snippets = {p.id: dict(p=p, url=f'/excerpt/{turn.trace_id}/{session.passage_ref(turn.trace_id, p.id)}',
                           parts=list(marked(p, rows)), n=i) for i, p in enumerate(result.passages, 1)}
    fields = {}
    for row in rows:
        fields.setdefault(row.property, {})[row.paper_id] = dict(
            status=row.status, reason=row.reason,
            links=[dict(**snippets[h.passage_id], lead=h) for h in row.leads])
    return dict(trace=turn.trace_id, question=turn.question, papers=papers, fields=fields,
                clarify=result.request.ambiguity, comparison=result.request.comparison, notice=result.notice,
                gaps=sum(r.status == 'gap' for r in rows), cautions=sum(r.status == 'check' for r in rows),
                words=result.trace['context_wordpieces'], digest=result.trace['context_sha256'],
                hits=sum(c['requested'] for c in result.trace['lookups']),
                scoped=bool(result.request.paper_ids),
                missing=[access.engine.titles[p] for p in result.missing],
                feedback=session.feedback.get(turn.trace_id), snippets=snippets, answer=turn.answer)


def feedback(service, access, turn, category):
    if category not in FEEDBACK or (category == 'wrong_quotation' and not turn.answer):
        raise Denied()
    entry = dict(trace=turn.trace_id, reason=category, time=int(time.time()))
    path = service.store / 'feedback.jsonl'
    flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW
    fd = os.open(path, flags, 0o600)
    try:
        st = os.fstat(fd)
        if st.st_mode & 0o077 or st.st_uid != os.getuid() or st.st_nlink != 1:
            raise Unavailable()
        os.write(fd, (json.dumps(entry) + '\n').encode())
        os.fsync(fd)
    finally:
        os.close(fd)
    access.session.feedback[turn.trace_id] = category


def protected(service, sid, action, params, form):
    with service.session(sid).lock:
        access = service.authorize(sid)
        session, engine = access.session, access.engine
        ctx = dict(allowed=access.allowed, csrf=session.csrf, fixture=service.fixture, principal=session.principal,
                   backend=engine.backend, comparisons=access.policy.comparisons, local=service.local_operator)
        if action in {'search', 'logout', 'feedback', 'reset', 'quote', 'record'}:
            if not hmac.compare_digest(form.get('csrf', [''])[0].encode(), session.csrf.encode()):
                raise Denied()
        if action == 'logout':
            service.logout(sid)
            return None
        if action == 'record':
            if not service.local_operator:
                raise Denied()
            turn = access.turn(params['trace'])
            if not turn.result.passages:
                raise Denied()
            try:
                payload = make_record(engine, turn.result)
            except (ValueError, OSError, IndexError):
                service.suspend(engine)
                raise Unavailable() from None
            service.recheck(sid, access)
            return Response(json.dumps(payload, ensure_ascii=False, indent=2), media_type='application/json',
                            headers={'Content-Disposition': 'attachment; filename="sources.json"'})
        if action in {'pdf', 'excerpt', 'preview'}:
            p = access.passage(params['trace'], params['ref'])
            try:
                path = engine.pdf_path(p.edition)
                if action == 'pdf':
                    content = path.read_bytes()
                    if sha256(content).hexdigest() != p.edition:
                        raise ValueError('Changed PDF')
                    response = Response(content, media_type='application/pdf',
                                        headers={'Content-Disposition': 'inline; filename="paper.pdf"'})
                elif action == 'preview':
                    page = str(p.page)
                    png = poppler(path, ['/usr/bin/pdftoppm', '-f', page, '-l', page, '-singlefile',
                                          '-scale-to', '1400', '-png', '-'])
                    if not png.startswith(b'\x89PNG'):
                        raise ValueError('Invalid preview')
                    response = Response(png, media_type='image/png')
                else:
                    page = engine.page(p)
                    rows = guide(access.turn(params['trace']).result)
                    response = render('excerpt', **ctx, page=page, p=p, parts=marked(p, rows), **params)
            except (ValueError, OSError, IndexError):
                service.suspend(engine)
                raise Unavailable() from None
            service.recheck(sid, access)
            return response
        turn = None
        error = None
        busy = False
        if action == 'search':
            try:
                turn = service.search(sid, access, form.get('question', [''])[0], form.get('paper', []),
                                      replace='replace' in form)
            except SearchBusy:
                service.recheck(sid, access)
                busy = True
                error = 'The search worker is busy. Your search did not start. Try again in a moment.'
            except ValidationError:
                error = 'Check your question and select up to six available papers.'
            except (ValueError, OSError):
                service.suspend(engine)
                raise Unavailable() from None
            if turn:
                LOG.info('search trace=%s backend=%s ms=%.2f gaps=%d clarification=%d', turn.trace_id,
                         engine.backend, turn.result.trace['elapsed_ms'], len(turn.result.missing),
                         int(turn.result.request.unresolved_scope))
        elif action == 'reset':
            session.selected = ()
        elif action == 'quote':
            turn = service.request_quotes(sid, access, params['trace'])
            LOG.info('quotation trace=%s shown=%d', turn.trace_id, int(turn.answer is not None))
        elif action in {'history', 'feedback'}:
            turn = access.turn(params['trace'])
            if action == 'feedback':
                if service.local_operator:
                    raise Denied()
                service.recheck(sid, access)
                feedback(service, access, turn, form.get('reason', [''])[0])
        elif session.history and action == 'home':
            turn = access.turn(session.history[0].trace_id)
        # Recheck all items at the read boundary, even when reached via the back link.
        history = [access.turn(t.trace_id) for t in session.history]
        checked = session.selected
        if busy:
            checked = tuple(access.picker()[ref] for ref in form.get('paper', []))
            ctx['draft'] = form['question'][0]
        picker = [(ref, engine.titles[k], k in checked) for ref, k in access.picker().items()]
        keywords = {}
        if service.local_operator:
            registry = {p['short_id']: p for p in engine.registry.papers}
            for ref, key in access.picker().items():
                row = registry[key]
                keywords[ref] = ' '.join([key, row.get('authors') or '', *(row.get('aliases') or [])])
        response = render('home', **ctx, picker=picker, history=history, error=error,
                          keywords=keywords, integrity=INTEGRITY,
                          quote_enabled=turn and service.can_quote(access, turn),
                          quote_requested=turn and turn.requested_answer,
                          view=turn_view(access, turn) if turn else None)
        if busy:
            response.status_code = 503
        service.recheck(sid, access)
        return response


async def body(request):
    if request.headers.get('content-type', '').split(';')[0] != 'application/x-www-form-urlencoded':
        raise Denied()
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > 32768:
            raise Denied()
        data.extend(chunk)
    try:
        result = parse_qs(data.decode('utf-8'), max_num_fields=16, strict_parsing=True, errors='strict')
    except (ValueError, UnicodeError):
        raise Denied() from None
    if any((len(values) != 1 and key != 'paper') or key not in
           {'credential', 'question', 'paper', 'csrf', 'replace', 'reason'} for key, values in result.items()):
        raise Denied()
    return result


def create_app(store, settings=None, *, fixture=False, port=8877, service=None, answers=None):
    service = service or Research(store, settings, fixture=fixture, port=port, answers=answers)
    cookie = 'rag-demo' if service.fixture else '__Host-rag'
    async def handle(request):
        action = request.scope['endpoint'].action
        try:
            if action == 'health':
                return PlainTextResponse('alive')
            engine, policy = await run_in_threadpool(service.state)
            origin = service.origin(policy)
            if (request.headers.getlist('host') != [urlsplit(origin).netloc]
                    or (request.method == 'POST' and request.headers.getlist('origin') != [origin])
                    or (service.fixture and (request.client is None or request.client.host != '127.0.0.1'
                        or any(h.startswith(('forwarded', 'x-forwarded-', 'x-real-ip')) for h in request.headers)))):
                return PlainTextResponse('Unavailable', status_code=404)
            if action == 'ready':
                try:
                    await run_in_threadpool(verify_search_bundle, engine.root, engine.record['identity'])
                except Exception:
                    await run_in_threadpool(service.suspend, engine)
                    raise Unavailable() from None
                current, _ = await run_in_threadpool(service.state)
                if current is not engine:
                    raise Unavailable()
                return PlainTextResponse('ready')
            if action == 'style':
                return Response((ASSETS / 'site.css').read_bytes(), media_type='text/css')
            form = await body(request) if request.method == 'POST' else {}
            sid = request.scope.get('rag.operator') if service.local_operator else request.cookies.get(cookie)
            if service.local_operator and (action == 'login' or not sid):
                raise Denied()
            if action == 'controls':
                if not service.local_operator:
                    raise Denied()
                return Response(CONTROLS, media_type='text/javascript')
            if action == 'login':
                sid = await run_in_threadpool(service.login, form.get('credential', [''])[0])
                response = RedirectResponse('/', status_code=303)
                response.set_cookie(cookie, sid, httponly=True, secure=not service.fixture,
                                    samesite='strict', max_age=policy.ttl_seconds, path='/')
                return response
            if action == 'home' and not sid:
                return render('login', fixture=service.fixture)
            response = await run_in_threadpool(protected, service, sid, action, request.path_params, form)
            if response is None:
                if service.local_operator:
                    return PlainTextResponse('Session ended. Close this window and stop the reader in your terminal.')
                response = RedirectResponse('/', status_code=303)
                response.delete_cookie(cookie, path='/', secure=not service.fixture, httponly=True, samesite='strict')
            return response
        except Denied:
            if action == 'home' and not service.local_operator:
                response = render('login', fixture=service.fixture)
                response.delete_cookie(cookie, path='/', secure=not service.fixture, httponly=True, samesite='strict')
                return response
            return PlainTextResponse('Unavailable. Sign in again or return to search.', status_code=404)
        except Exception:
            LOG.warning('request unavailable action=%s', action)
            return PlainTextResponse('Service unavailable', status_code=503)

    def endpoint(name):
        async def dispatch(request):
            return await handle(request)
        dispatch.action = name
        return dispatch

    routes = [Route(path, endpoint(name), methods=[method], name=name) for path, name, method in (
        ('/', 'home', 'GET'), ('/site.css', 'style', 'GET'), ('/reader.js', 'controls', 'GET'),
        ('/health', 'health', 'GET'),
        ('/ready', 'ready', 'GET'), ('/login', 'login', 'POST'), ('/logout', 'logout', 'POST'),
        ('/search', 'search', 'POST'), ('/reset', 'reset', 'POST'), ('/turn/{trace}', 'history', 'GET'),
        ('/quote/{trace}', 'quote', 'POST'),
        ('/record/{trace}', 'record', 'POST'),
        ('/feedback/{trace}', 'feedback', 'POST'), ('/excerpt/{trace}/{ref}', 'excerpt', 'GET'),
        ('/pdf/{trace}/{ref}', 'pdf', 'GET'), ('/preview/{trace}/{ref}', 'preview', 'GET'))]
    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await run_in_threadpool(service.close)

    app = Starlette(routes=routes, debug=False, lifespan=lifespan)
    app.state.research = service

    async def protect(request, call_next):
        response = await call_next(request)
        response.headers.update(SECURITY)
        if service.local_operator:
            response.headers['Vary'] = 'Authorization'
            if response.headers.get('content-type', '').startswith('text/html'):
                response.headers['Content-Security-Policy'] += f"; script-src '{INTEGRITY}'"
        if response.headers.get('content-type') == 'application/pdf':
            response.headers['Content-Security-Policy'] = "sandbox; default-src 'none'; frame-ancestors 'none'"
        return response
    app.add_middleware(BaseHTTPMiddleware, dispatch=protect)
    return app


def serve(store, settings, fixture, port):
    import uvicorn
    app = create_app(store, settings, fixture=fixture, port=port)
    uvicorn.run(app, host='127.0.0.1', port=port, proxy_headers=False, access_log=False,
                server_header=False, limit_concurrency=32, timeout_keep_alive=5)
