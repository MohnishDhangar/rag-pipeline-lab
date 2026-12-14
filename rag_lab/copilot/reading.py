"""Find places to read within a displayed result, without grading or changing it."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Literal

from rag_lab.copilot.quotations import (
    BOUNDARIES, COUNT, INSTRUCTION, NEGATION, NUMBERS, REFERENCE, SENTENCE, UNITS,
    count_field, counts, experiments,
)
from rag_lab.copilot.scope import properties
from rag_lab.retrieval.bounded_repair import query_terms
from rag_lab.retrieval.scientific_evidence import clauses, strength, topics
from rag_lab.retrieval.scientific_focus import CUES, DEFINITION, PROCEDURE, cue, words


@dataclass(frozen=True)
class Lead:
    passage_id: str
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Reading:
    paper_id: str
    property: str
    status: Literal['gap', 'check', 'related', 'value']
    reason: str
    leads: tuple[Lead, ...]


# A single number anywhere on the page, or even anywhere in the sentence,
# is insufficient. Only look for an explicit assignment to a known quantity.
_FIELD = re.compile(r'\b(?:time[- ]step|learning[- ]rate|runtime|(?:training|test) time|memory use|'
                    r'(?:temperature|velocity|pressure) change|(?:loss|regularization) weight|'
                    r'error (?:rate|bound))s?\b', re.I)
_QUALIFIER = re.compile(r'\b(?:training|test(?:ing)?|validation|inverse|forward|interior|exterior)\b', re.I)
_CAVEAT = re.compile(r'\b(?:except|unless|instead|rather than|at most|at least|only|up to|fewer|over|'
                     r'less than|more than|approximately|between|below|above|respectively)\b|[<>≤≥±]', re.I)
_SOURCE = re.compile(r'^(?:references|bibliography)\s*$|^\s*\[\d+\]\s+[A-Z]', re.I | re.M)
_JOIN = r'\s+(?:(?:was|is|were|are)\s+)?(?:(?:set|fixed|chosen)\s+(?:to|at)\s+|(?:of|at)\s+)?|\s*[=:]\s*'
_TIME_UNITS = {'s', 'ms', 'μs', 'ns', 'h', 'min', 'sec', 'seconds', 'minutes', 'hours'}
_EXTRA = re.compile(r'(?:h|mins?|sec|seconds?|hours?|minutes?|[kMGT]i?B)\b')
_GENERIC = {'paper', 'model', 'approach', 'system', 'work', 'author', 'experiment', 'study', 'method'}
_QUALIFIED = words(r'(?:is|are|was|were|then|we|by|using|held|first|fixed|while|every|via|instead|each|respectively)')
_DETAILS = (
    cue('computation', r'solvers?|software|packages?|reference (?:data|computation)',
        r'solvers?|software|packages?|commercial|libraries|toolkits?',
        r'solved|generated|obtained|computed|implemented|simulated|employ\w*'),
    cue('selection', r'select\w*|pick\w*|choos\w*|coars\w*', r'select\w*|sampl\w*|coars\w*|keep\w*',
        r'rank\w*|determin\w*|probabili\w*|random\w*|cluster\w*|residual\w*|sample\w*'),
    cue('resolution', r'sampling interval|resolution|frequency|duration|how often|year\w*|split|how large',
        r'sampl\w*|interva\w*|resolution|split|dataset\w*|years?|change\w*|varie\w*',
        r'\d+|time\w*|training|validation|test|every|total'),
    cue('update', r'alternat\w*|updat\w*|fixed|refin\w*', r'fixed|held|frozen|constant|alternat\w*',
        r'optimi[sz]\w*|updat\w*|refin\w*|train\w*|chang\w*|while'),
    cue('neighborhood', r'clusters?|neighbors?|neighbours?|messages?',
        r'clusters?|nodes?|neighbors?|neighbours?', r'adjacent|reconstruct\w*|propagat\w*|aggregat\w*'),
    cue('training', r'train\w*|optimi\w*|decay|schedul\w*|epochs?|step size',
        r'train\w*|learning rate|steps?|decay|epochs?|iterations?', r'\d+|Adam\w*|SGD|L[- ]?BFGS'),
    cue('validation', r'labels?|supervis\w*|training data', r'reference data|supervis\w*|labels?|ground[- ]truth',
        r'loss|norm|defined|data|observations?|samples?|train\w*'),
    cue('parameters', r'levels?|noise|increment\w*|relaxation|sweep|swept|range|magnitudes?',
        r'levels?|noise|increment\w*|relaxation|varie\w*|range|values?', r'\d+'),
)
_SPLIT = re.compile(r'(?<=[a-z])-\s*\n\s*(?=[a-z])')
_FORMULA = re.compile(r'\b[A-Za-zα-ωΑ-Ω](?:_[a-z0-9]+)?\s*=\s*', re.I)


def _roots(text):
    # Permit variations such as reconstruct / reconstruction in a reading
    # suggestion. Never apply stemming to literals, conditions or units.
    return {w[:5] for w in query_terms(text) if w not in _GENERIC and len(w) >= 3}


def _method_score(terms, roots, sentence, frames, cues, multiple):
    overlap = (terms - _GENERIC) & set(query_terms(sentence))
    shared = roots & _roots(sentence)
    linked = sum(1 for c in cues if c.subject.search(sentence) and c.relation.search(sentence))
    detail = max((strength(f, sentence) for f in frames), default=0)
    if 'boundary' in terms and BOUNDARIES.search(sentence):
        linked += 1
    if not linked and detail < 2 and len(overlap) < min(2, max(1, len(terms - _GENERIC))):
        if len(shared) < 2 and not (multiple and shared and _QUALIFIED.search(sentence)):
            return 0
    action = 5 if DEFINITION.search(sentence) else 3 if PROCEDURE.search(sentence) else 0
    return (min(5, len(shared)) + min(len(overlap), 3) + 8 * linked + 3 * detail + action
            + int(bool(_QUALIFIED.search(sentence))))


def _pieces(passage):
    """Keep raw offsets. Normalize whitespace only in a separate scoring copy."""
    text = passage.text
    if INSTRUCTION.search(text) or _SOURCE.search(text):
        return
    left, right = passage.quotation_edges
    pos = 0
    for piece in SENTENCE.split(text):
        pos = text.find(piece, pos)
        value = piece.strip()
        start = pos + len(piece) - len(piece.lstrip())
        pos += len(piece)
        if (not value.endswith(('.', '!')) or len(value) > 640
                or (not left and not text[:start].strip())
                or (not right and not text[pos:].strip())):
            continue
        offset = passage.start + start
        yield Lead(passage.id, offset, offset + len(value), value), ' '.join(_SPLIT.sub('', value).split())


def _regimes(text):
    return {v.casefold().removesuffix('ing') if v.casefold() == 'testing' else v.casefold()
            for v in _QUALIFIER.findall(text)}


def _values(field, terms, kind, sentence):
    # References must never become values, or bring a number next to a
    # property by having the intervening words removed.
    text = REFERENCE.sub(' [reference] ', sentence)
    if kind == 'count':
        return {(n.replace(',', ''), 'count') for n in counts(terms, text)}
    if kind == 'scalar':
        label = re.escape(field.casefold().removesuffix('s')).replace(r'\ ', '[- ]')
        found = set()
        for m in re.finditer(rf'\b{label}s?\b(?:{_JOIN})', text, re.I):
            symbol = _FORMULA.match(text, m.end())
            number = NUMBERS.match(text, symbol.end() if symbol else m.end())
            if number:
                tail = text[number.end():].lstrip()
                unit = UNITS.match(tail) or _EXTRA.match(tail)
                found.add((number[0], unit[0] if unit else ''))
        return found
    return set()


def _negative(text):
    return bool(NEGATION.search(re.sub(r'\bno[- ]+slip\b', '', text, flags=re.I)))


def _literal_difference(expected, observed):
    """Compare like-for-like text only. Do not convert units or infer an experiment."""
    if len(expected) != 1 or len(observed) != 1:
        return 'Check the premise, including any sign, unit or qualifier in the question.'
    (want, unit), = expected
    (actual, used), = observed
    if used != unit:
        if not unit or not used:
            return 'The unit is missing on one side. Check the original page.'
        return 'The unit differs from the question. No conversion was applied.'
    if want.lstrip('+−-') != actual.lstrip('+−-'):
        return 'The written value differs from the question. Check the setting and precision.'
    if want.startswith(('−', '-')) != actual.startswith(('−', '-')):
        return 'The sign differs from the question. Check the definition on the page.'
    return ''


def _read(paper, field, question, aliases, pieces):
    terms = set(query_terms(field, aliases))
    subject = _FIELD.search(field)
    kind = ''
    if (count_field(terms, field) or (terms & COUNT and
            ('how many' in question.casefold() or NUMBERS.search(question)))):
        kind = 'count'
    elif subject:
        kind = 'scalar'
    query = REFERENCE.sub(' ', question)
    requested = experiments(query)
    regimes = _regimes(query)
    # When a specific property was parsed, do not borrow matching details
    # about another property in the same question.
    concept = question if field == question or len(properties(question)) == 1 else field
    frames = topics(concept) if not kind else ()
    cues = [c for c in (*CUES, *_DETAILS) if c.question.search(concept)] if not kind else []
    roots = _roots(field)
    multiple = field == question and bool(re.search(r'\b(?:and|or|while|both|also)\b', question, re.I))
    negative = _negative(query)
    qualifier = bool(_CAVEAT.search(query))
    numbers = NUMBERS.findall(query)
    label = subject[0] if subject else field
    expected = _values(label, terms, kind, query) if len(numbers) == 1 else set()
    choices = []
    for lead, sentence in pieces:
        if requested and requested != experiments(sentence):
            continue
        observed = _regimes(sentence)
        if regimes and not regimes <= observed:
            continue
        values = _values(label, terms, kind, sentence)
        score = 0
        if kind:
            if not values:
                continue
            score = 1
        else:
            score = _method_score(terms, roots, sentence, frames, cues, multiple)
            if not score:
                continue
        concern = ''
        if negative or _negative(sentence):
            concern = 'Check the negation in the question or excerpt.'
        elif qualifier or _CAVEAT.search(sentence):
            concern = 'Check the qualifier in the question or excerpt.'
        elif len(observed) > 1 or len(experiments(sentence)) > 1:
            concern = 'Several settings appear together. Check which one applies.'
        elif kind and (len(NUMBERS.findall(REFERENCE.sub(' ', sentence))) > 1 or _FORMULA.search(sentence)):
            concern = 'Several numbers appear together. Check what each one measures.'
        elif numbers:
            concern = _literal_difference(expected, values)
        if not concern and kind == 'scalar' and 'time' in terms and any(u not in _TIME_UNITS for _, u in values):
            concern = 'Check the time unit on the original page.'
        choices.append((score, lead, frozenset(values), concern))
    if not choices:
        reason = ('No direct quantity in a matching sentence.' if kind else
                  'No whole sentence matched the requested terms and setting.')
        return Reading(paper, field, 'gap', reason, ())
    choices.sort(key=lambda v: -v[0])
    _, first, values, concern = choices[0]
    for _, other, other_values, other_concern in choices[1:]:
        if values != other_values:
            return Reading(paper, field, 'check', 'Different values or units. Compare the settings.',
                           (first, other))
        if _negative(first.text) != _negative(other.text):
            return Reading(paper, field, 'check', 'Check for a change in wording or negation.', (first, other))
        if kind and not concern and other_concern:
            return Reading(paper, field, 'check', other_concern, (first, other))
    leads = (first,)
    if not kind and field == question:
        for score, other, _, warning in choices[1:]:
            if (other.text != first.text and (multiple or score >= max(6, choices[0][0] * .55))
                    and len(first.text) + len(other.text) <= 820):
                leads = first, other
                concern = concern or warning
                break
    if concern:
        return Reading(paper, field, 'check', concern, leads)
    if values:
        note = 'Same literal in the text.' if expected else 'A quantity appears beside this field.'
        return Reading(paper, field, 'value', note + ' Verify the setting.', (first,))
    return Reading(paper, field, 'related', 'Related wording only. Read the context.', leads)


def guide(result):
    """This view never searches, promotes a candidate or adds undisplayed text."""
    request = result.request
    if request.unresolved_scope:
        return ()
    papers = request.paper_ids or tuple(dict.fromkeys(p.paper_id for p in result.passages))
    by_paper = {paper: [] for paper in papers}
    for passage in result.passages:
        if passage.paper_id in by_paper:
            by_paper[passage.paper_id].extend(_pieces(passage))
    by_name = clauses(request) if request.paper_ids else {}
    rows = []
    for paper in papers:
        question = by_name.get(paper) or request.question
        for field in properties(question):
            rows.append(_read(paper, field, question, request.explicit_matches, by_paper[paper]))
    return tuple(rows)


def public_result(result):
    data = result.public()
    data['reading'] = [asdict(r) for r in guide(result)]
    data['cell_semantics'] = 'Lexical search diagnostics only. No support or completeness judgment.'
    return data
