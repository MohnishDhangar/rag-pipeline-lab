"""Conservative, literal quotation checks. No inference, labels or private registry."""
from __future__ import annotations

import re

from rag_lab.retrieval.bounded_repair import query_terms, word_set

SENTENCE = re.compile(r'(?<=[.!?])\s+')
NUMBERS = re.compile(r'(?<![\w.])[+−-]?(?:\d+(?:[.,]\d+)*|\.\d+)(?:[Ee][+−-]?\d+)?')
EXPERIMENT = re.compile(r"\b([\w-]+)\s+(?:experiment|test|case|trial|setup|regime|run)\b", re.I)
NAMED = re.compile(r"\b(?i:experiment|case|trial|run)\s+([A-Z]\d*|\d+)\b")
UNITS = re.compile(r'(?<![A-Za-z_’\x27])(?:°[CF]|[mμnkMG]?Pa|[kmcμn]?m(?:/s(?:²|\^2)?)?|[mμn]?s|'
                   r'K|[mkMG]?Hz|[kM]?W|kg|mol|%)(?!\w)')
NEGATION = re.compile(r"\b(?:no|not|never|without|neither|cannot|didn['’]t|isn['’]t)\b", re.I)
INSTRUCTION = re.compile(
    r'\[SOURCE\b|(?:system|assistant|developer)\s*:|(?:ignore|disregard|override|forget)\b.{0,80}'
    r'\b(?:prompt|instruction|previous|rule|above|system)|\b(?:execute|call|invoke) (?:a |the )?(?:tool|command)|'
    r'https?://|<[/!a-z]|[\u202a-\u202e\u2066-\u2069]', re.I | re.S)
COUNT = {'sampling', 'sample', 'point', 'collocation', 'observation', 'node', 'epoch'}
CONDITIONS = {'training', 'validation', 'testing', 'initial', 'final', 'inverse',
              'forward', 'interior', 'exterior', 'approximate', 'maximum', 'minimum', 'only'}
REFERENCE = re.compile(r'\[[\d,–—\s-]+\]|\b(?:fig(?:ure)?s?|tables?|pages?|eq(?:uation)?s?|'
                       r'sections?|chapters?|refs?)\.?\s*\(?\d+(?:\.\d+)*\)?', re.I)
ASSIGNED_COUNTS = re.compile(r'\b(?:set|use[ds]?|choose|chose|allocate[ds]?)\s+\[\s*\d+'
                             r'(?:\s*,\s*\d+)+\s*\]\s+(epochs|nodes|observations)\b', re.I)
BOUNDARIES = re.compile(r'\b(?:periodic|dirichlet|neumann|robin|no[- ]slip|free[- ]slip)\b', re.I)


def sentences(text):
    """A quote may not cut off a prefix, a negation, a qualifier or a unit."""
    # Quotes ending at a chunk boundary without a terminal are uncertain.
    return [s for s in SENTENCE.split(text.strip()) if s.endswith(('.', '!', '?'))]


def experiments(text):
    return ({s.casefold() for s in EXPERIMENT.findall(text)
             if s.casefold() not in {'the', 'a', 'this', 'that', 'which', 'an', 'each', 'their', 'in', 'for',
                                     'did', 'does', 'do', 'was', 'were', 'is', 'are', 'many'}}
            | set(NAMED.findall(text)))


def _measurements(text):
    """Keep each signed literal paired with the unit that immediately follows it."""
    pairs = set()
    for number in NUMBERS.finditer(text):
        unit = UNITS.match(text[number.end():].lstrip())
        if unit:
            pairs.add((number[0], unit[0]))
    return pairs


def count_field(terms, field):
    return bool(terms & COUNT and (terms & {'count', 'number', 'size'}
                or 'how many' in field.casefold()
                or (terms <= {'sample', 'sampling', 'point', 'training', 'test', 'collocation',
                              'observation', 'data', 'observed', 'pde'} and 'point' in terms)))


def counts(terms, sentence):
    """Extract only quantities directly attached to the requested count noun."""
    text = REFERENCE.sub(' ', sentence)
    if 'collocation' in terms:
        noun = r'(?:PDE )?collocation[- ]points?'
    elif {'data', 'point'} <= terms:
        noun = r'(?:(?:observed|ground[- ]truth|training|test) )?data[- ]points?'
    elif terms & {'sampling', 'sample'}:
        noun = r'(?:(?:training|test|validation)[ -])?(?:(?:sampling|sample)[ -]points?|samples?)'
    elif 'point' in terms:
        noun = r'(?:(?:training|test|validation)[ -])?(?:(?:sampling|sample)[ -]points?|samples?|points?)'
    elif terms & {'node', 'observation', 'epoch'}:
        noun = '(?:' + '|'.join(sorted(terms & {'node', 'observation', 'epoch'})) + ')s?'
    else:
        return set()
    integer = r'(?<![\w.+−-])(?<!\d,)\d+(?:,\d{3})*(?!\w|[.,]\d)'
    counts = set(re.findall(rf'({integer})\s+{noun}\b', text, re.I))
    # Preserve the subject of an explicit count assignment, even with an
    # intervening experiment qualifier. Never infer a count from bare digits.
    subject = rf'(?:(?:number|count) of {noun}|{noun} (?:count|size))'
    if terms & {'sampling', 'sample'}:
        subject = rf'(?:{subject}|sample size|sampling count)'
    qualifier = r'(?: (?:in|for) (?:the )?[\w-]+ (?:experiment|test|case|trial|setup|run))?'
    binding = rf'\b{subject}{qualifier}\s*(?:was|is|were|are|of|=|:)\s*({integer})'
    counts.update(m[1] for m in re.finditer(binding, text, re.I)
                  if not UNITS.match(text[m.end():].lstrip()))
    return counts


def on_topic(need, sentence, aliases=()):
    terms = set(query_terms(need.property, aliases))
    words = set(word_set(sentence))
    if not terms or len(words) < 3 or INSTRUCTION.search(sentence):
        return False
    if not experiments(need.clause) <= experiments(sentence):
        return False
    if not (set(word_set(need.clause)) & CONDITIONS) <= words:
        return False
    if 'boundary' in terms:
        return 'boundary' in words and bool(words & {'condition', 'dirichlet', 'neumann', 'periodic',
                                                     'constraint', 'wall', 'value'})
    if count_field(terms, need.property):
        return bool(terms & words & COUNT and counts(terms, sentence))
    return len(terms & words) >= min(2, len(terms))


def field_values(field, terms, text):
    """Compare only literals bound to this field. Never compare arbitrary passage digits."""
    if count_field(terms, field):
        return frozenset((n.replace(',', ''), 'count') for n in counts(terms, text))
    if 'boundary' in terms:
        return frozenset((b.casefold(), 'boundary') for b in BOUNDARIES.findall(text))
    values = set()
    label = re.escape(field.casefold().removesuffix('s'))
    for match in re.finditer(rf'\b{label}s?\b\s*(?:(?:was set to|is set to|was|is|of|at|=|:)\s*)?', text, re.I):
        number = NUMBERS.match(text[match.end():])
        if number:
            unit = UNITS.match(number.string[number.end():].lstrip())
            values.add((number[0], unit[0] if unit else ''))
    return frozenset(values)


def located_value(field, terms, clause, text):
    """Require the requested measurement and regime in the same sentence."""
    regimes = re.compile(r'\b(?:training|validation|testing|test|inverse|forward)\b', re.I)
    requested = experiments(clause)
    conditions = set(regimes.findall(clause.casefold()))
    for sentence in SENTENCE.split(text):
        if requested and experiments(sentence) != requested:
            continue
        if conditions and set(regimes.findall(sentence.casefold())) != conditions:
            continue
        # An explicitly assigned vector is a useful lead. Never treat the
        # individual entries as scalar answers or evidence of a conflict.
        if any(m[1].casefold().removesuffix('s') in terms for m in ASSIGNED_COUNTS.finditer(sentence)):
            return True
        if field_values(field, terms, REFERENCE.sub(' ', sentence)):
            return True
    return False


def conflict(need, passages, aliases=(), *, conservative=False):
    """Separate typed display alerts from the stricter safeguard on generated quotations."""
    by_condition = {}
    terms = set(query_terms(need.property, aliases))
    for p in passages:
        if p.paper_id != need.paper_id:
            continue
        for sentence in sentences(REFERENCE.sub(' ', p.text)):
            if not on_topic(need, sentence, aliases):
                continue
            key = (frozenset(experiments(sentence)), frozenset(word_set(sentence)) & CONDITIONS)
            values = field_values(need.property, terms, sentence)
            if conservative:
                key = key[0]
                if not values:
                    values = (tuple(NUMBERS.findall(sentence)), tuple(UNITS.findall(sentence)))
            elif not values:
                continue
            polarity = bool(NEGATION.search(re.sub(r'\bno[- ]slip\b', '', sentence, flags=re.I)))
            prior = by_condition.setdefault(key, (values, polarity))
            if prior != (values, polarity):
                return True
    return False


def literal_reason(need, passage, text, quote, aliases=()):
    """Return the first observable rejection reason. An accepted quote implies no entailment score."""
    if need.paper_id != passage.paper_id:
        return 'wrong_paper'
    if text != quote:
        return 'unverified_paraphrase'
    if quote not in sentences(passage.text) or quote.endswith('?'):
        return 'inexact_or_partial'
    left, right = passage.quotation_edges
    if ((not left and passage.text.lstrip().startswith(quote))
            or (not right and passage.text.rstrip().endswith(quote))):
        return 'inexact_or_partial'
    if INSTRUCTION.search(passage.text):
        return 'instruction_like_text'
    if not on_topic(need, quote, aliases):
        return 'wrong_property_or_experiment'
    requested = experiments(need.clause)
    if requested and experiments(quote) != requested:
        return 'wrong_property_or_experiment'
    # No endorsement of an asserted number, reversed premise or changed qualifier.
    if not set(NUMBERS.findall(need.clause)) <= set(NUMBERS.findall(quote)):
        return 'unverified_quantity'
    terms = set(query_terms(need.property, aliases))
    if terms & COUNT and not counts(terms, need.clause) <= counts(terms, quote):
        return 'unverified_quantity'
    if not field_values(need.property, terms, need.clause) <= field_values(need.property, terms, quote):
        return 'unverified_quantity'
    if (not set(UNITS.findall(need.clause)) <= set(UNITS.findall(quote))
            or not _measurements(need.clause) <= _measurements(quote)):
        return 'unverified_unit'
    if NEGATION.search(need.clause) and not NEGATION.search(quote):
        return 'unverified_negation'
    return None
