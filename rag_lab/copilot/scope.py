"""Resolve one question against the caller's permitted registry, once per turn."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from pydantic import BaseModel, ConfigDict, Field, field_validator

from rag_lab.knowledge.paper_registry import PaperRegistry
from rag_lab.retrieval.source_aware import EXPLICIT_NAMES, requested_sources


class Query(BaseModel):
    """The complete runtime input. Session and permissions come from the server."""
    model_config = ConfigDict(extra='forbid', frozen=True, strict=True)
    question: str = Field(min_length=1, max_length=2048)
    selected: tuple[str, ...] = Field(default=(), max_length=6)
    reset: bool = False

    @field_validator('question')
    @classmethod
    def visible(cls, value):
        if not value.strip() or any(ord(c) < 32 and c not in '\n\r\t' for c in value):
            raise ValueError('Enter a question')
        return value

    @field_validator('selected')
    @classmethod
    def unique(cls, keys):
        if len(set(keys)) != len(keys) or any(not k or len(k) > 128 for k in keys):
            raise ValueError('Invalid selection')
        return keys


@dataclass(frozen=True)
class Need:
    paper_id: str
    property: str
    clause: str


@dataclass(frozen=True)
class Request:
    question: str
    paper_ids: tuple[str, ...]
    explicit_matches: tuple[str, ...]
    selected: tuple[str, ...]
    unresolved: tuple[str, ...]
    ambiguity: str | None
    comparison: bool
    needs: tuple[Need, ...]
    inherited: bool = False

    @property
    def unresolved_scope(self):
        return bool(self.ambiguity or self.unresolved)

    def missing(self, present):
        seen = set(present)
        return tuple(p for p in self.paper_ids if p not in seen)


def permitted_registry(registry, allowed):
    allowed = frozenset(allowed)
    return PaperRegistry(p for p in registry.papers if p['short_id'] in allowed)


# The original question and clause always travel with the displayed field. Never
# normalize quantities or remove qualifications when building the evidence view.
_FIELDS = re.compile(
    r'\b(?:boundary (?:conditions?|values?|information|constraints?)|'
    r'(?:sampling|sample|training sample|data[- ]point|collocation[- ]point|observation) (?:counts?|sizes?|points?)|'
    r'(?:number of |how many )(?:training |test |observation |collocation |sample )*(?:samples?|points?|nodes?|epochs?)|'
    r'(?:initial|interface) conditions?|time steps?|learning rates?|'
    r'(?:pressure|velocity|temperature) (?:measurements?|observations?|fields?)|'
    r'(?:loss|regularization) weights?|error (?:rates?|bounds?)|runtime|memory use|'
    r'(?:training|test) (?:time|resolution|grid sizes?))\b', re.I)


_POINT = r'(?:(?:observed|training|test|PDE) )?(?:data|collocation|sampling)[- ]points?'
_SCIENCE = re.compile(
    rf'\b(?:(?P<left>{_POINT}) and (?P<right>{_POINT}) (?P<unit>counts?|sizes?)|'
    r'(?P<joined>(?:node|edge|graph) and (?:node|edge|graph) (?:attributes?|features?)|'
    r'(?:velocity|pressure|temperature) and (?:velocity|pressure|temperature) (?:fields?|measurements?)|'
    r'(?:observation|physics|data) and (?:observation|physics|data) loss (?:weighting|weights?))|'
    rf'{_POINT} (?:counts?|sizes?)|'
    r'(?:node|nodal|edge|graph|input|output) (?:features?|attributes?|labels?|quantities|values?|nodes?)|'
    r'(?:training|validation|reference) labels?|label(?:l)?ed (?:[\w-]+ )?solutions?|'
    r'(?:physics|observation|data|regularization|loss) (?:weighting|weights?)|'
    r'(?:force |equilibrium |PDE )?residuals?(?: (?:quantity|norms?))?|'
    r'(?:initial |interface |boundary )?constraints?|quadrature rules?|'
    r'mesh(?: (?:sizes?|resolution|refinement))?|(?:flow|experimental) (?:settings?|regimes?)|'
    r'(?:temperature|pressure|velocity) changes?|(?:graph|mathematical) operations?|'
    r'(?:random|training|test) points?)\b|' + _FIELDS.pattern, re.I)


def properties(question, *, legacy=False):
    fields = {}
    for match in (_FIELDS if legacy else _SCIENCE).finditer(question):
        if not legacy and match['left']:
            # Distribute a shared count noun. Keep the original clause intact.
            names = (match['left'] + ' ' + match['unit'], match['right'] + ' ' + match['unit'])
        elif not legacy and match['joined']:
            left, _, right, unit = match[0].split(' ', 3)
            names = (left + ' ' + unit, right + ' ' + unit)
        else:
            names = (match[0],)
        for name in names:
            fields.setdefault(name if legacy else name.casefold(), name)
    # Unknown properties stay as the researcher's question, without guessing a value.
    return tuple(fields.values()) or (question,)


def needs(question, papers, aliases, *, legacy=False):
    from rag_lab.retrieval.comparison_evidence import comparison_queries
    from rag_lab.retrieval.source_aware import SourceRequest
    if len(papers) == len(aliases):
        clauses = comparison_queries(question, SourceRequest(papers, False, aliases))
    else:
        clauses = dict.fromkeys(papers, question)
    fields = properties(question, legacy=legacy)
    cells = []
    for paper in papers:
        clause = clauses[paper]
        if legacy:
            local = tuple(f for f in fields if f.casefold() in clause.casefold())
        else:
            local = properties(clause) if _SCIENCE.search(clause) else fields
        for field in local or fields:
            cells.append(Need(paper, field, clause))
    return tuple(cells)


def control_request(request):
    """Keep earlier retrieval experiments reproducible as the displayed fields evolve."""
    from dataclasses import replace
    return replace(request, needs=needs(request.question, request.paper_ids,
                                        request.explicit_matches, legacy=True))


_MULTIPLE = re.compile(
    r"\b(?:(?i:(?:each|either|both|these|those|two|all three|the three)\s+(?:of (?:the )?)?"
    r"(?:[\w-]+\s+)?(?:papers?|stud(?:y|ies)|publications?|articles?)|"
    r"across (?:the )?(?:papers|studies)|this batch)|"
    r"(?i:(?:did|does|has|is|do|are|can|would) (?:either|both)) [A-Z][\w-]*)\b")
_THIS = re.compile(r"\b(?:this|that) (?:paper|article|publication|study)\b", re.I)
_QUOTED = re.compile(r'["“]([^"“”\n]{1,250})["”]')
_TITLE = re.compile(r"\b(?i:in|from|by|according to|compare|contrast|versus|vs\.?|with|to) "
                    r"(?i:the )?([A-Z][\w-]+(?: [A-Z][\w-]+){0,5})\b")
_AUTHOR = re.compile(r"\b([A-Z][\w-]+) (?i:et al\.|(?:paper|study|article)\b)")
_ATTRIBUTION = re.compile(
    r"\b(?i:did|does|in|from|by) ([A-Z][\w-]+(?: [A-Z][\w-]+){0,5})"
    r"(?=,| (?i:report|find|use|show|conclude|say|describe|measure|observe|specify|state|claim)\b)")
_PEER = re.compile(r"(?:@ (?i:versus|vs\.?) [\w-]+|[\w-]+ (?i:versus|vs\.?) @|"
                   r"@ (?i:with|and|to|&) (?:the )?[A-Z][\w-]*\b)")


def _mentions(text, registry, *, compatibility=False):
    # Preserve the historical registry ordering for interleaving. Only aliases of
    # already authorized papers participate, including in ambiguity detection.
    request = requested_sources(text, registry, prefer_full_names=not compatibility)
    by_name = {}
    for paper in registry.papers:
        key = paper['short_id']
        for name in (*EXPLICIT_NAMES.get(key, ()), paper.get('title'), *paper.get('aliases', ())):
            if name:
                by_name.setdefault(name.casefold(), set()).add(key)
    ambiguous = tuple(a for a in request.explicit_matches if len(by_name.get(a.casefold(), ())) > 1)
    return request, ambiguous, by_name


def _unknown_titles(text, by_name, compare):
    """Mask recognized titles first so shared selections cannot hide a new mention."""
    residual = text
    for name in sorted(by_name, key=len, reverse=True):
        residual = re.sub(r'(?<!\w)' + re.escape(name) + r'(?!\w)', '@', residual, flags=re.I)
    if re.search(r'\b\w+[-‐‑]@', residual):
        yield text
    for match in _QUOTED.finditer(residual):
        if match[1] != '@' and (compare or re.search(
                r'(?:paper|article|study|from|in)\s*$', residual[:match.start()], re.I)):
            yield match[1]
    for match in _AUTHOR.finditer(residual):
        if re.match(r"['’]s @", residual[match.end():]):
            continue
        if match[1].casefold() not in {'this', 'that', 'each', 'the', 'one', 'either'}:
            yield match[1]
    for match in _ATTRIBUTION.finditer(residual):
        yield match[1]
    for match in _TITLE.finditer(residual):
        if (compare or match[0].casefold().startswith('according to ')
                or (' ' in match[1] and re.match(r"[,?:.]|$|['’]s", residual[match.end():]))):
            yield match[1]
    if _PEER.search(residual) and not re.search(r"@['’]s\s+[^?.!]{0,90}\b(?:table|figure|ablation)\b",
                                                residual, re.I):
        yield text


def resolve(query: Query, registry, *, previous=(), compatibility=False):
    """Registry must already be permission-filtered. No inaccessible title lookup."""
    question = query.question
    text = ' '.join(unicodedata.normalize('NFKC', question).split())
    found, ambiguous, by_name = _mentions(text, registry, compatibility=compatibility)
    names = found.paper_ids
    if compatibility:
        # Historical rankings for exposed offline controls only.
        return Request(question, names, found.explicit_matches, (), (), 'legacy' if found.unresolved_scope else None,
                       len(names) > 1, needs(question, names, found.explicit_matches))
    prior = () if query.reset else tuple(previous)
    selected = query.selected or prior
    inherited = bool(prior and not query.selected)
    allowed = {p['short_id'] for p in registry.papers}
    if not allowed or not set(selected) <= allowed:
        return Request(question, (), (), (), (), 'choose_sources', False, ())
    mentions = dict(zip(names, found.explicit_matches, strict=True))
    if ambiguous and query.selected:
        resolved = {a for a in ambiguous if len(set(selected) & by_name[a.casefold()]) == 1}
        names = tuple(k for k in names if mentions[k] not in resolved or k in selected)
        ambiguous = tuple(a for a in ambiguous if a not in resolved)
    papers = selected or names
    aliases = tuple(mentions[p] for p in papers if p in mentions)
    reason = None
    unknown = list(ambiguous)
    if ambiguous:
        reason = 'ambiguous_title'
    elif selected and set(names) - set(selected):
        reason = 'selection_conflict'
    elif len(papers) > 6:
        reason = 'narrow_scope'
    # Protect comparisons even if only one (or neither) of the named
    # participants is in the permitted registry.
    multi = bool(_MULTIPLE.search(text))
    compare = bool(re.search(r'\b(?:compar(?:e|ing)|contrast)\b', text, re.I))
    peer = False
    if len(names) == 1:
        from rag_lab.retrieval.comparison_evidence import partial_comparison
        peer = partial_comparison(text, found)
        # A table within one explicitly named paper may compare several methods.
        owner = re.escape(found.explicit_matches[0])
        if re.search(rf"\b{owner}['’]s\s+[^?.!]{{0,90}}\b(?:table|figure|ablation)\b", text, re.I):
            peer = False
    multi |= peer or (compare and len(names) < 2 and bool(
        re.search(r'\b(?:with|and|versus|vs\.?)\s+(?:the\s+)?[A-Z][\w-]*', text)))
    if (multi and len(papers) < 2) or (re.search(r'\bthree papers\b', text, re.I) and len(papers) < 3):
        reason = reason or 'choose_comparison'
        unknown.append(text)
    elif _THIS.search(text) and len(papers) != 1:
        reason = reason or 'choose_source'
        unknown.append(_THIS.search(text).group())
    for mention in _unknown_titles(text, by_name, compare):
        reason = reason or 'choose_source'
        unknown.append(mention)
    return Request(question, papers, aliases, selected, tuple(dict.fromkeys(unknown)), reason, len(papers) > 1 or multi,
                   needs(question, papers, aliases), inherited)
