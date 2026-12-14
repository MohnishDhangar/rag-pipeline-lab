"""Sentence-level scientific retrieval inside the prepaid page-window budget.

The index describes relations, not answers. It is built from the edition at
startup. At display time only the returned passage IDs may compete.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import re
import unicodedata

from rag_lab.retrieval.bounded_repair import query_terms
from rag_lab.retrieval.comparison_evidence import ATTRIBUTED_CLAIM
from rag_lab.retrieval.scientific_focus import Focus, focus_queries, sentences, words
from rag_lab.retrieval.scientific_structure import LOCATOR, unique
from rag_lab.retrieval.scoped_colbert import remove_source_mentions


# Split only when each interrogative contains a distinct, already resolved name.
# A negation or condition can apply to the entire question.
_BOUND = words(r'no|not|never|except|without|unless|only|neither|if|assuming|excluding|cannot')
_BREAK = re.compile(r'(?:[?;.]\s+|,?\s+(?:and|while|whereas)\s+)'
                    r'(?=(?:what|which|how|why|where|when|did|does|do|is|are|can|who|'
                    r'\w+ed (?:to|in|as|by|using|through))\b)', re.I)


def clauses(request):
    """Retain shared questions. Attribute independent clauses by name, not position."""
    papers, aliases = request.paper_ids, request.explicit_matches
    text = ' '.join(unicodedata.normalize('NFKC', request.question).split())
    shared = remove_source_mentions(text, aliases)
    if (len(papers) != 2 or len(aliases) != 2 or _BOUND.search(text)
            or re.search(r'[<>≤≥±]', text)):
        return dict.fromkeys(papers, shared or text)
    parts = _BREAK.split(text)
    if len(parts) == 2:
        local = {}
        for part in parts:
            found = [p for p, alias in zip(papers, aliases, strict=True)
                     if re.search(r'(?<!\w)' + re.escape(alias) + r'(?!\w)', part, re.I)]
            clause = remove_source_mentions(part, aliases)
            if len(found) == 1 and query_terms(clause):
                local[found[0]] = clause
        if len(local) == 2:
            return local
    return focus_queries(request)


@dataclass(frozen=True)
class Frame:
    """A topic and independently recognizable details of an experimental statement."""
    name: str
    question: re.Pattern
    topic: re.Pattern
    details: tuple[re.Pattern, ...]


def frame(name, question, topic, *details):
    return Frame(name, words(question), words(topic), tuple(map(words, details)))


# Detail groups have equal weight. Repeating the same word earns no credit.
# Matching across sentences would attach unrelated conditions or measurements.
_OPT = r'optimi[sz]ers?|adamw?|sgd|rmsprop|l[- ]?bfgs|adagrad|gradient descent'
_RATE = r'learning[- ]rates?|step[- ]sizes?'
_NORM = r'(?:[lr] ?[012]|r?mse|mae|nrmse|mean (?:absolute|squared?) error|cross[- ]entropy|huber)'
_TIME = r'time[- ]?steps?|steps?|intervals?|horizons?|rollouts?|trajector\w*'
_EDGE = r'boundar\w*|Dirichlet|Neumann|BCs?|prescribed (?:values?|displacements?)'
_ESTIMATE = r'estimat\w*|infer\w*|identif\w*|recover\w*|reconstruct\w*'
FRAMES = (
    frame('training', _OPT + '|' + _RATE + r'|epochs?|training (?:schedule|algorithm)|optimi[sz]ation schedule',
          _OPT + '|' + _RATE + r'|epochs?', _OPT, _RATE,
          r'\d[\d,.]* (?:training )?(?:epochs?|iterations?|steps?)',
          r'decay\w*|anneal\w*|schedul\w*|clip\w*|warm[- ]?up|refine\w*'),
    frame('forecast interval', r'(?:known|observe\w*|given|forecast\w*|predict\w*).{0,60}(?:steps?|interval|rollout)|'
          r'(?:steps?|interval|rollout).{0,60}(?:known|observe\w*|forecast\w*|predict\w*)',
          _TIME, r'\d+', r'known|observe\w*|inputs?|giv\w*|context|initial',
          r'predict\w*|forecast\w*|rollouts?|extrapolat\w*', r'next|first|last|from|until|remaining',
          r'\d+ (?:to|through|until|[-–]) \d+|\d+[-–]\d+'),
    frame('evaluation', r'RMSE|root[- ]mean[- ]squared? errors?', _NORM,
          _TIME, r'whole|total|all|full|entire|average\w*', r'final|single|first|last|one|1',
          r'report\w*|comput\w*|evaluat\w*|measur\w*'),
    frame('time resolution', r'snapshots?|interpolat\w*|intermediate times?', r'times?|temporal',
          r'predic\w*|evaluat\w*|solutio\w*', r'snapshots?|discrete|stored|recorded',
          r'continu\w*|interpolat\w*|arbitrary|intermediate|between|any'),
    frame('boundary enforcement', r'prescribed displacements?|impos\w*|enforc\w*|boundary values?',
          _EDGE, r'assign\w*|replac\w*|mask\w*|appl\w*|project\w*|prescrib\w*',
          r'enforc\w*|impos\w*|direct\w*|exact\w*|satisf\w*|hard',
          r'outputs?|fields?|predict\w*|nodes?|inputs?|solutions?|network\w*'),
    frame('inverse model', r'inverse (?:target|problem)|unknown|inferred|identified|estimated',
          _ESTIMATE, r'unknown|inverse|missing|unavailable|unobserved',
          r'measurements?|sensors?|observations?|readings?|samples?', r'fields?|parameters?|coefficients?|properties'),
    frame('training loss', r'loss (?:functions?|norms?)|error measures?|training metrics?',
          _NORM, r'loss(?:es)?|objective|train\w*|optimi[sz]\w*', r'denot\w*|defin\w*|given|use\w*|where|represents?',
          r'minimi[sz]\w*|arg *min|back[- ]?propagat\w*'),
    frame('normalization', r'(?:normaliz\w*|normalis\w*|scal\w*).{0,40}(?:error|metric)|'
          r'(?:error|metric).{0,40}(?:normaliz\w*|normalis\w*|scaled)',
          r'normali[sz]\w*|rescal\w*|standardiz\w*', r'errors?|metrics?|' + _NORM,
          r'evaluat\w*|measur\w*|test\w*|results?|report\w*'),
    frame('time features', r'history|historical|past (?:states?|values?)|temporal (?:information|features?)',
          r'history|previous|preceding|historical|past|temporal', r'input\w*|features?|attribute\w*',
          r'add\w*|extra|append\w*|concatenat\w*|stack\w*|augment\w*|includ\w*', r'nodes?|derivatives?|states?'),
    frame('spatial approximation', r'local fields?|local behavio\w*|spatial (?:derivatives?|gradients?)',
          r'basis|kernel\w*|polynomial\w*|shape functions?|interpolat\w*',
          r'function\w*|solvers?|derivativ\w*|gradients?', r'combin\w*|sum|approximat\w*|estimat\w*|comput\w*'),
    frame('stencil', r'stencils?|difference formulas?', r'stencils?|difference formulas?',
          r'points?|order\w*|nodes?', r'discreti[sz]\w*|approximat\w*|derivativ\w*|scheme\w*|use\w*'),
    frame('integration', r'integration (?:method|scheme)|numerical scheme|time discretization|time[- ]stepping',
          r'methods?|scheme\w*|integrat\w*|discreti[sz]\w*',
          r'based on|derived from|inspired by|motivated by|adopt\w*|implement\w*',
          r'time|model\w*|equation\w*|stepp\w*|explicit|implicit', r'equations?|formulas?|updates?|schemes?'),
    frame('decoder', r'decod\w*|field (?:is )?reconstruct\w*|reconstruct\w* a field',
          r'decod\w*|reconstruct\w*', r'graph\w*|layers?|network\w*|architecture\w*|function\w*',
          r'replac\w*|map\w*|transform\w*|project\w*|implement\w*|consists?|combin\w*|comprised',
          r'(?:is|are|was|were) \w+ed (?:by|with|using|as|to)|defined on'),
)


def topics(query):
    requested = [item for item in FRAMES if item.question.search(query)]
    # Scaling an evaluation metric and fitting a loss are independent tasks.
    if (any(item.name == 'normalization' for item in requested)
            and not re.search(r'\b(?:train\w*|loss|learn\w*)\b', query, re.I)):
        requested = [item for item in requested if item.name != 'training loss']
    return requested


def strength(item, text):
    if not item.topic.search(text):
        return 0
    return sum(bool(detail.search(text)) for detail in item.details)


class Evidence(Focus):
    """Look up scientific details by paper, then rank only the returned windows."""

    def __init__(self, windows, docs):
        super().__init__(windows, docs)
        self.statements = defaultdict(dict)
        for wid, window in windows.documents.items():
            if wid in self.citations:
                continue
            paper = self.owners[wid]
            for sentence in sentences(window.page_content):
                tokens = None
                for item in FRAMES:
                    quality = strength(item, sentence)
                    if quality < 2:
                        continue
                    if tokens is None:
                        tokens = frozenset(query_terms(sentence))
                    entries = self.statements[paper, item.name].setdefault(wid, [])
                    entries.append((quality, tokens))

    def statement_scores(self, paper, request, pool=None):
        if (request.unresolved_scope or len(request.paper_ids) not in (1, 2)
                or paper not in request.paper_ids or LOCATOR.search(request.question)
                or ATTRIBUTED_CLAIM.search(request.question)):
            return {}
        query = clauses(request)[paper]
        terms = set(query_terms(query))
        scores = {}
        for item in topics(query):
            # A single slot cannot represent a list of interface and boundary
            # conditions. Keep the coverage selector on multi-field requests.
            if item.name == 'boundary enforcement' and (
                    sum(n.paper_id == paper for n in request.needs) > 1 or _BREAK.search(query)):
                continue
            index = self.statements.get((paper, item.name), {})
            for wid in index if pool is None else pool:
                if wid in index:
                    best = max((value, len(terms & tokens)) for value, tokens in index[wid])
                    # Prefer the first definition when later experiments
                    # repeat it with the same specificity.
                    page = self.page[self.representative[wid]]
                    scores[wid] = max(scores.get(wid, ()), (*best, -page))
        return scores

    def reserve(self, paper, request, seeds, depth):
        if depth <= 0:
            return []
        original = super().reserve(paper, request, seeds, depth)
        scores = self.statement_scores(paper, request)
        if not scores:
            return original
        best = max(scores, key=scores.get)
        if best in {self.windows.by_key[k] for k in (*seeds, *original)}:
            return original
        return unique([self.representative[best]] + original)[:depth]

    def order(self, request, keys, leads):
        order = super().order(request, keys, leads)
        for paper in request.paper_ids:
            scores = self.statement_scores(paper, request, pool=order)
            if not scores:
                continue
            best_score = max(scores.values())
            if any(scores.get(wid) == best_score for wid in order[:6]):
                continue
            best = min((wid for wid, score in scores.items() if score == best_score),
                       key=lambda wid: self.position[self.windows.members[wid][0]])
            slots = [i for i, wid in enumerate(order[:6]) if self.owners[wid] == paper]
            if len(request.paper_ids) == 2 and len(slots) < 3:
                slots = [i for i, wid in enumerate(order[:6]) if self.owners[wid] != paper]
            if len(slots) >= 3:
                target, previous = slots[-1], order.index(best)
                order[target], order[previous] = best, order[target]
        return order
