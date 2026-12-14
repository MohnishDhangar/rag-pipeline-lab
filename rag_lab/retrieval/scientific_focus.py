"""Find concrete experimental details in authorized scientific page windows.

Role matches are retrieval cues only. They do not assert that a claim is true.
The index keeps a posting per display window, with no review data or scores.
"""
from collections import defaultdict
from dataclasses import dataclass
import re
import unicodedata

from rag_lab.retrieval.bounded_repair import query_terms
from rag_lab.retrieval.comparison_evidence import ATTRIBUTED_CLAIM, comparison_queries
from rag_lab.retrieval.scientific_structure import LOCATOR, Structure
from rag_lab.retrieval.scoped_colbert import remove_source_mentions


def focus_queries(request):
    """Preserve shared predicates when a paper name is followed by a noun.

    For independent questions joined by a conjunction, use each half on its
    own. Keep qualifications and negation in both queries when in doubt.
    """
    text = ' '.join(unicodedata.normalize('NFKC', request.question).split())
    papers, aliases = request.paper_ids, request.explicit_matches
    if len(papers) != 2 or len(aliases) != 2:
        return comparison_queries(text, request)
    joint = remove_source_mentions(text, aliases)
    shared = dict.fromkeys(papers, joint if query_terms(joint) else text)
    if re.search(r'\b(?:no|not|never|except|without|unless|only|neither)\b|[<>≤≥±]', text, re.I):
        return shared
    split = re.split(r',?\s+(?:and|while|whereas)\s+(?=(?:which|what|how|where|when|why|does|do|is|are)\b)',
                     text, flags=re.I)
    if len(split) == 2:
        local = {}
        for part in split:
            found = [p for p, name in zip(papers, aliases, strict=True)
                     if re.search(r'(?<!\w)' + re.escape(name) + r'(?!\w)', part, re.I)]
            clause = remove_source_mentions(part, aliases)
            if len(found) == 1 and query_terms(clause):
                local[found[0]] = clause
        if len(local) == 2:
            return local
    # Names can have short modifiers, as in "A baseline and B differ in ...".
    # The shared predicate after both names must reach the first paper too.
    if re.search(r'\b(?:differ|for (?:their|each|both)|use (?:for|to))\b', joint, re.I):
        return shared
    return comparison_queries(text, request)


def primary_queries(request):
    """Only repair a split that lost a shared predicate.

    If the original lookup kept both scientific clauses together, retain
    their context. The field index can still use a narrower local clause.
    """
    text = ' '.join(unicodedata.normalize('NFKC', request.question).split())
    original = comparison_queries(text, request)
    if len(set(original.values())) < 2:
        return original
    focused = focus_queries(request)
    return focused if len(set(focused.values())) == 1 else original


def words(pattern):
    return re.compile(r'\b(?:' + pattern + r')\b', re.I)


@dataclass(frozen=True)
class Cue:
    """A requested concept, its local evidence vocabulary and a related action."""
    name: str
    question: re.Pattern
    subject: re.Pattern
    relation: re.Pattern


def cue(name, question, subject, relation):
    return Cue(name, words(question), words(subject), words(relation))


CUES = (
    cue('hardware', r'accelerators?|GPUs?|CPUs?|processors?|hardware',
        r'GPUs?|CPUs?|TPUs?|cores?|processors?|accelerators?',
        r'(?:\d+|single|one|two|three|four|five|six|seven|eight|sixteen|multiple) (?:[\w-]+ ){0,3}'
        r'(?:GPUs?|CPUs?|TPUs?|cores?|processors?|accelerators?)'),
    cue('software', r'software|(?:external|commercial|simulation|numerical) (?:packages?|codes?|solvers?)',
        r'software|commercial|packages?|toolkits?|libraries|library',
        r'solv(?:e|es|ed|ing)|simulat(?:e|es|ed|ing|ion)|comput(?:e|es|ed|ing|ation)|implement\w*|generat\w*'),
    cue('duration', r'(?:how long|length|duration|steps?)\b.{0,45}\b(?:trajector\w*|sequence\w*|rollouts?)|'
                    r'(?:trajector\w*|sequence\w*|rollouts?)\b.{0,45}\b(?:length|duration|steps?)',
        r'trajector\w*|sequences?|rollouts?', r'\d+ (?:time[- ]?)?steps?|length (?:of |is )?\d+'),
    cue('variational', r'functionals?|minimi[sz]\w*',
        r'functionals?|energy|objectives?|loss(?:es)?', r'minimi[sz]\w*|optimi[sz]\w*'),
    cue('metric', r'loss norms?|error measures?|training metrics?',
        r'MSE|MAE|RMSE|mean (?:absolute|squared?) error|L ?[012]|cross[- ]entropy',
        r'loss|train\w*|learn\w*|minimi[sz]\w*|objective'),
    cue('forecast', r'root[- ]mean[- ]squared? errors?|RMSE',
        r'root[- ]mean[- ]squared? errors?|RMSE', r'rollouts?|horizons?|steps?|forecast\w*|trajector\w*'),
    cue('boundary_weight', r'boundar\w*\b.{0,35}\bweight\w*|weight\w*\b.{0,35}\bboundar\w*',
        r'boundar\w*|BCs?|Dirichlet|Neumann', r'weight\w*|penalt\w*|balanc\w*'),
    cue('boundary', r'(?:impos\w*|prescrib\w*|enforc\w*)\b.{0,50}\b(?:boundar\w*|displacements?|constraints?)',
        r'Dirichlet|Neumann|boundary (?:conditions?|values?)', r'impos\w*|prescrib\w*|enforc\w*|assign\w*'),
    cue('labels', r'labels?|label(?:l)?ed|supervis\w*',
        r'label\w*|supervis\w*|ground[- ]truth', r'train\w*|minimi[sz]\w*|optimi[sz]\w*|loss(?:es)?'),
    cue('architecture', r'architectures?|input representations?',
        r'architectures?|representations?', r'combin\w*|hybrid|instead|unlike|in contrast|versus|both'),
    cue('hierarchy', r'hierarch\w*|coarsen\w*',
        r'hierarch\w*|coarsen\w*', r'construct\w*|sampl\w*|cluster\w*|pool\w*|select\w*'),
    cue('derivative', r'derivatives?|gradients?',
        r'derivatives?|gradients?', r'kernel\w*|approximat\w*|comput\w*|discreti[sz]\w*|stencils?'),
    cue('forcing', r'forcing', r'forcing', r'interpolat\w*|construct\w*|encod\w*|convert\w*|defin\w*'),
    cue('discretization', r'stencils?|difference formulas?',
        r'stencils?|finite[- ]difference\w*', r'points?|order|approximat\w*|discreti[sz]\w*'),
)

# Prefer an operational explanation to a list of related terms. These signals
# describe the form of a statement, never a specific answer or paper.
PROCEDURE = words(
    r'(?:is|are|was|were|be) (?:(?:then|\w+ly) )?(?:\w+ed|given|built|chosen) (?:\w+ly )?'
    r'(?:by|through|with|as|to|from|via|using)|'
    r'(?:constructs?|defines?|computes?|assigns?|creates?) .{1,72} (?:via|through|using|by)|'
    r'(?:we|model|network) (?:minimi[sz]e\w*|solve\w*|combine\w*)|'
    r'by minimi[sz]ing|instead of|rather than|in contrast to')

DEFINITION = words(
    r'(?:by|via) (?:minimi[sz]ing|optimi[sz]ing)|'
    r'(?:assigned|given|set to) (?:equal|unequal|constant|fixed|different) \w+|'
    r'(?:is|are|was|were|be) (?:\w+ly )?(?:defined|constructed|calculated|enforced|reported|'
    r'assigned|generated|estimated|obtained|approximated|built|computed|used) (?:\w+ly )?'
    r'(?:by|through|with|as|to|from|via|using|for|throughout)|'
    r'(?:constructs?|defines?|computes?|assigns?|creates?) .{1,72} (?:via|through|using|by)')
EQUATION = words(r'eq(?:uation)?\.? *\(?\d+|arg ?min|arg ?max')


def sentences(text):
    text = re.sub(r'([a-z])-\s+([a-z])', r'\1\2', unicodedata.normalize('NFKC', text))
    return re.split(r'(?<=[.!?])\s+(?=[A-Z])', ' '.join(text.split()))


class Focus(Structure):
    """Reserve at most one display slot per paper for a matching statement."""

    def __init__(self, windows, docs):
        super().__init__(windows, docs)
        self.postings = defaultdict(dict)
        self.owners = {}
        self.representative = {}
        for paper in self.keys:
            for key in self.keys[paper]:
                self.representative.setdefault(windows.by_key[key], key)
        for wid, members in windows.members.items():
            paper = self.owners[wid] = self.source[members[0]]
            if wid in self.citations:
                continue
            for sentence in sentences(windows.documents[wid].page_content):
                for role in CUES:
                    subject = role.subject.search(sentence)
                    if not subject:
                        continue
                    local = sentence[max(0, subject.start()-150):subject.end()+150]
                    if role.relation.search(local):
                        posting = self.postings[paper, role.name].setdefault(wid, [])
                        strength = (2 if DEFINITION.search(local) else int(bool(PROCEDURE.search(local))))
                        posting.append((strength, bool(EQUATION.search(local)), frozenset(query_terms(local))))

    def matches(self, paper, request, *, pool=None):
        if (request.unresolved_scope or len(request.paper_ids) not in (1, 2)
                or paper not in request.paper_ids or LOCATOR.search(request.question)
                or ATTRIBUTED_CLAIM.search(request.question)):
            return {}
        clause = focus_queries(request)[paper]
        terms = set(query_terms(clause))
        for role in CUES:
            if role.question.search(clause):
                postings = self.postings.get((paper, role.name), {})
                math = role.name in {'variational', 'metric', 'discretization'}
                return {wid: max((strength, math and equation, len(terms & tokens))
                                 for strength, equation, tokens in postings[wid])
                        for wid in (postings if pool is None else pool) if wid in postings}
        return {}

    def reserve(self, paper, request, seeds, depth):
        """Take distinct pre-indexed hits within this paper's existing allowance."""
        if depth <= 0:
            return []
        if any(self.source[key] != paper for key in seeds):
            raise ValueError('Out-of-scope focus seed')
        matches = self.matches(paper, request)
        seen = {self.windows.by_key[key] for key in seeds}
        pages, result = set(), []
        for wid in sorted(matches, key=matches.get, reverse=True):
            key = self.representative[wid]
            if wid not in seen and self.page[key] not in pages:
                pages.add(self.page[key])
                result.append(key)
                if len(result) == depth:
                    break
        return result

    def order(self, request, keys, leads):
        order = super().order(request, keys, leads)
        for paper in request.paper_ids:
            matches = self.matches(paper, request, pool=order)
            present = [wid for wid in order if wid in matches]
            if not present:
                continue
            by_paper = [wid for wid in order if self.owners[wid] == paper]
            # With comparable definitions prefer a different page to a third
            # view of an existing one. A numbered locator bypasses this policy.
            pages = {self.page[self.representative[wid]] for wid in by_paper[:2]}

            def priority(wid):
                strength, formula, overlap = matches[wid]
                page = self.page[self.representative[wid]]
                diverse = len(request.paper_ids) == 2 and strength == 2 and page not in pages
                return strength, formula, diverse, overlap, -page if strength == 2 else 0

            best = max(present, key=priority)
            if best in order[:6]:
                continue
            slots = [i for i, wid in enumerate(order[:6]) if self.owners[wid] == paper]
            # Preserve at least the first two results for each source.
            if len(request.paper_ids) == 2:
                # Hold each third position for its own paper. If the initial
                # leaders split 4/2, the fourth position can go to the peer.
                if len(slots) < 3:
                    slots = [i for i, wid in enumerate(order[:6]) if self.owners[wid] != paper]
                else:
                    slots = slots[:3]
            if len(slots) >= 3:
                target, original = slots[-1], order.index(best)
                order[target], order[original] = best, order[target]
        return order
