from types import SimpleNamespace

import pytest

from rag_lab.evaluation.citation_groups import links, resolve_group
from rag_lab.evaluation.judge_v2 import Case, Passage


def make_case(answer):
    evidence = [Passage(id=k, paper_id=k[0], pdf_page_number=i, text='Synthetic text.')
                for i, k in enumerate(('a:1', 'b:2', 'c:3'), 1)]
    return SimpleNamespace(evidence=evidence, answer=answer, citations=Case.citations.__get__(
        SimpleNamespace(evidence=evidence, answer=answer)))


def claim(quote, cited, required, grounding='supported', worthy=True):
    return dict(quote=quote, citations=cited, evidence_ids=required, grounding=grounding, citation_worthy=worthy)


@pytest.mark.parametrize('sep', ['; SOURCE ', ', ', '; ', ';\nSOURCE ', ';SOURCE '])
def test_expand_precise_original_labels_only_without_renumbering_claims(sep):
    case = make_case('[SOURCE a:1:pdfpage1' + sep + 'b:2:pdfpage2] and [SOURCE c:3:pdfpage3]')
    claims = [claim('Pair', [1], ['a:1', 'b:2']), claim('Single', [2], ['c:3'])]
    a, b = (links(case, claims, expand=flag) for flag in (False, True))
    assert a['citation_identity'] == 0.5 and a['citation_completeness'] == 0.5
    assert b['citation_identity'] == b['citation_precision'] == b['citation_completeness'] == 1.0
    assert b['expanded_groups'] == 1 and b['expanded_labels'] == 2
    assert b['claims'][1]['cited'] == ['c:3']
    assert case.citations()[1]['passage_id'] is None


@pytest.mark.parametrize('bad', ['b:2:pdfpage1', 'b:1:pdfpage2', 'b:2', 'unknown', 'b:2:pdfpage2 extra',
                                 'b:2:pdfpage02', 'B:2:pdfpage2', 'b:2:page1', '', 'b:2:pdfpage2;'])
def test_invalid_member_leaves_the_original_group_unresolved(bad):
    labels = {'a:1:pdfpage1': 'a:1', 'b:2:pdfpage2': 'b:2'}
    assert resolve_group('a:1:pdfpage1; SOURCE ' + bad, labels) is None


@pytest.mark.parametrize('sep', [', SOURCE ', ',SOURCE '])
def test_an_existing_marker_split_remains_two_numbers_and_claim_assignment_is_preserved(sep):
    case = make_case('[SOURCE a:1:pdfpage1' + sep + 'b:2:pdfpage2]')
    result = links(case, [claim('Uses both', [1], ['a:1', 'b:2'])], expand=True)
    assert result['expanded_groups'] == 0 and result['unassigned_citation_markers'] == 1
    assert result['citation_completeness'] == 0 and result['citation_precision'] == 0.5
    assert result['claims'][0]['missing'] == ['b:2']


def test_valid_identity_does_not_imply_assigned_evidence():
    case = make_case('[SOURCE a:1:pdfpage1; b:2:pdfpage2]')
    claims = [claim('Only one required', [1], ['a:1']), claim('Other fact', [1], [], 'insufficient')]
    report = links(case, claims, expand=True)
    assert report['citation_identity'] == 1 and report['citation_precision'] == 0.25
    assert report['citation_completeness'] == 0.5
    assert report['claims'][0]['outside'] == ['b:2']
    assert not report['claims'][1]['full_group']


def test_same_label_never_earns_two_links_per_claim():
    case = make_case('[SOURCE a:1:pdfpage1; SOURCE a:1:pdfpage1; c:3:pdfpage3]')
    report = links(case, [claim('Only A', [1], ['a:1'])], expand=True)
    assert report['linked_citations'] == 2 and report['citation_precision'] == 0.5


def test_preserve_missing_citation_denominators_and_reject_out_of_range_claim_index():
    case = make_case('No links')
    report = links(case, [claim('Claim', [], ['a:1'])], expand=True)
    assert report['citation_precision'] is None and report['citation_identity'] is None
    assert report['citation_completeness'] == 0
    with pytest.raises(ValueError):
        links(case, [claim('Bad', [1], ['a:1'])], expand=True)
