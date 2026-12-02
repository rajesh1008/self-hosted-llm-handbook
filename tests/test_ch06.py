"""Tests for Chapter 6: the licence register and clause checker."""
import math, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.licence.register import (check, overall, trailing_sums, first_crossing, geometric_months, fingerprint,
                                   review_breakeven_months, UseProfile)
from shlh.synth import licence_cases as L

LIC = L.LICENCES
U = {u.key: u for u in L.USES}


def v(lk, uk):
    return overall(check(LIC[lk], U[uk]))


def test_serving_is_not_distribution_for_apache():
    assert v("apache-2.0", "saffron-pipelines") == "ok"
    assert v("apache-2.0", "nilgiri-desktop") == "obligation"     # shipping weights carries the notices


def test_internal_use_definitions_differ_but_pipelines_clear_both():
    # Kimi K3's internal use excludes outputs; Mistral's does not. Both clear pipelines, for different reasons.
    k = dict((c, r) for c, _, r in check(LIC["kimi-k3"], U["saffron-pipelines"]))
    m = dict((c, r) for c, _, r in check(LIC["mistral-ecosystem"], U["saffron-pipelines"]))
    assert k["model as a service"].startswith("not MaaS")
    assert m["model as a service"].startswith("internal use")


def test_maas_thresholds():
    assert v("kimi-k3", "saffron-erp-api") == "blocked"          # USD 41M combined revenue > USD 20M
    assert v("kimi-k3", "nilgiri-hosted-api") == "obligation"     # below the threshold: monitor
    assert v("mistral-ecosystem", "nilgiri-hosted-api") == "blocked"   # no threshold
    assert v("kimi-k3", "saffron-ask") == "review"


def test_osi_rule_is_a_gate():
    assert v("mit", "aldermoor-airgap") == "ok"
    for lk in ("kimi-k3", "mistral-ecosystem", "nvidia-nemotron"):
        assert v(lk, "aldermoor-airgap") == "blocked"


def test_indemnity_needs_counsel_unless_approved():
    u = UseProfile("x", "o", "d", "none", 1e6, accepts_indemnity=True)
    assert dict((c, vv) for c, vv, _ in check(LIC["nvidia-nemotron"], u))["indemnity"] == "ok"
    assert v("nvidia-nemotron", "saffron-internal") == "review"


def test_trailing_sum_by_hand():
    assert trailing_sums([1, 2, 3, 4], window=3) == [None, None, 6, 9]
    m = geometric_months(55_000, 0.12, 48)
    t = trailing_sums(m)
    n = first_crossing(t, 20e6)
    closed = math.log(20e6 * 0.12 * 1.12 ** 11 / (1.12 ** 12 - 1) / 55_000) / math.log(1.12)
    assert n == math.ceil(closed)                                    # 34.94 -> month 35


def test_fingerprint_normalises_whitespace_only():
    a = "Licence\nline two\n"
    assert fingerprint(a) == fingerprint("Licence  \r\nline two")
    assert fingerprint(a) != fingerprint("Licence\nline 2\n")


def test_review_breakeven():
    assert review_breakeven_months(2400, 300, 1200) == 2400 / 200
    assert review_breakeven_months(2400, 100, 1200) is None


def test_refresh_leaves_no_unknown_licences():
    assert set(L.TRACKER_LICENCE[k][0] for k in L.TRACKER_LICENCE) <= set(LIC)
    assert all(L.TRACKER_LICENCE[k][1] for k in L.TRACKER_LICENCE)


def test_unknown_and_empty_evidence_fail_closed():
    from shlh.licence.register import DatasetTerms, dataset_verdict
    assert overall([])=='review'
    assert dict((c,v) for c,v,_ in check(LIC['llama-3.1'],UseProfile('x','org','x','none',1)))['scale threshold']=='review'
    assert v('kimi-k3','nilgiri-hosted-api')=='obligation'
    assert dict((c,v) for c,v,_ in check(LIC['kimi-k3'],UseProfile('x','org','x','api',None)))['model as a service']=='review'
    assert dict((c,v) for c,v,_ in check(LIC['mistral-ecosystem'],UseProfile('x','org','x','api',0)))['model as a service']=='blocked'
    assert dataset_verdict(DatasetTerms('x','unknown','blocked','no grant'),commercial=False)[0]=='review'


def test_raw_digest_is_distinct_from_normalised_search_fingerprint():
    from shlh.licence.register import raw_fingerprint
    a,b=b'Clause\n',b'Clause  \r\n'
    assert fingerprint(a.decode())==fingerprint(b.decode())
    assert raw_fingerprint(a)!=raw_fingerprint(b)
    assert fingerprint('    Clause')!=fingerprint('Clause')
    assert fingerprint('\nClause')!=fingerprint('Clause')


def test_bad_usage_or_window_rejected():
    import pytest
    with pytest.raises(ValueError): check(LIC['kimi-k3'],UseProfile('x','o','d','typo',0))
    with pytest.raises(ValueError): check(LIC['kimi-k3'],UseProfile('x','o','d','api',float('nan')))
    with pytest.raises(ValueError): trailing_sums([1,2],0)
    with pytest.raises(ValueError): trailing_sums([1,float('nan')])


def test_unknown_display_thresholds_do_not_pass():
    use=UseProfile('x','o','d','api',1,product_mau=None,product_monthly_revenue=None)
    verdicts={c:v for c,v,_ in check(LIC['kimi-k3'],use)}
    assert verdicts['display attribution']=='review'
    use.product_mau=200_000_000
    assert {c:v for c,v,_ in check(LIC['kimi-k3'],use)}['display attribution']=='obligation'
