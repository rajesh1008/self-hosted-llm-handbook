import os, sys, csv, pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from shlh.deploy.modes import MODE_IDS, LAYERS, MATRIX, DUTIES, layer_counts, duty_counts, request_path, exposure_summary
from shlh.synth.saffron_modes import MODE_TABLE
from shlh.calculators import endpoint_breakeven as eb
from shlh.calculators import availability as av


def test_matrix_is_complete_and_uses_known_codes():
    for m in MODE_IDS:
        assert set(MATRIX[m]) == set(LAYERS)
        assert all(MATRIX[m][l][0] in "OSVDX" and MATRIX[m][l][1] for l in LAYERS)
        assert sum(layer_counts(m).values()) == len(LAYERS)


def test_closed_weights_are_never_available():
    assert MATRIX["frontier_api"]["weights"][0] == "X"
    assert all(MATRIX[m]["weights"][0] != "X" for m in MODE_IDS if m != "frontier_api")


def test_every_duty_row_covers_every_mode():
    for row in DUTIES:
        assert len(row) == 1 + len(MODE_IDS)
        assert all(c in "OSV-" for c in row[1:])


def test_evaluation_never_transfers():
    row = [r for r in DUTIES if r[0].startswith("evaluation")][0]
    assert set(row[1:]) == {"O"}


def test_owning_the_runtime_means_carrying_most_duties():
    assert duty_counts("own_cluster")["O"] > duty_counts("managed_dedicated")["O"] > duty_counts("frontier_api")["O"] - 1


def test_hosted_tracing_adds_an_outside_storer():
    a = exposure_summary(request_path("rented_gpu"))
    b = exposure_summary(request_path("rented_gpu", saas_tracing_with_prompts=True))
    assert b["n_outside_readers"] == a["n_outside_readers"] + 1
    assert b["n_outside_storers"] == a["n_outside_storers"] + 1
    assert exposure_summary(request_path("desk_side"))["n_outside_readers"] == 0


def test_serverless_by_hand():
    # 2,269.1 Mtok in at 0.15 + 281.0 Mtok out at 0.60
    assert eb.serverless_month(2269.1, 281.0, 0.15, 0.60) == pytest.approx(509.0, abs=0.1)


def test_breakeven_from_provider_illustration():
    # USD 3/hour against USD 1 per million tokens breaks even at 3 Mtok/h, 72 Mtok/day
    assert eb.breakeven_mtok_per_hour(3.0, 1.0) * 24 == pytest.approx(72)


def test_dedicated_cost_per_mtok_scales_inversely_with_utilisation():
    full = eb.dedicated_cost_per_mtok(4.0, 10_000, 1.0)
    assert eb.dedicated_cost_per_mtok(4.0, 10_000, 0.25) == pytest.approx(4 * full)
    with pytest.raises(ValueError):
        eb.dedicated_cost_per_mtok(4.0, 10_000, 0)


def test_availability_by_hand():
    # one failure a month, 8 hours to restore: 8/730 down
    assert av.unavailability_single(1, 8) == pytest.approx(8 / 730)
    assert av.downtime_minutes_per_month(0.001) == pytest.approx(43.8)


def test_common_cause_dominates_redundancy():
    indep = av.unavailability_replicated(1, 8, 2, 0.0)
    corr = av.unavailability_replicated(1, 8, 2, 0.05)
    assert corr > 5 * indep


def test_mode_table_uses_known_modes_and_has_current_mode_for_each_workload():
    for wk, rows in MODE_TABLE.items():
        assert all(m in MODE_IDS for m, _, _ in rows)
        assert sum(1 for _, s, _ in rows if s == "current") == 1


def test_lab_outputs_are_consistent():
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    p = os.path.join(here, "runs", "ch02", "breakeven.csv")
    if not os.path.exists(p):
        pytest.skip("run labs/ch02/run_ch02.py first")
    rows = list(csv.DictReader(open(p)))
    assert len(rows) == 7
    total = sum(float(r["serverless_usd"]) for r in rows)
    assert total < eb.dedicated_month(5.49)
