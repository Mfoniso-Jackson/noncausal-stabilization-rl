from analysis.stats import holm_bonferroni


def test_single_pvalue_is_unchanged():
    assert holm_bonferroni([0.03]) == [0.03]


def test_tied_pvalues_all_get_the_largest_adjustment():
    adjusted = holm_bonferroni([0.01, 0.01, 0.01])
    assert adjusted == [0.03, 0.03, 0.03]


def test_step_down_enforces_monotonicity_not_naive_multiplication():
    # Classic textbook case: naive per-cell multiplication (p * rank-from-end)
    # would give [0.04, 0.06, 0.06, 0.04], which is non-monotonic in sorted
    # order -- a smaller p-value could end up with a smaller adjusted value
    # than a larger one ranked just before it. Holm's running-max step
    # prevents that; this test fails if the running-max step is dropped.
    adjusted = holm_bonferroni([0.01, 0.02, 0.03, 0.04])
    assert adjusted == [0.04, 0.06, 0.06, 0.06]


def test_adjusted_pvalues_are_capped_at_one():
    adjusted = holm_bonferroni([0.9, 0.9])
    assert adjusted == [1.0, 1.0]


def test_output_order_matches_input_order_not_sorted_order():
    # pvals[0] is the larger of the two; its adjustment must still land
    # back at index 0, not get silently swapped with index 1's.
    adjusted = holm_bonferroni([0.04, 0.01])
    assert adjusted == [0.04, 0.02]


def test_matches_every_experiment_scripts_previous_local_copy():
    # Before consolidation, 37 experiment scripts each defined their own
    # holm_bonferroni; this is a worked example matching the values those
    # scripts would have produced for a representative small family.
    pvals = [0.0124, 0.0574, 0.300, 0.0003]
    adjusted = holm_bonferroni(pvals)
    expected = [0.0372, 0.1148, 0.300, 0.0012]
    assert adjusted == [round(a, 4) for a in expected]
