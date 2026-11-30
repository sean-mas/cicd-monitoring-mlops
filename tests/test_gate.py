from taxi_mlops import gate

CANDIDATE = {"train_month": "2024-01", "rmse": 6.0, "baseline_rmse": 9.0}


def test_first_model_only_needs_to_beat_the_baseline():
    assert gate.check(CANDIDATE, None, 0.02).passed


def test_model_that_learned_nothing_fails():
    verdict = gate.check({**CANDIDATE, "rmse": 9.5}, None, 0.02)
    assert not verdict.passed
    assert "baseline" in verdict.reasons[0]


def test_small_regression_passes_and_large_one_fails():
    production = {"train_month": "2024-01", "rmse": 6.0}
    assert gate.check({**CANDIDATE, "rmse": 6.1}, production, 0.02).passed
    failed = gate.check({**CANDIDATE, "rmse": 6.2}, production, 0.02)
    assert not failed.passed
    assert failed.limit_rmse == 6.12


def test_scores_from_different_months_are_not_compared():
    production = {"train_month": "2023-12", "rmse": 1.0}
    verdict = gate.check(CANDIDATE, production, 0.02)
    assert verdict.passed
    assert "not comparable" in verdict.reasons[1]


def test_markdown_names_the_result():
    text = gate.markdown(gate.check(CANDIDATE, None, 0.02))
    assert "passed" in text
