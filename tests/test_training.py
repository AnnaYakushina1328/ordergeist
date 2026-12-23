import joblib
import numpy as np
import pandas as pd
import pytest

from src.common import load_config
from src.features import FEATURE_COLUMNS

from src.models import (
    make_models,
    prepare_input,
    raw_scores,
    fit_calibrator,
    predict_probability,
)

from src.metrics import (
    business_metrics,
    classification_metrics,
    choose_threshold,
    expected_calibration_error,
)

from src.train import split_validation


@pytest.fixture(scope="module")
def sample():
    rng = np.random.default_rng(2026)
    n = 1200

    frame = pd.DataFrame({
        "amount_rub": rng.uniform(100, 50000, n),
        "account_age_days": rng.integers(0, 500, n),
        "payment_method": rng.choice(
            ["card", "sbp", "cash_on_delivery"],
            n,
        ),
        "orders_last_hour": rng.poisson(1, n),
        "device_risk": rng.uniform(0, 1, n),
        "device_missing": np.zeros(n, dtype=int),
    })

    y = (
        frame["device_risk"]
        + rng.normal(0, 0.15, n)
        > 0.8
    ).astype(int).to_numpy()

    frame.loc[0, "device_risk"] = np.nan
    frame.loc[0, "device_missing"] = 1

    return frame, y


@pytest.fixture(scope="module")
def bundles(sample):
    X, y = sample
    config = load_config()

    config["training"]["boosting"]["max_iter"] = 10

    result = {}

    for name, model in make_models(config).items():
        model.fit(X.iloc[:800], y[:800])

        scores = raw_scores(
            model,
            X.iloc[800:1000],
        )

        calibrator = fit_calibrator(
            scores,
            y[800:1000],
        )

        result[name] = {
            "model": model,
            "calibrator": calibrator,
        }

    return result


def test_feature_order(sample):
    X, _ = sample

    prepared = prepare_input(
        X[FEATURE_COLUMNS[::-1]]
    )

    assert prepared.columns.tolist() == FEATURE_COLUMNS


def test_missing_required_feature(sample):
    X, _ = sample

    with pytest.raises(ValueError):
        prepare_input(
            X.drop(columns="amount_rub")
        )


def test_business_cost():
    y = [1, 1, 0, 0]
    review = [True, False, True, False]

    result = business_metrics(
        y,
        review,
        load_config(),
    )

    assert result["tp"] == 1
    assert result["fp"] == 1
    assert result["fn"] == 1
    assert result["tn"] == 1

    assert result["cost_rub"] == 8150
    assert result["saved_rub"] == 7850


def test_no_review_cost():
    result = business_metrics(
        [1, 0, 1],
        [False, False, False],
        load_config(),
    )

    assert result["cost_rub"] == 16000
    assert result["reviews"] == 0


def test_threshold_budget():
    rng = np.random.default_rng(2026)

    y = rng.integers(0, 2, 1000)
    p = rng.random(1000)

    result = choose_threshold(
        y,
        p,
        load_config(),
    )

    assert result["reviews"] <= 15
    assert result["review_rate"] <= 0.015


def test_threshold_tied_scores():
    y = np.array([0, 1] * 100)
    p = np.full(200, 0.1)

    result = choose_threshold(
        y,
        p,
        load_config(),
    )

    assert result["reviews"] == 0


def test_perfect_calibration():
    assert expected_calibration_error(
        [0, 1],
        [0.0, 1.0],
    ) == 0.0


def test_perfect_ranking():
    result = classification_metrics(
        [0, 0, 1, 1],
        [0.1, 0.2, 0.8, 0.9],
    )

    assert result["roc_auc"] == 1.0
    assert result["pr_auc"] == 1.0


@pytest.mark.parametrize(
    "name",
    ["rule", "logistic", "boosting"],
)
def test_probability_range(
    name,
    bundles,
    sample,
):
    X, _ = sample

    p = predict_probability(
        bundles[name],
        X.iloc[:20],
    )

    assert p.shape == (20,)
    assert np.isfinite(p).all()
    assert ((p >= 0) & (p <= 1)).all()


@pytest.mark.parametrize(
    "name",
    ["rule", "logistic", "boosting"],
)
def test_column_permutation(
    name,
    bundles,
    sample,
):
    X, _ = sample

    first = predict_probability(
        bundles[name],
        X,
    )

    second = predict_probability(
        bundles[name],
        X[FEATURE_COLUMNS[::-1]],
    )

    np.testing.assert_allclose(
        first,
        second,
        atol=1e-12,
        rtol=0,
    )


@pytest.mark.parametrize(
    "name",
    ["rule", "logistic", "boosting"],
)
def test_unknown_category(
    name,
    bundles,
    sample,
):
    X, _ = sample

    frame = X.iloc[:5].copy()
    frame["payment_method"] = "new_payment"

    p = predict_probability(
        bundles[name],
        frame,
    )

    assert np.isfinite(p).all()


@pytest.mark.parametrize(
    "name",
    ["rule", "logistic", "boosting"],
)
def test_serialization(
    name,
    bundles,
    sample,
    tmp_path,
):
    X, _ = sample

    path = tmp_path / "model.joblib"

    joblib.dump(
        bundles[name],
        path,
    )

    restored = joblib.load(path)

    before = predict_probability(
        bundles[name],
        X,
    )

    after = predict_probability(
        restored,
        X,
    )

    np.testing.assert_allclose(
        before,
        after,
        atol=1e-12,
        rtol=0,
    )


def test_validation_is_chronological():
    frame = pd.DataFrame({
        "order_id": range(100),
        "decision_time": pd.date_range(
            "2026-03-01",
            periods=100,
            freq="h",
        ),
        "is_fraud": [0, 1] * 50,
    })

    calibration, selection = split_validation(
        frame.sample(
            frac=1,
            random_state=2026,
        ),
        0.5,
    )

    assert (
        calibration["decision_time"].max()
        < selection["decision_time"].min()
    )

    assert len(calibration) == 50
    assert len(selection) == 50
