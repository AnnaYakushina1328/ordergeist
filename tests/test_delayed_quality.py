import pandas as pd
import pytest

from src.delayed_quality import (
    available_labels,
    cohort_metrics,
)


CONFIG = {
    "business": {
        "false_negative_cost": 8000,
        "false_positive_cost": 150,
    }
}


@pytest.fixture
def data():
    predictions = pd.DataFrame({
        "order_id": [1, 2, 3, 4],
        "decision_time": [
            "2026-05-01T10:00:00Z",
            "2026-05-01T11:00:00Z",
            "2026-05-02T10:00:00Z",
            "2026-05-02T11:00:00Z",
        ],
        "probability": [0.9, 0.1, 0.8, 0.2],
        "review": [True, False, False, True],
        "model_version": ["v1"] * 4,
        "is_fraud": [1, 0, 1, 0],
    })

    labels = pd.DataFrame({
        "order_id": [1, 2, 3, 4],
        "label_ready_time": [
            "2026-05-08T10:00:00Z",
            "2026-05-08T11:00:00Z",
            "2026-05-09T10:00:00Z",
            "2026-05-09T11:00:00Z",
        ],
        "is_fraud": [1, 0, 1, 0],
    })

    return predictions, labels


def test_future_labels_hidden(data):
    predictions, labels = data

    result = available_labels(
        predictions, labels, "2026-05-07"
    )

    assert result["is_fraud"].isna().all()


def test_exact_maturity_boundary(data):
    predictions, labels = data

    result = available_labels(
        predictions,
        labels,
        "2026-05-08T10:00:00Z",
    )

    assert result["label_available"].sum() == 1


def test_future_orders_excluded(data):
    predictions, labels = data

    result = available_labels(
        predictions,
        labels,
        "2026-05-01T10:30:00Z",
    )

    assert len(result) == 1


def test_partial_cohort(data):
    predictions, labels = data

    result = cohort_metrics(
        predictions,
        labels,
        "2026-05-08T10:30:00Z",
        CONFIG,
    )

    assert result.iloc[0]["ready_fraction"] == 0.5
    assert result.iloc[0]["status"] == "partial_labels"


def test_waiting_cohort(data):
    predictions, labels = data

    result = cohort_metrics(
        predictions, labels, "2026-05-07", CONFIG
    )

    assert result["status"].eq("waiting_labels").all()


def test_mature_cohort(data):
    predictions, labels = data

    result = cohort_metrics(
        predictions,
        labels,
        "2026-05-10",
        CONFIG,
        min_samples=2,
        min_positives=1,
    )

    assert result["status"].eq("ready").all()

    assert result.iloc[0]["pr_auc"] == 1.0
    assert result.iloc[0]["cost_rub"] == 0

    assert result.iloc[1]["cost_rub"] == 8150


def test_insufficient_positives(data):
    predictions, labels = data

    result = cohort_metrics(
        predictions, labels, "2026-05-10", CONFIG
    )

    assert result["status"].eq(
        "insufficient_data"
    ).all()


def test_duplicate_labels_rejected(data):
    predictions, labels = data

    labels = pd.concat([labels, labels])

    with pytest.raises(pd.errors.MergeError):
        available_labels(
            predictions, labels, "2026-05-10"
        )


def test_fallback_included_in_business_cost(data):
    predictions, labels = data

    predictions.loc[0, "probability"] = float("nan")
    predictions.loc[0, "review"] = False

    result = cohort_metrics(
        predictions, labels, "2026-05-10", CONFIG
    )

    assert result.iloc[0]["cost_rub"] == 8000
    assert result.iloc[0]["score_coverage"] == 0.5


def test_future_label_change_has_no_effect(data):
    predictions, labels = data

    first = available_labels(
        predictions, labels, "2026-05-07"
    )

    labels["is_fraud"] = 1 - labels["is_fraud"]

    second = available_labels(
        predictions, labels, "2026-05-07"
    )

    pd.testing.assert_frame_equal(first, second)
