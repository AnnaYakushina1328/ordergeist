import pandas as pd
import pytest

from src.retraining_data import select_mature
from src.evaluate_retraining import quality_gates
from src.update_gate import decide_update, technical_gates


@pytest.fixture
def gates():
    return {
        "require_positive_savings": True,
        "require_positive_ci": True,
        "require_pr_auc_not_lower": True,
        "max_monthly_reviews": 3000,
        "max_p95_ms": 100,
        "max_error_rate": 0.01,
    }


@pytest.fixture
def temporal_data():
    return pd.DataFrame({
        "order_id": [1, 2, 3, 4, 5],
        "decision_time": pd.to_datetime([
            "2026-06-01",
            "2026-06-02",
            "2026-06-08",
            "2026-06-09",
            "2026-06-16",
        ], utc=True),
        "label_ready_time": pd.to_datetime([
            "2026-06-08",
            "2026-06-09",
            "2026-06-15",
            "2026-06-16",
            "2026-06-23",
        ], utc=True),
        "is_fraud": [0, 1, 0, 1, 0],
    })


def test_mature_selection(temporal_data):
    selected, info = select_mature(
        temporal_data,
        pd.Timestamp("2026-06-01", tz="UTC"),
        pd.Timestamp("2026-06-15", tz="UTC"),
    )

    assert selected["order_id"].tolist() == [1, 2, 3]
    assert info["excluded_immature"] == 1


def test_label_ready_at_boundary(temporal_data):
    selected, _ = select_mature(
        temporal_data,
        pd.Timestamp("2026-06-01", tz="UTC"),
        pd.Timestamp("2026-06-15", tz="UTC"),
    )

    assert 3 in selected["order_id"].tolist()


def test_future_order_excluded(temporal_data):
    selected, _ = select_mature(
        temporal_data,
        pd.Timestamp("2026-06-01", tz="UTC"),
        pd.Timestamp("2026-06-15", tz="UTC"),
    )

    assert 5 not in selected["order_id"].tolist()


def test_missing_mature_label(temporal_data):
    temporal_data.loc[0, "is_fraud"] = float("nan")

    with pytest.raises(ValueError):
        select_mature(
            temporal_data,
            pd.Timestamp("2026-06-01", tz="UTC"),
            pd.Timestamp("2026-06-15", tz="UTC"),
        )


def test_selection_does_not_change_source(temporal_data):
    original = temporal_data.copy(deep=True)

    select_mature(
        temporal_data,
        pd.Timestamp("2026-06-01", tz="UTC"),
        pd.Timestamp("2026-06-15", tz="UTC"),
    )

    pd.testing.assert_frame_equal(
        temporal_data, original
    )


def test_approval_preserves_active_version():
    result = decide_update(
        {"quality": True},
        {"latency": True},
    )

    assert result["status"] == "approved_for_shadow"
    assert result["active_version"] == "v1"
    assert result["shadow_allowed"] is True
    assert result["automatic_promotion"] is False


def test_quality_rejection():
    result = decide_update(
        {"quality": False},
        {"latency": True},
    )

    assert result["status"] == "rejected"
    assert result["active_version"] == "v1"
    assert result["shadow_allowed"] is False


def test_technical_rejection():
    result = decide_update(
        {"quality": True},
        {"latency": False},
    )

    assert result["status"] == "rejected"
    assert "latency" in result["failed_checks"]


def test_pending_measurement():
    result = decide_update(
        {"quality": True},
        {"latency": None},
    )

    assert result["status"] == "pending"
    assert result["shadow_allowed"] is False


def test_empty_checks():
    with pytest.raises(ValueError):
        decide_update({}, {})


def test_all_quality_gates(gates):
    result = quality_gates(
        {"cost_rub": 1000, "pr_auc": 0.02},
        {
            "cost_rub": 900,
            "pr_auc": 0.03,
            "stream_reviews": 3000,
        },
        {"ci_low": 0.01},
        gates,
    )

    assert all(result.values())


def test_negative_confidence_interval(gates):
    result = quality_gates(
        {"cost_rub": 1000, "pr_auc": 0.02},
        {
            "cost_rub": 900,
            "pr_auc": 0.03,
            "stream_reviews": 1000,
        },
        {"ci_low": -0.01},
        gates,
    )

    assert result["positive_confidence_interval"] is False


def test_lower_pr_auc(gates):
    result = quality_gates(
        {"cost_rub": 1000, "pr_auc": 0.02},
        {
            "cost_rub": 900,
            "pr_auc": 0.01,
            "stream_reviews": 1000,
        },
        {"ci_low": 0.01},
        gates,
    )

    assert result["pr_auc_not_lower"] is False


def test_higher_cost(gates):
    result = quality_gates(
        {"cost_rub": 1000, "pr_auc": 0.02},
        {
            "cost_rub": 1100,
            "pr_auc": 0.03,
            "stream_reviews": 1000,
        },
        {"ci_low": -0.01},
        gates,
    )

    assert result["positive_savings"] is False


def test_budget_violation(gates):
    result = quality_gates(
        {"cost_rub": 1000, "pr_auc": 0.02},
        {
            "cost_rub": 900,
            "pr_auc": 0.03,
            "stream_reviews": 3001,
        },
        {"ci_low": 0.01},
        gates,
    )

    assert result["monthly_budget"] is False


def test_technical_success(gates):
    result = technical_gates(
        25, 0.0, 200, 200, True, True, gates
    )

    assert all(result.values())


def test_latency_violation(gates):
    result = technical_gates(
        101, 0.0, 200, 200, True, True, gates
    )

    assert result["latency"] is False


def test_error_rate_violation(gates):
    result = technical_gates(
        25, 0.02, 200, 200, True, True, gates
    )

    assert result["error_rate"] is False


def test_throughput_violation(gates):
    result = technical_gates(
        25, 0.0, 180, 200, True, True, gates
    )

    assert result["throughput"] is False


def test_incompatible_features(gates):
    result = technical_gates(
        25, 0.0, 200, 200, False, True, gates
    )

    assert result["feature_compatibility"] is False


def test_failed_tests(gates):
    result = technical_gates(
        25, 0.0, 200, 200, True, False, gates
    )

    assert result["automated_tests"] is False


def test_invalid_latency(gates):
    result = technical_gates(
        float("nan"), 0.0, 200, 200, True, True, gates
    )

    assert result["latency"] is False