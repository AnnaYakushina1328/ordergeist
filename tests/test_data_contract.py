import numpy as np
import pandas as pd
import pytest

from src.data_contract import validate_features


@pytest.fixture
def frame():
    return pd.DataFrame({
        "amount_rub": [1000, 2000, 3000],
        "account_age_days": [10, 20, 30],
        "payment_method": ["card", "sbp", "card"],
        "orders_last_hour": [0, 1, 2],
        "device_risk": [0.1, 0.8, np.nan],
        "device_missing": [0, 0, 1],
    })


def test_valid_contract(frame):
    result = validate_features(frame)

    assert result["invalid_rows"] == 0
    assert result["valid_rows"] == 3


def test_missing_column(frame):
    result = validate_features(
        frame.drop(columns=["device_risk"])
    )

    assert result["schema_error"]
    assert result["invalid_rows"] == 3


@pytest.mark.parametrize(
    "feature,value",
    [
        ("amount_rub", -100),
        ("amount_rub", np.inf),
        ("account_age_days", -1),
        ("account_age_days", 1.5),
        ("orders_last_hour", -1),
        ("orders_last_hour", 2.5),
        ("device_risk", 85),
        ("device_risk", -0.5),
        ("device_missing", 2),
        ("payment_method", ""),
    ],
)
def test_invalid_values(frame, feature, value):
    frame[feature] = frame[feature].astype(object)
    frame.loc[0, feature] = value

    result = validate_features(frame)

    assert result["invalid_rows"] == 1
    assert result["violations"][feature] == 1


def test_missing_flag_mismatch(frame):
    frame.loc[0, "device_missing"] = 1

    result = validate_features(frame)

    assert result["invalid_rows"] == 1
    assert result["violations"]["device_missing"] == 1


def test_unknown_category_is_not_invalid(frame):
    frame.loc[0, "payment_method"] = "new_method"

    result = validate_features(
        frame,
        known_categories=["card", "sbp"],
    )

    assert result["invalid_rows"] == 0

    assert result["unknown_category_rate"] == pytest.approx(
        1 / 3
    )


def test_multiple_errors_count_order_once(frame):
    frame.loc[0, "amount_rub"] = -100
    frame.loc[0, "device_risk"] = 100

    result = validate_features(frame)

    assert result["invalid_rows"] == 1


def test_invalid_string_is_not_missing(frame):
    frame["device_risk"] = frame["device_risk"].astype(object)
    frame.loc[0, "device_risk"] = "broken"

    result = validate_features(frame)

    assert result["violations"]["device_risk"] == 1


def test_input_is_not_modified(frame):
    original = frame.copy(deep=True)

    validate_features(frame)

    pd.testing.assert_frame_equal(
        frame,
        original,
    )
