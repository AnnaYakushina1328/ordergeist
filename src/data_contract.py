import numpy as np
import pandas as pd


FEATURES = (
    "amount_rub",
    "account_age_days",
    "payment_method",
    "orders_last_hour",
    "device_risk",
    "device_missing",
)


def numeric_values(series):
    return pd.to_numeric(
        series,
        errors="coerce",
    ).astype(float)


def validate_features(frame, known_categories=None):
    """Проверка контракта признаков без изменения данных."""

    missing_columns = [
        name for name in FEATURES
        if name not in frame.columns
    ]

    if missing_columns:
        return {
            "rows": len(frame),
            "valid_rows": 0,
            "invalid_rows": len(frame),
            "invalid_rate": 1.0,
            "schema_error": True,
            "missing_columns": missing_columns,
            "violations": {},
            "unknown_category_rate": None,
        }

    amount = numeric_values(frame["amount_rub"])
    age = numeric_values(frame["account_age_days"])
    frequency = numeric_values(frame["orders_last_hour"])
    risk = numeric_values(frame["device_risk"])
    missing = numeric_values(frame["device_missing"])

    payment = frame["payment_method"]

    payment_valid = payment.map(
        lambda value: (
            isinstance(value, str)
            and bool(value.strip())
        )
    )

    actual_missing = frame["device_risk"].isna()

    checks = {
        "amount_rub": (
            np.isfinite(amount)
            & amount.gt(0)
        ),
        "account_age_days": (
            np.isfinite(age)
            & age.ge(0)
            & age.mod(1).eq(0)
        ),
        "payment_method": payment_valid,
        "orders_last_hour": (
            np.isfinite(frequency)
            & frequency.ge(0)
            & frequency.mod(1).eq(0)
        ),
        "device_risk": (
            actual_missing
            | (
                np.isfinite(risk)
                & risk.between(0, 1)
            )
        ),
        "device_missing": (
            missing.isin([0, 1])
            & missing.eq(actual_missing.astype(int))
        ),
    }

    valid = pd.DataFrame(checks).all(axis=1)

    violations = {
        name: int((~mask).sum())
        for name, mask in checks.items()
    }

    unknown_rate = None

    if known_categories is not None:
        unknown = (
            payment_valid
            & ~payment.isin(known_categories)
        )

        unknown_rate = (
            float(unknown.mean())
            if len(frame) else 0.0
        )

    invalid_rows = int((~valid).sum())

    return {
        "rows": len(frame),
        "valid_rows": int(valid.sum()),
        "invalid_rows": invalid_rows,
        "invalid_rate": (
            invalid_rows / len(frame)
            if len(frame) else 0.0
        ),
        "schema_error": False,
        "missing_columns": [],
        "violations": violations,
        "unknown_category_rate": unknown_rate,
    }
