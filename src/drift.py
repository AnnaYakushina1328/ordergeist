import numpy as np
import pandas as pd


NUMERIC_FEATURES = (
    "amount_rub",
    "account_age_days",
    "orders_last_hour",
    "device_risk",
)

CATEGORICAL_FEATURES = (
    "payment_method",
    "device_missing",
)


def psi(expected, actual, epsilon=1e-6):
    """PSI со сглаживанием пустых интервалов."""

    expected = np.asarray(expected, dtype=float)
    actual = np.asarray(actual, dtype=float)

    if expected.shape != actual.shape:
        raise ValueError("Размеры распределений различаются")

    if expected.size == 0:
        raise ValueError("Пустое распределение")

    if (
        not np.isfinite(expected).all()
        or not np.isfinite(actual).all()
        or (expected < 0).any()
        or (actual < 0).any()
        or expected.sum() <= 0
        or actual.sum() <= 0
        or epsilon <= 0
    ):
        raise ValueError("Некорректное распределение")

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    expected = np.maximum(expected, epsilon)
    actual = np.maximum(actual, epsilon)

    expected /= expected.sum()
    actual /= actual.sum()

    return float(np.sum(
        (actual - expected)
        * np.log(actual / expected)
    ))


def numeric_edges(series, bins=10):
    values = pd.to_numeric(
        series,
        errors="coerce",
    ).to_numpy(dtype=float)

    values = values[np.isfinite(values)]

    if not len(values):
        return np.array([-np.inf, np.inf])

    quantiles = np.unique(
        np.quantile(
            values,
            np.linspace(0, 1, bins + 1),
        )
    )

    if len(quantiles) == 1:
        internal = quantiles
    else:
        internal = quantiles[1:-1]

    return np.concatenate((
        [-np.inf],
        internal,
        [np.inf],
    ))


def numeric_counts(series, edges):
    values = pd.to_numeric(
        series,
        errors="coerce",
    ).to_numpy(dtype=float)

    finite = np.isfinite(values)

    counts, _ = np.histogram(
        values[finite],
        bins=edges,
    )

    return np.append(
        counts,
        int((~finite).sum()),
    )


def categorical_counts(series, categories):
    counts = [
        int(series.eq(category).sum())
        for category in categories
    ]

    missing = series.isna()

    unknown = (
        ~missing
        & ~series.isin(categories)
    )

    return np.array(
        counts
        + [
            int(unknown.sum()),
            int(missing.sum()),
        ]
    )


class DriftMonitor:
    """Замороженные эталонные распределения."""

    def __init__(
        self,
        bins=10,
        min_samples=1000,
        warning=0.10,
        critical=0.25,
        epsilon=1e-6,
    ):
        self.bins = bins
        self.min_samples = min_samples
        self.warning = warning
        self.critical = critical
        self.epsilon = epsilon
        self.reference = {}

    def fit(self, frame):
        if frame.empty:
            raise ValueError("Пустая обучающая выборка")

        self.reference = {}

        for name in NUMERIC_FEATURES:
            edges = numeric_edges(
                frame[name],
                self.bins,
            )

            self.reference[name] = {
                "type": "numeric",
                "edges": edges,
                "counts": numeric_counts(
                    frame[name],
                    edges,
                ),
            }

        for name in CATEGORICAL_FEATURES:
            categories = sorted(
                frame[name].dropna().unique().tolist()
            )

            self.reference[name] = {
                "type": "categorical",
                "categories": categories,
                "counts": categorical_counts(
                    frame[name],
                    categories,
                ),
            }

        return self

    def compare(self, frame):
        if not self.reference:
            raise RuntimeError("Эталон не построен")

        rows = []

        for name, reference in self.reference.items():
            if name not in frame.columns:
                rows.append({
                    "feature": name,
                    "psi": None,
                    "status": "contract_error",
                    "samples": len(frame),
                })

                continue

            if len(frame) < self.min_samples:
                rows.append({
                    "feature": name,
                    "psi": None,
                    "status": "insufficient_data",
                    "samples": len(frame),
                })

                continue

            if reference["type"] == "numeric":
                actual = numeric_counts(
                    frame[name],
                    reference["edges"],
                )
            else:
                actual = categorical_counts(
                    frame[name],
                    reference["categories"],
                )

            value = psi(
                reference["counts"],
                actual,
                self.epsilon,
            )

            if value >= self.critical:
                status = "critical"
            elif value >= self.warning:
                status = "warning"
            else:
                status = "stable"

            rows.append({
                "feature": name,
                "psi": value,
                "status": status,
                "samples": len(frame),
            })

        return pd.DataFrame(rows)
