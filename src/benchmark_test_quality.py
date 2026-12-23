import json
from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from src.models import predict_probability


def main():
    data = pd.read_csv(
        "data/generated/full/test.csv.gz"
    )

    bundle = joblib.load(
        "artifacts/generated/full/selected.joblib"
    )

    columns = [
        "amount_rub",
        "account_age_days",
        "payment_method",
        "orders_last_hour",
        "device_risk",
        "device_missing",
    ]

    features = data[columns].copy()

    baseline = np.asarray(
        predict_probability(bundle, features)
    ).reshape(-1)

    # Проверяем все строки через дедупликацию
    # идентичных наборов признаков.
    unique = features.drop_duplicates()

    unique = unique.reset_index(drop=True)
    unique["_row"] = np.arange(len(unique))

    unique_scores = np.asarray(
        predict_probability(
            bundle,
            unique[columns],
        )
    ).reshape(-1)

    restored = features.merge(
        unique,
        on=columns,
        how="left",
        sort=False,
        validate="many_to_one",
    )

    optimized = unique_scores[
        restored["_row"].to_numpy(dtype=int)
    ]

    threshold = bundle["threshold"]

    report = {
        "test_rows": len(features),
        "unique_feature_sets": len(unique),
        "duplicate_feature_sets": (
            len(features) - len(unique)
        ),
        "duplicate_rate": float(
            1 - len(unique) / len(features)
        ),
        "max_probability_difference": float(
            np.max(np.abs(baseline - optimized))
        ),
        "probabilities_equal": bool(
            np.allclose(
                baseline,
                optimized,
                rtol=0,
                atol=1e-12,
            )
        ),
        "same_threshold_decisions": bool(
            np.array_equal(
                baseline >= threshold,
                optimized >= threshold,
            )
        ),
    }

    # Дополнительно проверяем реальный LRU-кеш
    # на воспроизводимой выборке закрытого теста.
    sample = features.sample(
        n=min(1000, len(features)),
        random_state=2026,
    )

    @lru_cache(maxsize=4096)
    def cached(key):
        row = pd.DataFrame(
            [key],
            columns=columns,
        )

        return float(
            predict_probability(bundle, row)[0]
        )

    errors = []

    for row in sample.itertuples(
        index=False, name=None
    ):
        key = tuple(
            None if pd.isna(value) else value
            for value in row
        )

        frame = pd.DataFrame(
            [key],
            columns=columns,
        )

        expected = float(
            predict_probability(bundle, frame)[0]
        )

        actual = cached(key)
        repeated = cached(key)

        errors.append(abs(expected - actual))
        errors.append(abs(expected - repeated))

    report["lru_test_rows"] = len(sample)
    report["lru_max_difference"] = max(errors)
    report["lru_hits"] = cached.cache_info().hits

    path = Path(
        "reports/benchmark/test_equivalence.json"
    )

    path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
    ))

    assert report["probabilities_equal"]
    assert report["same_threshold_decisions"]
    assert report["lru_max_difference"] <= 1e-12


if __name__ == "__main__":
    main()
