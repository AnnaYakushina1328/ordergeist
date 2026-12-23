import json
import time

import numpy as np
import pandas as pd

from src.service import load_bundle
from src.predictor import Predictor
from src.models import predict_probability
from src.schemas import OrderRequest, FeatureSnapshot
from src.benchmark import make_payloads, OUTPUT


def main():
    bundle = load_bundle()

    baseline = Predictor(bundle, 0)
    optimized = Predictor(bundle, 4096)

    snapshots = {
        "demo-low": FeatureSnapshot(
            orders_last_hour=0,
            device_risk=0.1,
        ),
        "demo-medium": FeatureSnapshot(
            orders_last_hour=1,
            device_risk=0.5,
        ),
        "demo-high": FeatureSnapshot(
            orders_last_hour=5,
            device_risk=0.95,
        ),
        "unknown-user": FeatureSnapshot(
            orders_last_hour=0,
            device_risk=None,
        ),
    }

    requests = [
        OrderRequest.model_validate(row)
        for row in make_payloads(
            2000, "repeated"
        )
    ]

    results = {}
    timings = []

    for name, predictor in [
        ("baseline", baseline),
        ("optimized", optimized),
    ]:
        for order in requests[:200]:
            predictor.predict(
                order,
                snapshots[order.user_id],
            )

        for repeat in range(3):
            values = []
            durations = []

            for order in requests:
                started = time.perf_counter()

                value = predictor.predict(
                    order,
                    snapshots[order.user_id],
                )

                durations.append(
                    (time.perf_counter() - started)
                    * 1000
                )

                values.append(value)

            results[name] = np.asarray(values)

            timings.append({
                "mode": name,
                "repeat": repeat,
                "median_ms": float(
                    np.median(durations)
                ),
                "p95_ms": float(
                    np.percentile(durations, 95)
                ),
            })

    old = results["baseline"]
    new = results["optimized"]

    # Отдельно измеряем вызов модели
    # на уже подготовленном DataFrame.
    sample = requests[0]
    snapshot = snapshots[sample.user_id]

    frame = pd.DataFrame([{
        "amount_rub": sample.amount_rub,
        "account_age_days": sample.account_age_days,
        "payment_method": sample.payment_method,
        "orders_last_hour": snapshot.orders_last_hour,
        "device_risk": (
            np.nan
            if snapshot.device_risk is None
            else snapshot.device_risk
        ),
        "device_missing": int(
            snapshot.device_risk is None
        ),
    }])

    for _ in range(100):
        predict_probability(bundle, frame)

    model_times = []

    for _ in range(1000):
        started = time.perf_counter()
        predict_probability(bundle, frame)

        model_times.append(
            (time.perf_counter() - started) * 1000
        )

    threshold = bundle["threshold"]

    report = {
        "rows": len(requests),
        "max_probability_difference": float(
            np.max(np.abs(old - new))
        ),
        "same_threshold_decisions": bool(
            np.array_equal(
                old >= threshold,
                new >= threshold,
            )
        ),
        "probabilities_equal": bool(
            np.array_equal(old, new)
        ),
        "timings": timings,
        "model_call_only": {
            "median_ms": float(
                np.median(model_times)
            ),
            "p95_ms": float(
                np.percentile(model_times, 95)
            ),
        },
        "cache": optimized.stats(),
    }

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    (OUTPUT / "equivalence.json").write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
    )

    assert report["probabilities_equal"]
    assert report["same_threshold_decisions"]


if __name__ == "__main__":
    main()
