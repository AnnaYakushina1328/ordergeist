import json
from pathlib import Path

import httpx
import numpy as np


rng = np.random.default_rng(2026)

base = "http://127.0.0.1:8000"

with httpx.Client(timeout=30) as client:
    before = client.get(
        base + "/monitoring/status"
    ).json()

    for i in range(2000):
        payload = {
            "order_id": f"monitor-demo-{i}",
            "user_id": [
                "demo-low",
                "demo-medium",
                "demo-high",
                "unknown-user",
            ][i % 4],
            "amount_rub": float(
                rng.uniform(100, 20000)
            ),
            "account_age_days": int(
                rng.integers(0, 1000)
            ),
            "payment_method": [
                "card", "sbp", "cash"
            ][i % 3],
        }

        response = client.post(
            base + "/predict",
            json=payload,
        )

        response.raise_for_status()

        if response.json()["action"] == "manual_review":
            client.post(
                base + "/reviews/complete"
            ).raise_for_status()

        if (i + 1) % 500 == 0:
            print(f"Обработано: {i + 1}")

    after = client.get(
        base + "/monitoring/status"
    ).json()

    assert after["enabled"]
    assert after["total_observed"] == (
        before["total_observed"] + 2000
    )
    assert after["monitoring_errors"] == 0

    # Повторный запрос не создаёт новое наблюдение.
    client.post(
        base + "/predict",
        json=payload,
    ).raise_for_status()

    duplicate = client.get(
        base + "/monitoring/status"
    ).json()

    assert duplicate["total_observed"] == (
        after["total_observed"]
    )

    result = {
        "before": before,
        "after": after,
        "duplicate_not_counted": True,
    }

    path = Path(
        "reports/monitoring/live_smoke.json"
    )

    path.parent.mkdir(
        parents=True, exist_ok=True
    )

    path.write_text(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps(
        after,
        ensure_ascii=False,
        indent=2,
    ))
