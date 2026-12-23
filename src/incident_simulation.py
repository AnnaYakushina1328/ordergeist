import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.data_contract import validate_features
from src.monitor import MonitoringSystem
from src.models import predict_probability
from src.delayed_quality import cohort_metrics
from src.policy import ReviewBudget


DATA = Path("data/generated/full")
ARTIFACTS = Path("artifacts/generated/full")
OUTPUT = Path("reports/monitoring")


def save_json(path, value):
    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    config = yaml.safe_load(
        Path("configs/base.yaml").read_text(
            encoding="utf-8-sig"
        )
    )

    train = pd.read_csv(DATA / "train.csv.gz")

    predictions = pd.read_csv(
        DATA / "replay_predictions.csv.gz"
    )

    labels = pd.read_csv(DATA / "labels.csv.gz")

    bundle = joblib.load(
        ARTIFACTS / "selected.joblib"
    )

    monitor = MonitoringSystem(train)

    cfg = monitor.config["simulation"]

    rng = np.random.default_rng(
        monitor.config["seed"]
    )

    size = cfg["window_size"]

    baseline = train.sample(
        n=size,
        random_state=2026,
    ).reset_index(drop=True)

    broken = baseline.copy()

    eligible = broken.index[
        broken["device_risk"].notna()
    ]

    broken_ids = rng.choice(
        eligible,
        size=int(
            size * cfg["contract_break_fraction"]
        ),
        replace=False,
    )

    # Гарантированно нарушаем допустимый диапазон.
    broken.loc[broken_ids, "device_risk"] = (
        broken.loc[broken_ids, "device_risk"] * 100
        + 2
    )

    shifted = baseline.copy()

    shifted["amount_rub"] *= cfg["amount_scale"]

    shifted["device_risk"] = (
        shifted["device_risk"]
        + cfg["device_risk_shift"]
    ).clip(0, 1)

    scenarios = [
        ("baseline", baseline),
        ("contract_break", broken),
        ("contract_recovery", baseline.copy()),
        ("distribution_shift", shifted),
        ("shift_confirmation", shifted.copy()),
    ]

    reports = []
    drift_rows = []
    window_rows = []
    signal_rows = []

    budget = ReviewBudget(
        config["business"]["monthly_review_limit"]
    )

    processed = 0

    for window, (phase, frame) in enumerate(
        scenarios, start=1
    ):
        # Проверяем каждую строку перед прогнозом.
        # Для данного эксперимента единственное внесённое
        # нарушение касается диапазона device_risk.
        invalid = (
            frame["device_risk"].notna()
            & ~frame["device_risk"].between(0, 1)
        )

        clean = frame.loc[~invalid]

        assert validate_features(clean)["invalid_rows"] == 0

        probabilities = np.full(
            len(frame),
            np.nan,
        )

        probabilities[~invalid.to_numpy()] = (
            predict_probability(bundle, clean)
        )

        events = []
        reviews = 0

        for i, probability in enumerate(probabilities):
            fallback = bool(
                not np.isfinite(probability)
            )

            if not fallback:
                review, reason = budget.decide(
                    float(probability),
                    bundle["threshold"],
                )

                reviews += int(review)

            else:
                reason = "contract_error"

            events.append({
                "error": fallback,
                "fallback": fallback,
                "device_missing": bool(
                    frame.iloc[i]["device_missing"]
                ),
                "processing_ms": None,
                "reason": reason,
            })

        processed += len(frame)

        result = monitor.evaluate(
            frame,
            events=events,
            budget={
                "processed_orders": processed,
                "used": budget.used,
                "queue_size": 0,
                "queue_capacity": 100,
            },
            window_id=window,
        )

        result["phase"] = phase
        result["reviews"] = reviews

        reports.append(result)

        for item in result["drift"]:
            drift_rows.append({
                "window": window,
                "phase": phase,
                **item,
            })

        for item in result["signals"]:
            signal_rows.append({
                "window": window,
                "phase": phase,
                **item,
            })

        window_rows.append({
            "window": window,
            "phase": phase,
            "requests": len(frame),
            "invalid_rate": result["contract"]["invalid_rate"],
            "fallback_rate": result["technical"]["fallback_rate"],
            "drift_status": result["drift_status"],
            "reviews": reviews,
            "budget_used": budget.used,
            "budget_remaining": budget.remaining,
            "budget_overflow": budget.overflow,
            "signals": len(result["signals"]),
        })

        print(
            f"Окно {window}: {phase}; "
            f"сигналов: {len(result['signals'])}"
        )

    windows = pd.DataFrame(window_rows)
    drift = pd.DataFrame(drift_rows)
    signals = pd.DataFrame(signal_rows)

    windows.to_csv(
        OUTPUT / "incident_windows.csv",
        index=False,
    )

    drift.to_csv(
        OUTPUT / "drift.csv",
        index=False,
    )

    signals.to_csv(
        OUTPUT / "signals.csv",
        index=False,
    )

    save_json(
        OUTPUT / "incident_details.json",
        reports,
    )

    quality_cfg = monitor.config["quality"]

    snapshots = []

    for as_of in [
        "2026-05-08T00:00:00Z",
        "2026-05-15T00:00:00Z",
        "2026-05-31T00:00:00Z",
        "2026-06-07T00:00:00Z",
    ]:
        quality = cohort_metrics(
            predictions,
            labels,
            as_of,
            config,
            min_samples=quality_cfg["min_samples"],
            min_positives=quality_cfg["min_positives"],
            min_ready_fraction=(
                quality_cfg["min_ready_fraction"]
            ),
        )

        snapshots.append(quality)

    quality = pd.concat(
        snapshots,
        ignore_index=True,
    )

    quality.to_csv(
        OUTPUT / "delayed_quality.csv",
        index=False,
    )

    maturity = quality.groupby(
        "as_of",
        as_index=False,
    ).agg(
        total_orders=("total_orders", "sum"),
        mature_orders=("mature_orders", "sum"),
        immature_orders=("immature_orders", "sum"),
    )

    maturity["ready_fraction"] = (
        maturity["mature_orders"]
        / maturity["total_orders"]
    )

    maturity.to_csv(
        OUTPUT / "label_maturity.csv",
        index=False,
    )

    summary = {
        "windows": len(scenarios),
        "processed_orders": processed,
        "contract_break_detected": any(
            item["code"] == "CONTRACT_ERROR"
            and item["window"] == 2
            for item in signal_rows
        ),
        "drift_blocked_during_contract_break": (
            reports[1]["drift_status"]
            == "blocked_by_contract"
        ),
        "contract_recovered": (
            reports[2]["contract"]["invalid_rows"] == 0
        ),
        "distribution_shift_detected": any(
            item["code"] == "DATA_DRIFT"
            and item["window"] == 4
            for item in signal_rows
        ),
        "automatic_retraining": False,
        "latency_measured": False,
        "predictions_are_real": True,
        "incidents_are_injected": True,
        "queue_simulated": False,
        "budget_used": budget.used,
        "budget_remaining": budget.remaining,
    }

    save_json(
        OUTPUT / "summary.json",
        summary,
    )

    print(json.dumps(
        summary,
        ensure_ascii=False,
        indent=2,
    ))


if __name__ == "__main__":
    main()
