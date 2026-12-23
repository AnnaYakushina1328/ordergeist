import json

import joblib
import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

from src.common import ROOT, load_config, save_json, file_hash
from src.registry import ModelRegistry
from src.models import predict_probability
from src.metrics import classification_metrics, business_metrics
from src.statistics import order_costs, paired_user_bootstrap
from src.policy import apply_policy
from src.features import FEATURE_COLUMNS


def evaluate_model(bundle, frame, mature, config):
    """Воспроизводит решения на полном месячном потоке."""

    probability = predict_probability(bundle, frame)

    if not np.isfinite(probability).all():
        raise ValueError("Обнаружены некорректные вероятности")

    if ((probability < 0) | (probability > 1)).any():
        raise ValueError("Вероятности вне диапазона")

    limit = config["business"]["monthly_review_limit"]

    review, reasons, budget = apply_policy(
        probability,
        bundle["threshold"],
        limit,
    )

    review = np.asarray(review, dtype=bool)

    y = frame.loc[mature, "is_fraud"].to_numpy(dtype=int)

    quality = classification_metrics(
        y, probability[mature]
    )

    business = business_metrics(
        y, review[mature], config
    )

    result = {
        "version": bundle["version"],
        "model": bundle["name"],
        "threshold": float(bundle["threshold"]),
        "stream_orders": len(frame),
        "mature_orders": int(mature.sum()),
        "label_ready_fraction": float(mature.mean()),
        "stream_reviews": int(review.sum()),
        "budget_limit": limit,
        "budget_remaining": limit - int(review.sum()),
        "threshold_candidates": int(
            (probability >= bundle["threshold"]).sum()
        ),
        "budget_overflow": int(budget.overflow),
        **quality,
        **business,
    }

    costs = order_costs(y, review[mature], config)

    predictions = frame[[
        "order_id",
        "user_id",
        "decision_time",
        "label_ready_time",
    ]].copy()

    predictions["version"] = bundle["version"]
    predictions["probability"] = probability
    predictions["review"] = review
    predictions["reason"] = reasons
    predictions["label_available"] = mature
    predictions["is_fraud"] = frame["is_fraud"].where(mature)

    return result, costs, predictions


def quality_gates(incumbent, candidate, interval, gates):
    """Проверяет заранее установленные критерии качества."""

    savings = (
        incumbent["cost_rub"] - candidate["cost_rub"]
    )

    return {
        "positive_savings": (
            savings > 0
            if gates["require_positive_savings"]
            else True
        ),
        "positive_confidence_interval": (
            interval["ci_low"] > 0
            if gates["require_positive_ci"]
            else True
        ),
        "pr_auc_not_lower": (
            candidate["pr_auc"] is not None
            and incumbent["pr_auc"] is not None
            and candidate["pr_auc"] >= incumbent["pr_auc"]
            if gates["require_pr_auc_not_lower"]
            else True
        ),
        "monthly_budget": (
            candidate["stream_reviews"]
            <= gates["max_monthly_reviews"]
        ),
    }


def main():
    config = load_config()
    update = load_config(ROOT / "configs/retraining.yaml")

    source = ROOT / "data/generated/retraining"
    artifacts = ROOT / "artifacts/generated/retraining"
    output = ROOT / "reports/retraining"

    registry = ModelRegistry.from_directory(
        ROOT / "artifacts/generated/full"
    )

    manifest = json.loads(
        (artifacts / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    candidate_path = artifacts / "candidate_v3.joblib"

    if file_hash(candidate_path) != manifest["sha256"]:
        raise ValueError("Контрольная сумма v3 не совпадает")

    candidate = joblib.load(candidate_path)

    if candidate["version"] != update["candidate_version"]:
        raise ValueError("Некорректная версия кандидата")

    if candidate["features"] != FEATURE_COLUMNS:
        raise ValueError("Нарушен контракт признаков")

    registry.register(
        "v3",
        candidate,
        {"sha256": manifest["sha256"]},
    )

    data_manifest = json.loads(
        (source / "manifest.json").read_text(encoding="utf-8")
    )

    feature_path = source / "extended_features.csv.gz"

    if file_hash(feature_path) != data_manifest["features_sha256"]:
        raise ValueError("Изменились данные оценки")

    frame = pd.read_csv(feature_path)

    start = pd.Timestamp(
        config["data"]["start_date"], tz="UTC"
    )

    left_day, right_day = update["periods"]["evaluation"]

    left = start + pd.Timedelta(days=left_day)
    right = start + pd.Timedelta(days=right_day)

    decision = pd.to_datetime(
        frame["decision_time"], utc=True
    )

    frame = frame.loc[
        (decision >= left) & (decision < right)
    ].copy()

    frame = frame.sort_values(
        ["decision_time", "order_id"]
    ).reset_index(drop=True)

    ready = pd.to_datetime(
        frame["label_ready_time"], utc=True
    )

    mature = (ready.notna() & (ready <= right)).to_numpy()

    if frame.loc[mature, "is_fraud"].isna().any():
        raise ValueError("Отсутствуют зрелые метки")

    if frame["order_id"].duplicated().any():
        raise ValueError("Обнаружены повторные заказы")

    # Незрелые метки недоступны на момент оценки.
    frame.loc[~mature, "is_fraud"] = np.nan

    results = {}
    costs = {}

    with threadpool_limits(limits=config["training"]["threads"]):
        for version in ["v1", "v2", "v3"]:
            result, model_costs, predictions = evaluate_model(
                registry.get(version),
                frame,
                mature,
                config,
            )

            results[version] = result
            costs[version] = model_costs

            predictions.to_csv(
                source / f"predictions_{version}.csv.gz",
                index=False,
                compression={"method": "gzip", "mtime": 0},
            )

    comparisons = {}

    for baseline in ["v1", "v2"]:
        comparisons[f"{baseline}_vs_v3"] = (
            paired_user_bootstrap(
                frame.loc[mature, "user_id"].to_numpy(),
                costs[baseline],
                costs["v3"],
                iterations=config["evaluation"][
                    "bootstrap_iterations"
                ],
                confidence=config["evaluation"][
                    "confidence_level"
                ],
                seed=update["seed"],
            )
        )

    checks = quality_gates(
        results["v1"],
        results["v3"],
        comparisons["v1_vs_v3"],
        update["gates"],
    )

    report = {
        "evaluation_start": str(left),
        "evaluation_end": str(right),
        "label_cutoff": str(right),
        "stream_orders": len(frame),
        "mature_orders": int(mature.sum()),
        "immature_orders": int((~mature).sum()),
        "candidate_sha256": manifest["sha256"],
        "models": results,
        "comparisons": comparisons,
        "quality_gates": checks,
        "quality_passed": all(checks.values()),
        "technical_gates_pending": True,
        "active_version": "v1",
        "automatic_promotion": False,
    }

    save_json(report, output / "evaluation.json")

    table = pd.DataFrame(results.values())

    table.to_csv(
        output / "comparison.csv",
        index=False,
    )

    print("\nСравнение моделей:")
    print(table[[
        "version",
        "pr_auc",
        "roc_auc",
        "cost_rub",
        "saved_rub",
        "recall",
        "stream_reviews",
        "budget_overflow",
    ]].to_string(index=False))

    print("\nДоверительные интервалы:")
    print(json.dumps(comparisons, ensure_ascii=False, indent=2))

    print("\nПроверки качества:")
    print(json.dumps(checks, ensure_ascii=False, indent=2))

    print("\nДействующая версия: v1")
    print("Автоматическое переключение не выполнялось.")


if __name__ == "__main__":
    main()