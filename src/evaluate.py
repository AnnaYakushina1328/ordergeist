import argparse
import json

import joblib
import numpy as np
import pandas as pd

from threadpoolctl import threadpool_limits

from src.common import (
    ROOT,
    load_config,
    file_hash,
    save_json,
)

from src.models import predict_probability

from src.metrics import (
    classification_metrics,
    business_metrics,
)

from src.policy import apply_policy

from src.statistics import (
    order_costs,
    paired_user_bootstrap,
)


def make_slices(frame, config):
    """Формирует заранее выбранные группы заказов."""

    cfg = config["evaluation"]

    new = (
        frame["account_age_days"]
        < cfg["new_account_days"]
    )

    expensive = (
        frame["amount_rub"]
        >= cfg["high_amount_rub"]
    )

    risky = (
        frame["device_risk"]
        >= cfg["high_device_risk"]
    )

    frequent = frame["orders_last_hour"] >= 1

    return {
        "all": np.ones(len(frame), dtype=bool),
        "new_accounts": new,
        "existing_accounts": ~new,
        "expensive_orders": expensive,
        "high_device_risk": risky,
        "frequent_orders": frequent,
        "missing_device": frame["device_missing"] == 1,
        "frequent_and_risky": frequent & risky,

        "payment_card": (
            frame["payment_method"] == "card"
        ),

        "payment_sbp": (
            frame["payment_method"] == "sbp"
        ),

        "payment_cash": (
            frame["payment_method"] == "cash_on_delivery"
        ),
    }


def calibration_table(y, p, bins=10):
    """Сравнивает прогнозы с реальной частотой нарушений."""

    y = np.asarray(y)
    p = np.asarray(p)

    # Равные по размеру группы удобнее для редкого события.
    order = np.argsort(p, kind="stable")

    rows = []

    for i, indices in enumerate(
        np.array_split(order, bins)
    ):
        if len(indices) == 0:
            continue

        rows.append({
            "bin": i + 1,
            "rows": int(len(indices)),
            "positives": int(y[indices].sum()),
            "min_probability": float(p[indices].min()),
            "max_probability": float(p[indices].max()),
            "mean_probability": float(p[indices].mean()),
            "actual_fraud_rate": float(y[indices].mean()),
        })

    return pd.DataFrame(rows)


def evaluate(quick=False):
    config = load_config()

    name = "quick" if quick else "full"

    data_dir = (
        ROOT / "data" / "generated" / name
    )

    artifact_dir = (
        ROOT / "artifacts" / "generated" / name
    )

    output = ROOT / "reports" / "evaluation"

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    manifest = json.loads(
        (artifact_dir / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    if manifest["test_used"]:
        raise ValueError(
            "Нарушен протокол выбора модели"
        )

    selected_name = manifest["selected_model"]

    selected_path = artifact_dir / "selected.joblib"

    if (
        file_hash(selected_path)
        != manifest["selected_sha256"]
    ):
        raise ValueError(
            "Контрольная сумма модели не совпадает"
        )

    test_path = data_dir / "test.csv.gz"

    test = pd.read_csv(test_path)

    test = test.sort_values(
        ["decision_time", "order_id"]
    ).reset_index(drop=True)

    y = test["is_fraud"].to_numpy(dtype=int)

    # Тест содержит только зрелую часть месяца.
    # Для неё используем пропорциональный бюджет.
    review_fraction = (
        config["business"]["monthly_review_limit"]
        / config["data"]["orders_per_month"]
    )

    test_limit = int(
        len(test) * review_fraction
    )

    baseline_review = np.zeros(
        len(test),
        dtype=bool,
    )

    baseline_costs = order_costs(
        y,
        baseline_review,
        config,
    )

    baseline_probability = (
        manifest["splits"]["train"]["positives"]
        / manifest["splits"]["train"]["rows"]
    )

    baseline = {
        "model": "no_review",

        **classification_metrics(
            y,
            np.full(
                len(test),
                baseline_probability,
            ),
        ),

        **business_metrics(
            y,
            baseline_review,
            config,
        ),
    }

    results = [baseline]
    predictions = {}

    with threadpool_limits(
        limits=config["training"]["threads"]
    ):
        for model_name in (
            "rule",
            "logistic",
            "boosting",
        ):
            path = artifact_dir / f"{model_name}.joblib"

            expected = next(
                row["sha256"]
                for row in manifest["results"]
                if row["model"] == model_name
            )

            if file_hash(path) != expected:
                raise ValueError(
                    f"Изменился артефакт {model_name}"
                )

            bundle = joblib.load(path)

            p = predict_probability(
                bundle,
                test,
            )

            review, reasons, budget = apply_policy(
                p,
                bundle["threshold"],
                test_limit,
            )

            result = {
                "model": model_name,
                "selected": model_name == selected_name,
                "threshold": bundle["threshold"],
                "overflow": budget.overflow,

                **classification_metrics(y, p),

                **business_metrics(
                    y,
                    review,
                    config,
                ),
            }

            results.append(result)

            predictions[model_name] = {
                "probability": p,
                "review": review,
                "reasons": reasons,
            }

    selected = predictions[selected_name]

    p = selected["probability"]
    review = selected["review"]

    model_costs = order_costs(
        y,
        review,
        config,
    )

    bootstrap = paired_user_bootstrap(
        test["user_id"].to_numpy(),
        baseline_costs,
        model_costs,

        iterations=config["evaluation"][
            "bootstrap_iterations"
        ],

        confidence=config["evaluation"][
            "confidence_level"
        ],

        seed=config["project"]["seed"],
    )

    slices = []

    for slice_name, mask in make_slices(
        test,
        config,
    ).items():
        mask = np.asarray(mask, dtype=bool)

        if not mask.any():
            slices.append({
                "slice": slice_name,
                "rows": 0,
                "status": "empty",
            })

            continue

        positives = int(y[mask].sum())

        slices.append({
            "slice": slice_name,

            "status": (
                "small_sample"
                if positives < 30
                else "ok"
            ),

            **classification_metrics(
                y[mask],
                p[mask],
            ),

            **business_metrics(
                y[mask],
                review[mask],
                config,
            ),
        })

    calibration = calibration_table(y, p)

    # Проверяем фиксированный порог на полном будущем потоке.
    # Метки здесь не используются для выбора модели.
    replay = pd.read_csv(
        data_dir / "replay.csv.gz"
    )

    replay = replay.sort_values(
        ["decision_time", "order_id"]
    ).reset_index(drop=True)

    bundle = joblib.load(selected_path)

    with threadpool_limits(
        limits=config["training"]["threads"]
    ):
        replay_p = predict_probability(
            bundle,
            replay,
        )

    monthly_limit = (
        config["business"]["monthly_review_limit"]
    )

    if quick:
        monthly_limit = int(
            len(replay) * review_fraction
        )

    replay_review, replay_reasons, replay_budget = (
        apply_policy(
            replay_p,
            bundle["threshold"],
            monthly_limit,
        )
    )

    mature = replay["is_fraud"].notna().to_numpy()

    replay_summary = {
        "orders": int(len(replay)),
        "monthly_limit": int(monthly_limit),

        "threshold_candidates": int(
            (replay_p >= bundle["threshold"]).sum()
        ),

        "reviews": int(replay_review.sum()),
        "review_rate": float(replay_review.mean()),
        "overflow": int(replay_budget.overflow),
        "remaining_budget": int(replay_budget.remaining),

        "mature_labels": int(mature.sum()),
        "immature_labels": int((~mature).sum()),
        "ready_fraction": float(mature.mean()),

        "budget_respected": bool(
            replay_review.sum() <= monthly_limit
        ),

        "first_overflow_time": next(
            (
                str(timestamp)
                for timestamp, reason in zip(
                    replay["decision_time"],
                    replay_reasons,
                )
                if reason == "budget_exhausted"
            ),
            None,
        ),
    }

    # Сохраняем решения для дальнейшего мониторинга.
    decisions = replay[[
        "order_id",
        "user_id",
        "decision_time",
        "label_ready_time",
        "is_fraud",
    ]].copy()

    decisions["probability"] = replay_p
    decisions["review"] = replay_review
    decisions["reason"] = replay_reasons
    decisions["model_version"] = bundle["version"]

    decisions.to_csv(
        data_dir / "replay_predictions.csv.gz",
        index=False,
        compression={
            "method": "gzip",
            "mtime": 0,
        },
    )

    summary = {
        "dataset": name,
        "selected_model": selected_name,
        "selection_changed_after_test": False,
        "test_sha256": file_hash(test_path),
        "model_sha256": file_hash(selected_path),
        "test_rows": int(len(test)),
        "test_review_limit": test_limit,
        "models": results,
        "bootstrap": bootstrap,
        "replay": replay_summary,
    }

    save_json(
        summary,
        output / f"test_{name}.json",
    )

    pd.DataFrame(results).to_csv(
        output / f"test_models_{name}.csv",
        index=False,
    )

    pd.DataFrame(slices).to_csv(
        output / f"slices_{name}.csv",
        index=False,
    )

    calibration.to_csv(
        output / f"calibration_{name}.csv",
        index=False,
    )

    print("\nРезультаты на закрытом тесте:")

    columns = [
        "model",
        "pr_auc",
        "roc_auc",
        "recall",
        "reviews",
        "cost_rub",
        "saved_rub",
    ]

    print(
        pd.DataFrame(results)[columns]
        .to_string(index=False)
    )

    print("\nДоверительный интервал экономии:")

    print(
        json.dumps(
            bootstrap,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nПроверка месячного бюджета:")

    print(
        json.dumps(
            replay_summary,
            ensure_ascii=False,
            indent=2,
        )
    )

    print("\nРезультаты по группам:")

    print(
        pd.DataFrame(slices)[[
            "slice",
            "rows",
            "positives",
            "recall",
            "saved_rub",
            "status",
        ]].to_string(index=False)
    )

    return summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    args = parser.parse_args()

    evaluate(quick=args.quick)


if __name__ == "__main__":
    main()
