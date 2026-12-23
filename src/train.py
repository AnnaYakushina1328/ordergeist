import argparse
import importlib.metadata
import platform
import subprocess
import time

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

from src.features import FEATURE_COLUMNS

from src.models import (
    make_models,
    prepare_input,
    raw_scores,
    fit_calibrator,
    predict_probability,
)

from src.metrics import (
    classification_metrics,
    choose_threshold,
)


def split_validation(frame, fraction):
    """Делит валидацию на две последовательные части."""

    frame = frame.sort_values(
        ["decision_time", "order_id"]
    ).reset_index(drop=True)

    index = int(len(frame) * fraction)

    calibration = frame.iloc[:index].copy()
    selection = frame.iloc[index:].copy()

    if calibration.empty or selection.empty:
        raise ValueError(
            "Слишком маленькая валидационная выборка"
        )

    for part in (calibration, selection):
        if part["is_fraud"].nunique() != 2:
            raise ValueError(
                "В части валидации отсутствует один из классов"
            )

    return calibration, selection


def git_version():
    """Получает текущую версию репозитория."""

    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()

        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                text=True,
            ).strip()
        )

        return {
            "commit": commit,
            "working_tree_dirty": dirty,
        }

    except (
        subprocess.CalledProcessError,
        FileNotFoundError,
    ):
        return {
            "commit": None,
            "working_tree_dirty": None,
        }


def versions():
    """Сохраняет версии основных библиотек."""

    packages = [
        "numpy",
        "pandas",
        "scikit-learn",
        "scipy",
        "joblib",
        "threadpoolctl",
    ]

    return {
        "python": platform.python_version(),
        "platform": platform.platform(),

        "packages": {
            name: importlib.metadata.version(name)
            for name in packages
        },
    }


def train_all(config, quick=False):
    name = "quick" if quick else "full"

    directory = (
        ROOT / "data" / "generated" / name
    )

    output = (
        ROOT / "artifacts" / "generated" / name
    )

    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Тестовая выборка здесь намеренно не читается.
    train_path = directory / "train.csv.gz"
    validation_path = directory / "validation.csv.gz"

    train = pd.read_csv(train_path)
    validation = pd.read_csv(validation_path)

    calibration, selection = split_validation(
        validation,
        config["training"]["calibration_fraction"],
    )

    X_train = prepare_input(train)

    y_train = train["is_fraud"].to_numpy(
        dtype=int
    )

    y_calibration = calibration["is_fraud"].to_numpy(
        dtype=int
    )

    y_selection = selection["is_fraud"].to_numpy(
        dtype=int
    )

    models = make_models(config)

    results = []
    bundles = {}

    with threadpool_limits(
        limits=config["training"]["threads"]
    ):
        for model_name, model in models.items():
            print(f"\nОбучаем: {model_name}")

            start = time.perf_counter()

            model.fit(
                X_train,
                y_train,
            )

            fit_seconds = (
                time.perf_counter() - start
            )

            calibration_scores = raw_scores(
                model,
                calibration,
            )

            calibrator = fit_calibrator(
                calibration_scores,
                y_calibration,
            )

            bundle = {
                "name": model_name,
                "version": "v1",
                "model": model,
                "calibrator": calibrator,
                "features": FEATURE_COLUMNS.copy(),
            }

            probabilities = predict_probability(
                bundle,
                selection,
            )

            raw = raw_scores(
                model,
                selection,
            )

            quality = classification_metrics(
                y_selection,
                probabilities,
            )

            threshold = choose_threshold(
                y_selection,
                probabilities,
                config,
            )

            bundle["threshold"] = threshold[
                "threshold"
            ]

            path = output / f"{model_name}.joblib"

            joblib.dump(
                bundle,
                path,
                compress=3,
            )

            result = {
                "model": model_name,
                "fit_seconds": float(fit_seconds),
                "size_bytes": path.stat().st_size,
                "sha256": file_hash(path),

                "raw_brier": classification_metrics(
                    y_selection,
                    raw,
                )["brier"],

                **quality,
                **threshold,
            }

            results.append(result)
            bundles[model_name] = bundle

            print(
                f"PR-AUC: {quality['pr_auc']:.6f}"
            )

            print(
                f"Стоимость ошибок: "
                f"{threshold['cost_rub']:,} руб."
            )

            print(
                f"Доля проверок: "
                f"{threshold['review_rate']:.3%}"
            )

    # Выбор делаем по стоимости ошибок.
    # При равенстве оставляем более простую модель.
    best = min(
        results,
        key=lambda item: item["cost_rub"],
    )

    selected = bundles[best["model"]]

    selected_path = output / "selected.joblib"

    joblib.dump(
        selected,
        selected_path,
        compress=3,
    )

    def describe(frame):
        return {
            "rows": int(len(frame)),
            "positives": int(
                frame["is_fraud"].sum()
            ),
            "start": str(
                frame["decision_time"].min()
            ),
            "end": str(
                frame["decision_time"].max()
            ),
        }

    manifest = {
        "dataset": name,
        "seed": config["project"]["seed"],
        "code_version": git_version(),
        "environment": versions(),
        "features": FEATURE_COLUMNS,
        "training_config": config["training"],

        "input_sha256": {
            "train": file_hash(train_path),
            "validation": file_hash(validation_path),
            "config": file_hash(
                ROOT / "configs" / "base.yaml"
            ),
            "lock": file_hash(ROOT / "uv.lock"),
        },

        "splits": {
            "train": describe(train),
            "calibration": describe(calibration),
            "selection": describe(selection),
        },

        "test_used": False,
        "selected_model": best["model"],
        "selected_threshold": best["threshold"],
        "selected_sha256": file_hash(selected_path),
        "results": results,
    }

    report_dir = (
        ROOT / "reports" / "evaluation"
    )

    report_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_json(
        manifest,
        output / "manifest.json",
    )

    save_json(
        manifest,
        report_dir / f"training_{name}.json",
    )

    table = pd.DataFrame(results)

    table.to_csv(
        report_dir / f"ladder_{name}.csv",
        index=False,
    )

    columns = [
        "model",
        "pr_auc",
        "roc_auc",
        "brier",
        "recall",
        "review_rate",
        "cost_rub",
        "fit_seconds",
        "size_bytes",
    ]

    print("\nСравнение моделей:")

    print(
        table[columns].to_string(
            index=False
        )
    )

    print(
        f"\nВыбрана модель: {best['model']}"
    )

    print(
        f"Порог: {best['threshold']:.8f}"
    )

    print(
        "Тестовая выборка не использовалась."
    )

    return manifest


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    args = parser.parse_args()

    train_all(
        load_config(),
        quick=args.quick,
    )


if __name__ == "__main__":
    main()
