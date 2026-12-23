import time

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from src.common import ROOT, load_config, save_json, file_hash
from src.features import FEATURE_COLUMNS
from src.models import (
    make_models,
    prepare_input,
    raw_scores,
    fit_calibrator,
    predict_probability,
)
from src.metrics import classification_metrics, choose_threshold
from src.train import git_version, versions


def main():
    config = load_config()
    update = load_config(ROOT / "configs/retraining.yaml")

    source = ROOT / "data/generated/retraining"
    output = ROOT / "artifacts/generated/retraining"
    output.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv(source / "train.csv.gz")
    calibration = pd.read_csv(source / "calibration.csv.gz")
    selection = pd.read_csv(source / "selection.csv.gz")

    # Независимая оценочная выборка здесь не читается.
    model = make_models(config)["logistic"]

    with threadpool_limits(limits=config["training"]["threads"]):
        started = time.perf_counter()

        model.fit(
            prepare_input(train),
            train["is_fraud"].to_numpy(dtype=int),
        )

        fit_seconds = time.perf_counter() - started

        calibrator = fit_calibrator(
            raw_scores(model, calibration),
            calibration["is_fraud"].to_numpy(dtype=int),
        )

        bundle = {
            "name": "logistic",
            "version": update["candidate_version"],
            "model": model,
            "calibrator": calibrator,
            "features": FEATURE_COLUMNS.copy(),
        }

        probability = predict_probability(bundle, selection)

        y = selection["is_fraud"].to_numpy(dtype=int)

        threshold = choose_threshold(y, probability, config)
        bundle["threshold"] = threshold["threshold"]

        quality = classification_metrics(y, probability)

    path = output / "candidate_v3.joblib"
    joblib.dump(bundle, path, compress=3)

    manifest = {
        "version": bundle["version"],
        "model": bundle["name"],
        "features": FEATURE_COLUMNS,
        "threshold": bundle["threshold"],
        "fit_seconds": fit_seconds,
        "size_bytes": path.stat().st_size,
        "sha256": file_hash(path),
        "code_version": git_version(),
        "environment": versions(),
        "training_config": config["training"],
        "evaluation_used": False,
        "input_sha256": {
            name: file_hash(source / f"{name}.csv.gz")
            for name in ["train", "calibration", "selection"]
        },
        "config_sha256": file_hash(
            ROOT / "configs/retraining.yaml"
        ),
        "lock_sha256": file_hash(ROOT / "uv.lock"),
        "selection_quality": quality,
        "selection_business": threshold,
    }

    save_json(manifest, output / "manifest.json")
    save_json(
        manifest,
        ROOT / "reports/retraining/training.json",
    )

    print("Кандидат v3 обучен.")
    print(f"Порог: {bundle['threshold']:.8f}")
    print(f"PR-AUC: {quality['pr_auc']:.6f}")
    print(f"Стоимость ошибок: {threshold['cost_rub']:,} руб.")
    print(f"Время обучения: {fit_seconds:.2f} с.")
    print("Независимая оценочная выборка не использовалась.")


if __name__ == "__main__":
    main()