import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.common import file_hash
from src.models import predict_probability


class ModelRegistry:
    """Хранилище проверенных версий моделей."""

    def __init__(self):
        self.bundles = {}
        self.metadata = {}
        self.features = None

    def register(self, version, bundle, metadata=None):
        if version in self.bundles:
            raise ValueError("Версия уже зарегистрирована")

        required = {
            "name", "version", "features", "threshold"
        }

        if not required.issubset(bundle):
            raise ValueError("Неполный артефакт модели")

        features = tuple(bundle["features"])

        if self.features is not None:
            if features != self.features:
                raise ValueError(
                    "Несовместимый набор признаков"
                )

        threshold = float(bundle["threshold"])

        if not np.isfinite(threshold):
            raise ValueError("Некорректный порог")

        if not 0 <= threshold <= 1:
            raise ValueError("Порог вне диапазона")

        registered = dict(bundle)
        registered["version"] = version

        self.features = features
        self.bundles[version] = registered
        self.metadata[version] = metadata or {}

    def get(self, version):
        return self.bundles[version]

    def describe(self):
        return {
            version: {
                "name": bundle["name"],
                "version": version,
                "threshold": float(bundle["threshold"]),
                "features": list(bundle["features"]),
                **self.metadata[version],
            }
            for version, bundle in self.bundles.items()
        }

    @classmethod
    def from_directory(cls, directory):
        directory = Path(directory)

        manifest = json.loads(
            (directory / "manifest.json").read_text(
                encoding="utf-8-sig"
            )
        )

        registry = cls()

        for version, name in [
            ("v1", "rule"),
            ("v2", "logistic"),
        ]:
            info = next(
                row for row in manifest["results"]
                if row["model"] == name
            )

            # Ищем артефакт по контрольной сумме,
            # а не по предположению о названии файла.
            matches = [
                path
                for path in directory.glob("*.joblib")
                if file_hash(path) == info["sha256"]
            ]

            if not matches:
                raise FileNotFoundError(
                    f"Не найден артефакт {name}"
                )

            path = matches[0]
            bundle = joblib.load(path)

            if bundle["name"] != name:
                raise ValueError("Имя модели не совпадает")

            if list(bundle["features"]) != manifest["features"]:
                raise ValueError("Нарушен контракт признаков")

            if not np.isclose(
                bundle["threshold"],
                info["threshold"],
                rtol=0,
                atol=1e-12,
            ):
                raise ValueError("Порог не совпадает")

            # Проверяем, что модель действительно
            # может обработать входные данные.
            probe = pd.DataFrame([{
                "amount_rub": 5000.0,
                "account_age_days": 30,
                "payment_method": "card",
                "orders_last_hour": 1,
                "device_risk": 0.5,
                "device_missing": 0,
            }])

            score = float(
                predict_probability(bundle, probe)[0]
            )

            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("Проверочный прогноз не прошёл")

            registry.register(
                version,
                bundle,
                {
                    "sha256": info["sha256"],
                    "artifact": path.name,
                    "training_commit": manifest[
                        "code_version"
                    ]["commit"],
                    "validation_cost_rub": info["cost_rub"],
                },
            )

        return registry


if __name__ == "__main__":
    registry = ModelRegistry.from_directory(
        "artifacts/generated/full"
    )

    print(json.dumps(
        registry.describe(),
        ensure_ascii=False,
        indent=2,
    ))
