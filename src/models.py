import numpy as np
import pandas as pd

from scipy.special import logit

from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import FEATURE_COLUMNS


NUMERIC_COLUMNS = [
    "amount_rub",
    "account_age_days",
    "orders_last_hour",
    "device_risk",
    "device_missing",
]

CATEGORICAL_COLUMNS = [
    "payment_method",
]


def prepare_input(frame):
    """Проверяет состав и порядок признаков."""

    missing = set(FEATURE_COLUMNS) - set(frame.columns)

    if missing:
        raise ValueError(
            f"Не хватает признаков: {sorted(missing)}"
        )

    return frame.loc[:, FEATURE_COLUMNS].copy()


class RuleModel(ClassifierMixin, BaseEstimator):
    """Простое правило на основе риска и активности."""

    def fit(self, X, y):
        X = prepare_input(X)

        median = X["device_risk"].median()

        self.device_median_ = (
            float(median)
            if pd.notna(median)
            else 0.0
        )

        self.classes_ = np.array([0, 1])

        return self

    def predict_proba(self, X):
        X = prepare_input(X)

        risk = (
            X["device_risk"]
            .fillna(self.device_median_)
            .to_numpy(dtype=float)
        )

        frequency = (
            X["orders_last_hour"]
            .to_numpy(dtype=float)
        )

        # Частые заказы увеличивают подозрительность.
        score = np.clip(
            0.7 * risk
            + 0.3 * np.minimum(frequency / 3, 1),
            1e-6,
            1 - 1e-6,
        )

        return np.column_stack(
            [1 - score, score]
        )


def make_preprocessor(scale=False):
    """Создаёт преобразования для чисел и категорий."""

    numeric_steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True,
            ),
        ),
    ]

    if scale:
        numeric_steps.append(
            ("scaler", StandardScaler())
        )

    return ColumnTransformer([
        (
            "numeric",
            Pipeline(numeric_steps),
            NUMERIC_COLUMNS,
        ),
        (
            "categorical",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
            ),
            CATEGORICAL_COLUMNS,
        ),
    ])


def make_models(config):
    """Собирает три ступени моделей."""

    cfg = config["training"]
    seed = cfg["random_state"]

    return {
        "rule": RuleModel(),

        "logistic": Pipeline([
            (
                "preprocessor",
                make_preprocessor(scale=True),
            ),
            (
                "classifier",
                LogisticRegression(
                    random_state=seed,
                    **cfg["logistic"],
                ),
            ),
        ]),

        "boosting": Pipeline([
            (
                "preprocessor",
                make_preprocessor(scale=False),
            ),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    random_state=seed,
                    early_stopping=False,
                    **cfg["boosting"],
                ),
            ),
        ]),
    }


def raw_scores(model, frame):
    """Возвращает исходные оценки модели."""

    X = prepare_input(frame)

    return model.predict_proba(X)[:, 1]


def calibration_input(scores):
    """Переводит оценки в логарифм отношения шансов."""

    scores = np.clip(
        np.asarray(scores, dtype=float),
        1e-6,
        1 - 1e-6,
    )

    return logit(scores).reshape(-1, 1)


def fit_calibrator(scores, labels):
    """Настраивает вероятности на отдельной выборке."""

    calibrator = LogisticRegression(
        C=100.0,
        max_iter=500,
    )

    calibrator.fit(
        calibration_input(scores),
        labels,
    )

    return calibrator


def predict_probability(bundle, frame):
    """Получает итоговую откалиброванную вероятность."""

    scores = raw_scores(
        bundle["model"],
        frame,
    )

    return bundle["calibrator"].predict_proba(
        calibration_input(scores)
    )[:, 1]
