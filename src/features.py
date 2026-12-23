import argparse
import heapq
from collections import defaultdict

import numpy as np
import pandas as pd

from src.common import ROOT, load_config, file_hash, save_json


# Только эти признаки разрешено передавать модели.
FEATURE_COLUMNS = [
    "amount_rub",
    "account_age_days",
    "payment_method",
    "orders_last_hour",
    "device_risk",
    "device_missing",
]


def timestamps(series):
    """Переводит время в наносекунды для быстрых сравнений."""

    return (
        pd.to_datetime(series, utc=True)
        .astype("datetime64[ns, UTC]")
        .astype("int64")
        .to_numpy()
    )


def build_features(orders, devices):
    """Восстанавливает признаки на момент каждого решения."""

    orders = orders.copy().reset_index(drop=True)
    devices = devices.copy().reset_index(drop=True)

    order_time = timestamps(orders["event_time"])
    order_arrival = timestamps(orders["arrival_time"])
    decision_time = timestamps(orders["decision_time"])

    device_time = timestamps(devices["event_time"])
    device_arrival = timestamps(devices["arrival_time"])

    order_users = orders["user_id"].to_numpy()
    device_users = devices["user_id"].to_numpy()
    device_values = devices["device_risk"].to_numpy()
    device_ids = devices["device_event_id"].to_numpy()

    n = len(orders)

    # Текущий заказ не должен попасть в собственную историю.
    # Заказы с одинаковым временем также не считаем предыдущими.
    order_available = np.maximum(
        order_arrival,
        order_time + 1,
    )

    device_available = np.maximum(
        device_time,
        device_arrival,
    )

    order_sequence = np.argsort(
        order_available,
        kind="stable",
    )

    device_sequence = np.argsort(
        device_available,
        kind="stable",
    )

    decision_sequence = np.argsort(
        decision_time,
        kind="stable",
    )

    hour_ns = 3600 * 10**9

    counts = np.zeros(n, dtype=np.int32)
    risks = np.full(n, np.nan, dtype=np.float64)
    missing = np.ones(n, dtype=np.int8)

    # Для каждого пользователя храним доступную историю заказов.
    history = defaultdict(list)

    # Здесь лежит последняя известная оценка устройства.
    latest_device = {}

    order_pointer = 0
    device_pointer = 0

    for i in decision_sequence:
        now = decision_time[i]
        user = order_users[i]

        # Добавляем только уже доступные заказы.
        while order_pointer < n:
            j = order_sequence[order_pointer]

            if order_available[j] > now:
                break

            heapq.heappush(
                history[order_users[j]],
                (order_time[j], j),
            )

            order_pointer += 1

        # Добавляем только уже доступные события устройств.
        while device_pointer < len(devices):
            j = device_sequence[device_pointer]

            if device_available[j] > now:
                break

            device_user = device_users[j]

            key = (
                device_time[j],
                device_ids[j],
            )

            previous = latest_device.get(device_user)

            # Поздно пришедшее старое событие не должно
            # перезаписывать более свежую оценку.
            if previous is None or key > previous[0]:
                latest_device[device_user] = (
                    key,
                    device_values[j],
                )

            device_pointer += 1

        queue = history[user]

        # Убираем заказы, вышедшие за границу последнего часа.
        while queue and queue[0][0] < now - hour_ns:
            heapq.heappop(queue)

        counts[i] = len(queue)

        # Дополнительная защита на случай, если время
        # решения позже времени оформления текущего заказа.
        if (
            order_available[i] <= now
            and order_time[i] >= now - hour_ns
        ):
            counts[i] -= 1

        current_device = latest_device.get(user)

        if current_device is not None:
            value = current_device[1]

            if np.isfinite(value):
                risks[i] = value
                missing[i] = 0

    result = orders[
        [
            "order_id",
            "user_id",
            "event_time",
            "decision_time",
            "month",
            "amount_rub",
            "account_age_days",
            "payment_method",
        ]
    ].copy()

    result["orders_last_hour"] = counts
    result["device_risk"] = risks
    result["device_missing"] = missing

    return result


def make_splits(features, labels, config):
    """Разделяет данные по времени и готовности меток."""

    start = pd.Timestamp(
        config["data"]["start_date"],
        tz="UTC",
    )

    frame = features.merge(
        labels[[
            "order_id",
            "label_ready_time",
            "is_fraud",
        ]],
        on="order_id",
        how="left",
        validate="one_to_one",
    )

    frame["decision_time"] = pd.to_datetime(
        frame["decision_time"],
        utc=True,
    )

    frame["label_ready_time"] = pd.to_datetime(
        frame["label_ready_time"],
        utc=True,
    )

    splits = {}
    statistics = {}

    for name, bounds in config["split"].items():
        left = start + pd.Timedelta(days=bounds[0])
        right = start + pd.Timedelta(days=bounds[1])

        period_mask = (
            (frame["decision_time"] >= left)
            & (frame["decision_time"] < right)
        )

        period = frame.loc[period_mask].copy()

        mature = (
            period["label_ready_time"].notna()
            & (period["label_ready_time"] <= right)
        )

        # Для обучения и оценки берём только зрелые метки.
        # Поток сохраняем целиком для будущего воспроизведения.
        if name == "replay":
            selected = period.copy()

            # Незрелые метки не выдаём за известные.
            selected.loc[~mature, "is_fraud"] = np.nan
        else:
            selected = period.loc[mature].copy()

        splits[name] = selected.reset_index(drop=True)

        statistics[name] = {
            "period_start": str(left),
            "period_end": str(right),
            "label_cutoff": str(right),
            "total_rows": int(len(period)),
            "mature_rows": int(mature.sum()),
            "immature_rows": int((~mature).sum()),
            "excluded_rows": int(len(period) - len(selected)),
            "saved_rows": int(len(selected)),
            "known_fraud": int(
                selected["is_fraud"].sum()
            ),
            "missing_device_rate": float(
                selected["device_missing"].mean()
            ),
            "mean_orders_last_hour": float(
                selected["orders_last_hour"].mean()
            ),
        }

    return splits, statistics


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
    )

    args = parser.parse_args()
    config = load_config()

    name = "quick" if args.quick else "full"

    directory = (
        ROOT / "data" / "generated" / name
    )

    print("Читаем исходные события...")

    orders = pd.read_csv(
        directory / "orders.csv.gz"
    )

    devices = pd.read_csv(
        directory / "device_events.csv.gz"
    )

    labels = pd.read_csv(
        directory / "labels.csv.gz"
    )

    print("Восстанавливаем признаки на момент заказа...")

    features = build_features(orders, devices)

    print("Разделяем данные по времени...")

    splits, statistics = make_splits(
        features,
        labels,
        config,
    )

    manifest = {
        "dataset": name,
        "features": FEATURE_COLUMNS,
        "statistics": statistics,
        "sha256": {},
    }

    for split_name, frame in splits.items():
        path = directory / f"{split_name}.csv.gz"

        frame.to_csv(
            path,
            index=False,
            compression={
                "method": "gzip",
                "mtime": 0,
            },
        )

        manifest["sha256"][split_name] = file_hash(path)

        print(
            f"{split_name}: "
            f"{len(frame):,} строк"
        )

    save_json(
        manifest,
        directory / "features_manifest.json",
    )

    save_json(
        manifest,
        ROOT / "reports" / f"features_{name}.json",
    )

    print("\nСборка признаков завершена.")

    print(
        pd.DataFrame(statistics)
        .T
        .to_string()
    )


if __name__ == "__main__":
    main()
