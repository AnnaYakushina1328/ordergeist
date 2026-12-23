import argparse

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import brentq

from src.common import ROOT, load_config, file_hash, save_json


def generate(config, quick=False):
    """Создаёт заказы, события устройств и отложенные метки."""

    rng = np.random.default_rng(config["project"]["seed"])
    cfg = config["data"]

    days = cfg["days_per_month"]
    months = cfg["months"]

    per_month = 10000 if quick else cfg["orders_per_month"]
    n_users = 4000 if quick else cfg["users"]

    n = per_month * months
    start = pd.Timestamp(cfg["start_date"], tz="UTC")

    # Пользователи отличаются частотой покупок.
    activity = rng.lognormal(0, 1.2, n_users)
    activity /= activity.sum()

    users = rng.choice(
        n_users,
        size=n,
        p=activity,
    )

    # Аккаунты создаются в разные дни.
    registration_days = rng.integers(
        -730,
        days * months,
        size=n_users,
    )

    # В каждом месяце генерируем одинаковое число заказов.
    seconds = np.concatenate([
        np.sort(
            rng.integers(
                month * days * 86400,
                (month + 1) * days * 86400,
                size=per_month,
            )
        )
        for month in range(months)
    ])

    event_time = start + pd.to_timedelta(seconds, unit="s")
    day = seconds // 86400
    month = day // days

    # Аккаунт не может появиться позже своего первого заказа.
    first_day = np.full(n_users, days * months)
    np.minimum.at(first_day, users, day)

    registration_days = np.minimum(
        registration_days,
        first_day,
    )

    account_age = day - registration_days[users]

    # Большинство заказов недорогие, но есть длинный хвост.
    amount = np.clip(
        rng.lognormal(8.1, 0.9, n),
        100,
        150000,
    )

    payment = rng.choice(
        cfg["payment_methods"],
        size=n,
        p=cfg["payment_probabilities"],
    )

    # Устройство имеет собственную скрытую склонность к риску.
    user_risk = rng.beta(2, 8, n_users)

    device_risk = np.clip(
        user_risk[users] + rng.normal(0, 0.12, n),
        0,
        1,
    )

    # В последнем месяце меняется состав заказов.
    drift = month == months - 1

    amount[drift] = np.minimum(
        amount[drift] * 1.35,
        150000,
    )

    device_risk[drift] = np.clip(
        device_risk[drift] + 0.12,
        0,
        1,
    )

    # Время поступления заказа может отличаться от времени события.
    arrival_delay = rng.integers(0, 180, n)

    # Часть событий поступает заметно позже обычного.
    late = rng.random(n) < 0.015
    arrival_delay[late] += rng.integers(
        600,
        7200,
        late.sum(),
    )

    order_id = np.arange(1, n + 1)

    orders = pd.DataFrame({
        "order_id": order_id,
        "user_id": users,
        "event_time": event_time,
        "decision_time": event_time,
        "arrival_time": event_time + pd.to_timedelta(
            arrival_delay,
            unit="s",
        ),
        "amount_rub": np.round(amount, 2),
        "account_age_days": account_age,
        "payment_method": payment,
        "month": month,
    })

    # Оценка устройства приходит из отдельной системы.
    device_event_time = event_time - pd.to_timedelta(
        rng.integers(1, 1800, n),
        unit="s",
    )

    device_arrival_time = device_event_time + pd.to_timedelta(
        rng.integers(0, 900, n),
        unit="s",
    )

    devices = pd.DataFrame({
        "device_event_id": order_id,
        "user_id": users,
        "event_time": device_event_time,
        "arrival_time": device_arrival_time,
        "device_risk": device_risk,
    })

    # Истинная активность нужна только генератору меток.
    # Модель позже получит отдельные признаки без утечки.
    true_frequency = np.zeros(n, dtype=np.int32)

    from collections import defaultdict, deque

    history = defaultdict(deque)

    for i, (user, timestamp) in enumerate(zip(users, seconds)):
        queue = history[int(user)]

        while queue and queue[0] < timestamp - 3600:
            queue.popleft()

        true_frequency[i] = len(queue)
        queue.append(timestamp)

    # Риск растёт нелинейно при сочетании нескольких факторов.
    frequent = np.log1p(true_frequency)

    risk_signal = (
        0.45 * np.log1p(amount / 5000)
        + 0.9 * (account_age < 7)
        + 0.5 * (payment == "cash_on_delivery")
        + 2.8 * device_risk
        + 0.65 * frequent
        + 2.5 * frequent * device_risk
    )

    # Свободный член настраиваем только на обучающем периоде.
    train_mask = day < config["split"]["train"][1]
    target = cfg["fraud_rate"]

    intercept = brentq(
        lambda b: expit(
            risk_signal[train_mask] + b
        ).mean() - target,
        -50,
        20,
    )

    fraud_probability = expit(risk_signal + intercept)

    fraud = rng.binomial(1, fraud_probability)

    labels = pd.DataFrame({
        "order_id": order_id,
        "event_time": event_time,
        "label_ready_time": event_time + pd.to_timedelta(
            cfg["label_delay_days"],
            unit="D",
        ),
        "is_fraud": fraud,
    })

    # Скрытые параметры хранятся отдельно от признаков модели.
    oracle = pd.DataFrame({
        "order_id": order_id,
        "true_frequency": true_frequency,
        "true_device_risk": device_risk,
        "true_fraud_probability": fraud_probability,
    })

    summary = {
        "seed": config["project"]["seed"],
        "quick": quick,
        "orders": n,
        "orders_per_month": per_month,
        "users": int(orders["user_id"].nunique()),
        "intercept": float(intercept),
        "expected_train_fraud_rate": float(
            fraud_probability[train_mask].mean()
        ),
        "actual_fraud_rate": float(fraud.mean()),
        "fraud_count": int(fraud.sum()),
        "monthly_statistics": [],
    }

    for m in range(months):
        mask = month == m

        summary["monthly_statistics"].append({
            "month": m + 1,
            "orders": int(mask.sum()),
            "fraud": int(fraud[mask].sum()),
            "fraud_rate": float(fraud[mask].mean()),
            "mean_amount": float(amount[mask].mean()),
            "mean_device_risk": float(device_risk[mask].mean()),
        })

    return orders, devices, labels, oracle, summary


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--quick",
        action="store_true",
        help="Создать небольшой набор для быстрой проверки",
    )

    args = parser.parse_args()
    config = load_config()

    orders, devices, labels, oracle, summary = generate(
        config,
        quick=args.quick,
    )

    name = "quick" if args.quick else "full"

    output = ROOT / "data" / "generated" / name
    output.mkdir(parents=True, exist_ok=True)

    datasets = {
        "orders.csv.gz": orders,
        "device_events.csv.gz": devices,
        "labels.csv.gz": labels,
        "oracle.csv.gz": oracle,
    }

    summary["sha256"] = {}

    for filename, frame in datasets.items():
        path = output / filename

        frame.to_csv(
            path,
            index=False,
            compression={
                "method": "gzip",
                "mtime": 0,
            },
        )

        summary["sha256"][filename] = file_hash(path)

        print(f"Сохранён {filename}: {len(frame):,} строк")

    save_json(summary, output / "manifest.json")

    save_json(
        summary,
        ROOT / "reports" / f"data_{name}.json",
    )

    print("\nГенерация завершена.")
    print(f"Заказов: {summary['orders']:,}")
    print(f"Мошеннических: {summary['fraud_count']:,}")
    print(
        f"Доля мошенничества: "
        f"{summary['actual_fraud_rate']:.3%}"
    )
    print(
        f"Ожидаемая доля на обучении: "
        f"{summary['expected_train_fraud_rate']:.3%}"
    )

    print("\nСтатистика по месяцам:")

    print(
        pd.DataFrame(
            summary["monthly_statistics"]
        ).to_string(index=False)
    )


if __name__ == "__main__":
    main()
