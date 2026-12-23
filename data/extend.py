import json
from collections import defaultdict, deque

import numpy as np
import pandas as pd
from scipy.special import expit

from src.common import ROOT, load_config, file_hash, save_json
from src.features import build_features


def main():
    config = load_config()
    update = load_config(ROOT / "configs/retraining.yaml")

    cfg = config["data"]
    ext = update["extension"]

    source = ROOT / "data/generated/full"
    output = ROOT / "data/generated/retraining"
    output.mkdir(parents=True, exist_ok=True)

    manifest = json.loads(
        (source / "manifest.json").read_text(encoding="utf-8-sig")
    )

    names = [
        "orders.csv.gz",
        "device_events.csv.gz",
        "labels.csv.gz",
        "oracle.csv.gz",
    ]

    original_hashes = {
        name: file_hash(source / name)
        for name in names
    }

    for name in names:
        if original_hashes[name] != manifest["sha256"][name]:
            raise ValueError(f"Изменились исходные данные: {name}")

    orders = pd.read_csv(source / names[0])
    devices = pd.read_csv(source / names[1])
    labels = pd.read_csv(source / names[2])

    for column in ["event_time", "decision_time", "arrival_time"]:
        orders[column] = pd.to_datetime(orders[column], utc=True)

    for column in ["event_time", "arrival_time"]:
        devices[column] = pd.to_datetime(devices[column], utc=True)

    for column in ["event_time", "label_ready_time"]:
        labels[column] = pd.to_datetime(labels[column], utc=True)

    rng = np.random.default_rng(update["seed"])

    start = pd.Timestamp(cfg["start_date"], tz="UTC")
    days = cfg["days_per_month"]
    old_months = cfg["months"]
    per_month = cfg["orders_per_month"]

    n = per_month * ext["months"]

    user_counts = orders["user_id"].value_counts().sort_index()
    user_ids = user_counts.index.to_numpy()
    activity = user_counts.to_numpy(dtype=float)
    activity /= activity.sum()

    users = rng.choice(user_ids, size=n, p=activity)

    seconds = np.concatenate([
        np.sort(rng.integers(
            month * days * 86400,
            (month + 1) * days * 86400,
            size=per_month,
        ))
        for month in range(old_months, old_months + ext["months"])
    ])

    event_time = start + pd.to_timedelta(seconds, unit="s")
    day = seconds // 86400

    # Восстанавливаем дату регистрации существующих аккаунтов.
    registration = (
        (orders["event_time"] - start).dt.days
        - orders["account_age_days"]
    )

    registration_by_user = (
        orders.assign(registration=registration)
        .groupby("user_id")["registration"]
        .first()
    )

    age = day - registration_by_user.reindex(users).to_numpy()

    amount = np.clip(
        rng.lognormal(8.1, 0.9, n)
        * ext["amount_multiplier"],
        100,
        150000,
    )

    payment = rng.choice(
        cfg["payment_methods"],
        size=n,
        p=cfg["payment_probabilities"],
    )

    # Оцениваем базовый риск по событиям до начала дрейфа.
    drift_start = start + pd.Timedelta(
        days=(old_months - 1) * days
    )

    historical_risk = (
        devices.loc[devices["event_time"] < drift_start]
        .groupby("user_id")["device_risk"]
        .mean()
    )

    base_risk = historical_risk.reindex(users).fillna(0.2).to_numpy()

    risk = np.clip(
        base_risk
        + rng.normal(0, 0.12, n)
        + ext["device_risk_shift"],
        0,
        1,
    )

    delay = rng.integers(0, 180, n)
    late = rng.random(n) < 0.015
    delay[late] += rng.integers(600, 7200, late.sum())

    first_id = int(orders["order_id"].max()) + 1
    order_ids = np.arange(first_id, first_id + n)

    new_orders = pd.DataFrame({
        "order_id": order_ids,
        "user_id": users,
        "event_time": event_time,
        "decision_time": event_time,
        "arrival_time": event_time + pd.to_timedelta(delay, unit="s"),
        "amount_rub": np.round(amount, 2),
        "account_age_days": age,
        "payment_method": payment,
        "month": day // days,
    })

    # Новые события не могут изменить решения прошлого периода.
    boundary = start + pd.Timedelta(days=old_months * days)

    device_time = event_time - pd.to_timedelta(
        rng.integers(1, 1800, n), unit="s"
    )

    device_time = pd.DatetimeIndex(
        np.maximum(
            device_time.asi8,
            boundary.value,
        ),
        tz="UTC",
    )

    new_devices = pd.DataFrame({
        "device_event_id": order_ids,
        "user_id": users,
        "event_time": device_time,
        "arrival_time": device_time + pd.to_timedelta(
            rng.integers(0, 900, n), unit="s"
        ),
        "device_risk": risk,
    })

    # Истинная частота используется только при генерации меток.
    history = defaultdict(deque)

    recent = orders.loc[
        orders["event_time"] >= boundary - pd.Timedelta(hours=1)
    ].sort_values("event_time")

    for row in recent.itertuples():
        timestamp = int((row.event_time - start).total_seconds())
        history[int(row.user_id)].append(timestamp)

    frequency = np.zeros(n, dtype=np.int32)

    for i, (user, timestamp) in enumerate(zip(users, seconds)):
        queue = history[int(user)]

        while queue and queue[0] < timestamp - 3600:
            queue.popleft()

        frequency[i] = len(queue)
        queue.append(timestamp)

    frequent = np.log1p(frequency)

    signal = (
        0.45 * np.log1p(amount / 5000)
        + 0.9 * (age < 7)
        + 0.5 * (payment == "cash_on_delivery")
        + 2.8 * risk
        + 0.65 * frequent
        + 2.5 * frequent * risk
    )

    probability = expit(signal + manifest["intercept"])
    fraud = rng.binomial(1, probability)

    new_labels = pd.DataFrame({
        "order_id": order_ids,
        "event_time": event_time,
        "label_ready_time": event_time + pd.Timedelta(
            days=cfg["label_delay_days"]
        ),
        "is_fraud": fraud,
    })

    all_orders = pd.concat([orders, new_orders], ignore_index=True)
    all_devices = pd.concat([devices, new_devices], ignore_index=True)
    all_labels = pd.concat([labels, new_labels], ignore_index=True)

    print("Восстанавливаем point-in-time признаки...")

    features = build_features(all_orders, all_devices)

    frame = features.merge(
        all_labels[["order_id", "label_ready_time", "is_fraud"]],
        on="order_id",
        validate="one_to_one",
    )

    frame = frame.sort_values(
        ["decision_time", "order_id"]
    ).reset_index(drop=True)

    frame.to_csv(
        output / "extended_features.csv.gz",
        index=False,
        compression={"method": "gzip", "mtime": 0},
    )

    # Проверяем неизменность ранее созданных файлов.
    for name, checksum in original_hashes.items():
        assert file_hash(source / name) == checksum

    summary = {
        "seed": update["seed"],
        "historical_orders": len(orders),
        "new_orders": n,
        "total_orders": len(frame),
        "new_fraud": int(fraud.sum()),
        "new_fraud_rate": float(fraud.mean()),
        "intercept": manifest["intercept"],
        "historical_files_unchanged": True,
        "historical_sha256": original_hashes,
        "features_sha256": file_hash(
            output / "extended_features.csv.gz"
        ),
        "monthly_statistics": (
            frame.groupby("month")["is_fraud"]
            .agg(["size", "sum", "mean"])
            .reset_index()
            .to_dict("records")
        ),
    }

    save_json(summary, output / "manifest.json")
    save_json(summary, ROOT / "reports/retraining/data.json")

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()