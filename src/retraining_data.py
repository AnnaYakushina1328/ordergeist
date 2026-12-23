import pandas as pd

from src.common import ROOT, load_config, save_json, file_hash


def select_mature(frame, left, right):
    decision = pd.to_datetime(frame["decision_time"], utc=True)
    ready = pd.to_datetime(frame["label_ready_time"], utc=True)

    period = (decision >= left) & (decision < right)
    mature = period & ready.notna() & (ready <= right)

    selected = frame.loc[mature].copy()

    if selected["is_fraud"].isna().any():
        raise ValueError("Отсутствуют зрелые метки")

    return selected, {
        "period_start": str(left),
        "period_end": str(right),
        "label_cutoff": str(right),
        "total_rows": int(period.sum()),
        "mature_rows": int(mature.sum()),
        "excluded_immature": int(period.sum() - mature.sum()),
        "positives": int(selected["is_fraud"].sum()),
    }


def main():
    config = load_config()
    update = load_config(ROOT / "configs/retraining.yaml")

    directory = ROOT / "data/generated/retraining"

    frame = pd.read_csv(
        directory / "extended_features.csv.gz"
    )

    start = pd.Timestamp(
        config["data"]["start_date"], tz="UTC"
    )

    statistics = {}
    seen = set()

    for name, bounds in update["periods"].items():
        left = start + pd.Timedelta(days=bounds[0])
        right = start + pd.Timedelta(days=bounds[1])

        selected, info = select_mature(frame, left, right)

        selected = selected.sort_values(
            ["decision_time", "order_id"]
        ).reset_index(drop=True)

        ids = set(selected["order_id"])

        if ids & seen:
            raise ValueError("Выборки пересекаются")

        seen.update(ids)

        if selected["is_fraud"].nunique() != 2:
            raise ValueError(f"Нет обоих классов: {name}")

        path = directory / f"{name}.csv.gz"

        selected.to_csv(
            path,
            index=False,
            compression={"method": "gzip", "mtime": 0},
        )

        info["sha256"] = file_hash(path)
        statistics[name] = info

        print(
            f"{name}: {len(selected):,} строк, "
            f"{info['positives']:,} мошеннических, "
            f"исключено незрелых: {info['excluded_immature']:,}"
        )

    save_json(
        statistics,
        ROOT / "reports/retraining/splits.json",
    )


if __name__ == "__main__":
    main()