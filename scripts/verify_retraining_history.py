import json

import pandas as pd

from src.common import ROOT, save_json, file_hash
from src.features import FEATURE_COLUMNS


def main():
    original = ROOT / "data/generated/full"
    extended = ROOT / "data/generated/retraining"

    columns = ["order_id", *FEATURE_COLUMNS]

    frame = pd.read_csv(
        extended / "extended_features.csv.gz",
        usecols=columns,
    ).set_index("order_id")

    if not frame.index.is_unique:
        raise ValueError("Повторные идентификаторы заказов")

    results = {}

    for name in [
        "train", "validation", "test", "replay"
    ]:
        path = original / f"{name}.csv.gz"

        if not path.exists():
            raise FileNotFoundError(path)

        old = pd.read_csv(
            path,
            usecols=columns,
        ).set_index("order_id")

        new = frame.loc[old.index, FEATURE_COLUMNS]

        pd.testing.assert_frame_equal(
            old[FEATURE_COLUMNS],
            new,
            check_dtype=False,
            check_exact=False,
            rtol=1e-10,
            atol=1e-10,
        )

        results[name] = {
            "rows": len(old),
            "equal": True,
            "sha256": file_hash(path),
        }

        print(
            f"{name}: {len(old):,} строк — "
            "исторические признаки совпадают"
        )

    report = {
        "historical_features_unchanged": True,
        "compared_rows": sum(
            item["rows"] for item in results.values()
        ),
        "splits": results,
        "relative_tolerance": 1e-10,
        "absolute_tolerance": 1e-10,
    }

    save_json(
        report,
        ROOT / "reports/retraining/history_check.json",
    )

    print(json.dumps(
        report, ensure_ascii=False, indent=2
    ))


if __name__ == "__main__":
    main()