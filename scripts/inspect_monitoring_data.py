from pathlib import Path

import pandas as pd


root = Path("data/generated/full")

for path in sorted(root.glob("*.csv.gz")):
    frame = pd.read_csv(
        path,
        nrows=5,
    )

    print("\n" + "=" * 70)
    print(path.name)
    print("=" * 70)

    print(frame.dtypes.to_string())

    time_columns = [
        name for name in frame.columns
        if (
            "time" in name
            or "date" in name
            or "ready" in name
            or "fraud" in name
        )
    ]

    if time_columns:
        print(
            frame[time_columns].head(3).to_string(
                index=False
            )
        )
