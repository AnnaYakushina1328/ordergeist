from pathlib import Path


path = Path("src/engine.py")
text = path.read_text(encoding="utf-8-sig")


def replace_once(old, new):
    global text

    if text.count(old) != 1:
        raise RuntimeError(
            f"Не найден однозначный участок: {old}"
        )

    text = text.replace(old, new, 1)


replace_once(
    "from src.models import predict_probability",
    "from src.predictor import Predictor",
)

replace_once(
    "self.bundle = bundle",
    """self.bundle = bundle

        self.predictor = Predictor(
            bundle,
            cache_size=config["service"].get(
                "cache_size", 0
            ),
        )""",
)

replace_once(
    """frame = self.make_frame(
                    order,
                    snapshot,
                )

                device_missing = bool(
                    frame.iloc[0]["device_missing"]
                )

                probability = float(
                    predict_probability(
                        self.bundle,
                        frame,
                    )[0]
                )""",

    """device_missing = (
                    snapshot.device_risk is None
                )

                probability = self.predictor.predict(
                    order,
                    snapshot,
                )""",
)

path.write_text(text, encoding="utf-8")

print("Оптимизация подключена к движку")
