from pathlib import Path

path = Path("src/service.py")
text = path.read_text(encoding="utf-8-sig")

changes = [
    (
        "import json",
        "import json\nimport os",
    ),
    (
        "config = load_config()",
        """config = load_config()

    config["service"]["cache_size"] = int(
        os.getenv("ORDERGEIST_CACHE_SIZE", "0")
    )""",
    ),
    (
        '"queue": engine.queue.status(),',
        '''"queue": engine.queue.status(),
            "cache": engine.predictor.stats(),''',
    ),
]

for old, new in changes:
    if text.count(old) != 1:
        raise RuntimeError(
            f"Не найден участок: {old}"
        )

    text = text.replace(old, new, 1)

path.write_text(text, encoding="utf-8")

print("Настройки кеша подключены к API")
