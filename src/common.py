from pathlib import Path
import hashlib
import json

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_config(path=None):
    """Загружает настройки проекта."""

    path = Path(path) if path else ROOT / "configs" / "base.yaml"

    with path.open(encoding="utf-8-sig") as file:
        return yaml.safe_load(file)


def file_hash(path):
    """Считает контрольную сумму файла."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def save_json(data, path):
    """Сохраняет результаты в читаемом виде."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
