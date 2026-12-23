import json
import os

import joblib

from src.common import ROOT, file_hash
from src.registry import ModelRegistry
from src.service import create_engine, create_app


def load_version(version):
    registry = ModelRegistry.from_directory(
        ROOT / "artifacts/generated/full"
    )

    if version == "v1":
        return registry.get("v1")

    if version != "v3":
        raise ValueError(f"Неизвестная версия: {version}")

    directory = ROOT / "artifacts/generated/retraining"

    manifest = json.loads(
        (directory / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    path = directory / "candidate_v3.joblib"

    if file_hash(path) != manifest["sha256"]:
        raise ValueError("Нарушена целостность артефакта v3")

    bundle = joblib.load(path)

    if bundle["version"] != version:
        raise ValueError("Некорректная версия артефакта")

    registry.register(
        version,
        bundle,
        {"sha256": manifest["sha256"]},
    )

    return registry.get(version)


def create_retraining_app(version):
    engine = create_engine()

    bundle = load_version(version)

    engine.bundle = bundle
    engine.predictor.replace_bundle(bundle)

    return create_app(engine)


app = create_retraining_app(
    os.getenv("ORDERGEIST_TEST_VERSION", "v3")
)