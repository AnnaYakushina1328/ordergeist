import json
import math
import xml.etree.ElementTree as ET

from datetime import datetime, timezone

import joblib

from src.common import ROOT, load_config, file_hash, save_json
from src.update_gate import decide_update
from src.registry import ModelRegistry


OUTPUT = ROOT / "reports/retraining"


def read_report(name):
    return json.loads(
        (OUTPUT / name).read_text(encoding="utf-8-sig")
    )


def test_results():
    root = ET.parse(OUTPUT / "tests.xml").getroot()

    suites = (
        [root]
        if root.tag == "testsuite"
        else root.findall(".//testsuite")
    )

    totals = {
        key: sum(
            int(suite.attrib.get(key, 0))
            for suite in suites
        )
        for key in ["tests", "failures", "errors", "skipped"]
    }

    totals["passed"] = (
        totals["tests"] >= 215
        and totals["failures"] == 0
        and totals["errors"] == 0
        and totals["skipped"] == 0
    )

    return totals


def within_limit(value, limit):
    return bool(
        math.isfinite(value)
        and 0 <= value <= limit
    )


def main():
    update = load_config(
        ROOT / "configs/retraining.yaml"
    )

    evaluation = read_report("evaluation.json")
    benchmark = read_report("benchmark.json")
    history = read_report("history_check.json")
    training = read_report("training.json")
    tests = test_results()

    gates = update["gates"]

    candidate_path = (
        ROOT / "artifacts/generated/retraining"
        / "candidate_v3.joblib"
    )

    checksum = file_hash(candidate_path)

    if not (
        checksum
        == training["sha256"]
        == evaluation["candidate_sha256"]
        == benchmark["candidate_sha256"]
    ):
        raise ValueError(
            "Отчёты относятся к разным артефактам"
        )

    stable_dir = ROOT / "artifacts/generated/full"

    registry = ModelRegistry.from_directory(stable_dir)
    incumbent = registry.get("v1")

    candidate = joblib.load(candidate_path)

    if candidate["version"] != "v3":
        raise ValueError("Некорректная версия кандидата")

    registry.register(
        "v3",
        candidate,
        {"sha256": checksum},
    )

    active_path = stable_dir / "selected.joblib"
    active_checksum = file_hash(active_path)

    stable_manifest = json.loads(
        (stable_dir / "manifest.json").read_text(
            encoding="utf-8-sig"
        )
    )

    active_unchanged = (
        active_checksum
        == stable_manifest["selected_sha256"]
    )

    quality = evaluation["quality_gates"]

    expected_quality = {
        "positive_savings",
        "positive_confidence_interval",
        "pr_auc_not_lower",
        "monthly_budget",
    }

    if set(quality) != expected_quality:
        raise ValueError("Неполный набор проверок качества")

    technical = {
        "latency": within_limit(
            benchmark["candidate_worst_p95_http_ms"],
            gates["max_p95_ms"],
        ),
        "scheduled_latency": within_limit(
            benchmark["candidate_worst_p95_scheduled_ms"],
            gates["max_p95_ms"],
        ),
        "error_rate": within_limit(
            benchmark["candidate_worst_error_rate"],
            gates["max_error_rate"],
        ),
        "throughput": bool(
            math.isfinite(
                benchmark["candidate_min_throughput_ratio"]
            )
            and benchmark["candidate_min_throughput_ratio"] >= 0.95
        ),
        "complete_benchmark": bool(
            benchmark["total_runs"] == 18
            and benchmark["candidate_runs"] == 9
            and benchmark["total_requests"] == 21000
        ),
        "feature_compatibility": (
            tuple(incumbent["features"])
            == tuple(candidate["features"])
        ),
        "historical_features_unchanged": (
            history["historical_features_unchanged"] is True
        ),
        "automated_tests": tests["passed"],
        "independent_evaluation": (
            training["evaluation_used"] is False
        ),
        "active_artifact_unchanged": active_unchanged,
    }

    decision = decide_update(
        quality,
        technical,
        incumbent="v1",
        candidate="v3",
    )

    decision.update({
        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "candidate_sha256": checksum,
        "active_artifact_sha256": active_checksum,
        "active_artifact_unchanged": active_unchanged,
        "tests": tests,
        "trigger": (
            "Плановое обновление после обнаружения "
            "устойчивого дрейфа"
        ),
        "responsible_role": "Ответственный за ML-систему",
        "next_review_days": update["schedule"]["interval_days"],
    })

    save_json(decision, OUTPUT / "decision.json")

    labels = {
        "rejected": "Кандидат отклонён",
        "pending": "Требуются дополнительные проверки",
        "approved_for_shadow": "Допущен к теневому запуску",
    }

    check_names = {
        "positive_savings": "Положительный экономический эффект",
        "positive_confidence_interval": "Доверительный интервал",
        "pr_auc_not_lower": "Качество ранжирования PR-AUC",
        "monthly_budget": "Месячный бюджет проверок",
        "latency": "Задержка HTTP p95",
        "scheduled_latency": "Задержка с учётом расписания",
        "error_rate": "Доля технических ошибок",
        "throughput": "Пропускная способность",
        "complete_benchmark": "Полнота нагрузочного эксперимента",
        "feature_compatibility": "Совместимость признаков",
        "historical_features_unchanged": "Исторические признаки",
        "automated_tests": "Автоматические тесты",
        "independent_evaluation": "Независимая оценка",
        "active_artifact_unchanged": "Целостность действующей модели",
    }

    lines = [
        "# Журнал обновления модели",
        "",
        f"Дата: {decision['timestamp_utc']}",
        "",
        "Действующая версия: v1.",
        "Проверяемая версия: v3.",
        "",
        f"Решение: {labels[decision['status']]}.",
        "",
        "## Результаты проверок",
        "",
        "| Проверка | Результат |",
        "|---|---|",
    ]

    for name, passed in decision["checks"].items():
        status = (
            "Пройдена" if passed is True
            else "Не пройдена" if passed is False
            else "Ожидается"
        )

        lines.append(
            f"| {check_names.get(name, name)} | {status} |"
        )

    models = evaluation["models"]
    savings = models["v1"]["cost_rub"] - models["v3"]["cost_rub"]

    lines.extend([
        "",
        "## Экономические результаты",
        "",
        f"Экономия относительно v1: {savings:,.0f} руб.",
        f"Проверок за месяц: {models['v3']['stream_reviews']}.",
        "",
        "## Технические результаты",
        "",
        "Худший HTTP p95: "
        f"{benchmark['candidate_worst_p95_http_ms']:.2f} мс.",
        "Худший scheduled p95: "
        f"{benchmark['candidate_worst_p95_scheduled_ms']:.2f} мс.",
        "",
        "## Дальнейшие действия",
        "",
        "Автоматическое переключение не выполнялось.",
        "Действующая модель сохраняется.",
        "",
        "При отказе кандидат сохраняется для анализа.",
        "Причины нестабильной задержки исследуются отдельно.",
        "Повторная оценка проводится на новом периоде.",
        "",
        "При допуске требуется отдельный Shadow,",
        "затем Canary и контроль технических метрик.",
        "",
        "Окончательное решение принимает ответственный",
        "за эксплуатацию ML-системы.",
    ])

    (OUTPUT / "update_log.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(
        decision, ensure_ascii=False, indent=2
    ))


if __name__ == "__main__":
    main()