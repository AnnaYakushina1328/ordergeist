import json
from pathlib import Path

import pandas as pd


def main():
    root = Path("reports/benchmark")

    data = pd.read_csv(
        root / "summary_full.csv"
    )

    quality = json.loads(
        (root / "test_equivalence.json")
        .read_text(encoding="utf-8")
    )

    environment = json.loads(
        (root / "environment_full.json")
        .read_text(encoding="utf-8")
    )

    lines = [
        "# Результаты оптимизации Ordergeist",
        "",
        "## Условия эксперимента",
        "",
        f"- ОС: {environment['platform']}",
        f"- Процессор: {environment['processor']}",
        f"- Python: {environment['python']}",
        f"- Физических ядер: {environment['physical_cores']}",
        f"- Оперативная память: {environment['ram_gb']:.2f} ГБ",
        f"- Вычислительных потоков: {environment['threads']}",
        f"- Повторов: {environment['repeats']}",
        f"- Размер модели: {environment['artifact_size_mb'] * 1024**2:.0f} байт",
        "",
        "## Сравнение производительности",
        "",
        "| Сценарий | RPS | Режим | Медиана, мс | p95, мс | Память, МБ | Попадания в кеш | Успешные прогоны |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]

    for keys, part in data.groupby([
        "workload",
        "target_rps",
        "mode",
    ]):
        workload, rps, mode = keys

        scenario = (
            "Повторяющиеся"
            if workload == "repeated"
            else "Уникальные"
        )

        name = (
            "С кешем"
            if mode == "optimized"
            else "Без кеша"
        )

        passed = int(part["passed"].sum())

        lines.append(
            f"| {scenario} | {rps} | {name} | "
            f"{part['median_http_ms'].median():.2f} | "
            f"{part['p95_http_ms'].median():.2f} | "
            f"{part['rss_after_mb'].median():.2f} | "
            f"{part['cache_hit_rate'].median():.1%} | "
            f"{passed}/{len(part)} |"
        )

    failed = data[~data["passed"]]

    lines.extend([
        "",
        "## Неудачные прогоны",
        "",
        f"Всего прогонов: {len(data)}.",
        f"Неудачных: {len(failed)}.",
        "",
    ])

    for row in failed.itertuples():
        lines.append(
            f"- {row.mode}, {row.workload}, "
            f"{row.target_rps} RPS, "
            f"повтор {row.repeat}: "
            f"p95 = {row.p95_http_ms:.2f} мс, "
            f"с ожиданием = {row.p95_scheduled_ms:.2f} мс, "
            f"ошибки = {row.error_rate:.2%}."
        )

    lines.extend([
        "",
        "## Проверка качества",
        "",
        f"Строк закрытого теста: {quality['test_rows']}.",
        "",
        f"Доля повторяющихся наборов: {quality['duplicate_rate']:.2%}.",
        "",
        f"Максимальная разница прогнозов: {quality['max_probability_difference']}.",
        "",
        f"Совпадение пороговых решений: {quality['same_threshold_decisions']}.",
        "",
        "## Решение",
        "",
        "Кеширование оставляем как дополнительный режим.",
        "По умолчанию оно отключено, поскольку польза зависит",
        "от повторяемости признаков.",
        "",
        "Первоначальный эксперимент сохранён в папке initial.",
        "В нём обнаружено пересечение данных прогрева",
        "и основной нагрузки для уникальных признаков.",
        "После исправления эксперимент повторён.",
        "",
        "## Ограничения",
        "",
        "Измерения выполнены на локальном компьютере.",
        "Короткие прогоны не подтверждают длительную устойчивость.",
        "Причины отдельных выбросов задержки требуют",
        "дополнительного исследования.",
        "",
        "[Интерактивный отчёт](performance.html)",
    ])

    path = root / "RESULTS.md"

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    print("Отчёт сформирован:", path)


if __name__ == "__main__":
    main()
