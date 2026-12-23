import pandas as pd
import streamlit as st

from dashboard.components.storage import (
    load_json, load_csv, download_report,
)
from dashboard.components.ui import (
    metrics, number, table, bar, line, historical,
)


CHECK_NAMES = {
    "positive_savings": "Положительная экономия",
    "positive_confidence_interval": "Положительный доверительный интервал",
    "pr_auc_not_lower": "PR-AUC не ниже текущей модели",
    "monthly_budget": "Соблюдение бюджета",
    "latency": "HTTP-задержка",
    "scheduled_latency": "Задержка с ожиданием",
    "error_rate": "Допустимая доля ошибок",
    "throughput": "Пропускная способность",
    "complete_benchmark": "Полнота нагрузочного эксперимента",
    "feature_compatibility": "Совместимость признаков",
    "historical_features_unchanged": "История признаков не изменена",
    "automated_tests": "Автоматические тесты",
    "independent_evaluation": "Независимая оценка",
    "active_artifact_unchanged": "Действующий артефакт сохранён",
}


def render():
    st.title("Переобучение и допуск моделей")
    historical()

    decision = load_json("retraining/decision.json")
    data = load_json("retraining/data.json")
    comparison = load_csv("retraining/comparison.csv")
    benchmark = load_csv("retraining/benchmark_summary.csv")

    checks = decision.get("checks", {})

    metrics([
        ("Новые заказы", number(data.get("new_orders"))),
        ("Кандидат", decision.get("candidate_version", "н/д")),
        ("Активная версия", decision.get("active_version", "н/д")),
        ("Пройдено критериев", (
            f"{sum(value is True for value in checks.values())}"
            f" / {len(checks)}"
        )),
    ])

    if decision.get("failed_checks"):
        st.error(
            "Кандидат не допущен. "
            "Действующая версия сохранена."
        )
    elif decision.get("shadow_allowed"):
        st.success("Кандидат допущен к теневому эксперименту.")
    else:
        st.info("Допуск кандидата не подтверждён.")

    tabs = st.tabs([
        "Критерии допуска",
        "Качество",
        "Нагрузка",
        "Данные и воспроизводимость",
    ])

    with tabs[0]:
        check_rows = []

        for key, value in checks.items():
            status = (
                "Пройден" if value is True
                else "Не пройден" if value is False
                else "Ожидает проверки"
            )

            check_rows.append({
                "Критерий": CHECK_NAMES.get(key, key),
                "Результат": status,
            })

        check_frame = pd.DataFrame(
            check_rows,
            columns=["Критерий", "Результат"],
        )

        def status_style(value):
            if value == "Пройден":
                return "color: #62C6AC; font-weight: bold"
            if value == "Не пройден":
                return "color: #E58B8B; font-weight: bold"
            return "color: #E5B76C"

        st.dataframe(
            check_frame.style.map(
                status_style,
                subset=["Результат"],
            ),
            hide_index=True,
            width="stretch",
            height=540,
        )

        st.caption(
            "Автоматическое продвижение модели отключено. "
            "Окончательное решение принимает ответственный специалист."
        )

    with tabs[1]:
        table(comparison, [
            "version", "model", "pr_auc", "roc_auc",
            "cost_rub", "saved_rub", "stream_reviews",
        ])

        left, right = st.columns(2)

        with left:
            st.subheader("Стоимость ошибок")
            bar(comparison, "version", "cost_rub", "version")

        with right:
            st.subheader("PR-AUC")
            bar(comparison, "version", "pr_auc", "version")

        evaluation = load_json("retraining/evaluation.json")

        st.subheader("Парные доверительные интервалы")

        table(
            pd.DataFrame.from_dict(
                evaluation.get("comparisons", {}),
                orient="index",
            ).reset_index(names="Сравнение")
        )

    with tabs[2]:
        if not benchmark.empty:
            aggregated = benchmark.groupby(
                ["version", "target_rps"],
                as_index=False,
            )[
                ["p95_http_ms", "p95_scheduled_ms", "successful_rps"]
            ].median()

            line(
                aggregated, "target_rps",
                "p95_http_ms", "version", limit=100,
            )

            line(
                aggregated, "target_rps",
                "p95_scheduled_ms", "version", limit=100,
            )

        table(benchmark)

    with tabs[3]:
        st.subheader("Новые временные выборки")

        splits = load_json("retraining/splits.json")

        table(
            pd.DataFrame.from_dict(
                splits, orient="index",
            ).reset_index(names="Выборка")
        )

        st.subheader("Проверка исторических признаков")
        st.json(load_json("retraining/history_check.json"))

        with st.expander("Полный протокол решения"):
            st.json(decision)

    download_report("retraining/retraining.html")