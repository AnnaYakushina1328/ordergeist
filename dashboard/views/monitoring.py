import pandas as pd
import streamlit as st

from dashboard.components.api import ApiError
from dashboard.components.storage import (
    load_csv, load_json, download_report,
)
from dashboard.components.ui import (
    metrics, number, percent, line, table, historical,
)


def render(api, connected):
    st.title("Мониторинг системы")

    tabs = st.tabs([
        "Инциденты",
        "Дрейф данных",
        "Отложенное качество",
        "Текущий мониторинг",
    ])

    with tabs[0]:
        historical()

        summary = load_json("monitoring/summary.json")
        windows = load_csv("monitoring/incident_windows.csv")

        metrics([
            ("Обработано", number(summary.get("processed_orders"))),
            ("Окна", number(summary.get("windows"))),
            ("Бюджет использован", number(summary.get("budget_used"))),
            ("Остаток", number(summary.get("budget_remaining"))),
        ])

        left, right = st.columns(2)

        with left:
            st.subheader("Нарушение контракта")
            line(windows, "window", "invalid_rate", limit=0.01)

        with right:
            st.subheader("Резервный сценарий")
            line(windows, "window", "fallback_rate", limit=0.01)

        st.subheader("Расход бюджета")
        line(windows, "window", "budget_used", limit=3000)

        st.subheader("Журнал сигналов")
        table(load_csv("monitoring/signals.csv"))

        st.caption(
            "Инциденты внедрены искусственно. "
            "HTTP-задержка в этом эксперименте не измерялась."
        )

    with tabs[1]:
        historical()

        drift = load_csv("monitoring/drift.csv")

        if not drift.empty:
            features = st.multiselect(
                "Признаки",
                sorted(drift["feature"].unique()),
                default=sorted(drift["feature"].unique()),
            )

            filtered = drift[drift["feature"].isin(features)]

            line(filtered, "window", "psi", "feature", limit=0.25)
            table(filtered)

        st.info(
            "PSI от 0,10 — предупреждение, от 0,25 — "
            "существенное изменение распределения. "
            "Дрейф не доказывает ухудшение качества модели."
        )

    with tabs[2]:
        historical()

        maturity = load_csv("monitoring/label_maturity.csv")
        quality = load_csv("monitoring/delayed_quality.csv")

        st.subheader("Доступность истинных меток")
        line(maturity, "as_of", "ready_fraction")

        st.subheader("PR-AUC по когортам")
        line(quality, "cohort", "pr_auc", "model_version")

        table(quality, [
            "cohort", "status", "mature_orders", "positives",
            "ready_fraction", "pr_auc", "recall", "cost_rub",
        ])

        st.caption(
            "Качество рассчитано по исходному replay-периоду, "
            "а не по искусственно повреждённым заказам."
        )

    with tabs[3]:
        if not connected:
            st.warning("API не запущен.")
        else:
            st.button("Обновить показатели")

            try:
                live = api.get("/monitoring/status")

                if not live.get("enabled"):
                    st.warning("Мониторинг не включён на сервере.")
                else:
                    technical = live.get("technical", {})
                    contract = live.get("contract", {})
                    budget = live.get("budget") or {}

                    metrics([
                        ("Запросы", number(live.get("total_observed"))),
                        ("Ошибки", percent(technical.get("error_rate"))),
                        ("Fallback", percent(technical.get("fallback_rate"))),
                        ("Внутренний p95, мс", number(
                            technical.get("p95_ms"), 2
                        )),
                    ])

                    metrics([
                        ("Невалидные данные", percent(
                            contract.get("invalid_rate")
                        )),
                        ("Неизвестные категории", percent(
                            contract.get("unknown_category_rate")
                        )),
                        ("Бюджет", number(budget.get("used"))),
                    ])

                    st.subheader("Текущие сигналы")
                    table(pd.DataFrame(live.get("signals", [])))

                    st.subheader("Дрейф признаков")
                    table(pd.DataFrame(live.get("drift", [])))

                    with st.expander("Полный ответ мониторинга"):
                        st.json(live)

                    st.caption(
                        "Внутреннее время обработки не равно "
                        "полной HTTP-задержке."
                    )

            except ApiError as exc:
                st.error(str(exc))

    download_report("monitoring/monitoring.html")