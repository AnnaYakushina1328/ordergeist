import streamlit as st

from dashboard.components.api import ApiError
from dashboard.components.storage import (
    load_csv, load_json, download_report,
)
from dashboard.components.ui import (
    metrics, number, line, table, historical,
)


def render(api, connected):
    st.title("Управление версиями")

    history, live = st.tabs([
        "Эксперимент",
        "Локальное управление",
    ])

    with history:
        historical()

        summary = load_json("rollout/summary.json")
        windows = load_csv("rollout/windows.csv")

        metrics([
            ("Заказы", number(summary.get("requests"))),
            ("Shadow-прогнозы", number(summary.get("shadow_predictions"))),
            ("Минута отката", number(summary.get("rollback_minute"))),
            ("Ошибки после отката", number(summary.get("recovery_errors"))),
        ])

        st.subheader("Распределение трафика")

        line(windows, "minute", "candidate_requests")
        line(windows, "minute", "shadow_requests")

        st.subheader("Срабатывание защитных ограничений")

        line(
            windows, "minute",
            "candidate_error_rate", limit=0.01,
        )

        st.caption(
            "Ошибки внедрены искусственно, "
            "время виртуальное, задержки синтетические."
        )

        table(windows, [
            "minute", "phase", "candidate_requests",
            "candidate_error_rate", "guardrail_decision",
            "error_streak", "mode_after",
        ])

        with st.expander("Журнал переключений"):
            st.json(load_json("rollout/switches.json"))

        download_report("rollout/release.html")

    with live:
        if not connected:
            st.warning("Необходимо запустить rollout API.")
            return

        try:
            status = api.get("/rollout/status")
        except ApiError as exc:
            st.warning(str(exc))
            st.info("Запустите src.rollout_service:app.")
            return

        st.subheader("Текущее состояние")
        st.json(status)

        st.warning(
            "Управление изменяет состояние локального стенда. "
            "Кандидат v2 используется только для демонстрации "
            "процесса выпуска, а не как одобренная production-модель."
        )

        confirmed = st.checkbox(
            "Подтверждаю изменение состояния локального стенда"
        )

        share = st.slider(
            "Доля canary-трафика, %",
            min_value=1,
            max_value=20,
            value=10,
        )

        left, middle, right = st.columns(3)

        action = None
        params = {}

        if left.button("Запустить Shadow", disabled=not confirmed):
            action = "/rollout/shadow"

        if middle.button("Запустить Canary", disabled=not confirmed):
            action = "/rollout/canary"
            params = {"share": share / 100}

        if right.button("Выполнить Rollback", disabled=not confirmed):
            action = "/rollout/rollback"

        if action:
            try:
                api.post(action, params=params)
                st.success("Команда выполнена.")
                st.json(api.get("/rollout/status"))
            except ApiError as exc:
                st.error(str(exc))

        st.subheader("Проверка стабильности маршрутизации")

        user = st.text_input(
            "Пользователь для проверки маршрута",
            value="user-4",
        )

        if st.button("Проверить назначение"):
            try:
                from urllib.parse import quote

                st.json(
                    api.get(
                        "/rollout/assignment/" + quote(user, safe="")
                    )
                )
            except ApiError as exc:
                st.error(str(exc))

        with st.expander("Защитные ограничения"):
            try:
                st.json(api.get("/rollout/guardrails"))
            except ApiError as exc:
                st.warning(str(exc))

        with st.expander("Последние Shadow-прогнозы"):
            try:
                st.json(api.get("/rollout/shadow-events"))
            except ApiError as exc:
                st.warning(str(exc))