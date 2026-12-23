from dashboard.components.ui import translate
import pandas as pd
import streamlit as st

from dashboard.components.storage import load_json
from dashboard.components.ui import (
    metrics, number, rubles, percent, line, historical,
)


def render(api, connected):
    st.title("Обзор системы")
    st.write(
        "Ordergeist — экспериментальная ML-система "
        "оценки риска мошенничества при оформлении заказа."
    )

    data = load_json("data_full.json")
    test = load_json("evaluation/test_full.json")
    update = load_json("retraining/decision.json")
    extended = load_json("retraining/data.json")

    historical()

    metrics([
        ("Исходные заказы", number(data.get("orders"))),
        ("Расширенный набор", number(extended.get("total_orders"))),
        ("Версия стенда", update.get("active_version", "н/д")),
        ("Бюджет / месяц", number(3000)),
    ])

    st.divider()

    left, right = st.columns([2, 1])

    with left:
        st.subheader("Динамика мошенничества")

        frame = pd.DataFrame(data.get("monthly_statistics", []))
        line(frame, "month", "fraud_rate")

    with right:
        st.subheader("Контракт решения")
        st.markdown(
            "**Действие:** пропустить заказ или отправить на проверку.\n\n"
            "**Цена FN:** 8 000 ₽.\n\n"
            "**Цена FP:** 150 ₽.\n\n"
            "**SLO:** HTTP p95 не более 100 мс.\n\n"
            "**Метки:** задержка 7 дней."
        )

    st.subheader("Результат закрытого теста")

    selected = next(
        (
            item for item in test.get("models", [])
            if item.get("model") == test.get("selected_model")
        ),
        {},
    )

    metrics([
        ("Выбранная модель", translate(test.get("selected_model", "н/д"))),
        ("PR-AUC", number(selected.get("pr_auc"), 5)),
        ("Стоимость ошибок", rubles(selected.get("cost_rub"))),
        ("Экономия", rubles(selected.get("saved_rub"))),
    ])

    bootstrap = test.get("bootstrap", {})

    if bootstrap and not bootstrap.get("positive_effect_confirmed"):
        st.warning(
            "Положительный экономический эффект "
            "на закрытом тесте статистически не подтверждён."
        )

    st.subheader("Последнее решение об обновлении")

    if update:
        st.write(
            f"Кандидат: {update.get('candidate_version')} · "
            f"Статус: {translate(update.get('status'))}"
        )
        st.write(
            f"Сохранённая версия: {update.get('active_version')}"
        )

        if update.get("failed_checks"):
            st.warning(
                "Не выполнены критерии: "
                + ", ".join(update["failed_checks"])
            )

    st.divider()
    st.subheader("Текущее подключение")

    if connected:
        st.success("Локальный API доступен.")
    else:
        st.info(
            "Автономный режим. Доступны исторические отчёты."
        )