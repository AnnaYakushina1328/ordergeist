from dashboard.components.ui import translate
from uuid import uuid4

import streamlit as st

from dashboard.components.api import ApiError
from dashboard.components.ui import metrics, number, percent


def render(api, connected):
    st.title("Проверка заказа")

    if not connected:
        st.warning("Для проверки заказа необходимо запустить FastAPI.")
        return

    st.caption(
        "Демонстрационный запрос изменяет состояние локальной "
        "очереди и может расходовать бюджет ручных проверок."
    )

    with st.form("prediction_form"):
        left, right = st.columns(2)

        with left:
            amount = st.number_input(
                "Сумма заказа, руб.",
                min_value=1.0,
                value=15000.0,
                step=500.0,
            )

            user_id = st.text_input(
                "Идентификатор пользователя",
                value="demo-high",
            )

        with right:
            age = st.number_input(
                "Возраст аккаунта, дней",
                min_value=0,
                value=3,
                step=1,
            )

            payment = st.selectbox(
                "Способ оплаты",
                ["card", "sbp", "cash_on_delivery", "unknown"],
                format_func=lambda value: {
                    "card": "Банковская карта",
                    "sbp": "СБП",
                    "cash_on_delivery": "При получении",
                    "unknown": "Неизвестная категория",
                }[value],
            )

        submitted = st.form_submit_button(
            "Проверить заказ",
            type="primary",
            width="stretch",
        )

    if submitted:
        payload = {
            "order_id": f"dashboard-{uuid4().hex}",
            "user_id": user_id,
            "amount_rub": float(amount),
            "account_age_days": int(age),
            "payment_method": payment,
        }

        try:
            st.session_state["prediction_result"] = api.post(
                "/predict",
                json=payload,
            )
        except ApiError as exc:
            st.session_state.pop("prediction_result", None)
            st.error(str(exc))

    result = st.session_state.get("prediction_result")

    if result:
        st.subheader("Последнее решение")

        if result.get("fallback"):
            st.warning("Сработал резервный сценарий.")
        elif result.get("action") == "manual_review":
            st.warning("Заказ направлен на ручную проверку.")
        else:
            st.success("Заказ разрешён.")

        metrics([
            ("Вероятность риска", percent(result.get("probability"))),
            ("Версия", result.get("model_version", "н/д")),
            ("Обработка, мс", number(result.get("processing_ms"), 2)),
        ])

        st.write("Причина:", translate(result.get("reason")))

        with st.expander("Полный ответ API"):
            st.json(result)

    st.divider()
    st.subheader("Очередь проверок")

    try:
        queue = api.get("/metrics").get("queue", {})

        metrics([
            ("В очереди", number(queue.get("queue_size"))),
            ("Использовано", number(queue.get("used"))),
            ("Осталось", number(queue.get("remaining"))),
        ])

        limit = queue.get("monthly_limit", 0)

        if limit:
            st.progress(min(1.0, queue.get("used", 0) / limit))

        if st.button("Завершить одну ручную проверку"):
            response = api.post("/reviews/complete")

            if response.get("completed"):
                st.success("Проверка завершена.")
            else:
                st.info("Очередь пуста.")

            st.json(response)

    except ApiError as exc:
        st.error(str(exc))

    st.caption(
        "Завершение проверки освобождает место в очереди, "
        "но не восстанавливает месячный бюджет."
    )