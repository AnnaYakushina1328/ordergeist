import sys
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from dashboard.components.api import ApiClient
from dashboard.views import (
    overview,
    data,
    models,
    prediction,
    performance,
    rollout,
    monitoring,
    retraining,
)


st.set_page_config(
    page_title="Ordergeist — центр управления",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
    <style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    [data-testid="stMetric"] {
        background: #1B2838;
        border: 1px solid #2B3B4D;
        border-radius: 12px;
        padding: 18px;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.8rem;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid #2B3B4D;
    }

    h1 {
        letter-spacing: -0.035em;
    }

    div.stButton > button {
        border-radius: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


with st.sidebar:
    st.title("ORDERGEIST")
    st.caption("Центр управления антифрод-системой")

    st.divider()

    page = st.radio(
        "Рабочее пространство",
        [
            "Обзор",
            "Данные",
            "Модели",
            "Проверка заказа",
            "Производительность",
            "Управление версиями",
            "Мониторинг",
            "Переобучение",
        ],
    )

    st.divider()

    st.subheader("Подключение")

    enable_api = st.toggle(
        "Подключить локальный API",
        value=False,
    )

    port = st.number_input(
        "Порт API",
        min_value=1024,
        max_value=65535,
        value=8000,
        step=1,
    )

    api = ApiClient(port)
    connected = enable_api and api.available()

    if connected:
        st.success("API подключён")
    elif enable_api:
        st.error("API недоступен")
    else:
        st.info("Автономный режим")

    if st.button("Обновить отчёты", width="stretch"):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    st.caption(
        "Экспериментальная система · "
        "Синтетические данные · Локальный стенд"
    )


pages = {
    "Обзор": lambda: overview.render(api, connected),
    "Данные": data.render,
    "Модели": models.render,
    "Проверка заказа": lambda: prediction.render(api, connected),
    "Производительность": performance.render,
    "Управление версиями": lambda: rollout.render(api, connected),
    "Мониторинг": lambda: monitoring.render(api, connected),
    "Переобучение": retraining.render,
}

pages[page]()