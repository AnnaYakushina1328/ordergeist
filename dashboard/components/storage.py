import json
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports"


@st.cache_data(show_spinner=False)
def _read_json(path, modified):
    return json.loads(
        Path(path).read_text(encoding="utf-8-sig")
    )


@st.cache_data(show_spinner=False)
def _read_csv(path, modified):
    return pd.read_csv(path)


def load_json(name):
    path = REPORTS / name

    if not path.is_file():
        st.warning(f"Отчёт не найден: {name}")
        return {}

    try:
        return _read_json(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        st.error(f"Ошибка чтения отчёта: {exc}")
        return {}


def load_csv(name):
    path = REPORTS / name

    if not path.is_file():
        st.warning(f"Таблица не найдена: {name}")
        return pd.DataFrame()

    try:
        return _read_csv(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        st.error(f"Ошибка чтения таблицы: {exc}")
        return pd.DataFrame()


def download_report(name, label="Скачать полный отчёт"):
    path = REPORTS / name

    if path.is_file():
        st.download_button(
            label,
            data=path.read_bytes(),
            file_name=path.name,
            mime="text/html",
            key=f"download_{name}",
        )