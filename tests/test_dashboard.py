from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.components.api import ApiClient, ApiError
from dashboard.components.ui import number, percent, rubles


ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("page", [
    "Обзор",
    "Данные",
    "Модели",
    "Проверка заказа",
    "Производительность",
    "Управление версиями",
    "Мониторинг",
    "Переобучение",
])
def test_dashboard_page(page):
    app = AppTest.from_file(
        str(ROOT / "dashboard" / "app.py"),
        default_timeout=60,
    )

    app.run()

    assert not app.exception

    app.sidebar.radio[0].set_value(page).run()

    assert not app.exception


def test_number_format():
    assert number(1000000) == "1 000 000"
    assert number(None) == "н/д"


def test_percent_format():
    assert percent(0.005) == "0,50%"
    assert percent(None) == "н/д"


def test_rubles_format():
    assert rubles(8000) == "8 000 ₽"


def test_api_is_local():
    assert ApiClient(8000).base_url == "http://127.0.0.1:8000"


def test_api_unavailable(monkeypatch):
    def fail(*args, **kwargs):
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(httpx, "request", fail)

    client = ApiClient()

    assert client.available() is False

    with pytest.raises(ApiError):
        client.get("/health")


def test_api_success(monkeypatch):
    def success(*args, **kwargs):
        return httpx.Response(
            200,
            json={"status": "ok"},
        )

    monkeypatch.setattr(httpx, "request", success)

    assert ApiClient().available() is True


def test_api_http_error(monkeypatch):
    def fail(*args, **kwargs):
        return httpx.Response(
            503,
            json={"detail": "Unavailable"},
        )

    monkeypatch.setattr(httpx, "request", fail)

    with pytest.raises(ApiError, match="503"):
        ApiClient().get("/ready")