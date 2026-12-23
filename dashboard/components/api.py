import httpx


class ApiError(RuntimeError):
    pass


class ApiClient:
    def __init__(self, port=8000):
        self.base_url = f"http://127.0.0.1:{int(port)}"

    def request(self, method, path, **kwargs):
        try:
            response = httpx.request(
                method,
                self.base_url + path,
                timeout=5.0,
                trust_env=False,
                **kwargs,
            )
        except httpx.RequestError as exc:
            raise ApiError(
                "Локальный API недоступен. Проверьте запуск сервера."
            ) from exc

        if response.is_error:
            raise ApiError(
                f"HTTP {response.status_code}: {response.text[:500]}"
            )

        try:
            return response.json()
        except ValueError as exc:
            raise ApiError("Некорректный ответ API") from exc

    def get(self, path):
        return self.request("GET", path)

    def post(self, path, **kwargs):
        return self.request("POST", path, **kwargs)

    def available(self):
        try:
            self.get("/health")
            return True
        except ApiError:
            return False