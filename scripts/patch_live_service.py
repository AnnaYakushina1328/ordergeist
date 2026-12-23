from pathlib import Path


path = Path("src/service.py")
source = path.read_text(encoding="utf-8-sig")

old = """        yield

    app = FastAPI("""

new = """        if os.getenv("ORDERGEIST_MONITORING", "0") == "1":
            import pandas as pd

            from src.live_monitoring import LiveMonitoring

            reference = pd.read_csv(
                ROOT / "data/generated/full/train.csv.gz"
            )

            app.state.engine.live_monitor = LiveMonitoring(
                reference
            )

        yield

    app = FastAPI("""

if source.count(old) != 1:
    raise RuntimeError("Не найден lifespan")

source = source.replace(old, new, 1)

old = '    @app.post("/reviews/complete")'

new = '''    @app.get("/monitoring/status")
    def monitoring_status(request: Request):
        engine = request.app.state.engine

        if engine.live_monitor is None:
            return {
                "enabled": False,
                "reason": "Мониторинг отключён",
            }

        result = engine.live_monitor.status(
            engine.queue.status()
        )

        result["enabled"] = True
        result["monitoring_errors"] = (
            engine.monitoring_errors
        )

        return result

    @app.post("/reviews/complete")'''

if source.count(old) != 1:
    raise RuntimeError("Не найдена точка подключения API")

source = source.replace(old, new, 1)

compile(source, str(path), "exec")

path.write_text(source, encoding="utf-8")

print("API: эндпоинт мониторинга добавлен")
