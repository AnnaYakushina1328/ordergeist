from fastapi import HTTPException, Request

from src.service import create_app, create_engine
from src.registry import ModelRegistry
from src.rollout import RolloutController


def create_rollout_app():
    engine = create_engine()

    registry = ModelRegistry.from_directory(
        "artifacts/generated/full"
    )

    controller = RolloutController()

    engine.configure_rollout(
        registry, controller
    )

    app = create_app(engine)

    from src.release_middleware import attach_release_monitor

    app.state.release_monitor = attach_release_monitor(
        app, controller
    )

    @app.get("/rollout/status")
    def rollout_status():
        return controller.status()

    @app.get("/rollout/models")
    def rollout_models():
        return registry.describe()

    @app.post("/rollout/shadow")
    def start_shadow():
        try:
            return controller.start_shadow()
        except RuntimeError as error:
            raise HTTPException(
                status_code=409,
                detail=str(error),
            )

    @app.post("/rollout/canary")
    def start_canary(share: float = 0.1):
        try:
            return controller.start_canary(share)
        except (RuntimeError, ValueError) as error:
            raise HTTPException(
                status_code=409,
                detail=str(error),
            )

    @app.post("/rollout/rollback")
    def rollback():
        return controller.rollback(
            "Ручной откат оператором"
        )

    @app.get("/rollout/shadow-events")
    def shadow_events():
        with engine.lock:
            return list(engine.shadow_events)[-100:]

    @app.get("/rollout/assignment/{user_id}")
    def assignment(user_id: str):
        return {
            "user_id": user_id,
            "bucket": controller.bucket(user_id),
            "version": controller.route(user_id),
        }

    return app


app = create_rollout_app()
