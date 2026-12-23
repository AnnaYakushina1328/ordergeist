import asyncio

from src.schemas import FeatureSnapshot


class LocalFeatureStore:
    """Локальный источник признаков для экспериментов."""

    def __init__(self):
        self.snapshots = {}

        # Эти настройки нужны для тестирования отказов.
        self.delay_seconds = 0.0
        self.fail = False

    def put(self, user_id, snapshot):
        if not isinstance(snapshot, FeatureSnapshot):
            snapshot = FeatureSnapshot.model_validate(
                snapshot
            )

        self.snapshots[str(user_id)] = snapshot

    async def fetch(self, user_id):
        """Получает доступное состояние пользователя."""

        if self.delay_seconds:
            await asyncio.sleep(
                self.delay_seconds
            )

        if self.fail:
            raise ConnectionError(
                "Источник признаков недоступен"
            )

        return self.snapshots.get(
            str(user_id),

            FeatureSnapshot(
                orders_last_hour=0,
                device_risk=None,
            ),
        )
