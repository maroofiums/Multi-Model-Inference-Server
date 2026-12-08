from abc import ABC, abstractmethod
from typing import Any

class Inferenceruntime(ABC):

    @abstractmethod
    async def generate(
        self,
        model_id: str,
        messages: list[dict[str, Any]],
        temperature: float = 0.7,
    ) -> str:

        pass