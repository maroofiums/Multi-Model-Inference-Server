import os
import httpx


class VLLMRuntime:

    def __init__(self):
        self.timeout = httpx.Timeout(
            connect=10.0,
            read=300.0,
            write=30.0,
            pool=10.0,
        )

    async def generate(
        self,
        model: dict,
        messages: list[dict],
        temperature: float = 0.7,
    ) -> dict:

        base_url = model["endpoint"].rstrip("/")
        api_key_env = model.get("api_key_env")

        api_key = (
            os.getenv(api_key_env)
            if api_key_env
            else None
        )

        headers = {}

        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model["served_model"],
            "messages": messages,
            "temperature": temperature,
        }

        async with httpx.AsyncClient(
            timeout=self.timeout
        ) as client:
            response = await client.post(
                f"{base_url}/v1/chat/completions",
                json=payload,
                headers=headers,
            )

            response.raise_for_status()

            return response.json()