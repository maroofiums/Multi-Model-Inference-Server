import os
import httpx

from src.runtime.base import Inferenceruntime

class VLLMRuntime(Inferenceruntime):

    async def generate(
        self,
        model: dict,
        messages: list[dict],
        temperature: float = 0.7,
    ) -> dict:

        base_url = model["endpoint"].rstrip("/")
        api_key_env = model.get("api_key_env")

        headers = {}
    
        if api_key_env:
            api_key = os.getenv(api_key_env)


            if not api_key:
                raise RuntimeError(
                    f"Missing enviroment variable: {api_key_env}"
                )
           
            headers["Authorization"] = f"Bearer {api_key}"

        payload = {
            "model": model["served_model"],
            "messages": messages,
            "temperature": temperature,
        }

        timeout = httpx.Timeout(
            connect=10,
            read=300,
            write=30,
            pool=10
        )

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