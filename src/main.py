from pathlib import Path
from uuid import uuid4
from time import time

from fastapi import FastAPI, HTTPException

from src.registry.registry import ModelRegistry
from src.runtime.mock import MockRuntime
from src.api.schemas import ChatCompletionRequest

BASE_DIR = Path(__file__).resolve().parent.parent

app = FastAPI(
    title = "ModelHub",
    description = "Multi-Model Inference Server",
    version = "0.1.0",
)

registry = ModelRegistry(
    str(BASE_DIR / "configs" / "models.yaml")
)

runtime = MockRuntime()

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "service": "ModelHub",
    }


@app.get("/v1/models")
async def list_models():

    models = registry.list_models()

    return {
        "object": "list",
        "data": [
            {
                "id": model["name"],
                "model_id": model["model_id"],
                "object": "model",
            }
            for model in models
        ]
    }


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):

    model = registry.get_model(request.model)

    if not model or not model.get("enabled", False):
        raise HTTPException(
            status_code=404,
            detail=f"Model '{request.model}' not found or not enabled."
        )

    if model["runtime"] != "mock":
        raise HTTPException(
            status_code=501,
            detail=f"This runtime is not implemented yet. Only 'mock' runtime is supported."
        )

    try:
        output = await runtime.generate(
            model_id=model["model_id"],
            messages=[
                message.model_dump()
                for message in request.messages:
            ],
            temperature=request.temperature,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Error during model inference: {str(exc)}"
        ) from exc

    return {
        "id": f"chatcmpl-{uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time()),
        "model": request.model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": output,
                },
                "finish_reason": "stop",
            }
        ],
    }