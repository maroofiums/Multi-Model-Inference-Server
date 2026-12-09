from pathlib import Path
from uuid import uuid4
from time import time
import httpx

from fastapi import FastAPI, HTTPException

from src.registry.registry import ModelRegistry
from src.runtime.vllm_runtime import VLLMRuntime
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

vllm_runtime = VLLMRuntime()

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

    if model["runtime"] != "vllm":
        raise HTTPException(
            status_code=501,
            detail=f"This runtime is not implemented yet. Only 'vllm' runtime is supported."
        )

    try:
        result = await vllm_runtime.generate(
            model=model,    
            messages=[
                message.model_dump()
                for message in request.messages
            ],
            temperature=request.temperature,
        )

        result["model"] = request.model
        return result
    
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail= {
                "error": "Inference backend returned an error.",
                "backend_status": exc.response.status_code,
            },
        ) 

    except httpx.RequestError:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "Inference backend is unreachable.",
            },
        )

