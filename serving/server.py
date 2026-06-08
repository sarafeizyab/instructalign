"""FastAPI inference server for InstructAlign.

The default `mock` backend makes the API runnable on any machine. The
`transformers` backend is wired for later GPU deployment with the trained LoRA
adapter.
"""

from __future__ import annotations

import argparse
import os
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from serving.schemas import (
    EngineName,
    ErrorResponse,
    GenerationRequest,
    GenerationResponse,
    HealthResponse,
    HealthStatus,
    ModelInfoResponse,
    QuantizationName,
    TokenUsage,
)


SERVICE_NAME = "instructalign-api"
START_TIME = time.perf_counter()


@dataclass(frozen=True)
class ServerConfig:
    """Configuration for the inference server."""

    engine: EngineName = EngineName.MOCK
    model_name: str = "InstructAlign Mock"
    base_model_name_or_path: str = "mistralai/Mistral-7B-Instruct-v0.3"
    adapter_path: Path | None = None
    quantization: QuantizationName = QuantizationName.NONE
    max_context_length: int = 4_096
    device: str = "cpu"
    dtype: str | None = None
    revision: str | None = None
    trust_remote_code: bool = False
    load_in_4bit: bool = True


class InferenceBackend(Protocol):
    """Common backend interface for mock and real model engines."""

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate a response for one request."""

    def model_info(self) -> ModelInfoResponse:
        """Return model/backend metadata."""

    def health(self) -> HealthResponse:
        """Return backend health."""


class MockBackend:
    """Small deterministic backend for local API testing."""

    def __init__(self, config: ServerConfig) -> None:
        self.config = config
        self.loaded_at = time.perf_counter()

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate a deterministic answer without loading a model."""

        start_time = time.perf_counter()
        output = mock_answer(request.input)
        usage = TokenUsage(
            prompt_tokens=count_tokens(request.prompt),
            completion_tokens=count_tokens(output),
        )
        return GenerationResponse(
            request_id=str(uuid4()),
            model_name=self.config.model_name,
            output=output,
            latency_ms=round((time.perf_counter() - start_time) * 1000, 3),
            usage=usage,
            finish_reason="stop",
            metadata={"engine": self.config.engine.value} if request.return_metadata else {},
        )

    def model_info(self) -> ModelInfoResponse:
        """Return mock model info."""

        return ModelInfoResponse(
            model_name=self.config.model_name,
            base_model_name_or_path=self.config.base_model_name_or_path,
            adapter_path=str(self.config.adapter_path) if self.config.adapter_path else None,
            engine=self.config.engine,
            quantization=self.config.quantization,
            max_context_length=self.config.max_context_length,
            device=self.config.device,
            dtype=self.config.dtype,
            revision=self.config.revision,
            supports_streaming=False,
        )

    def health(self) -> HealthResponse:
        """Return healthy mock status."""

        return HealthResponse(
            status=HealthStatus.OK,
            service=SERVICE_NAME,
            model_loaded=True,
            uptime_seconds=uptime_seconds(),
            details={"engine": self.config.engine.value},
        )


class TransformersBackend:
    """Transformers + optional PEFT adapter backend for GPU serving."""

    def __init__(self, config: ServerConfig) -> None:
        try:
            import torch
            from peft import PeftModel
            from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        except ImportError as error:
            raise RuntimeError(
                "Transformers serving requires optional dependencies. Install with "
                "`pip install -r requirements-train.txt -r requirements-serving.txt` "
                "inside a Python 3.11 environment."
            ) from error

        self.config = config
        self.torch = torch
        tokenizer = AutoTokenizer.from_pretrained(
            config.base_model_name_or_path,
            trust_remote_code=config.trust_remote_code,
            revision=config.revision,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"
        self.tokenizer = tokenizer

        model_kwargs: dict[str, Any] = {
            "trust_remote_code": config.trust_remote_code,
            "device_map": "auto",
            "revision": config.revision,
        }
        if config.load_in_4bit:
            model_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )

        base_model = AutoModelForCausalLM.from_pretrained(config.base_model_name_or_path, **model_kwargs)
        if config.adapter_path is not None:
            if not Path(config.adapter_path).exists():
                raise FileNotFoundError(f"Adapter path does not exist: {config.adapter_path}")
            self.model = PeftModel.from_pretrained(base_model, str(config.adapter_path))
        else:
            self.model = base_model
        self.model.eval()

    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Generate a response using Transformers."""

        start_time = time.perf_counter()
        input_device = next(self.model.parameters()).device
        encoded_prompt = self.tokenizer(request.prompt, return_tensors="pt").to(input_device)
        generation_kwargs: dict[str, Any] = {
            "max_new_tokens": request.max_new_tokens,
            "do_sample": request.do_sample,
            "repetition_penalty": request.repetition_penalty,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if request.do_sample:
            generation_kwargs["temperature"] = request.temperature
            generation_kwargs["top_p"] = request.top_p

        with self.torch.inference_mode():
            generated_ids = self.model.generate(**encoded_prompt, **generation_kwargs)

        completion_ids = generated_ids[0, encoded_prompt["input_ids"].shape[-1] :]
        output = self.tokenizer.decode(completion_ids, skip_special_tokens=True).strip()
        usage = TokenUsage(
            prompt_tokens=int(encoded_prompt["input_ids"].shape[-1]),
            completion_tokens=int(completion_ids.shape[-1]),
        )
        return GenerationResponse(
            request_id=str(uuid4()),
            model_name=self.config.model_name,
            output=output,
            latency_ms=round((time.perf_counter() - start_time) * 1000, 3),
            usage=usage,
            finish_reason="length" if usage.completion_tokens >= request.max_new_tokens else "stop",
            metadata={"engine": self.config.engine.value} if request.return_metadata else {},
        )

    def model_info(self) -> ModelInfoResponse:
        """Return loaded model info."""

        return ModelInfoResponse(
            model_name=self.config.model_name,
            base_model_name_or_path=self.config.base_model_name_or_path,
            adapter_path=str(self.config.adapter_path) if self.config.adapter_path else None,
            engine=self.config.engine,
            quantization=self.config.quantization,
            max_context_length=self.config.max_context_length,
            device=str(next(self.model.parameters()).device),
            dtype=self.config.dtype,
            revision=self.config.revision,
            supports_streaming=False,
        )

    def health(self) -> HealthResponse:
        """Return model health."""

        return HealthResponse(
            status=HealthStatus.OK,
            service=SERVICE_NAME,
            model_loaded=True,
            uptime_seconds=uptime_seconds(),
            details={"engine": self.config.engine.value},
        )


def create_app(config: ServerConfig | None = None) -> FastAPI:
    """Create the FastAPI app and load the configured backend."""

    server_config = config or config_from_env()
    backend_holder: dict[str, InferenceBackend] = {}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        backend_holder["backend"] = create_backend(server_config)
        yield
        backend_holder.clear()

    app = FastAPI(
        title="InstructAlign API",
        version="0.1.0",
        description="Instruction-tuned scientific QA generation API.",
        lifespan=lifespan,
    )

    @app.exception_handler(Exception)
    async def generic_exception_handler(request: Request, exc: Exception):
        request_id = request.headers.get("x-request-id", str(uuid4()))
        status_code = 500
        if isinstance(exc, HTTPException):
            status_code = exc.status_code
        payload = ErrorResponse(
            error=exc.__class__.__name__,
            request_id=request_id,
            detail=str(exc),
            status_code=status_code,
        )
        return JSONResponse(status_code=status_code, content=payload.model_dump(mode="json"))

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return get_backend(backend_holder).health()

    @app.get("/")
    async def root() -> dict[str, Any]:
        return {
            "service": SERVICE_NAME,
            "status": "ok",
            "docs": "/docs",
            "health": "/health",
            "model_info": "/model-info",
            "generate": "/generate",
        }

    @app.get("/model-info", response_model=ModelInfoResponse)
    async def model_info() -> ModelInfoResponse:
        return get_backend(backend_holder).model_info()

    @app.post("/generate", response_model=GenerationResponse)
    async def generate(request: GenerationRequest) -> GenerationResponse:
        return get_backend(backend_holder).generate(request)

    return app


def create_backend(config: ServerConfig) -> InferenceBackend:
    """Create the configured inference backend."""

    if config.engine == EngineName.MOCK:
        return MockBackend(config)
    if config.engine == EngineName.TRANSFORMERS:
        return TransformersBackend(config)
    raise ValueError(f"Engine {config.engine.value!r} is not implemented in this server yet")


def get_backend(backend_holder: dict[str, InferenceBackend]) -> InferenceBackend:
    """Return the loaded backend or a clear startup error."""

    if "backend" not in backend_holder:
        raise RuntimeError("Inference backend is not loaded yet")
    return backend_holder["backend"]


def config_from_env() -> ServerConfig:
    """Build server config from environment variables."""

    engine = EngineName(os.getenv("INSTRUCTALIGN_ENGINE", EngineName.MOCK.value))
    adapter_path_value = os.getenv("INSTRUCTALIGN_ADAPTER_PATH")
    quantization = (
        QuantizationName.BITSANDBYTES_4BIT
        if engine == EngineName.TRANSFORMERS
        else QuantizationName.NONE
    )
    return ServerConfig(
        engine=engine,
        model_name=os.getenv("INSTRUCTALIGN_MODEL_NAME", "InstructAlign Mock"),
        base_model_name_or_path=os.getenv(
            "INSTRUCTALIGN_BASE_MODEL",
            "mistralai/Mistral-7B-Instruct-v0.3",
        ),
        adapter_path=Path(adapter_path_value) if adapter_path_value else None,
        quantization=quantization,
        device=os.getenv("INSTRUCTALIGN_DEVICE", "cpu"),
        dtype=os.getenv("INSTRUCTALIGN_DTYPE"),
        revision=os.getenv("INSTRUCTALIGN_REVISION"),
        trust_remote_code=os.getenv("INSTRUCTALIGN_TRUST_REMOTE_CODE", "false").lower() == "true",
        load_in_4bit=os.getenv("INSTRUCTALIGN_LOAD_IN_4BIT", "true").lower() == "true",
    )


def mock_answer(question: str) -> str:
    """Return a tiny deterministic response for local API demos."""

    normalized_question = question.lower()
    if "photosynthesis" in normalized_question or "plants make food" in normalized_question:
        return "Photosynthesis"
    if "gravity" in normalized_question:
        return "Gravity"
    if "clone" in normalized_question:
        return "Clone"
    return "This is a mock InstructAlign response. Configure a real backend for model inference."


def count_tokens(text: str) -> int:
    """Approximate token count for mock responses."""

    return len(text.split())


def uptime_seconds() -> float:
    """Return process uptime in seconds."""

    return round(time.perf_counter() - START_TIME, 3)


def build_arg_parser() -> argparse.ArgumentParser:
    """Create CLI for running uvicorn."""

    parser = argparse.ArgumentParser(description="Serve the InstructAlign FastAPI app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the API server with uvicorn."""

    args = build_arg_parser().parse_args(argv)
    try:
        import uvicorn
    except ImportError as error:
        raise RuntimeError(
            "Serving requires uvicorn. Install with `pip install -r requirements-serving.txt`."
        ) from error

    uvicorn.run(
        "serving.server:create_app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        factory=True,
    )
    return 0


app = create_app()


if __name__ == "__main__":
    raise SystemExit(main())
