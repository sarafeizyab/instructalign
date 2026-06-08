"""Pydantic schemas for the InstructAlign inference API.

These models define the public contract for `/generate`, `/model-info`, and
`/health`. Keeping them separate from the server makes validation testable
before any model backend is loaded.
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, computed_field, field_validator, model_validator


class EngineName(StrEnum):
    """Supported inference backend labels."""

    MOCK = "mock"
    TRANSFORMERS = "transformers"
    VLLM = "vllm"
    LLAMA_CPP = "llama_cpp"


class QuantizationName(StrEnum):
    """Supported deployment quantization labels."""

    NONE = "none"
    BITSANDBYTES_4BIT = "bitsandbytes-4bit"
    GGUF_Q4_K_M = "gguf-q4_k_m"
    GPTQ = "gptq"
    AWQ = "awq"


class HealthStatus(StrEnum):
    """Machine-readable health states."""

    OK = "ok"
    DEGRADED = "degraded"
    STARTING = "starting"
    ERROR = "error"


class TokenUsage(BaseModel):
    """Token accounting for one generation request."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def infer_total_tokens(self) -> "TokenUsage":
        """Fill `total_tokens` when only prompt/completion counts are known."""

        if self.total_tokens == 0 and (self.prompt_tokens or self.completion_tokens):
            object.__setattr__(self, "total_tokens", self.prompt_tokens + self.completion_tokens)
        return self


class GenerationRequest(BaseModel):
    """Request body for `POST /generate`."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    instruction: str = Field(
        default="Answer the science question using the provided context when available.",
        min_length=1,
        max_length=2_000,
    )
    input: str = Field(..., min_length=1, max_length=8_000)
    context: str | None = Field(default=None, max_length=8_000)
    max_new_tokens: int = Field(default=128, ge=1, le=1_024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float = Field(default=0.9, gt=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.05, ge=0.1, le=3.0)
    do_sample: bool = False
    stop: list[str] = Field(default_factory=list, max_length=8)
    return_metadata: bool = True

    @field_validator("stop")
    @classmethod
    def validate_stop_sequences(cls, stop_sequences: list[str]) -> list[str]:
        """Reject empty or excessively long stop sequences."""

        cleaned_sequences = [sequence.strip() for sequence in stop_sequences]
        if any(not sequence for sequence in cleaned_sequences):
            raise ValueError("stop sequences cannot be empty")
        if any(len(sequence) > 80 for sequence in cleaned_sequences):
            raise ValueError("stop sequences must be at most 80 characters")
        return cleaned_sequences

    @model_validator(mode="after")
    def validate_sampling_settings(self) -> "GenerationRequest":
        """Keep deterministic generation from carrying misleading sampling params."""

        if not self.do_sample and self.temperature not in {0.0, 1.0}:
            raise ValueError("temperature should be 0.0 or 1.0 when do_sample=false")
        return self

    @computed_field
    @property
    def prompt(self) -> str:
        """Render the request into the Alpaca-style prompt used by training."""

        sections = [f"### Instruction:\n{self.instruction}"]
        if self.context:
            sections.append(f"### Input:\nContext:\n{self.context}\n\nQuestion:\n{self.input}")
        else:
            sections.append(f"### Input:\nQuestion:\n{self.input}")
        sections.append("### Response:\n")
        return "\n\n".join(sections)


class GenerationResponse(BaseModel):
    """Response body for `POST /generate`."""

    model_config = ConfigDict(extra="forbid")

    request_id: str = Field(default_factory=lambda: str(uuid4()))
    model_name: str
    output: str
    latency_ms: float = Field(ge=0.0)
    usage: TokenUsage = Field(default_factory=TokenUsage)
    finish_reason: Literal["stop", "length", "error"] = "stop"
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class BatchGenerationRequest(BaseModel):
    """Optional batch request body for future demo/eval endpoints."""

    model_config = ConfigDict(extra="forbid")

    requests: list[GenerationRequest] = Field(..., min_length=1, max_length=16)


class BatchGenerationResponse(BaseModel):
    """Optional batch response body for future demo/eval endpoints."""

    model_config = ConfigDict(extra="forbid")

    responses: list[GenerationResponse]


class ModelInfoResponse(BaseModel):
    """Response body for `GET /model-info`."""

    model_config = ConfigDict(extra="forbid")

    model_name: str
    base_model_name_or_path: str
    adapter_path: str | None = None
    engine: EngineName
    quantization: QuantizationName = QuantizationName.NONE
    max_context_length: int = Field(default=4_096, ge=1)
    device: str = "unknown"
    dtype: str | None = None
    revision: str | None = None
    supports_streaming: bool = False
    loaded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class HealthResponse(BaseModel):
    """Response body for `GET /health`."""

    model_config = ConfigDict(extra="forbid")

    status: HealthStatus
    service: str = "instructalign-api"
    model_loaded: bool
    uptime_seconds: float = Field(ge=0.0)
    checked_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    details: dict[str, Any] = Field(default_factory=dict)


class ErrorResponse(BaseModel):
    """Structured error response for API exception handlers."""

    model_config = ConfigDict(extra="forbid")

    error: str
    request_id: str = Field(default_factory=lambda: str(uuid4()))
    detail: str | None = None
    status_code: int = Field(ge=100, le=599)


class StreamEvent(BaseModel):
    """Server-sent event payload for future streaming generation."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    event: Literal["token", "done", "error"]
    text: str = ""
    finish_reason: Literal["stop", "length", "error"] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
