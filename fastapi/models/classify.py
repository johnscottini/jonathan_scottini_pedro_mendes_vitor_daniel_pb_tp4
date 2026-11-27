"""Schemas do endpoint `POST /classify` (TP4).

Entrada herda de `StrictModel` (`extra="forbid"`): campo desconhecido → 422.
"""

from pydantic import BaseModel, Field

from models.base import StrictModel


class ClassifyRequest(StrictModel):
    text: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Mensagem do cliente a classificar (até 4000 caracteres)",
        examples=["I want to cancel my order"],
    )


class ClassifyResponse(BaseModel):
    intent: str = Field(..., description="Intenção prevista pelo modelo", examples=["cancel_order"])
    confidence: float = Field(
        ..., ge=0, le=1, description="Probabilidade da classe prevista (0 a 1)", examples=[0.98]
    )
