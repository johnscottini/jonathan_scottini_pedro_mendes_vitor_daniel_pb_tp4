"""Endpoint `POST /classify` — classificador de intenção real (TP4).

Diferente do `POST /predict` (saída simulada, herdado do TP3), esta rota roda o
modelo de ML treinado (`ml/classificador.py`) e devolve a intenção prevista com
a probabilidade. Protegida por JWT, como as demais rotas de negócio.
"""

from fastapi import APIRouter, Depends, status

from ml.classificador import classificar
from models.classify import ClassifyRequest, ClassifyResponse
from models.errors import ErrorResponse
from models.tables import User
from security.jwt import get_current_user

router = APIRouter(tags=["classify"])


@router.post(
    "/classify",
    response_model=ClassifyResponse,
    status_code=status.HTTP_200_OK,
    summary="Classifica a intenção de uma mensagem (modelo treinado)",
    description=(
        "Recebe o texto de uma mensagem de atendimento e devolve a intenção prevista "
        "pelo classificador treinado (CountVectorizer + Regressão Logística) com a probabilidade "
        "da classe.\n\n"
        "**Corpo:** `{\"text\": \"...\"}`, texto não vazio de até 4000 caracteres. "
        "Qualquer outro campo devolve 422.\n\n"
        "**Autenticação:** exige `Authorization: Bearer <token>` (no Swagger, use **Authorize**)."
    ),
    responses={
        401: {"model": ErrorResponse, "description": "Token ausente, inválido, expirado ou de usuário não autorizado"},
        422: {"model": ErrorResponse, "description": "Corpo da requisição inválido"},
    },
)
def classify(
    payload: ClassifyRequest,
    current_user: User = Depends(get_current_user),
) -> ClassifyResponse:
    intent, confidence = classificar(payload.text)
    return ClassifyResponse(intent=intent, confidence=confidence)
