"""Agente de atendimento ao cliente (TP4, tarefa 4).

Monta um `Agent` do OpenAI Agents SDK cuja única ferramenta
(`@function_tool`) chama o endpoint `POST /classify` da própria API para
descobrir a intenção da mensagem do usuário, e conversa com o cliente a partir
disso. O ciclo é executado com `Runner`.

O modelo de linguagem é servido pela **Groq** (plataforma gratuita e compatível
com a biblioteca da OpenAI, como visto na aula de 04/11), para não precisar de
créditos pagos da OpenAI.

Pré-requisitos para rodar (ver `requirements.txt` desta pasta):
    pip install openai-agents requests
    export GROQ_API_KEY="..."        # chave gratuita de console.groq.com
    # e a API no ar:  cd fastapi && uvicorn main:app --reload

Depois, da raiz do repositório:
    python fastapi/agente/agente.py

A chave fica SEMPRE em variável de ambiente, nunca no código (mesma regra do
`SECRET_KEY` da API).
"""

from __future__ import annotations

import os

import requests
from agents import (
    Agent,
    OpenAIChatCompletionsModel,
    Runner,
    function_tool,
    set_tracing_disabled,
)
from openai import AsyncOpenAI

# --- Configuração -----------------------------------------------------------
API_URL = os.getenv("API_URL", "http://localhost:8000")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# Credenciais de um usuário de teste para o agente autenticar no /classify.
# Em uso real viriam de variável de ambiente; aqui são as contas de exemplo.
AGENTE_USER = os.getenv("AGENTE_USER", "alice")
AGENTE_PASSWORD = os.getenv("AGENTE_PASSWORD", "alice123")

INSTRUCTIONS = (
    "Você é um agente de atendimento ao cliente. Para toda mensagem do usuário "
    "que expresse uma solicitação ou problema, use a ferramenta "
    "`classificar_intencao` para descobrir a intenção antes de responder. "
    "Responda de forma educada e objetiva, em português, confirmando ao usuário "
    "qual foi a intenção identificada. Não invente informações."
)

# A Groq não recebe o tracing da OpenAI; desligar evita erros de autenticação.
set_tracing_disabled(True)

# Token JWT obtido no login; preenchido por `_autenticar()` antes de rodar.
_token: str | None = None


def _autenticar() -> str:
    """Faz login no `/auth/token` e guarda o JWT para a ferramenta usar."""
    global _token
    resp = requests.post(
        f"{API_URL}/auth/token",
        data={"username": AGENTE_USER, "password": AGENTE_PASSWORD},
        timeout=5,
    )
    resp.raise_for_status()
    _token = resp.json()["access_token"]
    return _token


@function_tool
def classificar_intencao(texto: str) -> str:
    """Classifica a intenção de uma mensagem de atendimento ao cliente.

    Args:
        texto: a mensagem do cliente, em linguagem natural.
    """
    headers = {"Authorization": f"Bearer {_token}"}
    resp = requests.post(
        f"{API_URL}/classify", json={"text": texto}, headers=headers, timeout=10
    )
    resp.raise_for_status()
    dados = resp.json()
    return f"intenção={dados['intent']} (confiança={dados['confidence']:.2f})"


def construir_agente() -> Agent:
    client = AsyncOpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=GROQ_BASE_URL)
    model = OpenAIChatCompletionsModel(model=GROQ_MODEL, openai_client=client)
    return Agent(
        name="atendente",
        instructions=INSTRUCTIONS,
        tools=[classificar_intencao],
        model=model,
    )


def conversa_demo() -> None:
    """Demonstra uma conversa de 3 turnos, mantendo o histórico entre eles."""
    _autenticar()
    agente = construir_agente()

    turnos = [
        "Olá, preciso de ajuda com a minha conta.",
        "Na verdade, quero cancelar o meu pedido.",
        "E como faço para pedir o reembolso depois?",
    ]

    historico: list = []
    for i, mensagem in enumerate(turnos, start=1):
        historico = historico + [{"role": "user", "content": mensagem}]
        resultado = Runner.run_sync(agente, historico)
        print(f"\n--- Turno {i} ---")
        print(f"Usuário: {mensagem}")
        print(f"Agente:  {resultado.final_output}")
        # Carrega todo o histórico (inclusive as chamadas de ferramenta) para o próximo turno.
        historico = resultado.to_input_list()


if __name__ == "__main__":
    conversa_demo()
