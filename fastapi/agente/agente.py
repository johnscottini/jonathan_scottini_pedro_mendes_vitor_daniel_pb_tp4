"""Agente de atendimento ao cliente (TP4/TP5).

Monta um `Agent` do OpenAI Agents SDK com duas ferramentas (`@function_tool`)
que chamam a própria API via `requests`: `classificar_intencao` (POST
/classify) e `buscar_predicao` (GET /predictions/{id}, com input tipado em
Pydantic). A conversa usa `SQLiteSession` para memória persistente em disco
entre execuções do script, e o módulo também demonstra `tool_use_behavior`
(`stop_on_first_tool`) e `tool_choice` forçado.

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

import asyncio
import os
from pathlib import Path

import requests
from agents import (
    Agent,
    ModelSettings,
    OpenAIChatCompletionsModel,
    Runner,
    SQLiteSession,
    function_tool,
    set_tracing_disabled,
)
from openai import AsyncOpenAI
from pydantic import BaseModel, Field

# --- Configuração -----------------------------------------------------------
API_URL = os.getenv("API_URL", "http://localhost:8000")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")

# Banco local da SQLiteSession — persiste entre execuções do script (ao
# contrário de uma sessão em memória, sobrevive ao processo terminar).
SESSION_DB_PATH = Path(__file__).parent / "agente_sessions.db"
SESSION_ID = "demo-atendimento"

# Credenciais de um usuário de teste para o agente autenticar na API.
# Em uso real viriam de variável de ambiente; aqui são as contas de exemplo.
AGENTE_USER = os.getenv("AGENTE_USER", "alice")
AGENTE_PASSWORD = os.getenv("AGENTE_PASSWORD", "alice123")

INSTRUCTIONS = (
    "Você é um agente de atendimento ao cliente. Para toda mensagem do usuário "
    "que expresse uma solicitação ou problema, use a ferramenta "
    "`classificar_intencao` para descobrir a intenção antes de responder. "
    "Quando o cliente perguntar sobre uma predição já feita e informar o id "
    "dela, use `buscar_predicao`. Responda de forma educada e objetiva, em "
    "português, confirmando ao usuário qual foi a intenção identificada ou o "
    "que a predição consultada diz. Não invente informações."
)

# A Groq não recebe o tracing da OpenAI; desligar evita erros de autenticação.
set_tracing_disabled(True)

# Token JWT obtido no login; preenchido por `_autenticar()` antes de rodar.
_token: str | None = None


def _autenticar() -> str:
    """Faz login no `/auth/token` e guarda o JWT para as ferramentas usarem."""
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


class BuscarPredicaoInput(BaseModel):
    """Entrada tipada da ferramenta `buscar_predicao` (modelo Pydantic)."""

    prediction_id: int = Field(
        ..., description="ID da predição a consultar, devolvido por POST /predict."
    )


@function_tool
def buscar_predicao(dados: BuscarPredicaoInput) -> str:
    """Busca uma predição já registrada pelo seu ID, via GET /predictions/{id}.

    Args:
        dados: id da predição a consultar.
    """
    headers = {"Authorization": f"Bearer {_token}"}
    resp = requests.get(
        f"{API_URL}/predictions/{dados.prediction_id}", headers=headers, timeout=10
    )
    if resp.status_code == 404:
        return f"predição {dados.prediction_id} não encontrada (ou não pertence a este usuário)."
    resp.raise_for_status()
    p = resp.json()
    return (
        f'predição {p["id"]}: texto="{p["text"]}", intenção={p["intent"]} '
        f'(confiança={p["confidence"]:.2f}), registrada em {p["created_at"]}'
    )


def construir_agente(model: str = GROQ_MODEL, **kwargs) -> Agent:
    """Monta o agente. `kwargs` repassa `tool_use_behavior`/`model_settings`
    etc. para as demos de comportamento abaixo, sem duplicar a configuração
    base (ferramentas, modelo, instruções)."""
    client = AsyncOpenAI(api_key=os.environ["GROQ_API_KEY"], base_url=GROQ_BASE_URL)
    modelo = OpenAIChatCompletionsModel(model=model, openai_client=client)
    return Agent(
        name="atendente",
        instructions=INSTRUCTIONS,
        tools=[classificar_intencao, buscar_predicao],
        model=modelo,
        **kwargs,
    )


async def conversa_demo() -> None:
    """Demonstra uma conversa de 3 turnos com memória via `SQLiteSession`.

    A sessão é salva em disco (`agente_sessions.db`, `session_id="demo-atendimento"`):
    rodar o script de novo reabre a MESMA conversa — o SDK recupera o
    histórico do banco automaticamente, sem precisar reconstruí-lo manualmente
    turno a turno (como era feito no TP4 com `resultado.to_input_list()`).

    As mensagens do usuário estão em inglês porque o classificador treinado
    (`fastapi/ml/treino.py`) usa só o dataset Bitext, em inglês — em português
    a ferramenta não tem termos reconhecíveis e cai sempre em
    `contact_human_agent`. O agente, por sua vez, responde em português,
    conforme `INSTRUCTIONS`.
    """
    _autenticar()
    agente = construir_agente()
    session = SQLiteSession(SESSION_ID, db_path=str(SESSION_DB_PATH))

    turnos_antes = len(await session.get_items())
    print(f"[session] {turnos_antes} itens já salvos em {SESSION_DB_PATH.name} antes deste run.")

    turnos = [
        "Hi, I need help with my account.",
        "Actually, I want to cancel my order.",
        "And how do I request a refund afterwards?",
        "Can you look up prediction number 1 for me?",
    ]

    for i, mensagem in enumerate(turnos, start=1):
        resultado = await Runner.run(agente, mensagem, session=session)

        print(f"\n--- Turno {i} ---")
        print(f"Usuário: {mensagem}")
        # Evidência de que a ferramenta foi de fato chamada neste turno (ou não).
        for item in resultado.new_items:
            if item.type == "tool_call_item":
                print(f"  [tool_call] {item.tool_name} (call_id={item.call_id})")
            elif item.type == "tool_call_output_item":
                print(f"  [tool_output] {item.output}")
        print(f"Agente:  {resultado.final_output}")

    turnos_depois = len(await session.get_items())
    print(
        f"\n[session] {turnos_depois} itens persistidos em {SESSION_DB_PATH.name} "
        f"(session_id={SESSION_ID!r}) — rodar o script de novo CONTINUA esta "
        "mesma conversa em vez de recomeçá-la."
    )


async def demo_tool_use_behavior() -> None:
    """Compara `tool_use_behavior` padrão (`run_llm_again`) com `stop_on_first_tool`.

    - Padrão (`run_llm_again`): depois de `classificar_intencao` rodar, o
      modelo é chamado de novo para compor uma resposta em linguagem natural a
      partir do resultado da ferramenta.
    - `stop_on_first_tool`: o `final_output` passa a ser o retorno BRUTO da
      ferramenta — o agente encerra o turno assim que a ferramenta roda, sem
      uma segunda chamada ao modelo.
    """
    _autenticar()
    mensagem = "I want to cancel my order."

    agente_padrao = construir_agente()
    resultado_padrao = await Runner.run(agente_padrao, mensagem)

    agente_stop = construir_agente(tool_use_behavior="stop_on_first_tool")
    resultado_stop = await Runner.run(agente_stop, mensagem)

    print("\n=== tool_use_behavior ===")
    print(f"Usuário: {mensagem}")
    print("--- padrão (run_llm_again) ---")
    print(f"final_output: {resultado_padrao.final_output!r}")
    print("--- stop_on_first_tool ---")
    print(f"final_output: {resultado_stop.final_output!r}")


async def _run_com_retry(agente: Agent, mensagem: str, tentativas: int = 3):
    """Reexecuta em caso de `BadRequestError` da Groq ("model did not call a
    tool" com `tool_choice` forçado) — flutuação observada do modelo gratuito
    `openai/gpt-oss-20b`, não um bug do SDK ou do agente."""
    from openai import BadRequestError

    ultimo_erro: Exception | None = None
    for _ in range(tentativas):
        try:
            return await Runner.run(agente, mensagem)
        except BadRequestError as erro:
            ultimo_erro = erro
    raise ultimo_erro


# O modelo padrão (openai/gpt-oss-20b) falha com frequência em obedecer um
# tool_choice forçado via API compatível com OpenAI na Groq (erro 400 "Tool
# choice is required, but model did not call a tool" — limitação observada do
# modelo, não do SDK). O qwen3.8-27b, também gratuito na Groq, respeitou o
# tool_choice forçado em 100% das tentativas de teste (4/4); por isso só esta
# demo usa um modelo diferente — a demo principal e a de tool_use_behavior
# seguem no modelo padrão do projeto.
GROQ_MODEL_TOOL_CHOICE = os.getenv("GROQ_MODEL_TOOL_CHOICE", "qwen/qwen3.8-27b")


async def demo_tool_choice() -> None:
    """Compara `tool_choice` padrão (auto) com `tool_choice` forçado.

    Mensagem de cumprimento simples, sem pedido nenhum — o agente padrão não
    tem motivo para chamar nenhuma ferramenta. Com
    `ModelSettings(tool_choice="classificar_intencao")`, a ferramenta é
    chamada de qualquer forma, mesmo sem necessidade real.
    """
    _autenticar()
    mensagem = "Hi!"

    agente_auto = construir_agente(model=GROQ_MODEL_TOOL_CHOICE)
    resultado_auto = await _run_com_retry(agente_auto, mensagem)

    agente_forcado = construir_agente(
        model=GROQ_MODEL_TOOL_CHOICE,
        model_settings=ModelSettings(tool_choice="classificar_intencao"),
    )
    resultado_forcado = await _run_com_retry(agente_forcado, mensagem)

    def chamou_ferramenta(resultado) -> bool:
        return any(item.type == "tool_call_item" for item in resultado.new_items)

    print("\n=== tool_choice ===")
    print(f"Usuário: {mensagem}")
    print("--- padrão (auto) ---")
    print(f"Chamou ferramenta? {chamou_ferramenta(resultado_auto)}")
    print(f"Agente: {resultado_auto.final_output}")
    print("--- tool_choice='classificar_intencao' (forçado) ---")
    print(f"Chamou ferramenta? {chamou_ferramenta(resultado_forcado)}")
    print(f"Agente: {resultado_forcado.final_output}")


async def main() -> None:
    await conversa_demo()
    await demo_tool_use_behavior()
    await demo_tool_choice()


if __name__ == "__main__":
    asyncio.run(main())
