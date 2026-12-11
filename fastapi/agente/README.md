# Agente de atendimento (TP4, tarefa 4)

Agente do OpenAI Agents SDK que usa o endpoint `POST /classify` da API como
ferramenta (`@function_tool`) para descobrir a intenção da mensagem e responder
ao cliente. O modelo de linguagem é servido pela **Groq** (gratuito).

## Como rodar

```bash
# 1. dependências do agente (separadas das da API)
pip install -r fastapi/agente/requirements.txt

# 2. chave gratuita da Groq (console.groq.com) — NUNCA no código
export GROQ_API_KEY="..."

# 3. a API precisa estar no ar
cd fastapi && uvicorn main:app --reload      # em outro terminal

# 4. rodar a demo de 3 turnos (da raiz do repositório)
python fastapi/agente/agente.py
```

Variáveis de ambiente opcionais: `API_URL` (padrão `http://localhost:8000`),
`GROQ_MODEL` (padrão `openai/gpt-oss-20b`), `AGENTE_USER` / `AGENTE_PASSWORD`
(usuário de teste que o agente usa para autenticar no `/classify`).

## Limitação de idioma do classificador

O classificador servido por `/classify` foi treinado só com o dataset Bitext,
em **inglês** (`fastapi/ml/treino.py`). Mensagens em português não têm termos
reconhecidos pelo `CountVectorizer` e caem quase sempre em `contact_human_agent`,
com confiança baixa (medido: ~0,14, perto do acaso de 1/27 classes) — por isso
as mensagens do **usuário** na demo abaixo estão em inglês. A resposta do
**agente**, por outro lado, continua em português, porque é isso que as
`INSTRUCTIONS` do `Agent` pedem: o cliente escreve na língua que o classificador
entende, o atendimento responde na língua configurada.

## Demonstração de conversa (3 turnos)

Saída de `python fastapi/agente/agente.py` com `Runner.run` (assíncrono, via
`asyncio.run`), modelo `openai/gpt-oss-20b` na Groq, agente autenticado como
usuário de teste e classificação via `POST /classify`. Cada turno imprime a
chamada da ferramenta (`[tool_call]`) e sua saída (`[tool_output]`) antes da
resposta final do agente, como evidência de que o `/classify` foi de fato
usado para decidir a resposta:

```
--- Turno 1 ---
Usuário: Hi, I need help with my account.
  [tool_call] classificar_intencao (call_id=fc_cb34dd57-2082-4f62-9857-c2cfe1a3d12d)
  [tool_output] intenção=switch_account (confiança=0.34)
Agente:  Entendi, a sua intenção parece ser **alterar ou recuperar a senha da conta** (intenção "switch_account"). Em que posso ajudar especificamente?

--- Turno 2 ---
Usuário: Actually, I want to cancel my order.
  [tool_call] classificar_intencao (call_id=fc_4864d020-d564-4b1b-a1e4-ad741ae0f27e)
  [tool_output] intenção=cancel_order (confiança=0.99)
Agente:  Entendi, a sua intenção é **cancelar um pedido** (intenção "cancel_order"). Como posso proceder com o cancelamento?

--- Turno 3 ---
Usuário: And how do I request a refund afterwards?
  [tool_call] classificar_intencao (call_id=fc_2143060c-2d0c-437e-a0fe-c1d84e81ce31)
  [tool_output] intenção=get_refund (confiança=0.94)
Agente:  Entendi, você deseja **solicitar um reembolso** (intenção "get_refund"). Como posso ajudá-lo com isso?
```

Os três turnos mostram a ferramenta sendo chamada (`[tool_call]`) e seu retorno
(`[tool_output]`) antes da resposta do agente, com intenções diferentes em cada
turno — nenhuma caiu em `contact_human_agent` como acontecia com as frases em
português. O turno 1 teve confiança mais baixa (0,34) porque "Hi, I need help
with my account" é uma frase mais genérica no dataset de treino; os turnos 2 e
3, com frases mais próximas das classes-alvo, tiveram confiança alta (0,99 e
0,94).

## Observações

- O `@function_tool classificar_intencao` faz `POST /classify` com o token JWT
  obtido no login — por isso o agente autentica antes de conversar.
- `set_tracing_disabled(True)`: o tracing padrão do SDK envia dados para a
  OpenAI; como usamos a Groq, ele é desligado.
- O agente decide quando chamar a ferramenta. Para forçar a classificação em
  todo turno (resposta determinística), use
  `tool_use_behavior="stop_on_first_tool"` e
  `ModelSettings(tool_choice="classificar_intencao")`, como na aula de 04/11.
