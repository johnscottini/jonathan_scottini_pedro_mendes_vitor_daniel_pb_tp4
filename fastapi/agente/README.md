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

## Demonstração de conversa (3 turnos)

Cole aqui a saída de `python fastapi/agente/agente.py` (os três turnos, com a
intenção que a ferramenta devolveu em cada um):

```
--- Turno 1 ---
Usuário: ...
Agente:  ...
--- Turno 2 ---
...
--- Turno 3 ---
...
```

## Observações

- O `@function_tool classificar_intencao` faz `POST /classify` com o token JWT
  obtido no login — por isso o agente autentica antes de conversar.
- `set_tracing_disabled(True)`: o tracing padrão do SDK envia dados para a
  OpenAI; como usamos a Groq, ele é desligado.
- O agente decide quando chamar a ferramenta. Para forçar a classificação em
  todo turno (resposta determinística), use
  `tool_use_behavior="stop_on_first_tool"` e
  `ModelSettings(tool_choice="classificar_intencao")`, como na aula de 04/11.
