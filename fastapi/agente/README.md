# Agente de atendimento (TP4 + TP5)

Agente do OpenAI Agents SDK com duas ferramentas (`@function_tool`) que chamam
a própria API via `requests`: `classificar_intencao` (`POST /classify`) e
`buscar_predicao` (`GET /predictions/{id}`, com input tipado em Pydantic). A
conversa usa `SQLiteSession` para memória persistente em disco entre
execuções do script. O modelo de linguagem é servido pela **Groq** (gratuito).

## Como rodar

```bash
# 1. dependências do agente (separadas das da API)
pip install -r fastapi/agente/requirements.txt

# 2. chave gratuita da Groq (console.groq.com) — NUNCA no código
export GROQ_API_KEY="..."

# 3. a API precisa estar no ar
cd fastapi && uvicorn main:app --reload      # em outro terminal

# 4. rodar a demo (da raiz do repositório)
python fastapi/agente/agente.py
```

Variáveis de ambiente opcionais: `API_URL` (padrão `http://localhost:8000`),
`GROQ_MODEL` (padrão `openai/gpt-oss-20b`), `GROQ_MODEL_TOOL_CHOICE` (padrão
`qwen/qwen3.8-27b`, usado só na demo de `tool_choice` forçado — ver
"Limitações observadas" abaixo), `AGENTE_USER` / `AGENTE_PASSWORD` (usuário de
teste que o agente usa para autenticar).

## Limitação de idioma do classificador

O classificador servido por `/classify` foi treinado só com o dataset Bitext,
em **inglês** (`fastapi/ml/treino.py`). Mensagens em português não têm termos
reconhecidos pelo `CountVectorizer` e caem quase sempre em `contact_human_agent`,
com confiança baixa (medido: ~0,14, perto do acaso de 1/27 classes) — por isso
as mensagens do **usuário** na demo abaixo estão em inglês. A resposta do
**agente**, por outro lado, continua em português, porque é isso que as
`INSTRUCTIONS` do `Agent` pedem: o cliente escreve na língua que o classificador
entende, o atendimento responde na língua configurada.

## Demonstração de conversa com memória persistente (`SQLiteSession`)

Saída real de `python fastapi/agente/agente.py`, modelo `openai/gpt-oss-20b`
na Groq, agente autenticado como usuário de teste. A conversa usa
`SQLiteSession("demo-atendimento", db_path="agente_sessions.db")` passada a
`Runner.run(..., session=session)` — o SDK lê/grava o histórico nesse banco
sozinho, sem precisar reconstruí-lo manualmente turno a turno (diferente do
TP4, que usava `historico = resultado.to_input_list()`). Cada turno imprime a
chamada da ferramenta (`[tool_call]`) e sua saída (`[tool_output]`) antes da
resposta final do agente, como evidência de que as ferramentas foram de fato
usadas:

```
[session] 0 itens já salvos em agente_sessions.db antes deste run.

--- Turno 1 ---
Usuário: Hi, I need help with my account.
  [tool_call] classificar_intencao (call_id=fc_97e9ff0c-b6a8-437c-8234-096c64466316)
  [tool_output] intenção=switch_account (confiança=0.34)
Agente:  **Intenção identificada:** switch_account (confiança 0,34)

Parece que você deseja trocar ou ajustar algo na sua conta. Posso ajudar com isso! Por favor, me diga mais detalhes sobre o que precisa fazer.

--- Turno 2 ---
Usuário: Actually, I want to cancel my order.
  [tool_call] classificar_intencao (call_id=fc_b16563bd-e58a-45d0-a5fe-92f504e42948)
  [tool_output] intenção=cancel_order (confiança=0.99)
Agente:  **Intenção identificada:** cancel_order (confiança 0,99)

Entendi que você quer cancelar seu pedido. Em que posso ajudar?

--- Turno 3 ---
Usuário: And how do I request a refund afterwards?
  [tool_call] classificar_intencao (call_id=fc_2b2b99b4-b5ee-4131-9341-973e20f8c273)
  [tool_output] intenção=get_refund (confiança=0.94)
Agente:  **Intenção identificada:** get_refund (confiança 0,94)

Você deseja saber como solicitar um reembolso após o cancelamento. Posso te orientar sobre o procedimento!

--- Turno 4 ---
Usuário: Can you look up prediction number 1 for me?
  [tool_call] buscar_predicao (call_id=fc_2e4bee19-faf5-4aa3-82b6-405ea4f37654)
  [tool_output] predição 1: texto="I was charged twice for my last order, please check my bill.", intenção=billing_inquiry (confiança=0.50), registrada em 2026-10-26T21:28:40.383669
Agente:  **Predição consultada:**
- **Texto:** "I was charged twice for my last order, please check my bill."
- **Intenção identificada:** billing_inquiry (confiança 0,50)
- **Data de registro:** 2026-10-26T21:28:40.383669

Se precisar de mais alguma coisa, estou à disposição!

[session] 20 itens persistidos em agente_sessions.db (session_id='demo-atendimento') — rodar o script de novo CONTINUA esta mesma conversa em vez de recomeçá-la.
```

O turno 4 exercita a ferramenta nova, `buscar_predicao`, com o input tipado
`BuscarPredicaoInput(prediction_id: int)` (modelo Pydantic): o agente extraiu o
id "1" da mensagem em linguagem natural, chamou `GET /predictions/1` e usou o
retorno (texto, intenção e data originais) para responder.

**Persistência confirmada entre execuções:** rodando de novo um script
separado, sem limpar o banco, com uma pergunta nova sobre o que já foi
conversado:

```
[session] 20 itens já salvos ANTES deste novo run (persistência entre execuções).
Usuário: Do you remember what my previous request was about?
Agente: **Intenção identificada:** get_refund (confiança 0,51)

Se precisar de mais detalhes sobre sua solicitação anterior, basta me avisar!
```

O banco (`agente_sessions.db`, SQLite) continha os 20 itens da conversa
anterior antes mesmo deste novo processo rodar — prova de que a memória é
persistida em disco pela `SQLiteSession`, não apenas em memória do processo.

## `tool_use_behavior`: `run_llm_again` (padrão) vs. `stop_on_first_tool`

Mesma mensagem ("I want to cancel my order."), dois agentes idênticos exceto
no `tool_use_behavior`:

```
--- padrão (run_llm_again) ---
final_output: '**Intenção identificada:** Cancelamento de pedido (confidence: 0.99).\nComo podemos prosseguir com a cancelação?'
--- stop_on_first_tool ---
final_output: 'intenção=cancel_order (confiança=0.99)'
```

Com o comportamento **padrão**, depois que `classificar_intencao` roda, o
SDK chama o modelo DE NOVO para compor uma resposta em linguagem natural a
partir do resultado da ferramenta. Com `tool_use_behavior="stop_on_first_tool"`,
o `final_output` passa a ser o retorno BRUTO da ferramenta — o agente encerra
o turno assim que ela executa, sem uma segunda chamada ao modelo (mais rápido
e determinístico, mas sem a resposta "humanizada").

## `tool_choice`: automático (padrão) vs. forçado

Mensagem de cumprimento simples ("Hi!"), sem pedido nenhum:

```
--- padrão (auto) ---
Chamou ferramenta? False
Agente: Olá! Como posso ajudar você hoje?
--- tool_choice='classificar_intencao' (forçado) ---
Chamou ferramenta? True
Agente: Olá! 😊

Classifiquei sua mensagem com a intenção "place_order" (fazer pedido), mas com uma confiança bem baixa (0,13). Isso faz sentido, pois "Hi!" é apenas um cumprimento e ainda não traz detalhes sobre o que você precisa.

Como posso ajudar você hoje? Sinta-se à vontade para descrever sua solicitação, dúvida ou problema.
```

Com `tool_choice` **padrão** (auto), o modelo decide por conta própria não
chamar nenhuma ferramenta para um simples "Hi!". Com
`ModelSettings(tool_choice="classificar_intencao")`, a ferramenta é chamada
de qualquer forma, mesmo sem necessidade real — o modelo é obrigado a
classificar até um cumprimento vazio de conteúdo.

### Limitações observadas (modelo gratuito da Groq)

O modelo padrão do projeto (`openai/gpt-oss-20b`) falhou de forma consistente
em obedecer um `tool_choice` forçado através da API compatível com OpenAI da
Groq, retornando `400 - Tool choice is required, but model did not call a
tool` (falha do modelo em honrar a própria restrição que lhe foi passada, não
um erro do SDK). Testado também o `openai/gpt-oss-120b` (falhou na 1ª
tentativa, funcionou na 2ª — instável) e o `qwen/qwen3.8-27b`, que respeitou o
`tool_choice` forçado em 100% das tentativas de teste (4/4). Por isso **só a
demo de `tool_choice`** usa `qwen/qwen3.8-27b` (`GROQ_MODEL_TOOL_CHOICE`); a
demo principal e a de `tool_use_behavior` seguem no modelo padrão do projeto.

## Observações

- `classificar_intencao` e `buscar_predicao` fazem a chamada HTTP com o token
  JWT obtido no login — por isso o agente autentica antes de conversar.
- `set_tracing_disabled(True)`: o tracing padrão do SDK envia dados para a
  OpenAI; como usamos a Groq, ele é desligado.
- `agente_sessions.db` (SQLite da sessão) não é versionado (`*.db` no
  `.gitignore`) — é estado local de execução, não entrega.
