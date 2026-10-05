# Validação

Executada em 2026-10-02 com Qwen3.8-27B-exl3-SC_3.00bpw_H4_V4 (`-cs 65536 -cq 8 -pcs 1024
-mtp -ndt 3`), RX 7900 XT, Chrome do sistema.

- `node --test tests/server.test.mjs`: 8/8. Descoberta de modelos/contexto, tradução de
  `repeat_penalty`/`repeat_last_n`, campos de raciocínio repassados, rota de controle,
  autenticação, erros, SSE fragmentado, cancelamento, backend offline (502) e rotas desativadas.
- `python ../exl3_server/test_reasoning.py`: 8/8. Separação de `<think>` com qualquer
  fragmentação do stream, bloco aberto pelo template ou pelo modelo, histórico bruto.
- `EXL3_TEST_CHROMIUM=/usr/bin/google-chrome-stable node tests/browser.mjs` (mock): 11/11.
  Stream, Markdown/código, bloco Reasoning, histórico após reload, vários turnos,
  regeneração, edição, parâmetros e `chat_template_kwargs`, exportação/importação ZIP,
  Stop, reload durante stream, troca de modelo, página offline com reconexão, API key,
  nenhuma exceção no navegador.
- Modelo real pela UI (Chrome): primeira mensagem sem `max_tokens` (antes: HTTP 500),
  raciocínio no bloco Reasoning sem `<think>` na tela, t/s exibido, histórico com
  `reasoning_content`, Low → `thinking_budget_tokens: 512`, Off → `enable_thinking: false`,
  Skip reasoning → `/v1/chat/completions/control`, configuração antiga do navegador migrada.
- Modelo real pela API: saída padrão (sem `reasoning_format`) idêntica à anterior;
  `auto` separa raciocínio e resposta; orçamento de 64 tokens encerra o raciocínio;
  `/apply-template` gera um único bloco `<think>` limpo para histórico bruto ou estruturado.
- `npm run check`: 0 erros; `npm run build` concluído via `prepare.sh`.
