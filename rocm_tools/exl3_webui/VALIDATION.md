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

## Imagens e ferramentas (2026-10-03)

Qwen3.8-Flash-Next-exl3-3.05bpw_h5_ng5 (`-gs 18 -mcl 40 -mct 18 -cs 32768 -cq 8,8 -pcs 2048
-mtp -ndt 2 -dds -vision`), RX 7900 XT, Chrome do sistema.

- `node --test tests/server.test.mjs`: 11/11. Inclui `modalities.vision` repassado; campos de
  ferramentas (`tools`, `tool_choice`, `parallel_tool_calls`) com histórico de `tool_calls`; e o
  `/cors-proxy` do MCP (desligado por padrão, só mesma origem, só cabeçalhos com prefixo, POST e
  cabeçalho de sessão repassados, destinos inválidos recusados) e a requisição acima de 64 MiB
  lida até o fim antes do 413 (antes a conexão era cortada e a UI dizia "Unable to connect").
- `python ../exl3_server/test_messages.py` 13/13, `test_tool_calls.py` 13/13,
  `test_reasoning.py` 8/8.
- `tests/browser.mjs` (mock): 15/15. Inclui o laço agêntico (chamada `get_datetime`, pedido de
  permissão, ferramenta do navegador, segundo turno com o resultado), o sandbox JavaScript ligado
  nas configurações (`console.log(6*7)` → 42 volta ao modelo), MCP com um servidor direto (CORS)
  e outro sem CORS pelo `/cors-proxy` (servidores de teste em `tests/mcp-server.mjs`), a migração
  única das configurações salvas (limite de imagem 2 MP gravado e mantido após recarregar) e uma
  foto de 6 MP reduzida a 2 MP antes do envio, e nenhuma chamada a `/tools`.
- Modelo real pela UI: imagem anexada e descrita (círculo vermelho e quadrado azul); "Que dia
  e que horas são agora?" → `get_datetime` → Allow once → resposta com a hora retornada.
- Modelo real pela API: chamada → resultado → resposta; duas chamadas paralelas em stream com
  argumentos tipados pelo schema; `tool_choice` `none` e `required` (400).
- Modelo real pela UI, sandbox e nerdamer ligados: soma dos quadrados de 1 a 1000 por
  `run_javascript` → 333833500; `nerdamer('diff(x^3*sin(x), x)')` → `3*sin(x)*x^2+cos(x)*x^3`.
- Modelo real pela UI com MCP: `soma(1234, 4321)` → 5555 (direto) e `multiplica(12, 34)` → 408
  (pelo `/cors-proxy`); Settings → Tools lista Browser, calc e calc2.

## Ferramentas de servidor (2026-10-03)

Mesmo modelo e comando (`-cs 32768`), auxiliar com `--tools all,exec_shell_command`
e raiz temporária.

- `node --test tests/tools.test.mjs`: 11/11. Lista (`all` sem o shell), globs, confinamento
  à raiz (`..`, caminho absoluto, links para fora em leitura, escrita e grep, `~` = raiz,
  `x-tool-cwd` fora da raiz), `read_file` (intervalos, limite, base64 só por `x-resp-type`),
  `file_glob_search` (pastas de lixo, profundidade, limite, `.gitignore`), `grep_search`,
  `write_file`/`edit_file` (exata, tipográfica, unicidade, sobreposição), shell (saída,
  código de saída, tempo limite matando o grupo de processos, truncamento), 403 sem
  `--tools`, erros HTTP como o llama-server, recusa de outra origem, de host rebatido
  (DNS rebinding) e de POST não JSON, e streaming SSE do shell.
- `node --test tests/server.test.mjs`: 11/11 (`/tools` sem `--tools` responde 403).
- `tests/browser.mjs` (mock): 16/16. Inclui `read_file` e `exec_shell_command` (em
  streaming) pelo laço agêntico, menção `@READ` listando `README.md` e o seletor de
  diretório de trabalho listando `src`; sem `--tools`, toda resposta de `/tools` é 403.
- Modelo real pela UI: "Leia o arquivo notas.txt…" → `file_glob_search` + `read_file` →
  frase correta; "Use o shell… wc -l" → `exec_shell_command` → 3; "Edite notas.txt…" →
  `edit_file` (e `cat -A` para conferir) → arquivo alterado no disco. Sem erros na página.

## 2026-12-01 — correções da revisão (L-041)

- `node --test tests/server.test.mjs tests/tools.test.mjs`: 27/27. Novos: o proxy recusa navegação
  (`Sec-Fetch-Mode: navigate`, destino `document`/`iframe`) e responde com CSP `sandbox`,
  `nosniff` e `attachment`; `write_file`/`edit_file` recusam arquivo com hard link (o de fora fica
  intacto; leitura continua); regex catastrófica no `grep_search` termina no prazo sem travar o
  laço de eventos; o stream do shell termina com `[output truncated]`.
- Contra o `server.mjs`/`tools.mjs` anteriores: proxy, marcador e hard link falham; o teste da
  regex trava até o tempo limite do executor.
- Não rodados nesta data: `tests/browser.mjs` e `tests/real-browser.mjs`.

