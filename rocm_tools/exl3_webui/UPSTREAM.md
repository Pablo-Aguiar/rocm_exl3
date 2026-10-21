# Origem

Interface: https://github.com/ggml-org/llama.cpp/tree/6a1a922d269908a29cbd4b49c27e6a8e7fd10fae/tools/ui

Revisão fixa: `6a1a922d269908a29cbd4b49c27e6a8e7fd10fae`.
Checkout de origem: um clone local do llama.cpp, usado somente para leitura (`prepare.sh` aceita o caminho
como argumento ou em `LLAMA_CPP_DIR`).
Licença MIT original: `LICENSE.llama.cpp`. Dependências mantêm suas próprias licenças.

`prepare.sh` extrai exclusivamente essa revisão via `git archive`, instala o
`package-lock.json` original com `npm ci`, aplica `adapt.mjs`, verifica os tipos e
compila a aplicação Svelte. Adaptações usam âncoras verificadas e AST TypeScript;
uma revisão incompatível deve falhar, não produzir silenciosamente outra UI.
Fontes, dependências e compilação ficam em `.cache/`, ignorado pelo Git.

Adaptações: sem pré-preenchimento automático,
geração automática de títulos, retomada/replay de streams ou service worker.
Permanecem os componentes de chat, Markdown/código, IndexedDB, edição, regeneração,
pesquisa e importação/exportação upstream, e o raciocínio upstream: bloco
Reasoning, menu de esforço (no menu "+", pois o upstream só o mostra no desktop em
modo router), Skip reasoning e estatísticas. O `server.py` do EXL3 implementa os
campos correspondentes (`reasoning_format`, `thinking_budget_tokens`,
`timings_per_token`, `/v1/chat/completions/control`). Backend desligado responde
502 com reconexão automática (503 seria lido como "Loading model").
Uma geração que falha no meio do stream termina com um evento `{"error": ...}` sem
`[DONE]` (mesmo formato do llama-server); a UI mostra a mensagem em vez de tratar o
fim como conexão perdida.
Os campos de amostragem ficam sem valor até configurados pelo usuário; Custom
JSON permite as extensões EXL3 aceitas, inclusive `chat_template_kwargs`.
Ferramentas: registro, submenu Tools, aba Settings → Tools/Agentic e laço agêntico
ficam upstream; o `server.py` analisa as chamadas do modelo (`tool_calls`). As
ferramentas de servidor, menções @ e o seletor de diretório de trabalho também ficam
upstream: o auxiliar implementa `/tools` (`tools.mjs`, opcional com `--tools`) com os
nomes, parâmetros e respostas de `tools/server/server-tools.cpp`, mais a raiz
obrigatória (`--tools-root`) que o upstream não tem; `--tools-runtime` (containers/ssh)
e servidores MCP stdio (`--mcp-servers-config`) não foram portados. MCP fica upstream; o
auxiliar implementa `/cors-proxy` (opcional, `--mcp-proxy`) e informa `cors_proxy_enabled`.
O sandbox JavaScript e o nerdamer ficam upstream (desligados por padrão, como no llama.cpp).
