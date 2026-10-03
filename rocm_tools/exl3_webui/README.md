# WebUI llama.cpp para EXL3

Processo independente em **http://127.0.0.1:3954**, com backend padrão em
**http://127.0.0.1:3953**. Não carrega modelos nem usa GPU. Não modifica o Python,
as dependências ROCm, o servidor EXL3 ou o checkout do llama.cpp.

## Preparação explícita

Requer Git, Node.js >= 22, npm e um checkout local do llama.cpp que contenha a
revisão registrada em [UPSTREAM.md](UPSTREAM.md). A preparação usa rede apenas
para obter dependências npm; execução usa somente os módulos nativos do Node.

```bash
cd /path/to/rocm_exl3
./rocm_tools/exl3_webui/prepare.sh
# Ou indique outro checkout de origem:
./rocm_tools/exl3_webui/prepare.sh /caminho/llama.cpp
```

Os arquivos compilados ficam em `.cache/ui/dist`. A preparação guarda uma
compilação anterior em `.cache/prepare-*/previous-ui` quando existente.
O lançador nunca instala dependências nem recompila automaticamente.

## Execução

```bash
cd /path/to/rocm_exl3
./rocm_tools/exl3_webui/run.sh
./rocm_tools/exl3_webui/run.sh --backend http://127.0.0.1:OUTRA_PORTA --port 3954
./rocm_tools/exl3_webui/run.sh --mcp-proxy   # habilita o proxy para servidores MCP sem CORS
```

Inicie seu servidor EXL3 com o comando habitual. Abra a interface e converse.
Ao carregar outro modelo, recarregue a página: `/v1/models` e `/props` são lidos
novamente, incluindo nome, contexto e template. Não há cadastro de modelos.
O auxiliar permanece ativo durante a troca. Se o EXL3 estiver desligado, a página
continua disponível e informa indisponibilidade; há nova tentativa de conexão.

**Ctrl+C encerra somente o auxiliar.** O Qwen Code continua acessando diretamente
3953. Não há serviço de inicialização automática.

## Parâmetros e autenticação

Em Settings → Sampling & Penalties, campos vazios herdam os valores do servidor.
O EXL3 atual não publica padrões de amostragem; a interface não inventa valores.
`Repeat penalty` vira `repetition_penalty`; `Repeat last N` vira `penalty_range`.
Limites de saída vazios, zero ou negativos herdam o limite disponível no backend.

Settings → Developer → Custom JSON aceita, por exemplo:

```json
{"chat_template_kwargs":{"enable_thinking":false},"seed":42,"stop":["FIM"]}
```

O template é aplicado exclusivamente pelo EXL3. O auxiliar mantém os campos
aceitos por `ChatCompletionRequest`/`SamplingFields` do servidor atual, inclusive
`tools`, `tool_choice` e `parallel_tool_calls`; campos exclusivos do llama.cpp são
descartados. Extensões aceitas
incluem XTC, DRY, `logit_bias`, `banned_strings`, `decode_special_tokens` e
`continue_final_message` (lista exata em `server.mjs`).

Configure a chave em Settings → General → API Key ou na tela de autenticação.
Ela segue como Authorization para o EXL3. Erros HTTP do backend são preservados;
a UI também apresenta o `detail` usado pelo FastAPI.

O raciocínio funciona como no llama.cpp. A UI pede `reasoning_format: "auto"` e o
EXL3 devolve o bloco `<think>` em `reasoning_content`, mostrado no bloco recolhível
**Reasoning**; o histórico reenvia o raciocínio nesse campo. Em **+ → Reasoning**
escolha Default, Off (`enable_thinking: false`), Low/Medium/High (orçamento de
512/2048/8192 tokens de raciocínio) ou Max. Durante o raciocínio, **Skip reasoning**
o encerra e o modelo passa à resposta. Cada resposta mostra tokens, tempo e t/s.
Settings → Developer permite desligar o parsing (saída bruta com `<think>`) ou
excluir o raciocínio do contexto. Isso requer o `server.py` deste repositório; o
Qwen Code e outros clientes que não pedem `reasoning_format` recebem a saída de antes.

Ferramentas funcionam como no llama.cpp: a UI envia as ferramentas habilitadas,
o EXL3 devolve as chamadas do modelo em `tool_calls` e a UI as executa e continua
a conversa (laço agêntico, até Settings → Agentic → Agentic turns). A primeira
chamada de cada ferramenta pede permissão (Allow once / Always allow / Deny). Em
**+ → Tools** e Settings → Tools liga-se ou desliga-se cada ferramenta. Disponíveis:
as do navegador, `get_datetime` e `get_info`, e, ligando Settings → Developer →
JavaScript sandbox tool, `run_javascript` (Web Worker num iframe isolado, com tempo
limite), opcionalmente com nerdamer para matemática simbólica (Symbolic math).
Ferramentas de servidor (`/tools`, arquivos/shell) ainda não existem no EXL3.

MCP: em **+ → MCP Servers** (ou Settings → Tools) adicione a URL de um servidor MCP
remoto (Streamable HTTP, SSE ou WebSocket). O navegador conecta-se diretamente,
então o servidor precisa liberar CORS. Para servidores sem CORS, inicie o auxiliar
com `--mcp-proxy` e marque **Use proxy** no servidor: as requisições passam por
`/cors-proxy` do auxiliar (como `--webui-mcp-proxy` do llama.cpp). O proxy só aceita
GET/POST para `http(s)`, repassa apenas os cabeçalhos `x-llama-server-proxy-header-*`
e recusa requisições de outra origem, para que páginas abertas no navegador não o
usem para alcançar a rede local. Prompts MCP aparecem no seletor de prompts.

Imagens: com o servidor iniciado com `-vision`, a UI oferece anexar imagens
(`/props` informa `modalities.vision`). Antes do envio, imagens acima de 2 MP são
reduzidas no navegador (Settings → General → Maximum image resolution; 0 desativa),
o que também aplica a rotação EXIF das fotos de celular. O histórico inteiro, com as
imagens, é reenviado a cada turno, e o auxiliar recusa requisições acima de 64 MiB.

O SSE passa sem alterações. Parar ou fechar/recarregar a página fecha a
conexão upstream. Nenhuma geração é repetida automaticamente. Não há retomada de
streams nem geração automática de títulos/pré-preenchimento.

Histórico e configurações ficam no armazenamento local do navegador, por origem
(host/porta). Use Import/Export para transferir conversas ou antes de limpar dados.

## Verificação

```bash
node --test rocm_tools/exl3_webui/tests/server.test.mjs
python rocm_tools/exl3_server/test_reasoning.py
python rocm_tools/exl3_server/test_messages.py
python rocm_tools/exl3_server/test_tool_calls.py
# Navegador: use o Chrome do sistema (o download do Playwright pode travar)
EXL3_TEST_CHROMIUM=/usr/bin/google-chrome-stable node rocm_tools/exl3_webui/tests/browser.mjs
```

Testes simulados não utilizam GPU nem alteram modelos reais. Evidências ficam em
`test-results/`. Consulte `VALIDATION.md` para resultados e limitações da execução.

## Remoção

Encerre `run.sh` com Ctrl+C e remova apenas a pasta
`/path/to/rocm_exl3/rocm_tools/exl3_webui`. Para remover só dependências/artefatos,
remova sua subpasta `.cache` e execute `prepare.sh` antes de reutilizar. Para apagar
histórico, limpe os dados do site no navegador após exportá-los, se desejado.
