# WebUI llama.cpp para EXL3

Processo independente em **http://127.0.0.1:3954**, com backend padrão em
**http://127.0.0.1:3953**. Não carrega modelos nem usa GPU. Não modifica o Python,
as dependências ROCm, o servidor EXL3 ou o checkout do llama.cpp.

## Preparação explícita

Requer Git, Node.js >= 22, npm e um checkout local do llama.cpp que contenha a
revisão registrada em [UPSTREAM.md](UPSTREAM.md). A preparação usa rede apenas
para obter dependências npm; execução usa somente os módulos nativos do Node.

```bash
cd rocm_exl3                                  # raiz do repositório
./rocm_tools/exl3_webui/prepare.sh            # checkout padrão: $LLAMA_CPP_DIR ou ~/llama.cpp
# Ou indique outro checkout de origem:
./rocm_tools/exl3_webui/prepare.sh /caminho/llama.cpp
```

Os arquivos compilados ficam em `.cache/ui/dist`. A preparação guarda uma
compilação anterior em `.cache/prepare-*/previous-ui` quando existente.
O lançador nunca instala dependências nem recompila automaticamente.

## Execução

O jeito normal é deixar o servidor EXL3 subir a interface, como faz o llama-server: ao
terminar de carregar o modelo, o `server.py` inicia o auxiliar na porta 3954 e o encerra
quando ele mesmo fecha (Ctrl+C, falha ou `kill`). As opções passam pelo `server.py`:

```bash
python rocm_tools/exl3_server/server.py -m MODELO -cs 32768 -vision \
    -webui_tools all -webui_tools_root /caminho/do/projeto   # opcional: ferramentas de servidor
# -webui_port N, -webui_mcp_proxy; -no_webui não inicia a interface
```

Sem `node` ou sem `prepare.sh`, ou com a porta ocupada, o servidor avisa com uma linha
`!!` e segue servindo a API. O `run.sh` continua disponível para usar a interface à
parte (outro backend, ou sem atrelar ao servidor):

```bash
cd rocm_exl3
./rocm_tools/exl3_webui/run.sh
./rocm_tools/exl3_webui/run.sh --backend http://127.0.0.1:OUTRA_PORTA --port 3954
./rocm_tools/exl3_webui/run.sh --mcp-proxy   # habilita o proxy para servidores MCP sem CORS
./rocm_tools/exl3_webui/run.sh --tools all --tools-root /caminho/do/projeto   # ferramentas de servidor (abaixo)
```

Inicie seu servidor EXL3 com o comando habitual. Abra a interface e converse.
Ao carregar outro modelo, recarregue a página: `/v1/models` e `/props` são lidos
novamente, incluindo nome, contexto e template. Não há cadastro de modelos.
O auxiliar permanece ativo durante a troca. Se o EXL3 estiver desligado, a página
continua disponível e informa indisponibilidade; há nova tentativa de conexão.

Com o `run.sh`, **Ctrl+C encerra somente o auxiliar**; o Qwen Code continua acessando
diretamente a 3953.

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
No gpt-oss (formato Harmony) e no Muse-Glimmer, o raciocínio aparece como **Reasoning** e a
resposta como mensagem, também para clientes que não pedem `reasoning_format`; o menu de
esforço funciona pelo orçamento de tokens (o Off manda `enable_thinking`, que os templates
desses modelos ignoram).

Ferramentas funcionam como no llama.cpp: a UI envia as ferramentas habilitadas,
o EXL3 devolve as chamadas do modelo em `tool_calls` e a UI as executa e continua
a conversa (laço agêntico, até Settings → Agentic → Agentic turns). A primeira
chamada de cada ferramenta pede permissão (Allow once / Always allow / Deny). Em
**+ → Tools** e Settings → Tools liga-se ou desliga-se cada ferramenta. Disponíveis:
as do navegador, `get_datetime` e `get_info`, e, ligando Settings → Developer →
JavaScript sandbox tool, `run_javascript` (Web Worker num iframe isolado, com tempo
limite), opcionalmente com nerdamer para matemática simbólica (Symbolic math).

Ferramentas de servidor (como `llama-server --tools`): o auxiliar as serve em `/tools`
quando iniciado com `--tools` e uma raiz obrigatória:

```bash
./run.sh --tools all --tools-root /caminho/do/projeto                      # arquivos
./run.sh --tools all,exec_shell_command --tools-root /caminho/do/projeto   # arquivos e shell
```

`all` liga `read_file`, `file_glob_search`, `grep_search`, `write_file`, `edit_file`
e `get_info`. Os caminhos ficam presos à raiz: `~` é a raiz, caminhos relativos partem
do diretório de trabalho da conversa (seletor **Set working directory**, abaixo da
caixa de texto) ou da raiz, e `..`, caminhos absolutos de fora e links simbólicos que
saem dela são recusados. `write_file` e `edit_file` recusam arquivos com mais de um
link físico (hard link), cujo outro nome pode estar fora da raiz; a leitura continua
permitida. `grep_search` roda numa thread separada com prazo de 20 s, para que um
padrão catastrófico vindo do modelo não trave o auxiliar. A UI também passa a oferecer menções `@arquivo` e anexos lidos
da raiz. `exec_shell_command` roda `sh -c` com as suas permissões e **não** fica preso à
raiz (um shell vai a qualquer lugar), por isso fica fora de `all` e precisa ser
nomeado. Como no llama.cpp, cada chamada pede permissão na primeira vez (Allow once /
Always allow / Deny); não use Always allow para o shell. O `/tools` só aceita
requisições JSON da própria página (mesma origem e host local), para que outras
páginas abertas no navegador não o usem. Sem `--tools`, `/tools` responde 403 como o
llama-server e a UI esconde as ferramentas de servidor.

MCP: em **+ → MCP Servers** (ou Settings → Tools) adicione a URL de um servidor MCP
remoto (Streamable HTTP, SSE ou WebSocket). O navegador conecta-se diretamente,
então o servidor precisa liberar CORS. Para servidores sem CORS, inicie o auxiliar
com `--mcp-proxy` e marque **Use proxy** no servidor: as requisições passam por
`/cors-proxy` do auxiliar (como `--webui-mcp-proxy` do llama.cpp). O proxy só aceita
GET/POST para `http(s)`, repassa apenas os cabeçalhos `x-llama-server-proxy-header-*`
e recusa requisições de outra origem, para que páginas abertas no navegador não o
usem para alcançar a rede local. Ele também recusa navegação (um link de
`/cors-proxy?url=…` colado na barra de endereço) e entrega as respostas com
`Content-Security-Policy: sandbox`, `nosniff` e `attachment`, para que uma página remota
nunca rode como página da UI. Prompts MCP aparecem no seletor de prompts.

Imagens: com o servidor iniciado com `-vision`, a UI oferece anexar imagens
(`/props` informa `modalities.vision`). Ao anexar, imagens acima de 2 MP são
reduzidas no navegador (Settings → General → Maximum image resolution; 0 desativa),
o que também aplica a rotação EXIF das fotos de celular. O histórico guarda a versão
reduzida, não o original. O histórico inteiro, com as imagens, é reenviado a cada
turno, e o auxiliar recusa requisições acima de 64 MiB.

O SSE passa sem alterações. Parar ou fechar/recarregar a página fecha a
conexão upstream. Nenhuma geração é repetida automaticamente. Não há retomada de
streams nem geração automática de títulos/pré-preenchimento.

Histórico e configurações ficam no armazenamento local do navegador, por origem
(host/porta). Use Import/Export para transferir conversas ou antes de limpar dados.
No primeiro anexo de imagem a UI pede armazenamento persistente (o Firefox pergunta;
aceitar aumenta a cota e impede que o navegador apague conversas sozinho). Se a cota
estourar, a UI avisa "Armazenamento do navegador cheio": apague conversas antigas com
imagens.

## Verificação

```bash
node --test rocm_tools/exl3_webui/tests/server.test.mjs rocm_tools/exl3_webui/tests/tools.test.mjs
python rocm_tools/exl3_server/test_reasoning.py
python rocm_tools/exl3_server/test_messages.py
python rocm_tools/exl3_server/test_tool_calls.py
# Navegador: use o Chrome do sistema (o download do Playwright pode travar)
EXL3_TEST_CHROMIUM=/usr/bin/google-chrome-stable node rocm_tools/exl3_webui/tests/browser.mjs
```

Testes simulados não utilizam GPU nem alteram modelos reais. Evidências ficam em
`test-results/`.

Dois testes opcionais usam o modelo já carregado no servidor EXL3, sem carregar nem trocar
nenhum. `tests/real-smoke.mjs` faz dois turnos e cancela um stream pela WebUI em execução.
`tests/real-browser.mjs` abre a WebUI num navegador sem interface contra o servidor: dois turnos
com raciocínio e uma chamada de ferramenta do navegador com o pedido de permissão. Ele confere
que nenhuma marcação de formato aparece na página:

```bash
EXL3_BACKEND_URL=http://127.0.0.1:3953 EXL3_TEST_CHROMIUM=<binário do chrome ou chromium> \
  node rocm_tools/exl3_webui/tests/real-browser.mjs
``` Consulte `VALIDATION.md` para resultados e limitações da execução.

## Remoção

Encerre `run.sh` com Ctrl+C e remova apenas a pasta
`rocm_tools/exl3_webui` do repositório. Para remover só dependências/artefatos,
remova sua subpasta `.cache` e execute `prepare.sh` antes de reutilizar. Para apagar
histórico, limpe os dados do site no navegador após exportá-los, se desejado.
