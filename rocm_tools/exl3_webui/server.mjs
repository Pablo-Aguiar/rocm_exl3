import http from 'node:http';
import https from 'node:https';
import { createReadStream } from 'node:fs';
import { stat } from 'node:fs/promises';
import { resolve, extname, sep } from 'node:path';
import { fileURLToPath } from 'node:url';
import { homedir } from 'node:os';
import { parseArgs } from 'node:util';
import { createTools, parseToolList, ToolNotFound, ToolParamError } from './tools.mjs';

export const sampling = ['temperature','top_p','top_k','min_p','frequency_penalty','presence_penalty',
  'repetition_penalty','penalty_range','logit_bias','seed','xtc_probability','xtc_threshold',
  'dry_multiplier','dry_base','dry_allowed_length','dry_penalty_last_n','dry_sequence_breakers',
  'banned_strings','decode_special_tokens'];
const accepted = new Set([...sampling, 'model','messages','max_tokens','max_completion_tokens','stream',
  'stream_options','stop','n','chat_template_kwargs','add_generation_prompt','continue_final_message',
  'reasoning_format','reasoning_effort','thinking_budget_tokens','timings_per_token',
  'tools','tool_choice','parallel_tool_calls']);
export function translate(body) {
  if (!body || !Array.isArray(body.messages)) throw new Error('messages deve ser uma lista');
  const out = {};
  for (const [key, value] of Object.entries(body)) {
    const mapped = ({repeat_penalty:'repetition_penalty', repeat_last_n:'penalty_range'})[key] ?? key;
    if (accepted.has(mapped) && value !== null && value !== '' && value !== undefined) out[mapped] = value;
  }
  for (const key of ['max_tokens','max_completion_tokens']) if (out[key] <= 0) delete out[key];
  if (Array.isArray(out.tools) && out.tools.length === 0) delete out.tools;
  return out;
}
export function propsForUi(p, {mcpProxy=false}={}) {
  return {...p, role:'model', model_alias:p.model, modalities:{vision:!!p.modalities?.vision,audio:false,video:false},
    default_generation_settings:{...p.default_generation_settings,
      n_ctx:p.n_ctx ?? p.default_generation_settings?.n_ctx,
      params:p.default_generation_settings?.params ?? {}},
    ui_settings:{showRawOutputSwitch:true, preEncodeConversation:false, titleGenerationUseLLM:false},
    cors_proxy_enabled:mcpProxy};
}
// llama.cpp's /cors-proxy (--webui-mcp-proxy): only headers carrying this prefix reach the target
const MAX_REQUEST_BYTES = 64 * 1024 * 1024;
const PROXY_HEADER_PREFIX = 'x-llama-server-proxy-header-';
const HOP_BY_HOP = new Set(['connection','keep-alive','proxy-authenticate','proxy-authorization','te','trailer',
  'transfer-encoding','upgrade','content-length']);
/** True for requests from the UI itself: same origin (any page open in the browser can send
 * requests here) and a loopback Host (a DNS-rebound attacker domain is "same origin" with itself). */
function fromUi(req) {
  const site = req.headers['sec-fetch-site'];
  let host;
  try { host = new URL(`http://${req.headers.host}`).hostname; } catch { return false; }
  return ['127.0.0.1','localhost','[::1]'].includes(host)
    && (!req.headers.origin || req.headers.origin === `http://${req.headers.host}`)
    && (!site || site === 'same-origin' || site === 'none');
}
/** Forward a UI request to an MCP server the browser cannot reach directly (no CORS). Off unless
 * --mcp-proxy; UI only, since any page open in the browser could otherwise use it to reach the
 * local network. */
function corsProxy(req, res, active) {
  if (!['GET','POST'].includes(req.method)) return json(res,405,{error:{message:'Método não permitido'}});
  if (!fromUi(req)) return json(res,403,{error:{message:'Origem não permitida'}});
  // Only the UI's fetch() may use the proxy: a navigation (a pasted /cors-proxy?url=… link) would
  // render remote HTML as a page of this origin, whose script could then call /tools.
  const dest = req.headers['sec-fetch-dest'], mode = req.headers['sec-fetch-mode'];
  if ((dest && dest !== 'empty') || mode === 'navigate')
    return json(res,403,{error:{message:'O proxy só atende a interface (fetch), não navegação'}});
  let target;
  try { target = new URL(new URL(req.url,'http://localhost').searchParams.get('url') ?? ''); }
  catch { return json(res,400,{error:{message:'URL de destino inválida'}}); }
  if (!['http:','https:'].includes(target.protocol)) return json(res,400,{error:{message:`Esquema não suportado: ${target.protocol}`}});
  if (target.username || target.password) return json(res,400,{error:{message:'Credenciais na URL de destino não são suportadas'}});
  const headers = {};
  for (const [key, value] of Object.entries(req.headers))
    if (key.startsWith(PROXY_HEADER_PREFIX) && key.length > PROXY_HEADER_PREFIX.length) headers[key.slice(PROXY_HEADER_PREFIX.length)] = value;
  const outgoing = (target.protocol === 'https:' ? https:http).request(target, {method:req.method,headers}, incoming => {
    const out = {};
    for (const [key, value] of Object.entries(incoming.headers)) if (!HOP_BY_HOP.has(key)) out[key] = value;
    // Even without Sec-Fetch-* (older browsers), remote content never runs as a document here.
    res.writeHead(incoming.statusCode, {...out,'cache-control':'no-store','x-accel-buffering':'no',
      'content-security-policy':"sandbox; default-src 'none'",'x-content-type-options':'nosniff',
      'content-disposition':'attachment'});
    res.flushHeaders();
    incoming.pipe(res);
    incoming.on('error', () => res.destroy());
    res.once('close', () => incoming.destroy());
  });
  active.add(outgoing);
  outgoing.once('close', () => active.delete(outgoing));
  res.once('close', () => outgoing.destroy());
  outgoing.on('error', e => {
    if (res.headersSent) res.destroy();
    else json(res,502,{error:{message:`Falha ao conectar a ${target.origin}: ${e.message}`}});
  });
  if (req.method === 'POST') req.pipe(outgoing); else outgoing.end();
}
/** llama-server's /tools (--tools): GET lists, POST {tool, params, stream} runs one. UI only, and
 * JSON only (a cross-site form or no-cors fetch cannot send it without a CORS preflight). */
async function toolsRoute(req, res, tools) {
  // the UI reads this message as "server started without --tools" and hides the server tools
  if (!tools) return json(res,403,{error:{message:'this feature is disabled',type:'feature_disabled'}});
  if (!fromUi(req)) return json(res,403,{error:{message:'Origem não permitida'}});
  if (req.method === 'GET') return json(res,200,tools.list());
  if (req.method !== 'POST') return json(res,405,{error:{message:'Método não permitido'}});
  if (!/^application\/json\b/i.test(req.headers['content-type'] ?? '')) return json(res,415,{error:{message:'Use Content-Type: application/json'}});
  const fail = e => e instanceof ToolParamError || e instanceof SyntaxError ? [400,'invalid_request_error']
    : e instanceof ToolNotFound ? [404,'invalid_request_error'] : [500,'server_error'];
  let body;
  try {
    const chunks = []; let size = 0;
    for await (const chunk of req) { size += chunk.length; if (size <= MAX_REQUEST_BYTES) chunks.push(chunk); }
    if (size > MAX_REQUEST_BYTES) return json(res,413,{error:{message:`Requisição excede ${MAX_REQUEST_BYTES / 2 ** 20} MiB`}});
    body = JSON.parse(Buffer.concat(chunks).toString());
    if (typeof body?.tool !== 'string') throw new ToolParamError('"tool" must be a string');
  } catch (e) { const [status, type] = fail(e); return json(res,status,{error:{message:e.message,type}}); }
  const params = {...(body.params ?? {})};
  // as upstream, the working directory and response type come from headers the model cannot set
  delete params.cwd; delete params.runtime; delete params.resp_type;
  const ctx = {cwd:req.headers['x-tool-cwd'] || undefined, respType:req.headers['x-resp-type'] || undefined};
  if (!body.stream) {
    try { return json(res,200,await tools.invoke(body.tool, params, ctx)); }
    catch (e) { const [status, type] = fail(e); return json(res,status,{error:{message:e.message,type}}); }
  }
  if (!tools.supportsStream(body.tool)) {
    const e = new ToolNotFound(tools.list().some(t => t.tool === body.tool)
      ? `tool "${body.tool}" does not support stream = true` : `unknown tool "${body.tool}"`);
    return json(res,404,{error:{message:e.message,type:'invalid_request_error'}});
  }
  const abort = new AbortController();
  res.once('close', () => abort.abort());
  res.writeHead(200,{'content-type':'text/event-stream','cache-control':'no-store','x-accel-buffering':'no'});
  res.flushHeaders();
  const send = event => { if (!res.destroyed) res.write(`data: ${JSON.stringify(event)}\n\n`); };
  let error;
  try {
    const out = await tools.invoke(body.tool, params, {...ctx, signal:abort.signal, push:chunk => { if (chunk) send({chunk}); }});
    if (out?.error) error = out.error;
  } catch (e) { error = e.message; }
  send(error ? {done:true, error} : {done:true});
  res.end();
}
const mime = {'.html':'text/html; charset=utf-8','.js':'text/javascript','.css':'text/css',
  '.json':'application/json','.svg':'image/svg+xml','.png':'image/png','.ico':'image/x-icon',
  '.woff2':'font/woff2','.woff':'font/woff','.wasm':'application/wasm','.webmanifest':'application/manifest+json'};
function json(res, status, value) {
  if (!res.destroyed && !res.headersSent) {
    res.writeHead(status, {'content-type':'application/json; charset=utf-8','cache-control':'no-store'});
    res.end(JSON.stringify(value));
  }
}
export function createWebui({backend='http://127.0.0.1:3953', root=resolve(import.meta.dirname,'.cache/ui/dist'), mcpProxy=false, tools=null}={}) {
  const upstream = new URL(backend);
  if (!['http:','https:'].includes(upstream.protocol) || upstream.username || upstream.password || upstream.search || upstream.hash) throw new Error('Backend HTTP(S) inválido');
  root = resolve(root);
  const active = new Set();
  const server = http.createServer(async (req,res) => {
    res.setHeader('cache-control','no-store');
    let pathname;
    try { pathname = decodeURIComponent(new URL(req.url,'http://localhost').pathname); }
    catch { return json(res,400,{error:{message:'URL inválida'}}); }
    const isChat = pathname === '/v1/chat/completions';
    const isControl = pathname === '/v1/chat/completions/control';
    const isProps = pathname === '/props';
    const isModels = pathname === '/v1/models';
    const isPost = isChat || isControl;
    if (isPost || isProps || isModels) {
      if (req.method !== (isPost ? 'POST':'GET')) return json(res,405,{error:{message:'Método não permitido'}});
      // The auxiliary is a same-origin UI, not a public CORS proxy.
      if (req.headers.origin && req.headers.origin !== `http://${req.headers.host}`) return json(res,403,{error:{message:'Origem não permitida'}});
      let body;
      if (isPost) {
        try {
          const chunks = []; let size = 0;
          for await (const chunk of req) {
            size += chunk.length;
            // Images travel as base64 data URLs and the whole history is resent each turn. Past
            // the limit keep reading (and dropping) the body: answering mid-upload resets the
            // connection, which the browser reports as "Unable to connect to server"
            if (size <= MAX_REQUEST_BYTES) chunks.push(chunk);
          }
          if (size > MAX_REQUEST_BYTES) return json(res,413,{error:{message:
            `Requisição de ${Math.round(size / 2 ** 20)} MiB excede ${MAX_REQUEST_BYTES / 2 ** 20} MiB. Reduza as imagens em `+
            'Settings → General → Maximum image resolution (ou envie menos imagens por conversa).'}});
          const parsed = JSON.parse(Buffer.concat(chunks).toString());
          // Control requests only carry {id, action, model}: forwarded as received
          body = Buffer.from(JSON.stringify(isChat ? translate(parsed) : parsed));
        } catch (e) { return json(res,400,{error:{message:e.message}}); }
      }
      if (res.destroyed) return;
      const target = new URL(upstream);
      target.pathname = upstream.pathname.replace(/\/$/,'') + pathname;
      const headers = {accept:isChat ? 'text/event-stream, application/json':'application/json'};
      if (req.headers.authorization) headers.authorization = req.headers.authorization;
      if (body) { headers['content-type']='application/json'; headers['content-length']=body.length; }
      const outgoing = (upstream.protocol === 'https:' ? https:http).request(target, {method:req.method,headers}, incoming => {
        outgoing.setTimeout(0);
        if (isProps && incoming.statusCode === 200) {
          const chunks = []; let bytes = 0;
          incoming.on('data', c => { bytes += c.length; if (bytes > 8 * 1024 * 1024) incoming.destroy(new Error('Metadados excessivos')); else chunks.push(c); });
          incoming.on('end', () => {
            try { json(res,200,propsForUi(JSON.parse(Buffer.concat(chunks).toString()),{mcpProxy})); }
            catch { json(res,502,{error:{message:'Resposta /props inválida do EXL3'}}); }
          });
        } else {
          res.writeHead(incoming.statusCode, {'content-type':incoming.headers['content-type'] ?? 'application/json',
            'cache-control':'no-store','x-accel-buffering':'no',
            ...(incoming.headers['www-authenticate'] ? {'www-authenticate':incoming.headers['www-authenticate']} : {})});
          res.flushHeaders();
          incoming.pipe(res); // byte-for-byte SSE, with native backpressure
        }
        incoming.on('error', () => {
          if (res.headersSent) res.destroy();
          else json(res,502,{error:{message:'Conexão com EXL3 interrompida'}});
        });
        res.once('close', () => incoming.destroy());
      });
      active.add(outgoing);
      outgoing.once('close', () => active.delete(outgoing));
      res.once('close', () => outgoing.destroy());
      outgoing.on('error', () => {
        if (res.headersSent) res.destroy();
        // 502, not 503: the UI reads 503 as "model loading" and hides the message
        else json(res,502,{error:{message:`EXL3 indisponível em ${upstream.origin}. Inicie seu servidor; a página reconecta sozinha.`}});
      });
      if (!isChat) outgoing.setTimeout(15000, () => outgoing.destroy());
      outgoing.end(body);
      return;
    }
    if (pathname === '/tools') return toolsRoute(req, res, tools);
    if (pathname === '/cors-proxy') {
      if (!mcpProxy) return json(res,403,{error:{message:'Proxy MCP desativado; inicie o auxiliar com --mcp-proxy'}});
      return corsProxy(req, res, active);
    }
    if (!['GET','HEAD'].includes(req.method) || /^\/(v1|props|slots|tools|models|mcp|stream|completion|apply-template|tokenize|cors-proxy)(\/|$)/.test(pathname)) {
      return json(res,404,{error:{message:'Recurso indisponível nesta WebUI EXL3'}});
    }
    let file = resolve(root, '.' + pathname);
    if (file !== root && !file.startsWith(root + sep)) return json(res,403,{error:{message:'Caminho inválido'}});
    try {
      let info = await stat(file).catch(() => null);
      if (!info?.isFile()) {
        if (extname(pathname)) return json(res,404,{error:{message:'Arquivo não encontrado'}});
        file = resolve(root,'index.html');
        info = await stat(file);
      }
      res.writeHead(200,{'content-type':mime[extname(file)] ?? 'application/octet-stream','content-length':info.size});
      if (req.method === 'HEAD') res.end(); else createReadStream(file).on('error',()=>res.destroy()).pipe(res);
    } catch { json(res,503,{error:{message:'Interface não preparada. Execute prepare.sh.'}}); }
  });
  server.requestTimeout = 0;
  server.headersTimeout = 60000;
  server.shutdown = () => { for (const r of active) r.destroy(); server.closeAllConnections(); server.close(); };
  return server;
}
const USAGE = 'run.sh [--backend http://127.0.0.1:3953] [--port 3954] [--mcp-proxy] [--tools all|LISTA --tools-root DIR] [--parent-pid PID]';
async function main() {
  const {values} = parseArgs({options:{backend:{type:'string',default:'http://127.0.0.1:3953'},port:{type:'string',default:'3954'},
    'mcp-proxy':{type:'boolean'},tools:{type:'string'},'tools-root':{type:'string'},'parent-pid':{type:'string'},help:{type:'boolean'}}});
  if (values.help) { console.log(USAGE); process.exit(0); }
  const port = Number(values.port);
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('Porta inválida');
  const parentPid = values['parent-pid'] === undefined ? null : Number(values['parent-pid']);
  if (parentPid !== null && !(Number.isInteger(parentPid) && parentPid > 0)) throw new Error(`--parent-pid inválido: ${values['parent-pid']}`);
  const root = resolve(import.meta.dirname,'.cache/ui/dist');
  await stat(resolve(root,'index.html')).catch(() => { throw new Error('Execute prepare.sh antes de iniciar.'); });
  let tools = null;
  if (values.tools) {
    const enabled = parseToolList(values.tools);
    if (!values['tools-root']) throw new Error('--tools exige --tools-root DIR (as ferramentas só acessam arquivos dentro dele)');
    const toolsRoot = resolve(process.env.EXL3_WEBUI_CALLER_CWD ?? process.cwd(), values['tools-root'].replace(/^~(?=\/|$)/, homedir()));
    const info = await stat(toolsRoot).catch(() => null);
    if (!info?.isDirectory()) throw new Error(`--tools-root não é um diretório: ${toolsRoot}`);
    tools = enabled.length ? createTools({enabled, root:toolsRoot}) : null;
    if (tools) console.log(`Ferramentas do servidor: ${enabled.join(', ')} (raiz ${tools.root})`);
    if (enabled.includes('exec_shell_command'))
      console.warn('AVISO: exec_shell_command roda comandos com as suas permissões e NÃO fica restrito à raiz.');
  }
  const server = createWebui({backend:values.backend,root,mcpProxy:!!values['mcp-proxy'],tools});
  // listen failures (port in use) end the process, watcher included, so a parent server sees the exit
  server.on('error',e=>{console.error(e.message);process.exit(1);});
  server.listen(port,'127.0.0.1',()=>console.log(`WebUI EXL3: http://127.0.0.1:${port} → ${values.backend}${values['mcp-proxy'] ? ' (proxy MCP ativo)' : ''}`));
  let watcher = null;
  const stop = () => { clearInterval(watcher); server.shutdown(); };
  for (const signal of ['SIGINT','SIGTERM']) process.on(signal,stop);
  // Started by exl3_server: exit with it. Linux also gets PDEATHSIG from the parent; this covers
  // the rest (other systems, a signal that never arrives)
  if (parentPid !== null) watcher = setInterval(() => {
    try { process.kill(parentPid, 0); }
    catch (e) { if (e.code === 'ESRCH') { console.log('Servidor EXL3 encerrado; encerrando a WebUI.'); stop(); } }
  }, 1000);
}
if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  // startup mistakes (bad flag, missing value, wrong directory) get a message, not a stack trace
  main().catch(e => {
    const flag = /'(--[\w-]+)/.exec(e.message)?.[1];
    const message = e.code === 'ERR_PARSE_ARGS_INVALID_OPTION_VALUE' ? `faltou o valor de ${flag}`
      : e.code === 'ERR_PARSE_ARGS_UNKNOWN_OPTION' ? `opção desconhecida ${flag ?? ''}`.trim() : e.message;
    console.error(`Erro: ${message}\nUso: ${USAGE}`);
    process.exit(2);
  });
}
