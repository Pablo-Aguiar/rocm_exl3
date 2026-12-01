import http from 'node:http';
import test from 'node:test';
import assert from 'node:assert/strict';
import { mkdtemp,writeFile,rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { setTimeout as delay } from 'node:timers/promises';
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import net from 'node:net';
import { createWebui,translate,sampling } from '../server.mjs';
import { mockBackend,listen } from './mock.mjs';
async function setup(t,options={}){
 const mock=await mockBackend();const root=await mkdtemp(join(tmpdir(),'exl3-webui-test-'));
 await writeFile(join(root,'index.html'),'<h1>WebUI</h1>');
 const server=createWebui({backend:mock.url,root,...options});const url=await listen(server);
 t.after(async()=>{server.shutdown();mock.close();await rm(root,{recursive:true,force:true});});
 return {...mock,serverUi:server,urlUi:url};
}
const chat=(url,body,extra={})=>fetch(url+'/v1/chat/completions',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({messages:[{role:'user',content:'Olá'}],...body}),...extra});
test('only defined supported fields, aliases, explicit zero and template kwargs',()=>{
 const b={messages:[],temperature:0,top_p:null,top_k:'',repeat_penalty:1.15,repeat_last_n:0,chat_template_kwargs:{enable_thinking:false},reasoning_control:true,tools:[],max_tokens:-1};
 assert.deepEqual(translate(b),{messages:[],temperature:0,repetition_penalty:1.15,penalty_range:0,chat_template_kwargs:{enable_thinking:false}});
 // llama.cpp reasoning fields the EXL3 server implements pass through, history reasoning included
 const history=[{role:'assistant',content:'4',reasoning_content:'2+2'}];
 assert.deepEqual(translate({messages:history,reasoning_format:'auto',thinking_budget_tokens:512,timings_per_token:true,return_progress:true}),
  {messages:history,reasoning_format:'auto',thinking_budget_tokens:512,timings_per_token:true});
 // OpenAI's reasoning_effort reaches the server (gpt-oss's template reads it)
 assert.deepEqual(translate({messages:history,reasoning_effort:'high'}),{messages:history,reasoning_effort:'high'});
 // Tool calling fields the EXL3 server implements pass through, tool history included
 const tools=[{type:'function',function:{name:'get_datetime',parameters:{type:'object',properties:{}}}}];
 const toolHistory=[{role:'user',content:'Que horas são?'},{role:'assistant',content:'',tool_calls:[{id:'c1',type:'function',function:{name:'get_datetime',arguments:'{}'}}]},{role:'tool',tool_call_id:'c1',content:'12:00'}];
 assert.deepEqual(translate({messages:toolHistory,tools,tool_choice:'auto',parallel_tool_calls:false}),
  {messages:toolHistory,tools,tool_choice:'auto',parallel_tool_calls:false});
 for(const name of sampling)assert.equal(translate({messages:[],[name]:0})[name],0);
});
test('dynamic models, context, template; no synthetic sampling defaults',async t=>{
 const f=await setup(t);
 for(const [model,ctx] of [['A',4096],['B',32768]]){
  f.state.model=model;f.state.context=ctx;
  const p=await (await fetch(f.urlUi+'/props')).json();
  assert.equal(p.model_alias,model);assert.equal(p.role,'model');assert.equal(p.default_generation_settings.n_ctx,ctx);
  assert.deepEqual(p.default_generation_settings.params,{});assert.deepEqual(p.modalities,{vision:false,audio:false,video:false});
  assert.equal((await (await fetch(f.urlUi+'/v1/models')).json()).data[0].id,model);
 }
});
test('vision modality follows the backend (-vision), off when the backend omits it',async t=>{
 const f=await setup(t);
 for(const [vision,expect] of [[undefined,false],[false,false],[true,true]]){
  f.state.vision=vision;
  const p=await (await fetch(f.urlUi+'/props')).json();
  assert.deepEqual(p.modalities,{vision:expect,audio:false,video:false});
 }
});
test('auth and backend error bytes/status preserved, no retry',async t=>{
 const f=await setup(t);f.state.key='secret';
 let r=await chat(f.urlUi,{});assert.equal(r.status,401);assert.deepEqual(await r.json(),{detail:'Invalid API key'});
 r=await chat(f.urlUi,{temperature:.2},{headers:{authorization:'Bearer secret','content-type':'application/json'}});assert.equal(r.status,200);
 assert.equal(f.state.requests.at(-1).body.temperature,.2);assert.equal(f.state.requests.at(-1).auth,'Bearer secret');
 f.state.key=null;
 for(const [status,message] of [[400,'Prompt exceeds context'],[400,'No chat template'],[422,'Invalid sampling']]){
  f.state.error={status,message};const before=f.state.requests.length;r=await chat(f.urlUi,{});
  assert.equal(r.status,status);assert.deepEqual(await r.json(),{detail:message});assert.equal(f.state.requests.length,before+1);
 }
});
test('fragmented SSE forwarded byte-for-byte and streamed incrementally',async t=>{
 const f=await setup(t);const r=await chat(f.urlUi,{stream:true});assert.equal(r.status,200);
 const reader=r.body.getReader();const first=await reader.read();assert.equal(f.state.done,0);
 const chunks=[first.value];while(true){const {done,value}=await reader.read();if(done)break;chunks.push(value);}
 assert.deepEqual(Buffer.concat(chunks),f.state.raw);assert.equal(f.state.done,1);
});
test('stop / disconnect closes upstream',async t=>{
 const f=await setup(t);f.state.slow=true;
 const ac=new AbortController();const r=await chat(f.urlUi,{stream:true},{signal:ac.signal});await r.body.getReader().read();ac.abort();
 for(let i=0;i<50&&!f.state.cancelled;i++)await delay(20);
 assert.equal(f.state.cancelled,1);assert.equal(f.state.done,0);
});
test('reasoning control forwarded to the backend',async t=>{
 const f=await setup(t);
 const r=await fetch(f.urlUi+'/v1/chat/completions/control',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({id:'chatcmpl-1',action:'reasoning_end'})});
 assert.deepEqual(await r.json(),{success:true});
 assert.deepEqual(f.state.requests.at(-1),{path:'/v1/chat/completions/control',body:{id:'chatcmpl-1',action:'reasoning_end'},auth:undefined});
 assert.equal((await fetch(f.urlUi+'/v1/chat/completions/control')).status,405);
});
test('offline API, static fallback, reconnect, and disabled routes',async t=>{
 const f=await setup(t);const backendPort=f.server.address().port;f.close();
 // 502, not 503: the UI reads 503 as "Loading model" and would hide this message
 const offline=await fetch(f.urlUi+'/props');assert.equal(offline.status,502);
 assert.match((await offline.json()).error.message,/EXL3 indisponível/);
 assert.match(await (await fetch(f.urlUi+'/chat/test')).text(),/WebUI/);
 for(const p of ['/slots','/models/load','/v1/stream','/apply-template'])assert.equal((await fetch(f.urlUi+p)).status,404);
 // without --tools, /tools answers as llama-server without --tools (the UI hides server tools)
 assert.equal((await fetch(f.urlUi+'/tools')).status,403);
 await new Promise(resolve=>f.server.listen(backendPort,'127.0.0.1',resolve));
 assert.equal((await fetch(f.urlUi+'/props')).status,200);
});
test('auxiliary shutdown leaves backend available',async t=>{
 const f=await setup(t);f.serverUi.shutdown();assert.equal((await fetch(f.url+'/v1/models')).status,200);
});
test('MCP CORS proxy: off by default, same-origin only, explicit headers, streamed both ways',async t=>{
 const off=await setup(t);
 assert.equal((await fetch(off.urlUi+'/cors-proxy?url=http://127.0.0.1:1/')).status,403);
 assert.equal((await (await fetch(off.urlUi+'/props')).json()).cors_proxy_enabled,false);
 const seen=[];
 const target=http.createServer(async(req,res)=>{
  const chunks=[];for await(const c of req)chunks.push(c);
  seen.push({method:req.method,url:req.url,headers:req.headers,body:Buffer.concat(chunks).toString()});
  res.writeHead(201,{'content-type':'application/json','mcp-session-id':'s-1'});res.end('{"ok":true}');
 });
 const targetUrl=await listen(target);t.after(()=>target.close());
 const f=await setup(t,{mcpProxy:true});
 assert.equal((await (await fetch(f.urlUi+'/props')).json()).cors_proxy_enabled,true);
 const proxied=u=>f.urlUi+'/cors-proxy?url='+encodeURIComponent(u);
 let r=await fetch(proxied(targetUrl+'/mcp?x=1'),{method:'POST',body:'{"jsonrpc":"2.0"}',headers:{
  'x-llama-server-proxy-header-content-type':'application/json','x-llama-server-proxy-header-authorization':'Bearer abc',
  authorization:'Bearer exl3-key','x-other':'1'}});
 assert.equal(r.status,201);assert.equal(r.headers.get('mcp-session-id'),'s-1');assert.deepEqual(await r.json(),{ok:true});
 const got=seen.at(-1);
 assert.equal(got.method,'POST');assert.equal(got.url,'/mcp?x=1');assert.equal(got.body,'{"jsonrpc":"2.0"}');
 assert.equal(got.headers.authorization,'Bearer abc');assert.equal(got.headers['content-type'],'application/json');
 assert.equal(got.headers['x-other'],undefined);
 r=await fetch(proxied(targetUrl+'/'),{headers:{origin:'http://evil.example'}});assert.equal(r.status,403);
 r=await fetch(proxied(targetUrl+'/'),{headers:{'sec-fetch-site':'same-site'}});assert.equal(r.status,403);
 assert.equal((await fetch(proxied('file:///etc/passwd'))).status,400);
 assert.equal((await fetch(proxied('http://u:p@127.0.0.1/'))).status,400);
 assert.equal((await fetch(proxied(targetUrl+'/'),{method:'DELETE'})).status,405);
 assert.equal((await fetch(proxied('http://127.0.0.1:1/'))).status,502);
 // review 2026-12-01: a navigation (pasted link) must not render remote HTML as a page of this origin
 for(const h of [{'sec-fetch-mode':'navigate','sec-fetch-dest':'document'},{'sec-fetch-dest':'iframe'}])
  assert.equal((await fetch(proxied(targetUrl+'/'),{headers:h})).status,403);
 assert.equal(seen.length,1,'rejected requests never reach the target');
 r=await fetch(proxied(targetUrl+'/'),{headers:{'sec-fetch-mode':'cors','sec-fetch-dest':'empty'}});
 assert.equal(r.status,201);await r.text();
 assert.match(r.headers.get('content-security-policy'),/^sandbox/);
 assert.equal(r.headers.get('x-content-type-options'),'nosniff');
 assert.equal(r.headers.get('content-disposition'),'attachment');
});
test('oversized request: body read to the end, then a 413 that names the image setting',async t=>{
 const f=await setup(t);
 const r=await chat(f.urlUi,{messages:[{role:'user',content:'x'.repeat(65*1024*1024)}]});
 assert.equal(r.status,413);
 assert.match((await r.json()).error.message,/excede 64 MiB.*Maximum image resolution/s);
 assert.equal(f.state.requests.filter(q=>q.path==='/v1/chat/completions').length,0,'never forwarded');
});

// Started by exl3_server (--parent-pid): the auxiliary exits when its parent process does
const cli=new URL('../server.mjs',import.meta.url).pathname;
const built=existsSync(new URL('../.cache/ui/dist/index.html',import.meta.url));
const freePort=()=>new Promise(r=>{const s=net.createServer().listen(0,'127.0.0.1',()=>{const {port}=s.address();s.close(()=>r(port));});});
test('--parent-pid: the WebUI exits when the parent process is gone',{skip:!built&&'prepare.sh not run'},async t=>{
 const mock=await mockBackend();t.after(()=>mock.close());
 const parent=spawn('sleep',['1.5']);
 const port=await freePort();
 const child=spawn(process.execPath,[cli,'--backend',mock.url,'--port',String(port),'--parent-pid',String(parent.pid)]);
 t.after(()=>child.kill('SIGKILL'));
 let out='';child.stdout.on('data',d=>out+=d);
 const exited=new Promise(r=>child.on('exit',code=>r(code)));
 for(let i=0;i<50&&!out.includes('WebUI EXL3:');i++)await delay(100);
 assert.match(out,/WebUI EXL3: http:\/\/127\.0\.0\.1:\d+/);
 assert.equal((await fetch(`http://127.0.0.1:${port}/props`)).status,200,'serving while the parent lives');
 const code=await Promise.race([exited,delay(6000).then(()=>'still running')]);
 assert.equal(code,0);
 assert.match(out,/Servidor EXL3 encerrado/);
});
test('--parent-pid must be a positive integer',async()=>{
 const child=spawn(process.execPath,[cli,'--parent-pid','abc','--port','1']);
 let err='';child.stderr.on('data',d=>err+=d);
 const code=await new Promise(r=>child.on('exit',r));
 assert.equal(code,2);assert.match(err,/--parent-pid inválido: abc/);
});
test('--parent-pid: a port already in use still ends the process',{skip:!built&&'prepare.sh not run'},async t=>{
 const busy=net.createServer().listen(0,'127.0.0.1');await new Promise(r=>busy.once('listening',r));t.after(()=>busy.close());
 const child=spawn(process.execPath,[cli,'--port',String(busy.address().port),'--parent-pid',String(process.pid)]);
 t.after(()=>child.kill('SIGKILL'));
 let err='';child.stderr.on('data',d=>err+=d);
 const code=await Promise.race([new Promise(r=>child.on('exit',r)),delay(5000).then(()=>'still running')]);
 assert.equal(code,1);assert.match(err,/EADDRINUSE/);
});
