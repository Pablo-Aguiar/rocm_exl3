import { chromium } from '../.cache/ui/node_modules/playwright/index.mjs';
import { expect } from '../.cache/ui/node_modules/@playwright/test/index.mjs';
import assert from 'node:assert/strict';
import { createWebui } from '../server.mjs';
import { mockBackend,listen } from './mock.mjs';
import { mcpServer } from './mcp-server.mjs';
import { mkdir,mkdtemp,rm,writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createTools,TOOL_NAMES } from '../tools.mjs';
const mock=await mockBackend();
const server=createWebui({backend:mock.url,mcpProxy:true});
const url=await listen(server);
const output=new URL('../test-results/',import.meta.url);
await mkdir(output,{recursive:true});
let browser;
const errors=[],paths=[],checks=[];
try {
 browser=await chromium.launch({headless:true,executablePath:process.env.EXL3_TEST_CHROMIUM,args:['--no-sandbox']});
 const page=await browser.newPage();
 page.on('pageerror',e=>errors.push(e.message));
 const toolStatuses=[];
 page.on('request',r=>paths.push(new URL(r.url()).pathname));
 page.on('response',r=>{if(new URL(r.url()).pathname==='/tools')toolStatuses.push(r.status());});
 const completions=()=>mock.state.requests.filter(r=>r.path==='/v1/chat/completions');
 const send=async text=>{await page.locator('textarea').fill(text);await page.locator('textarea').press('Enter');};
 const idle=()=>expect(page.getByRole('button',{name:'Send',exact:true})).toBeVisible();
 await page.goto(url);
 await expect(page.getByRole('button',{name:'Mock-A-EXL3',exact:true})).toBeVisible();
 await send('Teste de conversa');await expect(page.getByRole('button',{name:'Regenerate',exact:true})).toBeVisible();await idle();
 assert.equal(completions().length,1);
 assert.deepEqual(Object.keys(completions()[0].body).sort(),['messages','reasoning_format','stream','timings_per_token','tools']);
 assert.ok(completions()[0].body.tools.some(t=>t.function.name==='get_datetime'),'browser tools offered to the model');
 assert.equal(completions()[0].body.reasoning_format,'auto');
 // Reasoning goes to the collapsible thinking block, never inline as tags
 await expect(page.locator('body')).not.toContainText('<think>');
 await expect(page.locator('body')).not.toContainText('</think>');
 await page.getByRole('button',{name:/Reason/}).first().click();
 await expect(page.locator('body')).toContainText('raciocínio original');
 await expect(page.locator('pre')).toContainText('print("olá")');
 checks.push('stream, Markdown/code, reasoning block, inherited sampling, one generation');
 const conversationUrl=page.url();
 await page.reload();await expect(page.locator('body')).toContainText('Teste de conversa');await idle();
 assert.equal(completions().length,1);checks.push('history after reload; no replay or prefill');
 await send('Segundo turno');await expect.poll(()=>completions().length).toBe(2);await idle();
 assert.equal(completions()[1].body.messages.length,3);
 assert.equal(completions()[1].body.messages[1].reasoning_content,'raciocínio original');
 assert.doesNotMatch(completions()[1].body.messages[1].content,/think>/);
 await page.getByRole('button',{name:'Regenerate',exact:true}).last().click();
 await expect.poll(()=>completions().length).toBe(3);await idle();checks.push('multi-turn and regeneration');
 await page.getByRole('button',{name:'Edit',exact:true}).first().click();
 await page.locator('textarea').first().fill('Mensagem editada');
 await page.getByRole('button',{name:'Send',exact:true}).first().click();
 await expect.poll(()=>completions().length).toBe(4);await idle();
 assert.equal(completions().at(-1).body.messages[0].content,'Mensagem editada');
 checks.push('message edit and resend');
 await page.getByRole('button',{name:'Settings',exact:true}).click();
 await page.getByRole('button',{name:'Sampling & Penalties',exact:true}).click();
 await expect(page.getByLabel('Temperature',{exact:true})).toHaveValue('');
 await page.getByLabel('Temperature',{exact:true}).fill('0.25');
 await page.getByLabel('Repeat penalty',{exact:true}).fill('1.12');
 await page.getByLabel('Repeat last N',{exact:true}).fill('128');
 await page.getByRole('button',{name:'Developer',exact:true}).click();
 await page.getByLabel('Custom JSON',{exact:true}).fill('{"chat_template_kwargs":{"enable_thinking":false},"seed":42}');
 await page.getByRole('button',{name:'Save settings',exact:true}).click();
 await expect(page.getByRole('dialog')).toBeHidden();
 await send('Parâmetros explícitos');await expect.poll(()=>completions().length).toBe(5);await idle();
 const configured=completions().at(-1).body;
 assert.equal(configured.temperature,0.25);assert.equal(configured.repetition_penalty,1.12);assert.equal(configured.penalty_range,128);
 assert.deepEqual(configured.chat_template_kwargs,{enable_thinking:false});assert.equal(configured.seed,42);
 checks.push('parameters and template kwargs configured through UI');
 await page.getByRole('button',{name:'Settings',exact:true}).click();
 await page.getByRole('button',{name:'Import/Export',exact:true}).click();
 await page.getByRole('button',{name:'Export conversations',exact:true}).click();
 const downloadEvent=page.waitForEvent('download');
 await page.getByRole('button',{name:/^Export \(1\)$/}).click();
 const download=await downloadEvent;
 const archive=new URL('conversations.zip',output).pathname;
 await download.saveAs(archive);
 const importedPage=await browser.newPage();await importedPage.goto(url);
 await importedPage.getByRole('button',{name:'Settings',exact:true}).click();
 await importedPage.getByRole('button',{name:'Import/Export',exact:true}).click();
 const chooserEvent=importedPage.waitForEvent('filechooser');
 await importedPage.getByRole('button',{name:'Import conversations',exact:true}).click();
 await (await chooserEvent).setFiles(archive);
 await importedPage.getByRole('button',{name:/^Import \(1\)$/}).click();
 await expect(importedPage.locator('body')).toContainText(/imported/i);
 await importedPage.close();
 checks.push('conversation ZIP export and import');
 await page.getByRole('button',{name:'Close',exact:true}).click();
 await expect(page.getByRole('dialog')).toBeHidden();
 mock.state.slow=true;
 await send('Resposta longa para cancelar');
 await expect(page.getByRole('button',{name:'Stop',exact:true})).toBeVisible();
 await expect(page.locator('body')).toContainText('Palavra');
 await page.getByRole('button',{name:'Stop',exact:true}).click();
 await expect.poll(()=>mock.state.cancelled).toBe(1);await idle();
 checks.push('Stop closes upstream after incremental output');
 await send('Fechar página durante streaming');
 await expect(page.getByRole('button',{name:'Stop',exact:true})).toBeVisible();
 await expect.poll(()=>completions().length).toBe(7);
 await page.reload();await idle();
 await expect.poll(()=>mock.state.cancelled).toBe(2);
 mock.state.slow=false;
 const generationCount=completions().length;
 mock.state.model='Mock-B-EXL3';mock.state.context=32768;
 await page.reload();await idle();
 await expect(page.getByRole('button',{name:'Mock-B-EXL3',exact:true})).toBeVisible();
 assert.equal(completions().length,generationCount);
 assert.equal((await (await fetch(url+'/props')).json()).default_generation_settings.n_ctx,32768);
 checks.push('reload cancels stream, no generation retry, model/context switch without restarting helper');
 const beforeTool=completions().length;
 await send('Que horas são agora?');
 await page.getByRole('button',{name:'Allow once',exact:true}).click();
 await expect.poll(()=>completions().length).toBe(beforeTool+2);await idle();
 const toolTurn=completions().at(-1).body;
 assert.equal(toolTurn.messages.find(m=>m.role==='assistant'&&m.tool_calls)?.tool_calls[0].function.name,'get_datetime');
 const toolResult=toolTurn.messages.find(m=>m.role==='tool');
 assert.equal(toolResult?.tool_call_id,'call_mock1');assert.ok(toolResult.content.length>0,'datetime result sent back');
 await expect(page.locator('body')).toContainText('Resultado da ferramenta recebido.');
 checks.push('agentic loop: tool call, permission prompt, browser tool, follow-up turn');
 await page.getByRole('button',{name:'Settings',exact:true}).click();
 await page.getByRole('button',{name:'Developer',exact:true}).click();
 await page.getByLabel('JavaScript sandbox tool',{exact:true}).check();
 await page.getByRole('button',{name:'Save settings',exact:true}).click();
 await expect(page.getByRole('dialog')).toBeHidden();
 const beforeSandbox=completions().length;
 await send('Calcule 6*7 com JavaScript');
 assert.ok(await expect.poll(()=>completions().length).toBe(beforeSandbox+1).then(()=>true));
 assert.ok(completions().at(-1).body.tools.some(t=>t.function.name==='run_javascript'),'sandbox tool offered once enabled');
 await page.getByRole('button',{name:'Allow once',exact:true}).click();
 await expect.poll(()=>completions().length).toBe(beforeSandbox+2);await idle();
 const sandboxResult=completions().at(-1).body.messages.find(m=>m.role==='tool'&&m.tool_call_id==='call_mock2');
 assert.match(sandboxResult?.content??'',/42/);
 checks.push('JavaScript sandbox tool enabled in settings and run in the browser');
 // MCP: one server reachable directly (CORS), one only through the auxiliary's /cors-proxy
 const direct=await mcpServer({name:'calc',tool:'soma',op:(a,b)=>a+b,cors:true});
 const proxiedMcp=await mcpServer({name:'calc2',tool:'multiplica',op:(a,b)=>a*b,cors:false});
 try{
  const mcpContext=await browser.newContext();
  await mcpContext.addInitScript(servers=>{const k='LlamaUi.config';const c=JSON.parse(localStorage.getItem(k)||'{}');
   if(!c.mcpServers||c.mcpServers==='[]'){c.mcpServers=JSON.stringify(servers);localStorage.setItem(k,JSON.stringify(c));}},
   [{id:'mcp-direct',name:'calc',url:direct.url,enabled:true},{id:'mcp-proxied',name:'calc2',url:proxiedMcp.url,enabled:true,useProxy:true}]);
  const mcpPage=await mcpContext.newPage();mcpPage.on('pageerror',e=>errors.push(e.message));
  await mcpPage.goto(url);await expect(mcpPage.locator('textarea')).toBeVisible();
  for(const [question,id,expected] of [['Some 2 e 3','call_mock3','5'],['Multiplique 4 e 5','call_mock4','20']]){
   const before=completions().length;
   await mcpPage.locator('textarea').fill(question);await mcpPage.locator('textarea').press('Enter');
   await mcpPage.getByRole('button',{name:'Allow once',exact:true}).click({timeout:20000});
   await expect.poll(()=>completions().length).toBe(before+2);
   await expect(mcpPage.getByRole('button',{name:'Send',exact:true})).toBeVisible();
   const offered=completions().at(-1).body.tools.map(t=>t.function.name);
   assert.ok(offered.includes('soma')&&offered.includes('multiplica'),`MCP tools offered: ${offered}`);
   assert.equal(completions().at(-1).body.messages.find(m=>m.role==='tool'&&m.tool_call_id===id)?.content,expected);
  }
  assert.deepEqual(direct.state.calls,[{a:2,b:3}]);assert.deepEqual(proxiedMcp.state.calls,[{a:4,b:5}]);
  assert.ok(direct.state.origins.some(o=>o&&o.startsWith('http://127.0.0.1:')),'direct server reached from the page');
  assert.ok(proxiedMcp.state.origins.every(o=>o===null),'CORS-less server reached only through /cors-proxy');
  await mcpContext.close();
  checks.push('MCP tools: direct server (CORS) and CORS-less server through /cors-proxy');
 }finally{direct.close();proxiedMcp.close();}
 // Server tools (--tools): offered to the model, run by the auxiliary, @-mentions and cwd picker
 const toolsRoot=await mkdtemp(join(tmpdir(),'exl3-browser-tools-'));
 await mkdir(join(toolsRoot,'src'));await writeFile(join(toolsRoot,'README.md'),'conteúdo do README\n');
 const toolsServer=createWebui({backend:mock.url,tools:createTools({enabled:TOOL_NAMES,root:toolsRoot})});
 const toolsUrl=await listen(toolsServer);
 try{
  const toolsContext=await browser.newContext();const toolsPage=await toolsContext.newPage();
  toolsPage.on('pageerror',e=>errors.push(e.message));
  await toolsPage.goto(toolsUrl);await expect(toolsPage.locator('textarea')).toBeVisible();
  for(const [question,id,expected] of [['Leia o README','call_mock5',/^conteúdo do README\n$/],['Rode echo','call_mock6',/^shell-ok\n\n\[exit code: 0\]$/]]){
   const before=completions().length;
   await toolsPage.locator('textarea').fill(question);await toolsPage.locator('textarea').press('Enter');
   await toolsPage.getByRole('button',{name:'Allow once',exact:true}).click({timeout:20000});
   await expect.poll(()=>completions().length).toBe(before+2);
   await expect(toolsPage.getByRole('button',{name:'Send',exact:true})).toBeVisible();
   const offered=completions().at(-1).body.tools.map(t=>t.function.name);
   assert.ok(TOOL_NAMES.every(n=>offered.includes(n)),`server tools offered: ${offered}`);
   assert.match(completions().at(-1).body.messages.find(m=>m.role==='tool'&&m.tool_call_id===id)?.content??'',expected);
  }
  // @-mention searches the root's files through file_glob_search
  await toolsPage.locator('textarea').fill('@READ');
  await expect(toolsPage.getByText('README.md').first()).toBeVisible({timeout:10000});
  await toolsPage.locator('textarea').fill('');
  // the working directory picker browses the root's folders
  await toolsPage.getByRole('button',{name:'Set working directory'}).click();
  await toolsPage.getByPlaceholder('Choose working directory').fill('src');
  await expect(toolsPage.getByText('src',{exact:true}).first()).toBeVisible({timeout:10000});
  await toolsPage.keyboard.press('Escape');
  await toolsContext.close();
  checks.push('server tools: read_file and streamed exec_shell_command via /tools, @-mention and working directory picker');
 }finally{toolsServer.shutdown();await rm(toolsRoot,{recursive:true,force:true});}
 // Stored settings from older builds are fixed once and stay fixed; big photos are capped
 mock.state.vision=true;
 const imgContext=await browser.newContext();
 // Counts persistent-storage requests; resolves granted so a single request is expected
 await imgContext.addInitScript(()=>{window.__persistCalls=0;if(navigator.storage)navigator.storage.persist=async()=>{window.__persistCalls++;return true;};});
 const imgPage=await imgContext.newPage();
 imgPage.on('pageerror',e=>errors.push(e.message));
 await imgPage.goto(url);
 await imgPage.evaluate(()=>{localStorage.setItem('LlamaUi.config',JSON.stringify({maxImageMPixels:0,disableReasoningParsing:true}));
  localStorage.removeItem('exl3.imageCapMigrated');localStorage.removeItem('exl3.reasoningParsingMigrated');});
 for(let i=0;i<2;i++){
  await imgPage.reload();await expect(imgPage.locator('textarea')).toBeVisible();
  const stored=await imgPage.evaluate(()=>JSON.parse(localStorage.getItem('LlamaUi.config')));
  assert.equal(stored.maxImageMPixels,2);assert.equal(stored.disableReasoningParsing,false);
 }
 const photo=Buffer.from(await imgPage.evaluate(()=>{const c=document.createElement('canvas');c.width=3000;c.height=2000;
  const x=c.getContext('2d');x.fillStyle='#c22';x.fillRect(0,0,3000,2000);return c.toDataURL('image/jpeg').split(',')[1];}),'base64');
 await imgPage.locator('input[type=file]').first().setInputFiles({name:'foto.jpg',mimeType:'image/jpeg',buffer:photo});
 const beforeImage=completions().length;
 await imgPage.locator('textarea').fill('Descreva a foto');await imgPage.locator('textarea').press('Enter');
 await expect.poll(()=>completions().length).toBe(beforeImage+1);
 const sentImage=completions().at(-1).body.messages.at(-1).content.find(p=>p.type==='image_url').image_url.url;
 const pixels=await imgPage.evaluate(u=>new Promise(r=>{const i=new Image();i.onload=()=>r(i.naturalWidth*i.naturalHeight);i.src=u;}),sentImage);
 assert.ok(pixels<=2*1024*1024&&pixels>1.5e6,`photo capped to ~2 MP (got ${pixels} px)`);
 // The conversation history in IndexedDB keeps the capped photo, not the original
 const storedImage=await imgPage.evaluate(()=>new Promise((r,j)=>{const o=indexedDB.open('LlamaUi');o.onerror=()=>j(o.error);
  o.onsuccess=()=>{const q=o.result.transaction('messages').objectStore('messages').getAll();q.onerror=()=>j(q.error);
   q.onsuccess=()=>{const e=q.result.flatMap(m=>m.extra||[]).find(x=>x.type==='IMAGE'||x.base64Url);r(e&&{url:e.base64Url,size:e.size});};};}));
 assert.ok(storedImage,'image stored with the message');
 const storedPixels=await imgPage.evaluate(u=>new Promise(r=>{const i=new Image();i.onload=()=>r(i.naturalWidth*i.naturalHeight);i.src=u;}),storedImage.url);
 assert.ok(storedPixels<=2*1024*1024,`stored photo capped to 2 MP (got ${storedPixels} px)`);
 assert.ok(storedImage.size<photo.length,`stored size reflects the capped photo (${storedImage.size} >= ${photo.length})`);
 assert.equal(await imgPage.evaluate(()=>window.__persistCalls),1,'persistent storage requested once');
 await imgContext.close();
 // A full browser store (IndexedDB quota) is reported as such, in Portuguese, not as a server error
 const quotaContext=await browser.newContext();const quotaPage=await quotaContext.newPage();
 quotaPage.on('pageerror',e=>errors.push(e.message));
 await quotaPage.goto(url);await expect(quotaPage.locator('textarea')).toBeVisible();
 await quotaPage.evaluate(()=>{for(const m of ['add','put'])IDBObjectStore.prototype[m]=function(){
  throw new DOMException('The current transaction exceeded its quota limitations.','QuotaExceededError');};});
 await quotaPage.locator('textarea').fill('Olá');await quotaPage.locator('textarea').press('Enter');
 const quotaDialog=quotaPage.getByRole('alertdialog');
 await expect(quotaDialog).toContainText('Armazenamento do navegador cheio');
 await expect(quotaDialog).toContainText('apague conversas antigas');
 await expect(quotaDialog).not.toContainText('The server responded');
 await quotaContext.close();mock.state.vision=undefined;
 checks.push('stored settings migrated once and persisted; 6 MP photo capped to 2 MP before upload and in storage; persistent storage requested; full storage reported in Portuguese');
 await page.screenshot({path:new URL('chat.png',output).pathname,fullPage:true});
 // Exercise mobile menu as well as desktop controls.
 await page.setViewportSize({width:390,height:844});
 await page.getByRole('button',{name:'Add files, prompts, tools or MCP Servers',exact:true}).last().click();
 await expect(page.locator('body')).toContainText('MCP Servers');
 await page.screenshot({path:new URL('mobile.png',output).pathname,fullPage:true});
 await page.keyboard.press('Escape');
 // Offline and auth use fresh tabs, preserving the same running helper.
 const backendPort=mock.server.address().port;mock.close();
 const offline=await browser.newPage();
 offline.on('pageerror',e=>errors.push(e.message));
 await offline.goto(url);
 await expect(offline.locator('body')).toContainText('EXL3 indisponível');
 await offline.screenshot({path:new URL('offline.png',output).pathname,fullPage:true});
 await new Promise(resolve=>mock.server.listen(backendPort,'127.0.0.1',resolve));
 await expect(offline.getByRole('button',{name:'Mock-B-EXL3',exact:true})).toBeVisible({timeout:10000});
 await offline.close();checks.push('offline page and automatic metadata reconnect');
 mock.state.key='browser-test-key';
 const auth=await browser.newPage();await auth.goto(url);
 await auth.getByRole('button',{name:'Enter API Key',exact:true}).click();
 await auth.getByLabel('API Key',{exact:true}).fill(mock.state.key);
 await auth.getByLabel('API Key',{exact:true}).press('Enter');
 await expect(auth.getByRole('button',{name:'Mock-B-EXL3',exact:true})).toBeVisible({timeout:10000});
 await auth.locator('textarea').fill('Autenticado');await auth.locator('textarea').press('Enter');
 await expect(auth.getByRole('button',{name:'Regenerate',exact:true})).toBeVisible();
 // Regenerate can show before this page's request is logged (Brave every run, Chromium 1 in 4): wait for it
 await expect.poll(()=>completions().at(-1).auth,{timeout:10000}).toBe('Bearer browser-test-key');await auth.close();
 checks.push('API key entry and authenticated generation');
 assert.deepEqual(paths.filter(p=>/^\/(slots|models|mcp|stream|completion|apply-template|tokenize|cors-proxy)(\/|$)/.test(p)),[]);
 // without --tools every /tools request (listing, home lookup) gets llama-server's 403 and the UI hides server tools
 assert.ok(toolStatuses.length>0&&toolStatuses.every(s=>s===403),`/tools statuses: ${toolStatuses}`);
 assert.deepEqual(errors,[]);checks.push('no disabled endpoint calls or browser exceptions');
 await writeFile(new URL('browser.json',output),JSON.stringify({checks,paths:[...new Set(paths)],errors},null,2));
 console.log(JSON.stringify({passed:checks.length,checks},null,2));
} catch(e) { console.error(e.message); process.exitCode=1; }
finally {await browser?.close();server.shutdown();mock.close();}
