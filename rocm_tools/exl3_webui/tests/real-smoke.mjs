// Opt-in: sends two short chats and one cancelled stream to the currently loaded model.
// Never loads, unloads or changes a model. Run only with an EXL3 backend already started.
import assert from 'node:assert/strict';
const ui=process.env.EXL3_UI_URL ?? 'http://127.0.0.1:3954';
const backend=process.env.EXL3_BACKEND_URL ?? 'http://127.0.0.1:3953';
const headers={'content-type':'application/json',...(process.env.EXL3_API_KEY ? {authorization:`Bearer ${process.env.EXL3_API_KEY}`} : {})};
async function metadata(base,path){
 const r=await fetch(base+path,{headers,signal:AbortSignal.timeout(5000)});
 if(!r.ok)throw new Error(`${path}: HTTP ${r.status} ${await r.text()}`);
 return r.json();
}
async function completion(messages){
 const r=await fetch(ui+'/v1/chat/completions',{method:'POST',headers,
   body:JSON.stringify({messages,stream:true,max_tokens:128}),signal:AbortSignal.timeout(180000)});
 if(!r.ok)throw new Error(await r.text());
 let content='',pending='',chunks=0,done=false;const decoder=new TextDecoder();
 for await(const b of r.body){
  chunks++;pending+=decoder.decode(b,{stream:true});
  let i;while((i=pending.indexOf('\n'))>=0){
   const line=pending.slice(0,i).trim();pending=pending.slice(i+1);
   if(!line.startsWith('data:'))continue;
   const raw=line.slice(5).trim();if(raw==='[DONE]'){done=true;continue;}
   const e=JSON.parse(raw);content+=e.choices?.[0]?.delta?.content??'';
  }
 }
 assert.ok(done,'SSE must finish with [DONE]');assert.ok(content.length,'Nonempty response');
 console.log(`Resposta: ${chunks} blocos, ${content.length} caracteres.`);return content;
}
try{
 const before=await metadata(backend,'/v1/models');const props=await metadata(ui,'/props');
 console.log(`Modelo atual: ${before.data[0].id}; contexto: ${props.default_generation_settings.n_ctx}`);
 const messages=[{role:'user',content:'Responda brevemente em português: quanto é 2 + 2?'}];
 messages.push({role:'assistant',content:await completion(messages)});
 messages.push({role:'user',content:'Qual foi a operação que eu perguntei? Responda brevemente.'});
 await completion(messages);
 const ac=new AbortController();const timer=setTimeout(()=>ac.abort(),180000);
 try{
  const r=await fetch(ui+'/v1/chat/completions',{method:'POST',headers,signal:ac.signal,
   body:JSON.stringify({messages:[{role:'user',content:'Conte de 1 até 1000, um número por linha.'}],stream:true,max_tokens:1024})});
  if(!r.ok)throw new Error(await r.text());
  const reader=r.body.getReader();await reader.read();ac.abort();
 }finally{clearTimeout(timer);}
 const after=await metadata(backend,'/v1/models');
 assert.equal(after.data[0].id,before.data[0].id);
 console.log('PASS: dois turnos, SSE, cancelamento e acesso direto ao mesmo EXL3.');
}catch(e){console.error(`Não concluído: ${e.message}`);process.exitCode=1;}
