import http from 'node:http';
import { setTimeout as delay } from 'node:timers/promises';
export async function listen(server) {
  await new Promise((resolve,reject) => {server.once('error',reject);server.listen(0,'127.0.0.1',resolve);});
  return `http://127.0.0.1:${server.address().port}`;
}
export async function mockBackend() {
  const state={model:'Mock-A-EXL3',context:4096,requests:[],key:null,error:null,slow:false,cancelled:0,done:0};
  const server=http.createServer(async(req,res)=>{
    const chunks=[];for await (const c of req) chunks.push(c);
    const body=chunks.length ? JSON.parse(Buffer.concat(chunks)) : null;
    state.requests.push({path:req.url,body,auth:req.headers.authorization});
    const json=(status,data)=>{res.writeHead(status,{'content-type':'application/json'});res.end(JSON.stringify(data));};
    if (state.key && req.headers.authorization!==`Bearer ${state.key}`) return json(401,{detail:'Invalid API key'});
    if (req.url==='/props') return json(200,{model:state.model,n_ctx:state.context,chat_template:'{{ messages }}',has_chat_template:true,default_generation_settings:{n_ctx:state.context},...(state.vision!==undefined?{modalities:{vision:state.vision,audio:false,video:false}}:{})});
    if (req.url==='/v1/models') return json(200,{object:'list',data:[{id:state.model,object:'model',created:1,owned_by:'exl3_server'}]});
    if(req.url==='/v1/chat/completions/control') return json(200,{success:true});
    if(req.url!=='/v1/chat/completions') return json(404,{detail:'Unsupported route'});
    if(state.error) return json(state.error.status,{detail:state.error.message});
    // Like exl3_server: reasoning_format other than "none" splits <think> into reasoning_content
    const thought='raciocínio original', reply='Resposta **EXL3**.\n\n```python\nprint("olá")\n```';
    const parse=body.reasoning_format && body.reasoning_format!=='none';
    const answer=parse ? reply : `<think>${thought}</think>\n\n${reply}`;
    if(!body.stream) return json(200,{id:'mock-chat',model:state.model,choices:[{message:{role:'assistant',content:answer,...(parse?{reasoning_content:thought}:{})},finish_reason:'stop'}]});
    res.writeHead(200,{'content-type':'text/event-stream'});res.flushHeaders();
    let completed=false;
    res.on('close',()=>{if(!completed) state.cancelled++;});
    const event=(delta,finish_reason=null)=>`data: ${JSON.stringify({id:'mock-chat',object:'chat.completion.chunk',model:state.model,choices:[{index:0,delta,finish_reason}]})}\n\n`;
    // Like exl3_server with tools: a time question gets a get_datetime call, a tool result an answer
    const last=body.messages.at(-1);
    const offered=new Set((body.tools??[]).map(t=>t.function?.name));
    const asks=re=>last?.role==='user' && re.test(JSON.stringify(last.content));
    const call=offered.has('get_datetime') && asks(/que horas/i) ? {id:'call_mock1',name:'get_datetime',arguments:'{}'}
      : offered.has('run_javascript') && asks(/calcule/i) ? {id:'call_mock2',name:'run_javascript',arguments:JSON.stringify({code:'console.log(6*7)'})}
      : offered.has('soma') && asks(/some 2 e 3/i) ? {id:'call_mock3',name:'soma',arguments:JSON.stringify({a:2,b:3})}
      : offered.has('multiplica') && asks(/multiplique 4 e 5/i) ? {id:'call_mock4',name:'multiplica',arguments:JSON.stringify({a:4,b:5})}
      : offered.has('read_file') && asks(/leia o readme/i) ? {id:'call_mock5',name:'read_file',arguments:JSON.stringify({path:'README.md'})}
      : offered.has('exec_shell_command') && asks(/rode echo/i) ? {id:'call_mock6',name:'exec_shell_command',arguments:JSON.stringify({command:'echo shell-ok'})}
      : null;
    const raw=Buffer.from(call
      ? event({role:'assistant'})+event({tool_calls:[{index:0,id:call.id,type:'function',function:{name:call.name,arguments:call.arguments}}]})+event({},'tool_calls')+'data: [DONE]\n\n'
      : last?.role==='tool'
      ? event({role:'assistant'})+event({content:'Resultado da ferramenta recebido.'})+event({},'stop')+'data: [DONE]\n\n'
      : event({role:'assistant'})+(parse?event({reasoning_content:thought}):'')+event({content:answer.slice(0,20)})+event({content:answer.slice(20)})+event({},'stop')+'data: [DONE]\n\n');
    state.raw=raw;
    if(state.slow) {
      for(let i=0;i<500&&!res.destroyed;i++){res.write(event({content:`Palavra ${i} `}));await delay(40);}
    } else {
      // Split JSON, SSE delimiters and UTF-8 across writes.
      for(let i=0;i<raw.length&&!res.destroyed;i+=7){res.write(raw.subarray(i,i+7));await delay(2);}
    }
    if(!res.destroyed){completed=true;state.done++;res.end();}
  });
  const url=await listen(server);
  return {server,state,url,close:()=>{server.closeAllConnections();server.close();}};
}
