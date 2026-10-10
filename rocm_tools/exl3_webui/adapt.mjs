// Reproducible, fail-fast adaptations for the pinned upstream revision.
import { readFileSync, writeFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { createRequire } from 'node:module';
const root = resolve(process.argv[2]);
const require = createRequire(resolve(root,'package.json'));
const ts = require('typescript');
function edit(path, fn) { const file=resolve(root,path); writeFileSync(file,fn(readFileSync(file,'utf8'))); }
function replace(path, old, next) { edit(path,s=>{if (!s.includes(old)) throw new Error(`Patch anchor missing: ${path}: ${old}`);return s.replace(old,next);}); }
function methods(path, bodies, prepend={}) {
  edit(path,s=>{
    const ast=ts.createSourceFile(path,s,ts.ScriptTarget.Latest,true);
    const edits=[], found=new Set();
    function walk(n) {
      if ((ts.isMethodDeclaration(n)||ts.isGetAccessorDeclaration(n)) && n.body) {
        const name=n.name.getText(ast);
        if (Object.hasOwn(bodies,name)) { edits.push([n.body.pos,n.body.end,` {\n${bodies[name]}\n\t}`]);found.add(name); }
        if (Object.hasOwn(prepend,name)) { edits.push([n.body.getStart(ast)+1,n.body.getStart(ast)+1,'\n'+prepend[name]+'\n']);found.add(name); }
      }
      ts.forEachChild(n,walk);
    }
    walk(ast);
    for (const key of [...Object.keys(bodies),...Object.keys(prepend)]) if(!found.has(key)) throw new Error(`Missing method ${path}:${key}`);
    for (const [a,b,c] of edits.sort((a,b)=>b[0]-a[0])) s=s.slice(0,a)+c+s.slice(b);
    return s;
  });
}
const chat='src/lib/services/chat.service.ts';
methods(chat,{
  areAllSlotsIdle:'return true;', cancelServerStream:'return;', lookupStreamSessions:'return [];',
  preEncode:'return;', probeResumeStatus:'return 404;', resumeStream:'return null;',
  getStreamState:'return null;', saveStreamState:'return;', saveStreamStateThrottled:'return;',
  fetchStreamReplay:"throw new Error('Stream replay unavailable on EXL3');",
  generateTitle:"return '';"
},{sendMessage:'conversationId = undefined; // EXL3 streams are never replayed or retried.',
   handleStreamResponse:'conversationId = undefined; // No replay, including restored conversations.'});
replace(chat,'if (!conversationId) break;',"if (!conversationId) throw new Error('Conexão interrompida antes do término da resposta.');");
replace(chat,"const message = errorData.error?.message || 'Unknown server error';",`const detail = (errorData as unknown as { detail?: unknown }).detail;
      const message = errorData.error?.message || (typeof detail === 'string' ? detail : detail ? JSON.stringify(detail) : 'Unknown server error');`);
// A generation that fails mid-stream ends with an {"error": ...} event and no [DONE]
// (llama-server sends the same shape). Upstream parses it as an empty chunk and the stream then
// ends as a dropped connection; raise it outside the per-chunk try so onError shows the message.
replace(chat,'if (data === SSE_DONE_MARKER) {',`if (/^\\{\\s*"error"\\s*:/.test(data)) {
								let message = 'Erro do servidor EXL3';
								try { message = JSON.parse(data).error?.message || message; } catch { /* keep generic */ }
								throw new Error(message);
							}

							if (data === SSE_DONE_MARKER) {`);
// Tool registry, agentic loop, server tools (/tools, served by the auxiliary with --tools),
// @-mentions and the working directory picker stay upstream; without --tools the auxiliary
// answers /tools with llama-server's 403 and the UI hides the server tools as upstream does.
const add='src/lib/components/app/chat/ChatForm/ChatFormActions/ChatFormActionAdd/';
// Upstream offers the reasoning effort menu on desktop only in router mode (model selector);
// single-model EXL3 gets it next to the tools submenu, gated like the mobile sheet.
const dropdown=add+'ChatFormActionAddDropdown.svelte';
replace(dropdown,"import { ChatFormActionAddToolsSubmenu, McpLogo } from '$lib/components/app';",
  "import { ChatFormActionAddReasoningSubmenu, ChatFormActionAddToolsSubmenu, McpLogo } from '$lib/components/app';\n\timport { useReasoningMenu } from '$lib/hooks/use-reasoning-menu.svelte';");
replace(dropdown,'</script>','\n\tconst exl3Reasoning = useReasoningMenu();\n</script>');
replace(dropdown,'<ChatFormActionAddToolsSubmenu />','<ChatFormActionAddToolsSubmenu />\n\t\t\t{#if exl3Reasoning.modelSupportsThinking}\n\t\t\t\t<ChatFormActionAddReasoningSubmenu />\n\t\t\t{/if}');
// The EXL3 server returns reasoning_content, honors thinking_budget_tokens (effort menu) and
// /v1/chat/completions/control (skip reasoning button) like llama.cpp, so those stay upstream.
// Offline backend: the auxiliary answers 502 (503 would read as "Loading model" and hide the
// message); keep polling on 502 as upstream does on 503, without clearing the banner per retry.
const server='src/lib/stores/server.svelte.ts';
replace(server,'if (this.status !== 503) {','if (this.status !== 503 && this.status !== 502) {');
replace(server,'if (this.status === 503) {','if (this.status === 503 || this.status === 502) {');
// With EXL3 offline the start page's model fetch rejects unhandled; the banner already reports it
replace('src/routes/(chat)/+page.svelte','chatStore.clearUIState();\n\n\t\tawait modelsStore.fetch();',
  "chatStore.clearUIState();\n\n\t\tawait modelsStore.fetch().catch((error) => console.error('Unable to load models:', error));");
const EXL3_IMAGE_MP = 2;
const settings='src/lib/constants/settings.constants.ts';
replace(settings,'function getAllSettings(): SettingsEntry[] {',`
const exl3Sampling = new Set(['temperature','top_k','top_p','min_p','xtc_probability','xtc_threshold',
  'max_tokens','repeat_last_n','repeat_penalty','presence_penalty','frequency_penalty',
  'dry_multiplier','dry_base','dry_allowed_length','dry_penalty_last_n']);
const exl3Hidden = new Set<string>([
  SETTINGS_KEYS.PRE_ENCODE_CONVERSATION, SETTINGS_KEYS.TITLE_GENERATION_USE_FIRST_LINE,
  SETTINGS_KEYS.TITLE_GENERATION_USE_LLM, SETTINGS_KEYS.TITLE_GENERATION_PROMPT,
  SETTINGS_KEYS.AUTO_MIC_ON_EMPTY
]);
for (const section of SETTINGS_REGISTRY) {
  for (const field of section.settings) {
    if (exl3Hidden.has(field.key)) field.standaloneField = false;
    if (section.slug === SETTINGS_SECTION_SLUGS.SAMPLING_PENALTIES) {
      if (!exl3Sampling.has(field.key)) field.standaloneField = false;
      else {
        field.defaultValue = undefined;
        field.placeholder = 'Herdar do servidor';
        field.help += ' Deixe vazio para herdar do EXL3.';
      }
    }
    if (field.key === SETTINGS_KEYS.MAX_TOKENS) field.help = 'Limite de saída. Vazio, zero ou -1 herda o limite do EXL3 e do contexto.';
    if (field.key === SETTINGS_KEYS.SHOW_RAW_OUTPUT_SWITCH) field.defaultValue = true;
    // Phone photos are ~12 MP and resent with the whole history every turn; the EXL3 server
    // downscales to ~1 MP (-vmp) anyway. Capping also bakes the JPEG EXIF orientation in.
    if (field.key === SETTINGS_KEYS.MAX_IMAGE_RESOLUTION) {
      field.defaultValue = ${EXL3_IMAGE_MP};
      field.help = 'Imagens maiores são reduzidas no navegador antes do envio (0 desativa). O servidor EXL3 reduz para -vmp (~1 MP por padrão) de qualquer forma; fotos inteiras deixam a requisição enorme.';
    }
  }
}
function getAllSettings(): SettingsEntry[] {`);
// Persisted/imported settings cannot restore unsupported features.
const fixed = "Object.assign(this.config, {preEncodeConversation:false,titleGenerationUseLLM:false,titleGenerationUseFirstLine:true});";
methods('src/lib/stores/settings/index.svelte.ts',{}, {saveConfig:fixed});
// One-time fixes of stored settings, written back to storage (loadConfig never persists the
// merged config, and saveConfig here would drop the user overrides loaded after this point):
// the first EXL3 build forced disableReasoningParsing on; builds before vision left image
// capping off (0), which lets a few phone photos exceed the auxiliary's request limit.
const migrate = `{
  const exl3Migrate = (flag: string, apply: (c: Record<string, unknown>) => void) => {
    if (localStorage.getItem(flag) === '1') return;
    apply(this.config as unknown as Record<string, unknown>);
    try {
      const stored = JSON.parse(localStorage.getItem('LlamaUi.config') || '{}');
      if (Object.keys(stored).length) { apply(stored); localStorage.setItem('LlamaUi.config', JSON.stringify(stored)); }
    } catch { /* unreadable stored config: the in-memory fix still applies */ }
    localStorage.setItem(flag, '1');
  };
  exl3Migrate('exl3.reasoningParsingMigrated', (c) => { c.disableReasoningParsing = false; });
  exl3Migrate('exl3.imageCapMigrated', (c) => { if (!Number(c.maxImageMPixels)) c.maxImageMPixels = ${EXL3_IMAGE_MP}; });
}`;
replace('src/lib/stores/settings/index.svelte.ts', '...savedVal\n\t\t};', '...savedVal\n\t\t};\n' + fixed + '\n' + migrate);
// No offline service worker: each reload uses current metadata and assets.
edit('src/lib/hooks/use-pwa.svelte.ts', () => `import { writable } from 'svelte/store';
export function usePwa() {
  return { needRefresh: writable(false), needRefreshByStorage: false,
    updateServiceWorker: async (_reloadPage?: boolean) => {} };
}\n`);
// Branding remains attributable to llama.cpp.
replace('src/routes/+layout.svelte','<svelte:head>', '<svelte:head>\n\t<title>EXL3 · llama.cpp WebUI</title>');
console.log('EXL3 adaptations applied.');
