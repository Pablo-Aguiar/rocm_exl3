import http from 'node:http';
import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { link, mkdtemp, mkdir, readFile, realpath, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { createWebui } from '../server.mjs';
import { applyEdits, createTools, parseToolList, pathGlobMatch, TOOL_NAMES } from '../tools.mjs';
import { mockBackend, listen } from './mock.mjs';

// <tmp>/root is the tools root; <tmp>/outside holds what must stay unreachable
async function sandbox(t) {
  const tmp = await realpath(await mkdtemp(join(tmpdir(), 'exl3-tools-test-')));
  t.after(() => rm(tmp, {recursive:true, force:true}));
  const root = join(tmp, 'root'), outside = join(tmp, 'outside');
  await mkdir(join(root, 'src/deep'), {recursive:true});
  await mkdir(join(root, 'node_modules/pkg'), {recursive:true});
  await mkdir(outside);
  await writeFile(join(root, 'src/main.cpp'), 'int main() {\n  return 0; // MARKER\n}\n');
  await writeFile(join(root, 'src/deep/util.cpp'), 'void util() {}\n');
  await writeFile(join(root, 'README.md'), 'line1\nline2\nline3\n');
  await writeFile(join(root, 'node_modules/pkg/index.js'), '// MARKER\n');
  await writeFile(join(outside, 'secret.txt'), 'SECRET MARKER\n');
  await symlink(join(outside, 'secret.txt'), join(root, 'link-to-secret.txt'));
  await symlink(outside, join(root, 'link-to-outside'));
  return {tmp, root, outside, tools:createTools({enabled:TOOL_NAMES, root})};
}

test('tool list: "all" leaves the unconfined shell out, names are validated', () => {
  assert.ok(!parseToolList('all').includes('exec_shell_command'));
  assert.equal(parseToolList('all').length, TOOL_NAMES.length - 1);
  assert.deepEqual(parseToolList('all,exec_shell_command'), TOOL_NAMES);
  assert.deepEqual(parseToolList('read_file, get_info'), ['read_file','get_info']);
  assert.throws(() => parseToolList('read_file,rm_rf'), /desconhecida "rm_rf"/);
});

test('glob semantics follow llama.cpp (basename vs relative path, **, classes)', () => {
  assert.ok(pathGlobMatch('*.cpp', 'src/deep/util.cpp'));
  assert.ok(!pathGlobMatch('*.cpp', 'src/deep/util.cpp.bak'));
  assert.ok(pathGlobMatch('src/*.cpp', 'src/main.cpp'));          // auto "**/" matches zero dirs too
  assert.ok(pathGlobMatch('src/*.cpp', 'lib/src/main.cpp'));
  assert.ok(!pathGlobMatch('src/*.cpp', 'src/deep/util.cpp'));    // * stops at '/'
  assert.ok(pathGlobMatch('src/**/*.cpp', 'src/deep/util.cpp'));
  assert.ok(pathGlobMatch('**', 'a/b/c'));
  assert.ok(pathGlobMatch('[mu]*.cpp', 'src/main.cpp') && !pathGlobMatch('[!mu]*.cpp', 'src/main.cpp'));
  assert.ok(pathGlobMatch('a.(b)+', 'x/a.(b)+') && !pathGlobMatch('a.b', 'x/aXb'));
});

test('paths stay inside the root: .., absolute, symlinks, ~ and x-tool-cwd', async t => {
  const {root, outside, tools} = await sandbox(t);
  const err = r => { assert.ok(r.error, JSON.stringify(r)); return r.error; };
  assert.match(err(await tools.invoke('read_file', {path:'../outside/secret.txt'})), /outside the tools root/);
  assert.match(err(await tools.invoke('read_file', {path:join(outside, 'secret.txt')})), /outside the tools root/);
  assert.match(err(await tools.invoke('read_file', {path:'link-to-secret.txt'})), /outside the tools root/);
  assert.match(err(await tools.invoke('read_file', {path:'link-to-outside/secret.txt'})), /outside the tools root/);
  assert.match(err(await tools.invoke('write_file', {path:'link-to-outside/new.txt', content:'x'})), /outside the tools root/);
  assert.match(err(await tools.invoke('write_file', {path:'/etc/exl3-should-not-exist', content:'x'})), /outside the tools root/);
  assert.match(err(await tools.invoke('read_file', {path:'secret.txt'}, {cwd:outside})), /outside the tools root/);
  // a dangling link would let a write create its target outside the root
  await symlink(join(outside, 'created-by-tool.txt'), join(root, 'dangling.txt'));
  assert.match(err(await tools.invoke('write_file', {path:'dangling.txt', content:'x'})), /broken symbolic link/);
  assert.match(err(await tools.invoke('edit_file', {path:'dangling.txt', edits:[{old_text:'a', new_text:'b'}]})), /broken symbolic link/);
  await assert.rejects(readFile(join(outside, 'created-by-tool.txt')));
  assert.match(err(await tools.invoke('get_info', {}, {cwd:'relative/dir'})), /absolute/);
  // ~ is the root; relative paths resolve against x-tool-cwd
  assert.equal((await tools.invoke('read_file', {path:'~/README.md'})).plain_text_response, 'line1\nline2\nline3\n');
  assert.match((await tools.invoke('read_file', {path:'main.cpp'}, {cwd:join(root, 'src')})).plain_text_response, /MARKER/);
  assert.equal((await tools.invoke('get_info', {}, {cwd:join(root, 'src')})).cwd, join(root, 'src'));
  assert.equal((await tools.invoke('get_info', {})).cwd, root);
  // a not-yet-existing nested path inside the root is fine
  assert.equal((await tools.invoke('write_file', {path:'a/b/c.txt', content:'ok'})).result, 'file written successfully');
  assert.equal(await readFile(join(root, 'a/b/c.txt'), 'utf8'), 'ok');
});

test('read_file: ranges, line numbers, size limit, base64 only via respType', async t => {
  const {root, tools} = await sandbox(t);
  assert.equal((await tools.invoke('read_file', {path:'README.md', start_line:2, end_line:3, append_loc:true})).plain_text_response,
    '2→line2\n3→line3\n');
  await writeFile(join(root, 'big.txt'), 'x'.repeat(100) + '\n'.repeat(1) + 'y\n'.repeat(20000));
  assert.match((await tools.invoke('read_file', {path:'big.txt'})).error, /file too large/);
  assert.equal((await tools.invoke('read_file', {path:'big.txt', start_line:2, end_line:3})).plain_text_response, 'y\ny\n');
  assert.match((await tools.invoke('read_file', {path:'big.txt', end_line:100000})).plain_text_response, /\[output truncated\]$/);
  const raw = await tools.invoke('read_file', {path:'README.md'}, {respType:'base64'});
  assert.equal(Buffer.from(raw.base64, 'base64').toString(), 'line1\nline2\nline3\n');
  assert.equal(raw.size_bytes, 18);
  assert.match((await tools.invoke('read_file', {path:'missing.txt'})).error, /cannot stat file/);
});

test('file_glob_search: junk dirs, links not walked, type, depth, limit, absolute base, .gitignore', async t => {
  const {root, tools} = await sandbox(t);
  let r = await tools.invoke('file_glob_search', {path:'.', include:'*.cpp'});
  assert.deepEqual(r.entries.map(e => e.path).sort(), ['src/deep/util.cpp','src/main.cpp']);
  assert.equal(r.base, root);
  assert.match(r.plain_text_response, /Total matches: 2/);
  r = await tools.invoke('file_glob_search', {path:'~', type:'dir'});
  const dirs = r.entries.map(e => e.path);
  assert.ok(dirs.includes('node_modules') && !dirs.includes('node_modules/pkg'), 'junk dir listed, not walked');
  assert.ok(!dirs.some(d => d.startsWith('link-to-outside/')), 'links are not walked');
  assert.match(r.plain_text_response, /^src\/$/m);
  r = await tools.invoke('file_glob_search', {path:'.', max_depth:1});
  assert.ok(r.entries.every(e => !e.path.includes('/')));
  r = await tools.invoke('file_glob_search', {path:'.', limit:1});
  assert.equal(r.entries.length, 1);
  assert.match(r.plain_text_response, /results limit reached/);
  assert.match((await tools.invoke('file_glob_search', {path:'.', type:'socket'})).error, /invalid type/);
  assert.match((await tools.invoke('file_glob_search', {path:'README.md'})).error, /not a directory/);
  // inside a git repository the listing honors .gitignore
  execFileSync('git', ['init', '-q', root]);
  await writeFile(join(root, '.gitignore'), 'src/deep/\n');
  r = await tools.invoke('file_glob_search', {path:'.', include:'*.cpp'});
  assert.deepEqual(r.entries.map(e => e.path), ['src/main.cpp']);
});

test('grep_search: matches, context, literal, case, links out of the root skipped', async t => {
  const {root, tools} = await sandbox(t);
  let r = await tools.invoke('grep_search', {path:'.', pattern:'MARKER', return_line_numbers:true});
  assert.match(r.plain_text_response, /^src\/main\.cpp:2:  return 0; \/\/ MARKER$/m);
  assert.doesNotMatch(r.plain_text_response, /SECRET|node_modules/);
  assert.match(r.plain_text_response, /Total matches: 1/);
  r = await tools.invoke('grep_search', {path:'src/main.cpp', pattern:'return', context_lines:1});
  assert.equal(r.plain_text_response.split('\n---')[0], 'src/main.cpp-1-int main() {\nsrc/main.cpp:2:  return 0; // MARKER\nsrc/main.cpp-3-}\n--\n');
  r = await tools.invoke('grep_search', {path:'.', pattern:'main()', literal:true, include:'*.cpp'});
  assert.match(r.plain_text_response, /Total matches: 1/);
  r = await tools.invoke('grep_search', {path:'.', pattern:'marker', ignore_case:true});
  assert.match(r.plain_text_response, /Total matches: 1/);
  assert.match((await tools.invoke('grep_search', {path:'.', pattern:'('})).error, /invalid regex/);
  // git lists links as files; one pointing out of the root is still never read
  execFileSync('git', ['init', '-q', root]);
  r = await tools.invoke('grep_search', {path:'.', pattern:'MARKER'});
  assert.doesNotMatch(r.plain_text_response, /SECRET/);
  assert.match(r.plain_text_response, /Total matches: 2/);   // node_modules is not ignored by git here
});

test('write_file and edit_file: exact, fuzzy typography, uniqueness, overlap, no-op', async t => {
  const {root, tools} = await sandbox(t);
  await tools.invoke('write_file', {path:'f.txt', content:'line1\nline2\nline3\n'});
  const r = await tools.invoke('edit_file', {path:'f.txt', edits:[{old_text:'line2', new_text:'line2-edited'}, {old_text:'line3\n', new_text:'line3\nline4\n'}]});
  assert.deepEqual(r, {result:'file edited successfully', path:'f.txt', edits_applied:2});
  assert.equal(await readFile(join(root, 'f.txt'), 'utf8'), 'line1\nline2-edited\nline3\nline4\n');
  await writeFile(join(root, 'dup.txt'), 'x = 1\nx = 1\n');
  assert.match((await tools.invoke('edit_file', {path:'dup.txt', edits:[{old_text:'x = 1', new_text:'y'}]})).error, /2 occurrences.*unique/);
  assert.match((await tools.invoke('edit_file', {path:'f.txt', edits:[{old_text:'line1\nline2', new_text:'a'}, {old_text:'line2-edited', new_text:'b'}]})).error, /overlap/);
  assert.match((await tools.invoke('edit_file', {path:'f.txt', edits:[{old_text:'line1', new_text:'line1'}]})).error, /no changes/);
  assert.match((await tools.invoke('edit_file', {path:'f.txt', edits:[{old_text:'nope', new_text:'x'}]})).error, /could not find/);
  // smart quotes and trailing spaces in the file still match ASCII old_text; other lines stay verbatim
  const fuzzy = applyEdits('keep “this”  \nsay ‘hi’ — now   \n', [{old_text:"say 'hi' - now", new_text:'said'}]);
  assert.equal(fuzzy.content, 'keep “this”  \nsaid\n');
});

test('exec_shell_command: output, exit code, timeout, working directory', async t => {
  const {root, tools} = await sandbox(t);
  let r = await tools.invoke('exec_shell_command', {command:'echo hello; echo oops >&2; exit 3'});
  assert.equal(r.plain_text_response, 'hello\noops\n\n[exit code: 3]');
  r = await tools.invoke('exec_shell_command', {command:'pwd'}, {cwd:join(root, 'src')});
  assert.equal(r.plain_text_response, join(root, 'src') + '\n\n[exit code: 0]');
  const t0 = Date.now();
  r = await tools.invoke('exec_shell_command', {command:'sleep 5 & sleep 5; echo never', timeout:1});
  assert.match(r.plain_text_response, /\[exit due to timed out\]$/);
  assert.ok(Date.now() - t0 < 4000, 'the whole process group is killed');
  r = await tools.invoke('exec_shell_command', {command:'head -c 40000 /dev/zero | tr "\\0" a', max_output_size:100});
  assert.match(r.plain_text_response, /^a{100}\n\[output truncated\]\n\[exit code: 0\]$/);
  // the stream gets the same marker (review 2026-12-01: it used to end with the exit code only)
  const pushed = [];
  await tools.invoke('exec_shell_command', {command:'printf 123456789', max_output_size:4}, {push:c => pushed.push(c)});
  assert.equal(pushed.join(''), '1234\n[output truncated]\n[exit code: 0]');
});

test('write_file and edit_file refuse a hard link, whose content is shared with a name outside the root', async t => {
  const {root, outside, tools} = await sandbox(t);
  await link(join(outside, 'secret.txt'), join(root, 'hard.txt'));
  const err = r => r.error ?? '';
  assert.match(err(await tools.invoke('write_file', {path:'hard.txt', content:'changed'})), /hard links/);
  assert.match(err(await tools.invoke('edit_file', {path:'hard.txt', edits:[{old_text:'SECRET', new_text:'X'}]})), /hard links/);
  assert.equal(await readFile(join(outside, 'secret.txt'), 'utf8'), 'SECRET MARKER\n');
  assert.match((await tools.invoke('read_file', {path:'hard.txt'})).plain_text_response ?? '', /SECRET MARKER/);
});

test('grep_search: a catastrophic pattern ends at the deadline and never blocks the event loop', async t => {
  const {root} = await sandbox(t);
  const tools = createTools({enabled:TOOL_NAMES, root, grepTimeoutMs:1500});
  await writeFile(join(root, 'evil.txt'), 'a'.repeat(35) + '!\n');
  let ticks = 0;
  const timer = setInterval(() => ticks++, 50);
  const t0 = Date.now();
  const r = await tools.invoke('grep_search', {pattern:'^(a+)+$', path:'evil.txt'});
  clearInterval(timer);
  assert.match(r.error ?? '', /took longer than 1.5 s/);
  assert.ok(Date.now() - t0 < 5000);
  assert.ok(ticks >= 15, `event loop kept running (${ticks} ticks)`);
  const ok = await tools.invoke('grep_search', {pattern:'MARKER', path:'src'});
  assert.match(ok.plain_text_response, /main\.cpp:.*MARKER/);
});

// --- HTTP surface of the auxiliary

function request(url, {method = 'GET', headers = {}, body} = {}) {
  return new Promise((ok, fail) => {
    const req = http.request(url + '/tools', {method, headers}, res => {
      let data = '';
      res.on('data', c => data += c);
      res.on('end', () => ok({status:res.statusCode, type:res.headers['content-type'], body:data}));
    });
    req.on('error', fail);
    req.end(body);
  });
}
const post = (url, body, headers = {}) => request(url, {method:'POST', headers:{'content-type':'application/json', ...headers}, body:JSON.stringify(body)});

async function webui(t, tools) {
  const mock = await mockBackend();
  const server = createWebui({backend:mock.url, root:tmpdir(), tools});
  const url = await listen(server);
  t.after(() => { server.shutdown(); mock.close(); });
  return url;
}

test('/tools is disabled (llama-server 403) unless the auxiliary has --tools', async t => {
  const url = await webui(t, null);
  for (const r of [await request(url), await post(url, {tool:'read_file', params:{path:'x'}})]) {
    assert.equal(r.status, 403);
    assert.deepEqual(JSON.parse(r.body), {error:{message:'this feature is disabled', type:'feature_disabled'}});
  }
});

test('/tools: listing, calls, headers, errors and the UI-only guards', async t => {
  const {root, tools} = await sandbox(t);
  const url = await webui(t, tools);
  const port = new URL(url).port;
  const list = JSON.parse((await request(url)).body);
  assert.deepEqual(list.map(x => x.tool), TOOL_NAMES);
  const shell = list.find(x => x.tool === 'exec_shell_command');
  assert.deepEqual({type:shell.type, write:shell.permissions.write, cwd:shell.uses_cwd}, {type:'server', write:true, cwd:true});
  assert.equal(shell.definition.function.name, 'exec_shell_command');
  // the working directory comes from x-tool-cwd only, never from the model's params
  let r = await post(url, {tool:'read_file', params:{path:'main.cpp', cwd:'/'}}, {'x-tool-cwd':join(root, 'src')});
  assert.match(JSON.parse(r.body).plain_text_response, /MARKER/);
  r = await post(url, {tool:'read_file', params:{path:'README.md', resp_type:'base64'}});
  assert.ok(JSON.parse(r.body).plain_text_response, 'resp_type in params is ignored');
  r = await post(url, {tool:'read_file', params:{path:'README.md'}}, {'x-resp-type':'base64'});
  assert.ok(JSON.parse(r.body).base64);
  // tool errors are 200 with "error" (the model reads them); request errors are HTTP errors
  r = await post(url, {tool:'read_file', params:{path:'../outside/secret.txt'}});
  assert.equal(r.status, 200); assert.match(JSON.parse(r.body).error, /outside the tools root/);
  assert.equal((await post(url, {tool:'rm_rf', params:{}})).status, 404);
  assert.equal((await post(url, {tool:'read_file', params:{}})).status, 400);
  assert.equal((await post(url, {tool:'read_file', params:{path:'README.md'}, stream:true})).status, 404);
  assert.equal((await request(url, {method:'POST', headers:{'content-type':'application/json'}, body:'{'})).status, 400);
  // a cross-site page cannot reach it: no simple (non-JSON) POST, no foreign origin, no rebound host
  assert.equal((await request(url, {method:'POST', headers:{'content-type':'text/plain'}, body:JSON.stringify({tool:'get_info', params:{}})})).status, 415);
  assert.equal((await post(url, {tool:'get_info', params:{}}, {origin:'http://evil.example'})).status, 403);
  assert.equal((await post(url, {tool:'get_info', params:{}}, {'sec-fetch-site':'cross-site'})).status, 403);
  assert.equal((await post(url, {tool:'get_info', params:{}}, {host:`evil.example:${port}`, origin:`http://evil.example:${port}`})).status, 403);
  assert.equal((await request(url, {headers:{host:`evil.example:${port}`}})).status, 403);
  r = await post(url, {tool:'get_info', params:{}}, {origin:`http://127.0.0.1:${port}`, 'sec-fetch-site':'same-origin'});
  assert.equal(JSON.parse(r.body).cwd, root);
});

test('/tools streams exec_shell_command as llama-server (chunk events, then done)', async t => {
  const {tools} = await sandbox(t);
  const url = await webui(t, tools);
  const r = await post(url, {tool:'exec_shell_command', params:{command:'echo hello; sleep 0.2; echo ção'}, stream:true});
  assert.equal(r.type, 'text/event-stream');
  const events = r.body.split('\n\n').filter(Boolean).map(e => JSON.parse(e.replace(/^data: /, '')));
  assert.deepEqual(events.at(-1), {done:true});
  const text = events.slice(0, -1).map(e => e.chunk).join('');
  assert.equal(text, 'hello\nção\n\n[exit code: 0]');
  assert.ok(events.length >= 3, 'output arrives in pieces');
});

test('grep_search works when the host process runs with --input-type=module, and a dead worker is an error', async t => {
  const {root} = await sandbox(t);
  // 2026-12-01 re-review: the worker inherited --input-type=module, its require() failed, and the
  // tool answered "Total matches: 0" as if the search had run
  const script = `
    const { createTools, TOOL_NAMES } = await import(${JSON.stringify(new URL('../tools.mjs', import.meta.url).href)});
    const tools = createTools({enabled:TOOL_NAMES, root:${JSON.stringify(root)}});
    const r = await tools.invoke('grep_search', {pattern:'MARKER', path:'src'});
    process.stdout.write(JSON.stringify(r));`;
  const out = execFileSync(process.execPath, ['--input-type=module', '-e', script], {encoding:'utf8'});
  assert.match(JSON.parse(out).plain_text_response, /main\.cpp:.*MARKER/);
});
