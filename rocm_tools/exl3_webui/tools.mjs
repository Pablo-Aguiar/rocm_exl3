// llama.cpp server tools (llama-server --tools), served by the auxiliary: GET /tools lists them,
// POST /tools runs one ({tool, params, stream}). Same names, parameters and response fields as
// tools/server/server-tools.cpp at the pinned revision, so the WebUI's agentic loop, @-mentions
// and working directory picker work unchanged.
//
// Unlike upstream, every path is confined to a root directory (--tools-root): "~" means the
// root, relative paths resolve against the x-tool-cwd header (itself inside the root) or the
// root, and symlinks are resolved before the check. exec_shell_command cannot be confined (a
// shell can cd anywhere), so "all" leaves it out: it has to be named explicitly.
import { spawn, execFile } from 'node:child_process';
import { realpathSync } from 'node:fs';
import { lstat, mkdir, readFile, readdir, realpath, stat, writeFile } from 'node:fs/promises';
import { basename, dirname, isAbsolute, join, resolve, sep } from 'node:path';
import { StringDecoder } from 'node:string_decoder';
import { Worker } from 'node:worker_threads';

export const TOOL_NAMES = ['read_file','file_glob_search','grep_search','exec_shell_command','write_file','edit_file','get_info'];
const UNCONFINED = new Set(['exec_shell_command']);

const READ_FILE_MAX = 16 * 1024;
const READ_FILE_MAX_BASE64 = 32 * 1024 * 1024;
const SEARCH_MAX_RESULTS = 100;
const GREP_MAX_RESULTS = 100;
const GREP_MAX_FILE = 8 * 1024 * 1024;
const LIST_TIMEOUT_MS = 15000;
const GIT_LS_MAX_OUTPUT = 8 * 1024 * 1024;
const SHELL_MAX_OUTPUT = 16 * 1024;
const SHELL_MAX_TIMEOUT = 60;
const JUNK_DIRS = new Set(['.git','.svn','.hg','node_modules','__pycache__','.venv','venv','dist','build','target','.cache','.idea','.vscode']);

/** Bad request parameters (400), as opposed to tool errors the model gets to read. */
export class ToolParamError extends Error {}
/** Unknown tool or stream not supported (404). */
export class ToolNotFound extends Error {}

const obj = (props, required = []) => ({type:'object', properties:props, ...(required.length ? {required} : {})});
const str = description => ({type:'string', description});
const int = description => ({type:'integer', description});
const bool = description => ({type:'boolean', description});
const fn = (name, description, parameters) => ({type:'function', function:{name, description, parameters}});

const DEFINITIONS = {
  read_file: {display:'Read file', write:false, def:fn('read_file',
    'Read the contents of a file. Optionally specify a 1-based line range. If append_loc is true, each line is prefixed with its line number (e.g. "1→...").',
    obj({path:str('Path to the file'), start_line:int('First line to read, 1-based (default: 1)'),
      end_line:int('Last line to read, 1-based inclusive (default: end of file)'), append_loc:bool('Prefix each line with its line number')}, ['path']))},
  file_glob_search: {display:'File search', write:false, def:fn('file_glob_search',
    'Recursively search for files matching a glob pattern under a directory. Automatically skips files ignored by .gitignore (when the directory is inside a git repo) and common junk directories (.git, node_modules, build, dist, etc.) otherwise. A pattern with no \'/\' (e.g. "*.cpp") matches the file\'s basename at any depth. A pattern containing \'/\' matches the full relative path; unless already anchored with "**/" or a leading \'/\', it is automatically prefixed with "**/". Use type="dir" or "all" to also list directories; directory entries are suffixed with \'/\' in the output. Note: directory listings do not apply .gitignore filtering.',
    obj({path:str('Base directory to search in'), include:str('Glob pattern for files to include (e.g. "*.cpp" or "src/**/*.cpp"). Default: **'),
      exclude:str('Glob pattern for files to exclude'), type:str('Entry type to return: "file" (default), "dir" or "all"'),
      max_depth:int('Maximum depth to descend into subdirectories (default: 0 = unlimited; 1 = direct children only)'),
      limit:int(`Maximum number of results to return, capped at ${SEARCH_MAX_RESULTS} (default ${SEARCH_MAX_RESULTS})`)}, ['path']))},
  grep_search: {display:'Grep search', write:false, def:fn('grep_search',
    'Search for a pattern in files under a path. Returns matching lines with file paths (and, unless searching a single file, paths relative to the given directory). Automatically skips files ignored by .gitignore (when the directory is inside a git repo) and common junk directories (.git, node_modules, build, dist, etc.) otherwise. include/exclude: a pattern with no \'/\' matches the basename at any depth; a pattern containing \'/\' matches the full relative path (auto-anchored with "**/" unless already anchored).',
    obj({path:str('File or directory to search in'), pattern:str('Pattern to search for (regular expression unless literal is true)'),
      include:str('Glob pattern to filter files (default: **)'), exclude:str('Glob pattern to exclude files'),
      return_line_numbers:bool('If true, include line numbers in results'),
      literal:bool('Treat pattern as a literal string instead of a regular expression (default: false)'),
      ignore_case:bool('Case-insensitive search (default: false)'),
      context_lines:int('Number of lines of context to show before and after each match (default: 0)')}, ['path','pattern']))},
  exec_shell_command: {display:'Execute shell command', write:true, stream:true, def:fn('exec_shell_command',
    'Execute a shell command and return its output (stdout and stderr combined).',
    obj({command:str('Shell command to execute'), timeout:int(`Timeout in seconds (default 10, max ${SHELL_MAX_TIMEOUT})`),
      max_output_size:int(`Maximum output size in bytes (default ${SHELL_MAX_OUTPUT})`)}, ['command']))},
  write_file: {display:'Write file', write:true, def:fn('write_file',
    'Write content to a file, creating it (including parent directories) if it does not exist. May use with edit_file for more complex edits.',
    obj({path:str('Path of the file to write'), content:str('Content to write')}, ['path','content']))},
  edit_file: {display:'Edit file', write:true, def:fn('edit_file',
    'Edit a file using exact text replacement. Each edits[].old_text must be unique in the file and is matched against the original content, not incrementally. Merge nearby changes into one edit instead of overlapping edits. Use write_file to replace the whole file.',
    obj({path:str('Path to the file to edit'), edits:{type:'array', description:'One or more exact text replacements to apply',
      items:obj({old_text:str('Exact text to find; must be unique in the file and must not overlap with other edits'),
        new_text:str('Text to replace old_text with')}, ['old_text','new_text'])}}, ['path','edits']))},
  get_info: {display:'Get Runtime Info', write:false, def:fn('get_info',
    'Returns runtime info: the OS name/version and the current working directory', obj({}))},
};

/** Tool names from a --tools value: "all" is every tool except the unconfined shell. */
export function parseToolList(value) {
  const names = String(value ?? '').split(',').map(s => s.trim()).filter(Boolean);
  for (const n of names) if (n !== 'all' && !TOOL_NAMES.includes(n))
    throw new Error(`Ferramenta desconhecida "${n}". Disponíveis: ${TOOL_NAMES.join(', ')}`);
  return TOOL_NAMES.filter(n => names.includes(n) || (names.includes('all') && !UNCONFINED.has(n)));
}

// simple glob as llama.cpp's glob_match: * and ? stop at '/', ** crosses it, [] classes ([!..] negates);
// "**/" also matches zero directories, so "src/*.cpp" (auto-prefixed "**/src/*.cpp") matches top-level src
const globCache = new Map();
function globRegex(pattern) {
  let re = globCache.get(pattern);
  if (re) return re;
  let out = '';
  for (let i = 0; i < pattern.length; i++) {
    const c = pattern[i];
    if (c === '*' && pattern[i + 1] === '*') {
      if (pattern[i + 2] === '/') { out += '(?:.*/)?'; i += 2; } else { out += '.*'; i += 1; }
    } else if (c === '*') out += '[^/]*';
    else if (c === '?') out += '[^/]';
    else if (c === '[') {
      let j = i + 1;
      if (pattern[j] === '!' || pattern[j] === '^') j++;
      if (pattern[j] === ']' || pattern[j] === '-') j++;
      while (j < pattern.length && pattern[j] !== ']') j++;
      if (j >= pattern.length) { out += '\\['; continue; }
      let body = pattern.slice(i + 1, j);
      const negated = body[0] === '!' || body[0] === '^';
      if (negated) body = body.slice(1);
      out += '[' + (negated ? '^' : '') + body.replace(/[\\\]^]/g, '\\$&') + ']';
      i = j;
    } else out += c.replace(/[.+^${}()|\\\/]/g, '\\$&');
  }
  re = new RegExp('^' + out + '$');
  globCache.set(pattern, re);
  return re;
}
export function pathGlobMatch(pattern, rel) {
  if (!pattern.includes('/')) return globRegex(pattern).test(rel.slice(rel.lastIndexOf('/') + 1));
  if (pattern === '**' || pattern.startsWith('**/')) return globRegex(pattern).test(rel);
  if (pattern.startsWith('/')) return globRegex(pattern.slice(1)).test(rel);
  return globRegex('**/' + pattern).test(rel);
}

function run(args, {cwd, maxOutput, timeoutMs, onChunk, signal}) {
  return new Promise(done => {
    let child;
    try { child = spawn(args[0], args.slice(1), {cwd, detached:true, stdio:['ignore','pipe','pipe']}); }
    catch (e) { return done({output:`failed to spawn process: ${e.message}`, code:-1, timedOut:false}); }
    let size = 0, truncated = false, timedOut = false, settled = false;
    const chunks = [];
    const kill = () => { try { process.kill(-child.pid, 'SIGKILL'); } catch { try { child.kill('SIGKILL'); } catch {} } };
    const timer = setTimeout(() => { timedOut = true; kill(); }, timeoutMs);
    const onAbort = () => kill();
    signal?.addEventListener('abort', onAbort, {once:true});
    // one decoder per pipe: a chunk can end inside a UTF-8 sequence
    const take = decoder => buf => {
      if (truncated) return;
      const room = maxOutput - size;
      const part = buf.length <= room ? buf : buf.subarray(0, room);
      if (part.length) { chunks.push(part); size += part.length; const text = decoder.write(part); if (text) onChunk?.(text); }
      if (buf.length > room) truncated = true;
    };
    child.stdout.on('data', take(new StringDecoder('utf8')));
    child.stderr.on('data', take(new StringDecoder('utf8')));
    const finish = (code, sig) => {
      if (settled) return;
      settled = true;
      clearTimeout(timer);
      signal?.removeEventListener('abort', onAbort);
      let output = Buffer.concat(chunks).toString();
      if (truncated) output += '\n[output truncated]';
      done({output, code:code ?? (sig ? -1 : 0), timedOut, truncated});
    };
    child.on('error', e => { chunks.push(Buffer.from(`failed to spawn process: ${e.message}`)); finish(-1); });
    child.on('close', finish);
  });
}

const GREP_TIMEOUT_MS = 20000;
const GREP_WORKER = `
const { parentPort, workerData:w } = require('node:worker_threads');
const { readFileSync } = require('node:fs');
const regex = new RegExp(w.source, w.flags);
let text = '', total = 0, limited = false;
for (const [file, display] of w.files) {
  if (limited) break;
  let data;
  try { data = readFileSync(file); } catch { continue; }
  if (data.subarray(0, 8192).includes(0)) continue;
  const lines = data.toString().split('\\n');
  if (lines.at(-1) === '') lines.pop();
  for (let i = 0; i < lines.length; i++) {
    if (total >= w.maxResults) { limited = true; break; }
    if (!regex.test(lines[i])) continue;
    const a = w.ctxLines ? Math.max(0, i - w.ctxLines) : i, b = w.ctxLines ? Math.min(lines.length - 1, i + w.ctxLines) : i;
    for (let j = a; j <= b; j++) {
      const m = j === i ? ':' : '-';
      text += display + m + (w.showNum ? (j + 1) + m : '') + lines[j] + '\\n';
    }
    if (w.ctxLines) text += '--\\n';
    total++;
  }
}
parentPort.postMessage({text, total, limited});
`;
function grepInWorker(data, timeoutMs) {
  return new Promise(done => {
    // execArgv [] : the worker must not inherit options such as --input-type=module, under which
    // its CommonJS code fails (2026-12-01 re-review)
    const worker = new Worker(GREP_WORKER, {eval:true, workerData:data, execArgv:[]});
    const timer = setTimeout(() => { worker.terminate(); done({timedOut:true}); }, timeoutMs);
    worker.once('message', m => { clearTimeout(timer); worker.terminate(); done(m); });
    worker.once('error', e => { clearTimeout(timer); done({failed:e.message}); });
    worker.once('exit', code => { clearTimeout(timer); done({failed:`worker exited with code ${code}`}); });
  });
}

export function createTools({enabled, root, grepTimeoutMs = GREP_TIMEOUT_MS}) {
  const realRoot = realpathSync(resolve(root));
  const tools = enabled.map(name => ({name, ...DEFINITIONS[name]}));
  const byName = new Map(tools.map(t => [t.name, t]));
  const inside = p => p === realRoot || p.startsWith(realRoot.endsWith(sep) ? realRoot : realRoot + sep);

  // The real path of p (that of its nearest existing ancestor, plus the rest, when p does not
  // exist yet), if inside the root; links are resolved first, so none can lead out of it
  async function confine(p) {
    let existing = p, real;
    const rest = [];
    for (;;) {
      try { real = await realpath(existing); break; }
      catch (e) {
        const parent = dirname(existing);
        if ((e.code !== 'ENOENT' && e.code !== 'ENOTDIR') || parent === existing) throw new ToolError(`cannot access ${p}: ${e.code}`);
        // a dangling link: writing through it would create its target, wherever that is
        if ((await lstat(existing).catch(() => null))?.isSymbolicLink()) throw new ToolError(`path is a broken symbolic link: ${p}`);
        rest.unshift(basename(existing));
        existing = parent;
      }
    }
    const full = join(real, ...rest);
    if (!inside(full)) throw new ToolError(`path is outside the tools root (${realRoot}): ${p}`);
    return full;
  }
  function lexical(path, cwd) {
    if (typeof path !== 'string') throw new ToolParamError('"path" must be a string');
    let p = path;
    if (p === '~' || p.startsWith('~/')) p = realRoot + p.slice(1);
    return resolve(cwd ?? realRoot, p);
  }
  const resolvePath = (path, cwd) => confine(lexical(path, cwd));
  // A hard link inside the root shares its content with a name that may be outside it: writing
  // through it would change that file too. Reading stays allowed. The root guards against paths
  // the model gets wrong; a process racing to swap a checked directory for a link between the
  // check and the open is out of scope (with exec_shell_command enabled, nothing is confined).
  async function refuseSharedFile(file, shown) {
    const info = await lstat(file).catch(() => null);
    if (info?.isFile() && info.nlink > 1) throw new ToolError(`refusing to write a file with ${info.nlink} hard links: ${shown}`);
  }

  async function listEntries(base, maxDepth, kind) {
    const info = await stat(base).catch(() => null);
    if (!info?.isDirectory()) return {err:'path does not exist or is not a directory', entries:[]};
    const deadline = Date.now() + LIST_TIMEOUT_MS;
    if (kind === 'files') {
      const git = await new Promise(r => execFile('git', ['-C', base, 'ls-files', '--cached', '--others', '--exclude-standard', '-z'],
        {maxBuffer:GIT_LS_MAX_OUTPUT, timeout:LIST_TIMEOUT_MS}, (e, out) => r(e ? null : out)));
      if (git !== null) {
        const entries = [];
        for (const rel of git.split('\0')) {
          if (!rel || (maxDepth > 0 && rel.split('/').length > maxDepth)) continue;
          if ((await stat(join(base, rel)).catch(() => null))?.isFile()) entries.push({rel, dir:false});
        }
        return {entries};
      }
    }
    const entries = [];
    let truncated = false;
    const stack = [[base, '', 0]];
    while (stack.length) {
      if (Date.now() > deadline) { truncated = true; break; }
      const [dir, relDir, depth] = stack.pop();
      let items;
      try { items = await readdir(dir, {withFileTypes:true}); } catch { truncated = true; continue; }
      for (const d of items) {
        const rel = relDir ? `${relDir}/${d.name}` : d.name;
        // links are never walked (they can loop or leave the root), as upstream
        if (d.isDirectory()) {
          if (kind !== 'files') entries.push({rel, dir:true});
          if (!JUNK_DIRS.has(d.name) && (maxDepth === 0 || depth + 1 < maxDepth)) stack.push([join(dir, d.name), rel, depth + 1]);
        } else if (d.isFile() && kind !== 'dirs') entries.push({rel, dir:false});
      }
    }
    return {entries, truncated};
  }

  const impl = {
    async read_file(p, ctx) {
      const file = await resolvePath(p.path, ctx.cwd);
      const info = await stat(file).catch(() => null);
      if (!info) return {error:`cannot stat file: ${p.path}`};
      if (ctx.respType === 'base64') {
        if (info.size > READ_FILE_MAX_BASE64) return {error:`file too large (${info.size} bytes, max ${READ_FILE_MAX_BASE64})`};
        const data = await readFile(file).catch(() => null);
        if (!data) return {error:`failed to open file: ${p.path}`};
        return {base64:data.toString('base64'), size_bytes:data.length};
      }
      const start = p.start_line ?? 1, end = p.end_line ?? -1;
      if (info.size > READ_FILE_MAX && end === -1)
        return {error:`file too large (${info.size} bytes, max ${READ_FILE_MAX}). Use start_line/end_line to read a portion.`};
      const content = await readFile(file, 'utf8').catch(() => null);
      if (content === null) return {error:`failed to open file: ${p.path}`};
      const lines = content.split('\n');
      if (lines.at(-1) === '') lines.pop();
      let result = '';
      for (let i = 0; i < lines.length; i++) {
        const n = i + 1;
        if (n < start) continue;
        if (end !== -1 && n > end) break;
        const line = (p.append_loc ? `${n}→` : '') + lines[i] + '\n';
        if (Buffer.byteLength(result) + Buffer.byteLength(line) > READ_FILE_MAX) { result += '[output truncated]'; break; }
        result += line;
      }
      return {plain_text_response:result};
    },
    async file_glob_search(p, ctx) {
      const base = await resolvePath(p.path, ctx.cwd);
      const include = p.include ?? '**', exclude = p.exclude ?? '', type = p.type ?? 'file';
      const maxDepth = Math.max(0, p.max_depth ?? 0), limitReq = p.limit ?? SEARCH_MAX_RESULTS;
      if (limitReq < 1) return {error:`invalid limit: ${limitReq} (expected 1 or more)`};
      const kind = {file:'files', dir:'dirs', all:'all'}[type];
      if (!kind) return {error:`invalid type: ${type} (expected "file", "dir" or "all")`};
      const listing = await listEntries(base, maxDepth, kind);
      if (listing.err) return {error:`${listing.err}: ${p.path}`};
      const matches = listing.entries.filter(e => pathGlobMatch(include, e.rel) && !(exclude && pathGlobMatch(exclude, e.rel)));
      const shown = matches.slice(0, Math.min(limitReq, SEARCH_MAX_RESULTS));
      let text = shown.map(e => e.rel + (e.dir ? '/' : '') + '\n').join('');
      text += `\n---\nTotal matches: ${matches.length}\n`;
      if (matches.length > shown.length)
        text += `[${shown.length} results limit reached (${matches.length} total matches). Refine the glob pattern to narrow the search.]\n`;
      if (listing.truncated) text += '[results truncated: time budget or unreadable directory]\n';
      return {plain_text_response:text, entries:shown.map(e => ({path:e.rel, type:e.dir ? 'dir' : 'file'})), base};
    },
    async grep_search(p, ctx) {
      if (typeof p.pattern !== 'string') throw new ToolParamError('"pattern" must be a string');
      const include = p.include ?? '**', exclude = p.exclude ?? '', ctxLines = Math.max(0, p.context_lines ?? 0);
      let regex;
      try {
        const src = p.literal ? p.pattern.replace(/[\\^$.|?*+()[\]{}]/g, '\\$&') : p.pattern;
        regex = new RegExp(src, p.ignore_case ? 'i' : '');
      } catch (e) { return {error:`invalid regex: ${e.message}`}; }
      const target = await resolvePath(p.path, ctx.cwd);
      const info = await stat(target).catch(() => null);
      const files = [];
      if (info?.isFile()) files.push([target, p.path]);
      else if (info?.isDirectory()) {
        const listing = await listEntries(target, 0, 'files');
        if (listing.err) return {error:`${listing.err}: ${p.path}`};
        for (const e of listing.entries)
          if (pathGlobMatch(include, e.rel) && !(exclude && pathGlobMatch(exclude, e.rel))) files.push([join(target, e.rel), e.rel]);
      } else return {error:`path does not exist: ${p.path}`};
      const showNum = p.return_line_numbers || ctxLines > 0;
      // listed files can be links out of the root; binary and huge files are skipped
      const readable = [];
      for (const [file, display] of files) {
        const real = await confine(file).catch(() => null);
        if (real && ((await stat(real).catch(() => null))?.size ?? Infinity) <= GREP_MAX_FILE) readable.push([real, display]);
      }
      // The pattern comes from the model: a catastrophic one ("^(a+)+$") would block the event loop,
      // and every other request with it. Matching runs in a worker that is ended at the deadline.
      const found = await grepInWorker({source:regex.source, flags:regex.flags, files:readable, ctxLines, showNum,
        maxResults:GREP_MAX_RESULTS}, grepTimeoutMs);
      if (found.timedOut) return {error:`grep_search took longer than ${grepTimeoutMs / 1000} s (pattern too slow?); nothing returned`};
      if (found.failed) return {error:`grep_search failed: ${found.failed}`};
      let text = found.text;
      text += `\n---\nTotal matches: ${found.total}\n`;
      if (found.limited) text += `[${GREP_MAX_RESULTS} matches limit reached. Narrow the path/pattern/include to see more.]\n`;
      return {plain_text_response:text};
    },
    async exec_shell_command(p, ctx) {
      if (typeof p.command !== 'string') throw new ToolParamError('"command" must be a string');
      const timeout = Math.min(p.timeout ?? 10, SHELL_MAX_TIMEOUT);
      const maxOutput = Math.min(p.max_output_size ?? SHELL_MAX_OUTPUT, SHELL_MAX_OUTPUT);
      const res = await run(['sh', '-c', p.command], {cwd:ctx.cwd ?? realRoot, maxOutput, timeoutMs:timeout * 1000,
        onChunk:ctx.push, signal:ctx.signal});
      const tail = `\n[exit code: ${res.code}]` + (res.timedOut ? ' [exit due to timed out]' : '');
      // the non-stream output already ends with the marker; the stream got only the kept bytes
      if (ctx.push) { ctx.push((res.truncated ? '\n[output truncated]' : '') + tail); return null; }
      return {plain_text_response:res.output + tail};
    },
    async write_file(p, ctx) {
      if (typeof p.content !== 'string') throw new ToolParamError('"content" must be a string');
      const file = await resolvePath(p.path, ctx.cwd);
      await refuseSharedFile(file, p.path);
      try { await mkdir(dirname(file), {recursive:true}); await writeFile(file, p.content); }
      catch { return {error:`failed to write file: ${p.path}`}; }
      return {result:'file written successfully', path:p.path, bytes:Buffer.byteLength(p.content)};
    },
    async edit_file(p, ctx) {
      if (!Array.isArray(p.edits) || !p.edits.length) return {error:'"edits" must be a non-empty array'};
      const edits = p.edits.map((e, i) => {
        if (typeof e?.old_text !== 'string' || typeof e?.new_text !== 'string') throw new ToolParamError(`edits[${i}] needs old_text and new_text strings`);
        return e;
      });
      const i0 = edits.findIndex(e => !e.old_text);
      if (i0 >= 0) return {error:`edits[${i0}].old_text must not be empty`};
      const file = await resolvePath(p.path, ctx.cwd);
      await refuseSharedFile(file, p.path);
      const original = await readFile(file, 'utf8').catch(() => null);
      if (original === null) return {error:`failed to open file: ${p.path}`};
      const result = applyEdits(original, edits, p.path);
      if (result.error) return result;
      try { await writeFile(file, result.content); } catch { return {error:`failed to write file: ${p.path}`}; }
      return {result:'file edited successfully', path:p.path, edits_applied:edits.length};
    },
    async get_info(_p, ctx) {
      const res = await run(['uname', '-a'], {cwd:realRoot, maxOutput:4096, timeoutMs:5000});
      return {os:res.code === 0 && !res.timedOut ? res.output.trim() : 'unknown', cwd:ctx.cwd ?? realRoot};
    },
  };

  return {
    root: realRoot,
    list: () => tools.map(t => ({display_name:t.display, tool:t.name, type:'server', permissions:{write:t.write},
      uses_cwd:true, definition:t.def})),
    supportsStream: name => !!byName.get(name)?.stream,
    /** Run a tool. ctx: {cwd (x-tool-cwd), respType (x-resp-type), push (stream sink), signal}. */
    async invoke(name, params, ctx = {}) {
      const tool = byName.get(name);
      if (!tool) throw new ToolNotFound(`unknown tool "${name}"`);
      if (ctx.push && !tool.stream) throw new ToolNotFound(`tool "${name}" does not support stream = true`);
      if (!params || typeof params !== 'object' || Array.isArray(params)) throw new ToolParamError('"params" must be an object');
      for (const key of tool.def.function.parameters.required ?? [])
        if (params[key] === undefined) throw new ToolParamError(`missing parameter "${key}"`);
      try {
        const c = {...ctx};
        if (c.cwd) {
          if (!isAbsolute(c.cwd)) return {error:`x-tool-cwd must be an absolute path: ${c.cwd}`};
          c.cwd = await confine(resolve(c.cwd));
        } else c.cwd = undefined;
        return await impl[name](params, c);
      } catch (e) {
        if (e instanceof ToolError) return {error:e.message};
        throw e;
      }
    },
  };
}
class ToolError extends Error {}

// --- edit_file, as upstream: exact replacement, falling back to a whitespace/typography-insensitive match

function normalizeLine(line) {
  return line.replace(/[ \t\r]+$/, '')
    .replace(/[‘-‛]/g, "'").replace(/[“-‟]/g, '"')
    .replace(/[‐-―−]/g, '-')
    .replace(/[  -   　]/g, ' ');
}
const normalize = s => s.split('\n').map(normalizeLine).join('\n');
function countOccurrences(hay, needle) {
  let n = 0, i = 0;
  while ((i = hay.indexOf(needle, i)) !== -1) { n++; i += needle.length; }
  return n;
}
const splitKeep = s => s.match(/[^\n]*\n|[^\n]+$/g) ?? [];
function lineSpans(s) {
  const spans = []; let off = 0;
  for (const l of splitKeep(s)) { spans.push([off, off + l.length]); off += l.length; }
  return spans;
}
function applyReplacements(content, reps, offset) {
  let out = content;
  for (const r of [...reps].reverse()) {
    const at = r.index - offset;
    out = out.slice(0, at) + r.text + out.slice(at + r.length);
  }
  return out;
}
export function applyEdits(original, edits, path = 'file') {
  let fuzzy = false;
  for (let i = 0; i < edits.length; i++) {
    if (original.includes(edits[i].old_text)) continue;
    if (!normalize(original).includes(normalize(edits[i].old_text)))
      return {error:`could not find edits[${i}].old_text in ${path}, it must match the file's current content exactly`};
    fuzzy = true;
  }
  const base = fuzzy ? normalize(original) : original;
  const matched = [];
  for (let i = 0; i < edits.length; i++) {
    const needle = fuzzy ? normalize(edits[i].old_text) : edits[i].old_text;
    const n = countOccurrences(normalize(original), normalize(edits[i].old_text));
    if (n > 1) return {error:`found ${n} occurrences of edits[${i}].old_text in ${path}, it must be unique`};
    matched.push({edit:i, index:base.indexOf(needle), length:needle.length, text:edits[i].new_text});
  }
  matched.sort((a, b) => a.index - b.index);
  for (let i = 1; i < matched.length; i++)
    if (matched[i - 1].index + matched[i - 1].length > matched[i].index)
      return {error:`edits[${matched[i - 1].edit}] and edits[${matched[i].edit}] overlap in ${path}; merge them into one edit or target disjoint regions`};
  let content;
  if (!fuzzy) content = applyReplacements(base, matched, 0);
  else {
    // untouched lines come from the original, so only the edited lines lose their typography
    const origLines = splitKeep(original), spans = lineSpans(base), groups = [];
    for (const r of matched) {
      const s = spans.findIndex(([a, b]) => r.index >= a && r.index < b);
      let e = s;
      while (e < spans.length && spans[e][1] < r.index + r.length) e++;
      if (groups.length && s < groups.at(-1).end) { groups.at(-1).end = Math.max(groups.at(-1).end, e + 1); groups.at(-1).reps.push(r); }
      else groups.push({start:s, end:e + 1, reps:[r]});
    }
    content = ''; let line = 0;
    for (const g of groups) {
      content += origLines.slice(line, g.start).join('');
      const a = spans[g.start][0], b = spans[g.end - 1][1];
      content += applyReplacements(base.slice(a, b), g.reps, a);
      line = g.end;
    }
    content += origLines.slice(line).join('');
  }
  if (content === original) return {error:'no changes made: the replacement(s) produced identical content'};
  return {content};
}
