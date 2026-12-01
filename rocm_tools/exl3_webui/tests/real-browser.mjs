// Opt-in: the WebUI in a headless browser against the EXL3 server already running (a reasoning
// model with tool calling; written for gpt-oss, L-036). Never loads or changes a model.
//   EXL3_BACKEND_URL=http://127.0.0.1:3953 node rocm_tools/exl3_webui/tests/real-browser.mjs
// Checks: two turns (the second resends the first answer and its reasoning), the reasoning in its
// collapsible block, a browser tool call with the permission prompt and the follow-up turn, no
// format markup on the page, no page errors. Screenshot and request log go to test-results/.
import { chromium } from '../.cache/ui/node_modules/playwright/index.mjs';
import { expect } from '../.cache/ui/node_modules/@playwright/test/index.mjs';
import assert from 'node:assert/strict';
import { mkdir, writeFile } from 'node:fs/promises';
import { createWebui } from '../server.mjs';
import { listen } from './mock.mjs';

const backend = process.env.EXL3_BACKEND_URL ?? 'http://127.0.0.1:3953';
const LONG = { timeout: 240000 };
const MARKUP = ['<|channel|>', '<|message|>', '<|start|>', '<|end|>', '<think>', '</think>'];
const server = createWebui({ backend });
const url = await listen(server);
const output = new URL('../test-results/', import.meta.url);
await mkdir(output, { recursive: true });
let browser;
const errors = [], completions = [], checks = [];
try {
  browser = await chromium.launch({ headless: true, executablePath: process.env.EXL3_TEST_CHROMIUM, args: ['--no-sandbox'] });
  const page = await browser.newPage();
  page.on('pageerror', e => errors.push(e.message));
  page.on('request', r => {
    if (new URL(r.url()).pathname === '/v1/chat/completions' && r.method() === 'POST') completions.push({ body: r.postDataJSON() });
  });
  page.on('response', r => {
    if (new URL(r.url()).pathname === '/v1/chat/completions') {
      const c = completions.findLast(x => x.status === undefined);
      if (c) c.status = r.status();
    }
  });
  const send = async text => { await page.locator('textarea').fill(text); await page.locator('textarea').press('Enter'); };
  const idle = () => expect(page.getByRole('button', { name: 'Send', exact: true })).toBeVisible(LONG);
  const noMarkup = async () => { for (const m of MARKUP) await expect(page.locator('body')).not.toContainText(m); };

  await page.goto(url);
  await idle();
  await send('Quanto é 17*23? Responda só com o número.');
  await expect(page.getByRole('button', { name: 'Regenerate', exact: true })).toBeVisible(LONG);
  await idle();
  await expect(page.locator('body')).toContainText('391', LONG);
  await noMarkup();
  await expect(page.getByRole('button', { name: /Reason/ }).first()).toBeVisible();
  assert.equal(completions[0].status, 200);
  assert.equal(completions[0].body.reasoning_format, 'auto');
  checks.push('turn 1: answer shown, reasoning in its block, no markup');

  await send('Agora some 9 a esse resultado. Responda só com o número.');
  await expect(page.locator('body')).toContainText('400', LONG);
  await idle();
  await noMarkup();
  const turn2 = completions.at(-1);
  assert.equal(turn2.status, 200);
  const prev = turn2.body.messages.find(m => m.role === 'assistant');
  assert.ok(prev && prev.content.includes('391'), 'turn 2 resends the first answer');
  // README: "the history resends it in that field"; turn 1 showed a reasoning block
  assert.ok(typeof prev.reasoning_content === 'string' && prev.reasoning_content.trim(), 'turn 2 resends reasoning_content');
  checks.push('turn 2: HTTP 200, history resent with reasoning_content');

  const before = completions.length;
  await send('Que horas são agora? Use a ferramenta de data e hora.');
  await page.getByRole('button', { name: 'Allow once', exact: true }).click(LONG);
  await expect.poll(() => completions.length, LONG).toBeGreaterThanOrEqual(before + 2);
  await idle();
  await noMarkup();
  const toolTurn = completions.at(-1);
  assert.equal(toolTurn.status, 200);
  const call = toolTurn.body.messages.find(m => m.role === 'assistant' && m.tool_calls)?.tool_calls[0];
  assert.equal(call?.function.name, 'get_datetime');
  const result = toolTurn.body.messages.find(m => m.role === 'tool');
  assert.ok(result?.content?.length > 0, 'tool result sent back');
  checks.push('tool call: permission prompt, get_datetime run in the browser, follow-up answer, no markup');

  assert.deepEqual(errors, [], 'no page errors');
  await page.screenshot({ path: new URL('real-browser.png', output).pathname, fullPage: true });
  await writeFile(new URL('real-browser-requests.json', output),
    JSON.stringify(completions.map(c => ({ status: c.status, messages: c.body.messages.length,
      reasoning_format: c.body.reasoning_format, tools: (c.body.tools || []).length })), null, 1));
  for (const c of checks) console.log(`ok   ${c}`);
  console.log(`PASS: ${checks.length} checks, ${completions.length} completions`);
} catch (e) {
  for (const c of checks) console.log(`ok   ${c}`);
  console.error(`FAIL: ${e.message}`);
  if (errors.length) console.error(`page errors: ${errors.join(' | ')}`);
  process.exitCode = 1;
} finally {
  await browser?.close();
  server.close();
}
