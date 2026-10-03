// Minimal MCP server for tests (Streamable HTTP, stateless), built on the SDK the UI already
// depends on. One tool per server; cors=false omits the CORS headers, so a browser can only
// reach it through the auxiliary's /cors-proxy.
import http from 'node:http';
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
const modules = resolve(import.meta.dirname, '../.cache/ui/node_modules');
const require = createRequire(resolve(modules, '@modelcontextprotocol/sdk/package.json'));
const load = path => import(pathToFileURL(require.resolve(path)).href);
const { McpServer } = await load('@modelcontextprotocol/sdk/server/mcp.js');
const { StreamableHTTPServerTransport } = await load('@modelcontextprotocol/sdk/server/streamableHttp.js');
const { z } = await load('zod');

export async function mcpServer({ name, tool, op, cors }) {
  const state = { requests: 0, calls: [], origins: [] };
  const server = http.createServer(async (req, res) => {
    state.requests++;
    state.origins.push(req.headers.origin ?? null);
    if (cors) {
      res.setHeader('access-control-allow-origin', '*');
      res.setHeader('access-control-allow-headers', '*');
      res.setHeader('access-control-allow-methods', 'GET, POST, DELETE, OPTIONS');
      res.setHeader('access-control-expose-headers', 'mcp-session-id, mcp-protocol-version');
      if (req.method === 'OPTIONS') { res.writeHead(204); return res.end(); }
    }
    if (req.method !== 'POST') { res.writeHead(405, { allow: 'POST' }); return res.end(); }
    const chunks = []; for await (const c of req) chunks.push(c);
    const body = JSON.parse(Buffer.concat(chunks).toString() || 'null');
    const mcp = new McpServer({ name, version: '1.0.0' });
    mcp.registerTool(tool, { description: `${tool} de dois números`, inputSchema: { a: z.number(), b: z.number() } },
      async ({ a, b }) => { state.calls.push({ a, b }); return { content: [{ type: 'text', text: String(op(a, b)) }] }; });
    const transport = new StreamableHTTPServerTransport({ sessionIdGenerator: undefined, enableJsonResponse: true });
    res.on('close', () => { transport.close(); mcp.close(); });
    await mcp.connect(transport);
    await transport.handleRequest(req, res, body);
  });
  await new Promise(r => server.listen(0, '127.0.0.1', r));
  const url = `http://127.0.0.1:${server.address().port}/mcp`;
  return { url, state, close: () => { server.closeAllConnections(); server.close(); } };
}
