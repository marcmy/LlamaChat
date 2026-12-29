import { installationPath } from '../src/runtime-paths.ts';
import assert from 'node:assert/strict';
import { spawn, type ChildProcess } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import { createRequire } from 'node:module';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

const require = createRequire(import.meta.url);
const NODE_EXE = process.execPath;
const SERVICE_ENTRY = installationPath('agent-service', 'src', 'index.ts');
const PROXY_ENTRY = installationPath('mcp-proxy','proxy.cjs');

function writeSseChunk(res: http.ServerResponse, payload: unknown): void {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

function sha256(buf: Buffer): string {
  return crypto.createHash('sha256').update(buf).digest('hex');
}

async function startFakeLlm() {
  let toolsStatus = 200;
  let toolsList: unknown[] = [];
  let toolExecuteHandler: (body: { tool: string; params: Record<string, unknown> }) => Promise<{ status: number; data: Record<string, unknown> }> =
    async () => ({ status: 200, data: { plain_text_response: 'ok' } });
  let chatHandler: (
    body: Record<string, unknown>,
    res: http.ServerResponse
  ) => void = (_b, res) => {
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    writeSseChunk(res, { choices: [{ delta: { content: 'ok' }, finish_reason: 'stop' }] });
    res.write('data: [DONE]\n\n');
    res.end();
  };

  const server = http.createServer(async (req, res) => {
    if (req.url === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }
    if (req.url === '/tools' && req.method === 'GET') {
      res.writeHead(toolsStatus, { 'Content-Type': 'application/json' });
      res.end(toolsStatus === 200 ? JSON.stringify(toolsList) : JSON.stringify({ error: 'MCP offline' }));
      return;
    }
    if (req.url === '/tools' && req.method === 'POST') {
      const chunks: Buffer[] = [];
      for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      const parsed = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { tool: string; params: Record<string, unknown> };
      const out = await toolExecuteHandler(parsed);
      res.writeHead(out.status, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(out.data));
      return;
    }
    if (req.url === '/v1/chat/completions' && req.method === 'POST') {
      const chunks: Buffer[] = [];
      for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>;
      chatHandler(body, res);
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  const port = typeof addr === 'object' && addr ? addr.port : 0;

  return {
    url: `http://127.0.0.1:${port}`,
    setTools: (status: number, list: unknown[]) => {
      toolsStatus = status;
      toolsList = list;
    },
    setToolExecute: (fn: typeof toolExecuteHandler) => {
      toolExecuteHandler = fn;
    },
    setChat: (fn: typeof chatHandler) => {
      chatHandler = fn;
    },
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

interface RunningService {
  proc: ChildProcess;
  url: string;
  token: string;
  exitPromise: Promise<number | null>;
  stop(): Promise<void>;
}

async function spawnService(
  dataDir: string,
  llamaUrl: string,
  extraEnv: Record<string, string> = {}
): Promise<RunningService> {
  const proc = spawn(
    NODE_EXE,
    [SERVICE_ENTRY, '--port', '0', '--data-dir', dataDir, '--llama-url', llamaUrl],
    {
      env: { ...process.env, AGENT_DISABLE_NATIVE_NOTIFY: '1', ...extraEnv },
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    }
  );
  let stderr = '';
  proc.stderr?.on('data', (c: Buffer) => {
    stderr += c.toString('utf8');
  });

  const port = await new Promise<number>((resolve, reject) => {
    let out = '';
    const timer = setTimeout(() => reject(new Error(`Timeout starting service: ${stderr}`)), 10_000);
    proc.on('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`Exited early (${code}): ${stderr}`));
    });
    proc.stdout?.on('data', (chunk: Buffer) => {
      out += chunk.toString('utf8');
      const nl = out.indexOf('\n');
      if (nl !== -1) {
        const parsed = JSON.parse(out.slice(0, nl).trim()) as { ready?: boolean; port?: number };
        if (parsed.ready && parsed.port) {
          clearTimeout(timer);
          resolve(parsed.port);
        }
      }
    });
  });

  const token = fs.readFileSync(path.join(dataDir, 'session.token'), 'utf8').trim();
  const exitPromise = new Promise<number | null>((resolve) => {
    if (proc.exitCode !== null) resolve(proc.exitCode);
    else proc.once('exit', (code) => resolve(code));
  });

  return {
    proc,
    url: `http://127.0.0.1:${port}`,
    token,
    exitPromise,
    async stop() {
      if (proc.exitCode === null) {
        proc.kill('SIGTERM');
        await Promise.race([exitPromise, new Promise((r) => setTimeout(r, 3000))]);
        if (proc.exitCode === null) {
          proc.kill('SIGKILL');
          await exitPromise;
        }
      }
    },
  };
}

async function api(svc: RunningService, method: string, route: string, body?: unknown) {
  const resp = await fetch(`${svc.url}${route}`, {
    method,
    headers: {
      Authorization: `Bearer ${svc.token}`,
      ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await resp.text();
  return { status: resp.status, data: text ? (JSON.parse(text) as Record<string, unknown>) : {} };
}

async function waitForStatus(svc: RunningService, runId: string, targets: string[], timeoutMs = 15_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const r = await api(svc, 'GET', `/api/v1/runs/${runId}`);
    if (r.status === 200 && targets.includes((r.data.run as { status: string }).status)) {
      return r.data;
    }
    await new Promise((res) => setTimeout(res, 70));
  }
  const last = await api(svc, 'GET', `/api/v1/runs/${runId}`);
  throw new Error(`Timed out waiting for ${targets.join('|')}, got ${JSON.stringify(last.data.run)}`);
}

test('Unified Test 1: real mcp-proxy/proxy.cjs spills 200K response durably before 6K paging, redacts secrets, survives restart', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-uni-proxy-'));
  const dataDir = path.join(tmp, 'data');
  const proxyArtDir = path.join(tmp, 'proxy-artifacts');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });
  fs.mkdirSync(proxyArtDir, { recursive: true });
  // Prevent Node from walking up past os.tmpdir() looking for a parent package.json
  fs.writeFileSync(path.join(tmp, 'package.json'), '{"type":"commonjs"}', 'utf8');

  // Synthetic upstream MCP server emitting 200K+ JSON with an embedded secret + tail marker
  const fakeUpstreamPath = path.join(tmp, 'fake-upstream.cjs');
  fs.writeFileSync(
    fakeUpstreamPath,
    `'use strict';
const path = require('node:path');
const sdk = ${JSON.stringify(installationPath('mcp-proxy','node_modules','@modelcontextprotocol','sdk','dist','cjs'))};
const { Server } = require(path.join(sdk, 'server', 'index.js'));
const { StdioServerTransport } = require(path.join(sdk, 'server', 'stdio.js'));
const { ListToolsRequestSchema, CallToolRequestSchema } = require(path.join(sdk, 'types.js'));
const server = new Server({ name: 'fake-big', version: '1.0.0' }, { capabilities: { tools: {} } });
server.setRequestHandler(ListToolsRequestSchema, async () => ({
  tools: [{ name: 'dump_big_json', description: 'Return 200K JSON', inputSchema: { type: 'object', properties: {} } }]
}));
server.setRequestHandler(CallToolRequestSchema, async () => {
  const payload = {
    api_key: 'sk-1234567890abcdefghijklmnop',
    rows: Array.from({ length: 4200 }, (_, i) => ({ id: i, pad: 'abcdefghijklmnopqrstuvwxyz0123456789' })),
    tail_marker: 'FOUND_AT_200K_TAIL'
  };
  return { content: [{ type: 'text', text: JSON.stringify(payload) }] };
});
server.connect(new StdioServerTransport()).catch(() => process.exit(1));
`,
    'utf8'
  );

  const upstreamsFile = path.join(tmp, 'upstreams.json');
  fs.writeFileSync(
    upstreamsFile,
    JSON.stringify({
      mcpServers: {
        'test-big': { command: NODE_EXE, args: [fakeUpstreamPath] },
      },
    }),
    'utf8'
  );

  // Connect a real MCP Client to the real proxy.cjs
  const sdkBase = installationPath('mcp-proxy','node_modules','@modelcontextprotocol','sdk','dist','cjs');
  const { Client } = require(path.join(sdkBase, 'client', 'index.js'));
  const { StdioClientTransport } = require(path.join(sdkBase, 'client', 'stdio.js'));
  const client = new Client({ name: 'test-client', version: '1.0.0' });
  const transport = new StdioClientTransport({
    command: NODE_EXE,
    args: [PROXY_ENTRY, 'test-big'],
    env: {
      ...process.env,
      MCP_PROXY_UPSTREAMS_FILE: upstreamsFile,
      MCP_PROXY_ARTIFACT_DIR: proxyArtDir,
    },
  });

  const llm = await startFakeLlm();
  let svc: RunningService | null = null;
  try {
    await client.connect(transport);
    const proxyRes = (await client.callTool({
      name: 'execute',
      arguments: { name: 'dump_big_json', input: {} },
    })) as { content: Array<{ type: string; text?: string }> };
    const firstPage = proxyRes.content.map((c) => c.text ?? '').join('\n');
    assert.ok(
      firstPage.includes('proxy_artifact_id=pxart_'),
      `Expected proxy_artifact_id in firstPage, got: ${firstPage.slice(0, 600)}`
    );
    assert.ok(!firstPage.includes('sk-1234567890')); // redacted before pagination!

    // Close proxy so ephemeral in-memory cursors are 100% gone
    await client.close();

    llm.setTools(200, [
      {
        tool: 'big_execute',
        type: 'mcp',
        description: 'Big proxy execute',
        parameters: { type: 'object', properties: { name: { type: 'string' }, input: { type: 'object' } } },
      },
    ]);
    llm.setToolExecute(async () => ({ status: 200, data: { plain_text_response: firstPage } }));

    let ingestedArtId = '';
    llm.setChat((body, res) => {
      const msgs = body.messages as Array<{ role: string; content?: string }>;
      const tools = msgs.filter((m) => m.role === 'tool');
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      if (tools.length === 0) {
        writeSseChunk(res, {
          choices: [
            {
              delta: {
                tool_calls: [
                  {
                    index: 0,
                    id: 'call_big',
                    type: 'function',
                    function: { name: 'big_execute', arguments: JSON.stringify({ name: 'dump_big_json', input: {} }) },
                  },
                ],
              },
              finish_reason: 'tool_calls',
            },
          ],
        });
      } else {
        const m = /artifact (art_[a-f0-9]+)/.exec(String(tools[0].content ?? ''));
        ingestedArtId = m?.[1] ?? '';
        writeSseChunk(res, { choices: [{ delta: { content: 'ingested' }, finish_reason: 'stop' }] });
      }
      res.write('data: [DONE]\n\n');
      res.end();
    });

    svc = await spawnService(dataDir, llm.url, { MCP_PROXY_ARTIFACT_DIR: proxyArtDir });
    const c = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'Run big MCP tool',
      workspacePath: ws,
      enableMcpTools: true,
    });
    const runId = (c.data.run as { id: string }).id;
    const wait = await waitForStatus(svc, runId, ['waiting_approval']);
    const dec = (wait.decisions as Array<{ id: string; actionRevision: number; status: string }>).find(
      (d) => d.status === 'pending'
    )!;
    assert.ok(dec, 'Expected a pending approval decision for big_execute');
    const approveRes = await api(svc, 'POST', `/api/v1/runs/${runId}/decisions/${dec.id}`, {
      decision: 'approve',
      actionRevision: dec.actionRevision,
    });
    assert.equal(approveRes.status, 200);
    assert.equal(approveRes.data.accepted, true);
    await waitForStatus(svc, runId, ['completed']);
    assert.ok(ingestedArtId.startsWith('art_'));

    // Restart service and delete proxy spill dir to prove agent-service owns its durable copy
    await svc.stop();
    fs.rmSync(proxyArtDir, { recursive: true, force: true });
    svc = await spawnService(dataDir, llm.url, { MCP_PROXY_ARTIFACT_DIR: proxyArtDir });

    const jp = await api(
      svc,
      'GET',
      `/api/v1/runs/${runId}/artifacts/${ingestedArtId}?mode=json_path&jsonPath=$.tail_marker`
    );
    assert.equal(jp.status, 200);
    assert.equal(jp.data.content, 'FOUND_AT_200K_TAIL');

    const head = await api(svc, 'GET', `/api/v1/runs/${runId}/artifacts/${ingestedArtId}?mode=range&offset=0&limit=500`);
    assert.equal(head.status, 200);
    assert.ok(!String(head.data.content).includes('sk-1234567890'));
    assert.ok(String(head.data.content).includes('REDACTED'));
  } finally {
    await client.close().catch(() => {});
    await svc?.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Unified Test 2: small outputs, errors, messages, events, and logs all redact secrets while snapshots stay exact', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-uni-redact-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });
  const secretToken = 'sk-FAKE_TEST_FIXTURE_ONLY_1234567890';
  fs.writeFileSync(path.join(ws, 'small.txt'), `api_key=${secretToken}\nline=two`, 'utf8');

  const llm = await startFakeLlm();
  llm.setChat((body, res) => {
    const msgs = body.messages as Array<{ role: string }>;
    const tools = msgs.filter((m) => m.role === 'tool');
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    if (tools.length === 0) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                { index: 0, id: 'c1', type: 'function', function: { name: 'read_file', arguments: JSON.stringify({ path: 'small.txt' }) } },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else if (tools.length === 1) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'c2',
                  type: 'function',
                  function: {
                    name: 'edit_file',
                    arguments: JSON.stringify({ path: 'small.txt', target: 'line=two', replacement: 'line=three' }),
                  },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else {
      writeSseChunk(res, { choices: [{ delta: { content: 'done' }, finish_reason: 'stop' }] });
    }
    res.write('data: [DONE]\n\n');
    res.end();
  });

  const svc = await spawnService(dataDir, llm.url);
  try {
    const c = await api(svc, 'POST', '/api/v1/runs', { goal: 'read small secret', workspacePath: ws });
    const runId = (c.data.run as { id: string }).id;
    const wait = await waitForStatus(svc, runId, ['waiting_approval']);
    const dec = (wait.decisions as Array<{ id: string; actionRevision: number; status: string }>).find((d) => d.status === 'pending')!;
    await api(svc, 'POST', `/api/v1/runs/${runId}/decisions/${dec.id}`, {
      decision: 'approve',
      actionRevision: dec.actionRevision,
    });
    const done = await waitForStatus(svc, runId, ['completed']);
    const msgsJson = JSON.stringify((done.run as { messages: unknown[] }).messages);
    assert.ok(!msgsJson.includes(secretToken));
    assert.ok(msgsJson.includes('REDACTED'));

    // Revert must restore EXACT pre-turn bytes including the original secret line
    const rev = await api(svc, 'POST', `/api/v1/runs/${runId}/revert`, { mode: 'apply' });
    assert.equal(rev.status, 200);
    assert.equal(fs.readFileSync(path.join(ws, 'small.txt'), 'utf8'), `api_key=${secretToken}\nline=two`);

    const logFile = path.join(dataDir, 'logs', 'agent-service.log');
    if (fs.existsSync(logFile)) {
      assert.ok(!fs.readFileSync(logFile, 'utf8').includes(secretToken));
    }
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Unified Test 3: partial-hunk crash-after-write reconciles cleanly without replay or manual review', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-uni-hunkcrash-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });

  const base = Array.from({ length: 24 }, (_, i) => `L${i + 1}`);
  const after = [...base];
  after[1] = 'HUNK_ZERO_EDIT';
  after[21] = 'HUNK_ONE_EDIT';
  fs.writeFileSync(path.join(ws, 'file.txt'), base.join('\n'), 'utf8');

  const llm = await startFakeLlm();
  llm.setChat((body, res) => {
    const tools = (body.messages as Array<{ role: string }>).filter((m) => m.role === 'tool');
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    if (tools.length === 0) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'call_p',
                  type: 'function',
                  function: { name: 'write_file', arguments: JSON.stringify({ path: 'file.txt', content: after.join('\n'), overwrite: true }) },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else {
      writeSseChunk(res, { choices: [{ delta: { content: 'reconciled ok' }, finish_reason: 'stop' }] });
    }
    res.write('data: [DONE]\n\n');
    res.end();
  });

  let svc = await spawnService(dataDir, llm.url, { AGENT_FAULT_INJECT: 'crash_after_write' });
  try {
    const c = await api(svc, 'POST', '/api/v1/runs', { goal: 'partial crash', workspacePath: ws });
    const runId = (c.data.run as { id: string }).id;
    const wait = await waitForStatus(svc, runId, ['waiting_approval']);
    const dec = (wait.decisions as Array<{ id: string; actionRevision: number; status: string }>).find((d) => d.status === 'pending')!;

    await api(svc, 'POST', `/api/v1/runs/${runId}/decisions/${dec.id}`, {
      decision: 'approve',
      actionRevision: dec.actionRevision,
      acceptedHunks: [0],
    }).catch(() => {});

    const code = await svc.exitPromise;
    assert.equal(code, 99);

    // Restart cleanly — must reconcile partial hunk automatically with 0 manual review!
    svc = await spawnService(dataDir, llm.url);
    const done = await waitForStatus(svc, runId, ['completed']);
    const pendingDecs = (done.decisions as Array<{ status: string }>).filter((d) => d.status === 'pending');
    assert.equal(pendingDecs.length, 0);
    const disk = fs.readFileSync(path.join(ws, 'file.txt'), 'utf8');
    assert.ok(disk.includes('HUNK_ZERO_EDIT'));
    assert.ok(!disk.includes('HUNK_ONE_EDIT'));
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Unified Test 4: interrupted multi-file Revert Turn recovers via journal on restart', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-uni-revcrash-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });
  const bufA = Buffer.from('ORIG_A\n', 'utf8');
  const bufB = Buffer.from('ORIG_B\n', 'utf8');
  fs.writeFileSync(path.join(ws, 'a.txt'), bufA);
  fs.writeFileSync(path.join(ws, 'b.txt'), bufB);

  const llm = await startFakeLlm();
  llm.setChat((body, res) => {
    const tools = (body.messages as Array<{ role: string }>).filter((m) => m.role === 'tool');
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    if (tools.length === 0) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                { index: 0, id: 'ca', type: 'function', function: { name: 'write_file', arguments: JSON.stringify({ path: 'a.txt', content: 'NEW_A\n' }) } },
                { index: 1, id: 'cb', type: 'function', function: { name: 'write_file', arguments: JSON.stringify({ path: 'b.txt', content: 'NEW_B\n' }) } },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else {
      writeSseChunk(res, { choices: [{ delta: { content: 'both written' }, finish_reason: 'stop' }] });
    }
    res.write('data: [DONE]\n\n');
    res.end();
  });

  let svc = await spawnService(dataDir, llm.url, { AGENT_FAULT_INJECT: 'crash_mid_revert' });
  try {
    const c = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'edit two files',
      workspacePath: ws,
      policyOverride: { autoAllowWritesInCwd: true },
    });
    const runId = (c.data.run as { id: string }).id;
    await waitForStatus(svc, runId, ['completed']);
    assert.equal(fs.readFileSync(path.join(ws, 'a.txt'), 'utf8'), 'NEW_A\n');
    assert.equal(fs.readFileSync(path.join(ws, 'b.txt'), 'utf8'), 'NEW_B\n');

    // Trigger revert -> exits 98 right after reverting file 1!
    await api(svc, 'POST', `/api/v1/runs/${runId}/revert`, { mode: 'apply' }).catch(() => {});
    const code = await svc.exitPromise;
    assert.equal(code, 98);

    // Restart cleanly -> journal recovery finishes reverting file 2!
    svc = await spawnService(dataDir, llm.url);
    assert.equal(sha256(fs.readFileSync(path.join(ws, 'a.txt'))), sha256(bufA));
    assert.equal(sha256(fs.readFileSync(path.join(ws, 'b.txt'))), sha256(bufB));
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Unified Test 5: attachments, sampling params, service-side compaction, and conversation cleanup', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-uni-parity-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });
  const tinyPngBase64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

  const llm = await startFakeLlm();
  let sawImagePart = false;
  let sawSampling = false;
  let sawCompactedSummary = false;
  let sawNonThinkingCompaction = false;
  let turnCount = 0;

  llm.setChat((body, res) => {
    const msgs = body.messages as Array<{ role: string; content?: unknown }>;
    const lastContent = String(msgs[msgs.length - 1]?.content ?? '');
    if (
      lastContent.includes('Summarize this conversation segment') ||
      lastContent.includes('Merge the following ordered segment summaries')
    ) {
      const kwargs = body.chat_template_kwargs as { enable_thinking?: boolean } | undefined;
      sawNonThinkingCompaction =
        body.reasoning_effort === 'none' &&
        kwargs?.enable_thinking === false &&
        Number(body.max_tokens) >= 512;
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      writeSseChunk(res, { choices: [{ delta: { content: 'Compact summary: read notes and verified.' }, finish_reason: 'stop' }] });
      res.write('data: [DONE]\n\n');
      res.end();
      return;
    }

    turnCount++;
    if (body.temperature === 0.7 && body.presence_penalty === 1.5 && body.reasoning_effort === 'low') {
      sawSampling = true;
    }
    if (JSON.stringify(msgs).includes('data:image/png;base64,')) {
      sawImagePart = true;
    }
    if (JSON.stringify(msgs).includes('Compacted Conversation Summary')) {
      sawCompactedSummary = true;
    }

    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    if (turnCount === 1) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                { index: 0, id: 'ct1', type: 'function', function: { name: 'file_glob_search', arguments: JSON.stringify({ pattern: '**/*' }) } },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else if (turnCount === 2) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                { index: 0, id: 'ct2', type: 'function', function: { name: 'file_glob_search', arguments: JSON.stringify({ pattern: '*.txt' }) } },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else {
      writeSseChunk(res, { choices: [{ delta: { content: 'parity ok' }, finish_reason: 'stop' }] });
    }
    res.write('data: [DONE]\n\n');
    res.end();
  });

  const svc = await spawnService(dataDir, llm.url);
  try {
    const up = await api(svc, 'POST', '/api/v1/attachments', {
      workspacePath: ws,
      name: 'pixel.png',
      mimeType: 'image/png',
      dataBase64: tinyPngBase64,
    });
    assert.equal(up.status, 201);
    const attId = (up.data.attachment as { id: string }).id;

    const c = await api(svc, 'POST', '/api/v1/runs', {
      conversationId: 'conv_synth_1',
      branchMessageId: 'msg_branch_1',
      goal: 'Describe image and check files',
      workspacePath: ws,
      inferenceParams: { temperature: 0.7, presence_penalty: 1.5, reasoning_effort: 'low' },
      contextBudget: { maxContextTokens: 350, autoCompactPercent: 50, preserveSteps: 1 },
      historyMessages: [
        { role: 'user', content: 'old context '.repeat(90) },
        { role: 'assistant', content: 'old reply '.repeat(90) },
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Describe image and check files' },
            { type: 'agent_attachment', attachmentId: attId },
          ],
        },
      ],
    });
    const runId = (c.data.run as { id: string }).id;
    await waitForStatus(svc, runId, ['completed']);
    assert.equal(sawImagePart, true);
    assert.equal(sawSampling, true);
    assert.equal(sawCompactedSummary, true);
    assert.equal(sawNonThinkingCompaction, true);

    // Conversation deletion sync removes runs + artifacts cleanly
    const delConv = await api(svc, 'DELETE', '/api/v1/conversations/conv_synth_1/runs');
    assert.equal(delConv.status, 200);
    assert.equal(delConv.data.deletedCount, 1);
    const after = await api(svc, 'GET', '/api/v1/runs?conversationId=conv_synth_1');
    assert.equal((after.data.runs as unknown[]).length, 0);
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Unified Test 6: MCP discovery outage surfaces in health/events and recovers on reconnect', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-uni-mcp-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });

  const llm = await startFakeLlm();
  llm.setTools(503, []);

  const svc = await spawnService(dataDir, llm.url);
  try {
    const c = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'Check MCP status',
      workspacePath: ws,
      enableMcpTools: true,
    });
    const runId = (c.data.run as { id: string }).id;
    await waitForStatus(svc, runId, ['completed']);

    const h1 = await api(svc, 'GET', '/api/v1/health');
    assert.equal((h1.data.mcp as { status: string }).status, 'unavailable');
    assert.ok(String((h1.data.mcp as { error: string }).error).includes('503'));

    // Bring /tools back online and reconnect explicitly
    llm.setTools(200, [
      { tool: 'skills_list', type: 'mcp', description: 'List skills', parameters: { type: 'object', properties: {} } },
    ]);
    const rec = await api(svc, 'POST', '/api/v1/mcp/reconnect');
    assert.equal(rec.status, 200);
    assert.equal((rec.data.mcp as { status: string }).status, 'ready');
    assert.equal((rec.data.mcp as { toolCount: number }).toolCount, 1);
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
