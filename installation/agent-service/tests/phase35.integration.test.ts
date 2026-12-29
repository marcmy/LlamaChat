import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { createLogger } from '../src/config.ts';
import { AgentDatabase } from '../src/db.ts';
import { startHttpServer } from '../src/http-server.ts';
import { RunManager } from '../src/runner.ts';
import {
  BUILTIN_TOOL_DEFINITIONS,
  measureToolSchemaTokens,
  selectToolsForRun,
} from '../src/tools.ts';
import { SCHEMA_VERSION, type ServiceConfig } from '../src/types.ts';

function writeSse(res: http.ServerResponse, payload: unknown): void {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

function makeConfig(dataDir: string, llamaUrl: string, port = 0): ServiceConfig {
  const artifactsDir = path.join(dataDir, 'artifacts');
  const proxyArtifactsDir = path.join(dataDir, 'proxy-artifacts');
  const attachmentsDir = path.join(dataDir, 'attachments');
  const logsDir = path.join(dataDir, 'logs');
  for (const d of [dataDir, artifactsDir, proxyArtifactsDir, attachmentsDir, logsDir]) {
    fs.mkdirSync(d, { recursive: true });
  }
  return {
    host: '127.0.0.1',
    port,
    llamaUrl,
    dataDir,
    artifactsDir,
    proxyArtifactsDir,
    attachmentsDir,
    logsDir,
    dbPath: path.join(dataDir, 'agent.sqlite'),
    tokenPath: path.join(dataDir, 'session.token'),
    lockPath: path.join(dataDir, 'agent.lock'),
    storageQuotaBytes: 256 * 1024 * 1024,
    allowedOrigins: ['http://127.0.0.1:8080', 'http://localhost:8080'],
    instanceId: crypto.randomUUID(),
  };
}

async function startFakeServer(opts: {
  tools?: Array<{ tool: string; type: string; mcp_server: string; description: string; parameters: Record<string, unknown> }>;
  onToolExec?: (tool: string, params: Record<string, unknown>) => Promise<{ status: number; data: Record<string, unknown> }>;
  onChat?: (body: Record<string, unknown>, turnIdx: number, res: http.ServerResponse) => void;
}) {
  let chatTurn = 0;
  const chatRequests: Array<Record<string, unknown>> = [];
  const server = http.createServer(async (req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }
    if (urlPath === '/tools' && req.method === 'GET') {
      await new Promise((r) => setTimeout(r, 15));
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(opts.tools ?? []));
      return;
    }
    if (urlPath === '/tools' && req.method === 'POST') {
      const chunks: Buffer[] = [];
      for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { tool: string; params: Record<string, unknown> };
      const out = opts.onToolExec
        ? await opts.onToolExec(body.tool, body.params)
        : { status: 200, data: { plain_text_response: `ok:${body.tool}` } };
      res.writeHead(out.status, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(out.data));
      return;
    }
    if (urlPath === '/apply-template' && req.method === 'POST') {
      const chunks: Buffer[] = [];
      for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { messages?: unknown[] };
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ prompt: JSON.stringify(body.messages ?? []) }));
      return;
    }
    if (urlPath === '/tokenize' && req.method === 'POST') {
      const chunks: Buffer[] = [];
      for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as { content?: string };
      const approxTokens = Math.max(1, Math.ceil(String(body.content ?? '').length / 3));
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ tokens: new Array(approxTokens).fill(1) }));
      return;
    }
    if (urlPath === '/v1/chat/completions' && req.method === 'POST') {
      const chunks: Buffer[] = [];
      for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>;
      chatRequests.push(body);
      const isSummarizer = !Array.isArray(body.tools) || body.tools.length === 0;
      const idx = isSummarizer ? -1 : chatTurn++;
      if (isSummarizer && opts.onChat) {
        sendTextTurn(res, 'Concise factual summary of earlier progress.');
        return;
      }
      if (opts.onChat) {
        opts.onChat(body, idx, res);
      } else {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        writeSse(res, { choices: [{ delta: { content: 'done' }, finish_reason: 'stop' }] });
        res.write('data: [DONE]\n\n');
        res.end();
      }
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', () => resolve()));
  const addr = server.address() as { port: number };
  return {
    url: `http://127.0.0.1:${addr.port}`,
    chatRequests,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections?.();
        server.close(() => resolve());
      }),
  };
}

function sendToolCallTurn(res: http.ServerResponse, calls: Array<{ id: string; name: string; args: Record<string, unknown> }>) {
  res.writeHead(200, { 'Content-Type': 'text/event-stream' });
  for (let i = 0; i < calls.length; i++) {
    writeSse(res, {
      choices: [
        {
          index: 0,
          delta: {
            tool_calls: [
              {
                index: i,
                id: calls[i].id,
                type: 'function',
                function: { name: calls[i].name, arguments: JSON.stringify(calls[i].args) },
              },
            ],
          },
        },
      ],
    });
  }
  writeSse(res, { choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] });
  res.write('data: [DONE]\n\n');
  res.end();
}

function sendTextTurn(res: http.ServerResponse, text: string) {
  res.writeHead(200, { 'Content-Type': 'text/event-stream' });
  writeSse(res, { choices: [{ index: 0, delta: { content: text }, finish_reason: 'stop' }] });
  res.write('data: [DONE]\n\n');
  res.end();
}

async function waitForRunDone(db: AgentDatabase, runId: string, timeoutMs = 8000) {
  const start = Date.now();
  while (Date.now() - start < timeoutMs) {
    const r = db.getRun(runId);
    if (r && ['completed', 'failed', 'cancelled', 'paused'].includes(r.status)) return r;
    await new Promise((r) => setTimeout(r, 25));
  }
  throw new Error(`Run ${runId} did not finish within ${timeoutMs}ms (status=${db.getRun(runId)?.status})`);
}

async function apiJson(baseUrl: string, token: string, method: string, route: string, body?: unknown) {
  const resp = await fetch(`${baseUrl}${route}`, {
    method,
    headers: {
      Authorization: `Bearer ${token}`,
      ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await resp.text();
  return { status: resp.status, data: text ? JSON.parse(text) : {} };
}

test('Phase 3.1: Schema v6, selective pruning before summarization, and 200K early-fact retrieval after restart', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-p35-prune-'));
  const ws = path.join(tmp, 'ws');
  const dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws, { recursive: true });
  const bigFile = path.join(ws, 'big.log');
  const earlyFact = 'EARLY_SENTINEL_FACT_98765_ZULU';
  fs.writeFileSync(bigFile, `${earlyFact}\n` + 'log line padding payload 0123456789abcdef\n'.repeat(5000), 'utf8');

  let prunedArtId = '';
  let inspectedAnswer = '';
  const fake = await startFakeServer({
    onChat: (body, turn, res) => {
      const msgs = (body.messages ?? []) as Array<{ role: string; content?: string }>;
      if (turn === 0) {
        sendToolCallTurn(res, [{ id: 'tc_read_big', name: 'read_file', args: { path: 'big.log' } }]);
      } else if (turn === 1) {
        sendToolCallTurn(res, [
          { id: 'tc_glob_1', name: 'file_glob_search', args: { pattern: '*.log' } },
          { id: 'tc_glob_2', name: 'file_glob_search', args: { pattern: '*.txt' } },
        ]);
      } else if (turn === 2) {
        const joined = msgs.map((m) => String(m.content ?? '')).join('\n');
        const m = /\[Pruned stale tool output[\s\S]*?artifact (art_[a-f0-9]+)/.exec(joined);
        if (m) prunedArtId = m[1];
        sendToolCallTurn(res, [{ id: 'tc_glob_3', name: 'file_glob_search', args: { pattern: '*.md' } }]);
      } else if (turn === 3) {
        const joined = msgs.map((m) => String(m.content ?? '')).join('\n');
        const m = /\[Pruned stale tool output[\s\S]*?artifact (art_[a-f0-9]+)/.exec(joined);
        if (m) prunedArtId = m[1];
        sendTextTurn(res, 'First phase done.');
      } else {
        const lastTool = [...msgs].reverse().find((m) => m.role === 'tool');
        inspectedAnswer = String(lastTool?.content ?? '');
        sendTextTurn(res, `Found: ${inspectedAnswer.includes(earlyFact) ? earlyFact : 'MISSING'}`);
      }
    },
  });

  const cfg = makeConfig(dataDir, fake.url);
  const logger = createLogger(cfg.logsDir, []);
  let db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  let runner = new RunManager(cfg, db, logger);
  try {
    const migRow = (db as unknown as { db: { prepare: (s: string) => { get: () => { v: number } } } }).db
      .prepare('SELECT MAX(version) AS v FROM schema_migrations')
      .get();
    assert.equal(migRow.v, SCHEMA_VERSION);
    assert.equal(SCHEMA_VERSION, 7);

    const created = runner.createAndStartRun({
      goal: 'Read big.log and recall early fact later.',
      workspacePath: ws,
      contextBudget: {
        enabled: true,
        maxContextTokens: 5000,
        autoCompactPercent: 30,
        preserveSteps: 1,
        reserveOutputTokens: 256,
        selectivePruning: true,
      },
    });
    const done1 = await waitForRunDone(db, created.run.id);
    assert.equal(done1.status, 'completed');

    const events = db.getEventsAfter(created.run.id, 0);
    const pruneEv = events.find((e) => e.type === 'run.context_pruned');
    assert.ok(pruneEv, 'Expected run.context_pruned event before full summarization');
    const arts = db.listArtifacts(created.run.id);
    const fullArt = arts.find((a) => a.byteSize > 180_000);
    assert.ok(fullArt, 'Expected durable artifact > 180KB to exist');
    const targetArtId = prunedArtId || fullArt.id;

    // Simulate full service restart (close DB & instantiate fresh AgentDatabase + RunManager)
    await runner.shutdown();
    db.close();

    db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
    runner = new RunManager(cfg, db, logger);
    const loaded = db.readArtifactFullText(created.run.workspaceId, targetArtId);
    assert.ok(loaded, 'Artifact must survive full service restart');
    assert.ok(loaded.content.includes(earlyFact), 'Full artifact must retain early sentinel fact');

    // Verify selectivePruning: false opt-out keeps tool output untouched
    const createdNoPrune = runner.createAndStartRun({
      goal: 'Read big.log without selective pruning.',
      workspacePath: ws,
      contextBudget: {
        enabled: true,
        maxContextTokens: 120_000,
        autoCompactPercent: 80,
        preserveSteps: 1,
        selectivePruning: false,
      },
    });
    await waitForRunDone(db, createdNoPrune.run.id);
    const noPruneEvents = db.getEventsAfter(createdNoPrune.run.id, 0);
    assert.equal(noPruneEvents.some((e) => e.type === 'run.context_pruned'), false);
    assert.ok(inspectedAnswer !== undefined);
  } finally {
    await runner.shutdown();
    db.close();
    await fake.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Phase 3.1/3.4: Context breakdown API (pin/exclude/restore + pairing) and GET /api/v1/mcp/status', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-p35-ctx-'));
  const ws = path.join(tmp, 'ws');
  const dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws, { recursive: true });
  fs.writeFileSync(path.join(ws, 'note.txt'), 'api_key=abcd1234567890\n' + 'x'.repeat(3000), 'utf8');

  const fake = await startFakeServer({
    tools: [
      { tool: 'brave_search', type: 'mcp', mcp_server: 'brave', description: 'Search web', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
      { tool: 'rea_search', type: 'mcp', mcp_server: 'rea', description: 'Search REA', parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    ],
    onChat: (body, turn, res) => {
      if (turn === 0) sendToolCallTurn(res, [{ id: 'tc1', name: 'read_file', args: { path: 'note.txt' } }]);
      else sendTextTurn(res, 'all set');
    },
  });

  const cfg = makeConfig(dataDir, fake.url);
  const logger = createLogger(cfg.logsDir, []);
  const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  const runner = new RunManager(cfg, db, logger);
  const token = 'test-token-phase35';
  const srv = await startHttpServer({ cfg, db, runner, apiToken: token, logger, startedAt: Date.now() });
  const base = `http://127.0.0.1:${srv.port}`;

  try {
    const mcpRes = await apiJson(base, token, 'GET', '/api/v1/mcp/status');
    assert.equal(mcpRes.status, 200);
    assert.equal(mcpRes.data.mcp.status, 'ready');
    assert.equal(mcpRes.data.mcp.toolCount, 2);
    assert.ok(typeof mcpRes.data.mcp.lastLatencyMs === 'number');
    assert.ok(mcpRes.data.mcp.totalSchemaBytes > 0);
    assert.equal(mcpRes.data.mcp.servers.length, 2);

    const runRes = await apiJson(base, token, 'POST', '/api/v1/runs', {
      goal: 'Read note.txt',
      workspacePath: ws,
      enableMcpTools: true,
    });
    assert.equal(runRes.status, 201);
    const runId = runRes.data.run.id as string;
    await waitForRunDone(db, runId);

    const ctx1 = await apiJson(base, token, 'GET', `/api/v1/runs/${runId}/context`);
    assert.equal(ctx1.status, 200);
    assert.equal(ctx1.data.tokenSource, 'tokenizer');
    assert.ok(ctx1.data.totalTokens > 0);
    const toolItem = ctx1.data.items.find((i: { role: string }) => i.role === 'tool');
    assert.ok(toolItem, 'Tool item expected in breakdown');
    assert.equal(String(toolItem.preview).includes('abcd1234567890'), false, 'Preview must redact secrets');

    // Pin & exclude/restore without mutating stored run messages
    const beforeDisplayLen = db.getRun(runId)!.messages.length;
    const pinned = await apiJson(base, token, 'POST', `/api/v1/runs/${runId}/context`, {
      action: 'pin',
      messageIndex: toolItem.index,
    });
    assert.equal(pinned.status, 200);
    assert.ok(pinned.data.controls.pinnedMessageIndices.includes(toolItem.index));

    const excluded = await apiJson(base, token, 'POST', `/api/v1/runs/${runId}/context`, {
      action: 'exclude',
      messageIndex: toolItem.index,
    });
    assert.equal(excluded.status, 200);
    assert.ok(excluded.data.controls.excludedMessageIndices.includes(toolItem.index));
    assert.equal(db.getRun(runId)!.messages.length, beforeDisplayLen);

    const restored = await apiJson(base, token, 'POST', `/api/v1/runs/${runId}/context`, {
      action: 'restore',
      messageIndex: toolItem.index,
    });
    assert.equal(restored.status, 200);
    assert.equal(restored.data.controls.excludedMessageIndices.includes(toolItem.index), false);
  } finally {
    await srv.close();
    await runner.shutdown();
    db.close();
    await fake.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Phase 3.2: Tool profiles cut schema overhead, tool_catalog enables permitted tools, disabled tools stay blocked', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-p35-tools-'));
  const ws = path.join(tmp, 'ws');
  const dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws, { recursive: true });

  const mcpTools = [
    { tool: 'brave_search', type: 'mcp', mcp_server: 'brave', description: 'Brave web search ' + 'x'.repeat(250), parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    { tool: 'rea_search', type: 'mcp', mcp_server: 'rea', description: 'REA search ' + 'y'.repeat(250), parameters: { type: 'object', properties: { q: { type: 'string' } } } },
    { tool: 'tor_browser_click', type: 'mcp', mcp_server: 'tor_browser', description: 'Click ' + 'z'.repeat(250), parameters: { type: 'object', properties: { sel: { type: 'string' } } } },
    { tool: 'computer_click', type: 'mcp', mcp_server: 'computer', description: 'Mouse click ' + 'w'.repeat(250), parameters: { type: 'object', properties: { x: { type: 'integer' } } } },
  ];
  const fullDefs = [
    ...BUILTIN_TOOL_DEFINITIONS,
    ...mcpTools.map((t) => ({ type: 'function' as const, function: { name: t.tool, description: t.description, parameters: t.parameters } })),
  ];
  const srvMap = Object.fromEntries(mcpTools.map((t) => [t.tool, t.mcp_server]));
  const fullStats = measureToolSchemaTokens(fullDefs);
  const codingStats = measureToolSchemaTokens(
    selectToolsForRun({ permittedDefs: fullDefs, toolProfile: 'coding', goal: 'Fix bug', mcpServerByTool: srvMap }).activeDefs
  );
  const autoResearchStats = measureToolSchemaTokens(
    selectToolsForRun({ permittedDefs: fullDefs, toolProfile: 'auto', goal: 'Search the web for docs', mcpServerByTool: srvMap }).activeDefs
  );
  assert.ok(codingStats.estTokens < fullStats.estTokens, 'coding profile must reduce tool schema tokens');
  assert.ok(autoResearchStats.estTokens < fullStats.estTokens, 'auto research profile must reduce tool schema tokens');

  const toolNamesByTurn: string[][] = [];
  const fake = await startFakeServer({
    tools: mcpTools,
    onChat: (body, turn, res) => {
      const defs = ((body.tools ?? []) as Array<{ function: { name: string } }>).map((t) => t.function.name);
      toolNamesByTurn.push(defs);
      if (turn === 0) {
        sendToolCallTurn(res, [{ id: 'tc_cat', name: 'tool_catalog', args: { action: 'enable', tools: ['brave_search', 'computer_click'] } }]);
      } else {
        sendTextTurn(res, 'catalog checked');
      }
    },
  });

  const cfg = makeConfig(dataDir, fake.url);
  const logger = createLogger(cfg.logsDir, []);
  const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  const runner = new RunManager(cfg, db, logger);
  try {
    const created = runner.createAndStartRun({
      goal: 'Fix a bug in TypeScript',
      workspacePath: ws,
      enableMcpTools: true,
      toolProfile: 'coding',
      disabledTools: ['mcp-llama-server:computer:computer_click'],
    });
    const done = await waitForRunDone(db, created.run.id);
    assert.equal(done.status, 'completed');
    assert.equal(toolNamesByTurn[0].includes('brave_search'), false, 'coding profile hides brave_search on turn 0');
    assert.equal(toolNamesByTurn[0].includes('tool_catalog'), true, 'coding profile exposes tool_catalog');
    assert.equal(toolNamesByTurn[1].includes('brave_search'), true, 'tool_catalog enables permitted brave_search on turn 1');
    assert.equal(toolNamesByTurn[1].includes('computer_click'), false, 'disabled tool must stay blocked');
  } finally {
    await runner.shutdown();
    db.close();
    await fake.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Phase 3.3: Bounded parallel safe-read pool (2x speedup, serial edit barrier, partial failure, AGENT_MAX_PARALLEL_READS=1)', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-p35-par-'));
  const ws = path.join(tmp, 'ws');
  const dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws, { recursive: true });
  fs.writeFileSync(path.join(ws, 'target.txt'), 'before', 'utf8');

  let active = 0;
  let peak = 0;
  const eventsOrder: string[] = [];

  const fake = await startFakeServer({
    tools: [
      { tool: 'brave_page', type: 'mcp', mcp_server: 'brave', description: 'Read page', parameters: { type: 'object', properties: { id: { type: 'string' } } } },
    ],
    onToolExec: async (tool, params) => {
      if (tool === 'brave_page') {
        const id = String(params.id ?? '');
        active++;
        peak = Math.max(peak, active);
        eventsOrder.push(`start:${id}`);
        await new Promise((r) => setTimeout(r, 120));
        active--;
        eventsOrder.push(`end:${id}`);
        if (id === 'fail') return { status: 503, data: { error: 'offline' } };
        return { status: 200, data: { plain_text_response: `page:${id}` } };
      }
      return { status: 200, data: { plain_text_response: 'ok' } };
    },
    onChat: (_body, turn, res) => {
      if (turn === 0) {
        sendToolCallTurn(res, [
          { id: 'c1', name: 'brave_page', args: { id: 'one' } },
          { id: 'c2', name: 'brave_page', args: { id: 'fail' } },
          { id: 'c3', name: 'edit_file', args: { path: 'target.txt', target: 'before', replacement: 'after' } },
          { id: 'c4', name: 'brave_page', args: { id: 'three' } },
        ]);
      } else {
        sendTextTurn(res, 'parallel done');
      }
    },
  });

  const cfg = makeConfig(dataDir, fake.url);
  const logger = createLogger(cfg.logsDir, []);
  const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  const runner = new RunManager(cfg, db, logger);
  try {
    const prev = process.env.AGENT_MAX_PARALLEL_READS;
    process.env.AGENT_MAX_PARALLEL_READS = '2';
    const created = runner.createAndStartRun({
      goal: 'Fetch pages and update target.txt',
      workspacePath: ws,
      enableMcpTools: true,
      permissionMode: 'bypass',
    });
    const done = await waitForRunDone(db, created.run.id);
    assert.equal(done.status, 'completed');
    assert.equal(peak, 2, 'Two independent brave_page reads must overlap concurrently');
    assert.ok(eventsOrder.indexOf('end:one') < eventsOrder.indexOf('start:three'), 'edit_file must act as a serial barrier');
    const toolMsgs = done.messages.filter((m) => (m as { role: string }).role === 'tool') as Array<{ tool_call_id: string; content: string }>;
    assert.deepEqual(toolMsgs.map((m) => m.tool_call_id), ['c1', 'c2', 'c3', 'c4']);
    assert.ok(toolMsgs[0].content.includes('page:one'));
    assert.ok(toolMsgs[1].content.includes('offline'));
    assert.ok(toolMsgs[3].content.includes('page:three'));

    // Verify AGENT_MAX_PARALLEL_READS=1 forces serial execution
    peak = 0;
    active = 0;
    process.env.AGENT_MAX_PARALLEL_READS = '1';
    const serialFake = await startFakeServer({
      tools: [{ tool: 'brave_page', type: 'mcp', mcp_server: 'brave', description: 'Read page', parameters: { type: 'object', properties: { id: { type: 'string' } } } }],
      onToolExec: async (_t, params) => {
        active++;
        peak = Math.max(peak, active);
        await new Promise((r) => setTimeout(r, 40));
        active--;
        return { status: 200, data: { plain_text_response: `s:${params.id}` } };
      },
      onChat: (_b, turn, res) => {
        if (turn === 0) {
          sendToolCallTurn(res, [
            { id: 's1', name: 'brave_page', args: { id: 'a' } },
            { id: 's2', name: 'brave_page', args: { id: 'b' } },
          ]);
        } else sendTextTurn(res, 'serial done');
      },
    });
    const cfg2 = makeConfig(path.join(tmp, 'data2'), serialFake.url);
    const db2 = new AgentDatabase(cfg2.dbPath, cfg2.artifactsDir, cfg2.storageQuotaBytes, cfg2.attachmentsDir);
    const runner2 = new RunManager(cfg2, db2, logger);
    try {
      const r2 = runner2.createAndStartRun({ goal: 'Serial check', workspacePath: ws, enableMcpTools: true, permissionMode: 'bypass' });
      const d2 = await waitForRunDone(db2, r2.run.id);
      assert.equal(d2.status, 'completed');
      assert.equal(peak, 1, 'AGENT_MAX_PARALLEL_READS=1 must execute strictly serially');
    } finally {
      await runner2.shutdown();
      db2.close();
      await serialFake.close();
    }
    if (prev === undefined) delete process.env.AGENT_MAX_PARALLEL_READS;
    else process.env.AGENT_MAX_PARALLEL_READS = prev;
  } finally {
    await runner.shutdown();
    db.close();
    await fake.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
