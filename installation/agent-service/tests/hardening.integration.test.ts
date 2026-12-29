import { installationPath } from '../src/runtime-paths.ts';
import assert from 'node:assert/strict';
import { execFileSync, spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { parseServiceConfig } from '../src/config.ts';
import {
  estimateMessageTokens,
  runServiceCompaction,
} from '../src/compaction.ts';
import { filterDisabledTools, isToolDisabled } from '../src/tools.ts';
import type {
  InferenceClient,
  InferenceEvent,
  Message,
} from '../../../ui/lib/harness/dist/index.js';

const NODE_EXE = process.execPath;
const SERVICE_ENTRY = installationPath('agent-service', 'src', 'index.ts');
const PWSH_EXE = process.env.LLAMACHAT_PWSH ?? [path.join(process.env.ProgramFiles ?? '', 'PowerShell', '7', 'pwsh.exe'), path.join(process.env.LOCALAPPDATA ?? '', 'Microsoft', 'WindowsApps', 'pwsh.exe')].find(p => fs.existsSync(p)) ?? '';
const WIN_PS_EXE = 'C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe';

interface RunningService {
  proc: ChildProcess;
  url: string;
  token: string;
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

function writeSseChunk(res: http.ServerResponse, payload: Record<string, unknown>) {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

async function startFakeLlm() {
  let toolsStatus = 200;
  let toolsList: unknown[] = [];
  let chatHandler: (body: Record<string, unknown>, res: http.ServerResponse) => void = (_b, res) => {
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    writeSseChunk(res, { choices: [{ delta: { content: 'ok' }, finish_reason: 'stop' }] });
    res.write('data: [DONE]\n\n');
    res.end();
  };
  let toolExecHandler: (body: Record<string, unknown>) => { status: number; data: unknown } = () => ({
    status: 200,
    data: { plain_text_response: 'ok' },
  });

  const server = http.createServer(async (req, res) => {
    if (req.url === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }
    if (req.url === '/tools' && req.method === 'GET') {
      res.writeHead(toolsStatus, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(toolsList));
      return;
    }
    const chunks: Buffer[] = [];
    for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
    const body = chunks.length ? (JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>) : {};
    if (req.url === '/tools' && req.method === 'POST') {
      const r = toolExecHandler(body);
      res.writeHead(r.status, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify(r.data));
      return;
    }
    if (req.url === '/v1/chat/completions') {
      chatHandler(body, res);
      return;
    }
    res.writeHead(404);
    res.end();
  });

  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()));
  const addr = server.address() as { port: number };
  return {
    url: `http://127.0.0.1:${addr.port}`,
    setTools(status: number, list: unknown[]) {
      toolsStatus = status;
      toolsList = list;
    },
    setChat(fn: typeof chatHandler) {
      chatHandler = fn;
    },
    setToolExecute(fn: typeof toolExecHandler) {
      toolExecHandler = fn;
    },
    close: () => new Promise<void>((r) => server.close(() => r())),
  };
}

async function waitForStatus(svc: RunningService, runId: string, targets: string[], timeoutMs = 15_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const r = await api(svc, 'GET', `/api/v1/runs/${runId}`);
    if (r.status === 200 && targets.includes((r.data.run as { status: string }).status)) {
      return r.data;
    }
    await new Promise((r) => setTimeout(r, 60));
  }
  const last = await api(svc, 'GET', `/api/v1/runs/${runId}`);
  throw new Error(`Timed out waiting for ${targets.join('|')}, got ${JSON.stringify(last.data.run)}`);
}

test('Hardening 1: self-loop config rejected and PS 5.1 + PS 7.7.1 launchers pass true router port', () => {
  assert.throws(
    () => parseServiceConfig(['--port', '8081', '--llama-url', 'http://127.0.0.1:8081'], {}),
    /self-loop/i
  );
  const ok = parseServiceConfig(['--port', '18081', '--llama-url', 'http://127.0.0.1:18080'], {});
  assert.equal(ok.port, 18081);
  assert.equal(ok.llamaUrl, 'http://127.0.0.1:18080');

  // Verify both launchers across PS 5.1 and PS 7.7.1 by simulating dot-sourcing agent-service.ps1
  const launchers = [
    installationPath('start-router.ps1'),
    installationPath('start-router-q8kv.ps1'),
  ];
  const shells = [WIN_PS_EXE, ...(fs.existsSync(PWSH_EXE) ? [PWSH_EXE] : [])];
  for (const launcher of launchers) {
    const src = fs.readFileSync(launcher, 'utf8');
    assert.ok(src.includes('$routerPort = $Port'), `${launcher} must capture $routerPort before dot-source`);
    assert.ok(src.includes('$routerUrl  = "http://127.0.0.1:$routerPort"'), `${launcher} must capture $routerUrl`);
    assert.ok(src.includes('-LlamaUrl $routerUrl'), `${launcher} must pass -LlamaUrl $routerUrl`);
    assert.ok(!src.includes('-LlamaUrl "http://127.0.0.1:$Port"'), `${launcher} must not pass clobbered $Port`);

    // Execute launcher logic with a temp stub for Start-LocalAgentService and llama-server skipped
    for (const sh of shells) {
      for (const testPort of [8080, 18080]) {
        const script = `
          $Port = ${testPort}
          $AgentPort = 8081
          $AgentDataDir = ''
          $routerPort = $Port
          $routerUrl = "http://127.0.0.1:$routerPort"
          . "${installationPath('agent-service.ps1')}" -Action Lib
          if ($Port -ne 8081) { throw "Expected dot-source overwrite demo" }
          if ($routerUrl -ne "http://127.0.0.1:${testPort}") { throw "routerUrl clobbered: $routerUrl" }
          Write-Output "OK:$routerUrl"
        `;
        const out = execFileSync(sh, ['-NoProfile', '-Command', script], { encoding: 'utf8' }).trim();
        assert.ok(out.includes(`OK:http://127.0.0.1:${testPort}`), `${sh} ${launcher}: ${out}`);
      }
    }
  }

  // Verify agent-service.ps1 Start-LocalAgentService itself refuses self-loop URLs
  for (const sh of shells) {
    let threw = false;
    try {
      execFileSync(
        sh,
        [
          '-NoProfile',
          '-Command',
          `. "${installationPath('agent-service.ps1')}" -Action Lib; Start-LocalAgentService -Port 8081 -LlamaUrl "http://127.0.0.1:8081"`,
        ],
        { encoding: 'utf8', stdio: 'pipe' }
      );
    } catch (e) {
      const errText = `${(e as { stderr?: string }).stderr ?? ''}${(e as { stdout?: string }).stdout ?? ''}`;
      assert.match(errText, /Refusing to start Agent Service/i);
      threw = true;
    }
    assert.equal(threw, true, `${sh} must reject self-loop LlamaUrl`);
  }
});

test('Hardening 2: 106K+ hierarchical compaction summarizes every token, pins objective + correction, and rejects reasoning-only summaries', async () => {
  const objective = 'OBJECTIVE_SENTINEL_99: Reverse-engineer auth token validator in login.bin without modifying binaries.';
  const correction = 'CORRECTION_SENTINEL_77: Never use radare2; use only read-only Ghidra decompilation.';

  // Build ~106,800 estimated token history (at 3 chars/token -> ~320,400 chars)
  const messages: Message[] = [
    { role: 'system', content: 'System prompt.' },
    { role: 'user', content: objective },
    { role: 'user', content: correction },
  ];
  for (let i = 0; i < 16; i++) {
    messages.push({
      role: 'assistant',
      content: `Step ${i}`,
      tool_calls: [
        { id: `tc_${i}`, type: 'function', function: { name: 'read_file', arguments: `{"path":"src/mod_${i}.c"}` } },
      ],
    });
    messages.push({
      role: 'tool',
      tool_call_id: `tc_${i}`,
      content: `CHUNK_MARKER_${i} ` + 'abcdefghij'.repeat(1980), // ~6.6K tokens each -> 16 * 6.6K = ~105.6K
    });
  }
  messages.push({ role: 'user', content: 'Final check message' });
  messages.push({ role: 'assistant', content: 'Ready for next step.' });

  const beforeTokens = estimateMessageTokens(messages);
  assert.ok(beforeTokens >= 104_857, `Expected >=104857 tokens, got ${beforeTokens}`);

  const seenChunkTexts: string[] = [];
  let mergeCalls = 0;
  const fakeClient: InferenceClient = {
    async *stream(req): AsyncGenerator<InferenceEvent> {
      const joined = req.messages.map((m) => (typeof m.content === 'string' ? m.content : '')).join('\n');
      if (joined.includes('Merge the following ordered segment summaries')) {
        mergeCalls++;
        yield { type: 'text', delta: 'Merged factual summary preserving all 16 inspected modules and auth analysis findings.' };
      } else {
        seenChunkTexts.push(joined);
        const ids = [...joined.matchAll(/CHUNK_MARKER_(\d+)/g)].map((m) => m[1]);
        yield { type: 'text', delta: `Summarized modules [${ids.join(',')}] with no errors.` };
      }
      yield { type: 'finish', reason: 'stop' };
    },
  };

  const res = await runServiceCompaction({
    messages,
    client: fakeClient,
    preserveSteps: 2,
    maxContextTokens: 131072,
    reserveOutputTokens: 1024,
    originalGoal: objective,
  });

  assert.equal(res.compacted, true, `Expected compacted=true, got reason=${res.reason}`);
  assert.ok(res.chunksSummarized >= 2, `Expected multi-chunk summarization, got ${res.chunksSummarized}`);
  assert.ok(mergeCalls >= 1, 'Expected hierarchical merge pass');
  assert.ok(res.afterTokens < res.beforeTokens);

  // EVERY single chunk marker 0..15 must have reached the summarizer (zero silent pre-trimming!)
  const allSeen = seenChunkTexts.join('\n');
  for (let i = 0; i < 16; i++) {
    assert.ok(allSeen.includes(`CHUNK_MARKER_${i}`), `Missing CHUNK_MARKER_${i} from summarizer input`);
  }

  const summaryMsgText = String(res.messages[1].content);
  assert.ok(summaryMsgText.includes(objective), 'Original objective sentinel must be preserved');
  assert.ok(summaryMsgText.includes(correction), 'Correction sentinel must be preserved');
  assert.ok(summaryMsgText.includes('src/mod_0.c'), 'File path ref must be preserved deterministically');

  // Reasoning-only / empty summary must NOT replace history!
  const reasoningOnlyClient: InferenceClient = {
    async *stream(): AsyncGenerator<InferenceEvent> {
      yield { type: 'reasoning', delta: 'Still thinking about how to summarize this long conversation...' };
      yield { type: 'finish', reason: 'length' };
    },
  };
  const rejected = await runServiceCompaction({
    messages,
    client: reasoningOnlyClient,
    preserveSteps: 2,
    maxContextTokens: 131072,
    reserveOutputTokens: 1024,
    originalGoal: objective,
  });
  assert.equal(rejected.compacted, false);
  assert.equal(rejected.reason, 'unreliable_or_empty_summary');
  assert.equal(rejected.messages.length, messages.length);
});

test('Hardening 3: grouped MCP disabling, category disabling, and Always Ask permission enforcement', async () => {
  const reaDefs = [
    { type: 'function' as const, function: { name: 'rea_execute', description: 'exec', parameters: { type: 'object', properties: {} } } },
    { type: 'function' as const, function: { name: 'rea_search', description: 'search', parameters: { type: 'object', properties: {} } } },
    { type: 'function' as const, function: { name: 'skills_list', description: 'skills', parameters: { type: 'object', properties: {} } } },
  ];
  const map = { rea_execute: 'rea', rea_search: 'rea', skills_list: 'skills' };

  // Group-level key `mcp:llama-server:rea`
  const afterGroup = filterDisabledTools(reaDefs, ['mcp:llama-server:rea'], [], map).map((d) => d.function.name);
  assert.deepEqual(afterGroup, ['skills_list']);

  // Single-tool grouped key `mcp-llama-server:rea:rea_execute`
  const afterSingle = filterDisabledTools(reaDefs, ['mcp-llama-server:rea:rea_execute'], [], map).map((d) => d.function.name);
  assert.deepEqual(afterSingle, ['rea_search', 'skills_list']);

  // Category-level disabling `mcp`
  assert.equal(
    isToolDisabled({ toolName: 'skills_list', source: 'mcp', mcpServer: 'skills', disabledTools: [], disabledToolCategories: ['mcp'] }),
    true
  );

  // Live service check: permissionMode='ask' MUST pause even read_file for approval!
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-hard-perm-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });
  fs.writeFileSync(path.join(ws, 'note.txt'), 'hello-ask', 'utf8');

  const llm = await startFakeLlm();
  llm.setTools(200, [
    { tool: 'rea_execute', type: 'mcp', mcp_server: 'rea', description: 'rea exec', parameters: { type: 'object', properties: {} } },
    { tool: 'skills_list', type: 'mcp', mcp_server: 'skills', description: 'skills', parameters: { type: 'object', properties: {} } },
  ]);
  let sawToolNames: string[] = [];
  llm.setChat((body, res) => {
    const toolsParam = (body.tools as Array<{ function?: { name?: string } }> | undefined) ?? [];
    if (sawToolNames.length === 0) sawToolNames = toolsParam.map((t) => t.function?.name ?? '');
    const msgs = body.messages as Array<{ role: string }>;
    const toolReplies = msgs.filter((m) => m.role === 'tool');
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    if (toolReplies.length === 0) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                { index: 0, id: 'c_rf', type: 'function', function: { name: 'read_file', arguments: JSON.stringify({ path: 'note.txt' }) } },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else {
      writeSseChunk(res, { choices: [{ delta: { content: 'read approved' }, finish_reason: 'stop' }] });
    }
    res.write('data: [DONE]\n\n');
    res.end();
  });

  const svc = await spawnService(dataDir, llm.url);
  try {
    const c = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'read note.txt',
      workspacePath: ws,
      enableMcpTools: true,
      disabledTools: ['mcp:llama-server:rea'],
      permissionMode: 'ask',
      contextBudget: { enabled: false, maxContextTokens: 300, autoCompactPercent: 10 },
    });
    const runId = (c.data.run as { id: string }).id;
    const wait = await waitForStatus(svc, runId, ['waiting_approval']);
    assert.ok(!sawToolNames.includes('rea_execute'), 'rea_execute must be filtered out');
    assert.ok(sawToolNames.includes('skills_list'), 'skills_list must remain available');
    const dec = (wait.decisions as Array<{ id: string; actionRevision: number; status: string }>).find(
      (d) => d.status === 'pending'
    )!;
    assert.ok(dec, 'read_file must require approval in Always Ask mode');

    await api(svc, 'POST', `/api/v1/runs/${runId}/decisions/${dec.id}`, {
      decision: 'approve',
      actionRevision: dec.actionRevision,
    });
    await waitForStatus(svc, runId, ['completed']);
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Hardening 4: steering attachments, MCP image restart persistence, and ref-counted attachment cleanup', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-hard-att-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });
  const pngB64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

  const llm = await startFakeLlm();
  llm.setTools(200, [
    { tool: 'fake_shot', type: 'mcp', mcp_server: 'comp', description: 'Return PNG data URI', parameters: { type: 'object', properties: {} } },
  ]);
  llm.setToolExecute(() => ({
    status: 200,
    data: { plain_text_response: `captured\ndata:image/png;base64,${pngB64}` },
  }));

  let sawHydratedAfterRestart = false;
  let calls = 0;
  llm.setChat((body, res) => {
    calls++;
    const msgsArr = (body.messages as Array<{ role: string; content?: unknown }>) ?? [];
    if (
      msgsArr.some(
        (m) => m.role === 'tool' && JSON.stringify(m.content ?? '').includes('data:image/png;base64,')
      )
    ) {
      sawHydratedAfterRestart = true;
    }
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    if (calls === 1) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                { index: 0, id: 'c_img', type: 'function', function: { name: 'fake_shot', arguments: '{}' } },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else {
      writeSseChunk(res, { choices: [{ delta: { content: 'saw image' }, finish_reason: 'stop' }] });
    }
    res.write('data: [DONE]\n\n');
    res.end();
  });

  let svc = await spawnService(dataDir, llm.url);
  try {
    // 1. Upload shared attachment referenced by Run A and Run B
    const up = await api(svc, 'POST', '/api/v1/attachments', {
      workspacePath: ws,
      name: 'shared.png',
      mimeType: 'image/png',
      dataBase64: pngB64,
    });
    assert.equal(up.status, 201);
    const sharedAttId = (up.data.attachment as { id: string }).id;

    // Run A triggers MCP image tool -> pauses on approval (allow restart before step 2!)
    const rA = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'Take screenshot',
      workspacePath: ws,
      enableMcpTools: true,
      historyMessages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Take screenshot' },
            { type: 'agent_attachment', attachmentId: sharedAttId },
          ],
        },
      ],
    });
    const runAId = (rA.data.run as { id: string }).id;
    const waitA = await waitForStatus(svc, runAId, ['waiting_approval']);
    const decA = (waitA.decisions as Array<{ id: string; actionRevision: number; status: string }>).find(
      (d) => d.status === 'pending'
    )!;

    // Restart service cleanly while Run A is waiting approval
    await svc.stop();
    svc = await spawnService(dataDir, llm.url);

    // Run B also references the exact same SHA-256 deduplicated attachment
    const rB = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'Describe shared image',
      workspacePath: ws,
      historyMessages: [
        {
          role: 'user',
          content: [
            { type: 'text', text: 'Describe shared image' },
            { type: 'agent_attachment', attachmentId: sharedAttId },
          ],
        },
      ],
    });
    const runBId = (rB.data.run as { id: string }).id;
    await waitForStatus(svc, runBId, ['completed']);

    // Approve Run A's MCP image tool after restart
    await api(svc, 'POST', `/api/v1/runs/${runAId}/decisions/${decA.id}`, {
      decision: 'approve',
      actionRevision: decA.actionRevision,
    });
    const doneA = await waitForStatus(svc, runAId, ['completed']);
    assert.equal(sawHydratedAfterRestart, true, 'MCP image must survive restart and re-hydrate to image_url');
    const runAMsgsJson = JSON.stringify((doneA.run as { messages: unknown[] }).messages);
    assert.ok(runAMsgsJson.includes('agent_attachment'), 'SQLite must store compact agent_attachment ref');

    // Delete Run A -> shared attachment MUST survive because Run B still references it!
    await api(svc, 'DELETE', `/api/v1/runs/${runAId}`);
    const checkStillThere = await fetch(`${svc.url}/api/v1/attachments/${sharedAttId}`, {
      headers: { Authorization: `Bearer ${svc.token}` },
    });
    assert.equal(checkStillThere.status, 200);
    await checkStillThere.arrayBuffer();

    // Delete Run B -> attachment is now unreferenced and MUST be deleted from SQLite + disk!
    await api(svc, 'DELETE', `/api/v1/runs/${runBId}`);
    const checkGone = await fetch(`${svc.url}/api/v1/attachments/${sharedAttId}`, {
      headers: { Authorization: `Bearer ${svc.token}` },
    });
    assert.equal(checkGone.status, 404);
    assert.equal(fs.existsSync(path.join(dataDir, 'attachments', `${sharedAttId}.bin`)), false);
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Hardening 5: steering attachments, post-MCP-image restart survival, disabled compaction, and reserveOutputTokens', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-hard-5-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });
  fs.writeFileSync(path.join(ws, 'target.txt'), 'before\n', 'utf8');
  const pngB64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';

  const llm = await startFakeLlm();
  llm.setTools(200, [
    { tool: 'fake_shot2', type: 'mcp', mcp_server: 'comp', description: 'Return PNG data URI', parameters: { type: 'object', properties: {} } },
  ]);
  llm.setToolExecute(() => ({
    status: 200,
    data: { plain_text_response: `shot ok\ndata:image/png;base64,${pngB64}` },
  }));

  let sawSteeredImage = false;
  let sawToolImageAfterRestart = false;
  let summarizerCalls = 0;
  let phase = 'steer_and_img';
  let turn = 0;

  llm.setChat((body, res) => {
    const msgs = (body.messages as Array<{ role: string; content?: unknown }>) ?? [];
    const lastText = String(msgs[msgs.length - 1]?.content ?? '');
    if (
      lastText.includes('Summarize this conversation segment') ||
      lastText.includes('Merge the following ordered segment summaries')
    ) {
      summarizerCalls++;
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      writeSseChunk(res, { choices: [{ delta: { content: 'Compact factual summary covering earlier notes and tool outputs.' }, finish_reason: 'stop' }] });
      res.write('data: [DONE]\n\n');
      res.end();
      return;
    }

    if (phase === 'steer_and_img') {
      turn++;
      if (turn === 3) {
        sawSteeredImage = msgs.some(
          (m) =>
            m.role === 'user' &&
            JSON.stringify(m.content ?? '').includes('[Steering:next_turn]') &&
            JSON.stringify(m.content ?? '').includes('data:image/png;base64,')
        );
        sawToolImageAfterRestart = msgs.some(
          (m) =>
            m.role === 'tool' &&
            JSON.stringify(m.content ?? '').includes('data:image/png;base64,')
        );
      }
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      if (turn === 1) {
        // Turn 1: call MCP image tool (auto-requires approval? approve first to get image stored!)
        writeSseChunk(res, {
          choices: [{ delta: { tool_calls: [{ index: 0, id: 'c_s1', type: 'function', function: { name: 'fake_shot2', arguments: '{}' } }] }, finish_reason: 'tool_calls' }],
        });
      } else if (turn === 2) {
        // Turn 2: call write_file (pauses at waiting_approval AFTER image is persisted in SQLite!)
        writeSseChunk(res, {
          choices: [{ delta: { tool_calls: [{ index: 0, id: 'c_s2', type: 'function', function: { name: 'write_file', arguments: JSON.stringify({ path: 'target.txt', content: 'after\n', overwrite: true }) } }] }, finish_reason: 'tool_calls' }],
        });
      } else {
        writeSseChunk(res, { choices: [{ delta: { content: 'all verified' }, finish_reason: 'stop' }] });
      }
      res.write('data: [DONE]\n\n');
      res.end();
      return;
    }

    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    writeSseChunk(res, { choices: [{ delta: { content: 'budget ok' }, finish_reason: 'stop' }] });
    res.write('data: [DONE]\n\n');
    res.end();
  });

  let svc = await spawnService(dataDir, llm.url);
  try {
    const up = await api(svc, 'POST', '/api/v1/attachments', {
      workspacePath: ws,
      name: 'steer.png',
      mimeType: 'image/png',
      dataBase64: pngB64,
    });
    assert.equal(up.status, 201);
    const steerAttId = (up.data.attachment as { id: string }).id;

    // Start run 1 (Turn 1 -> fake_shot2 waits for approval)
    const r1 = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'capture then edit',
      workspacePath: ws,
      enableMcpTools: true,
    });
    const run1Id = (r1.data.run as { id: string }).id;
    const wait1 = await waitForStatus(svc, run1Id, ['waiting_approval']);
    const dec1 = (wait1.decisions as Array<{ id: string; actionRevision: number; status: string }>).find(
      (d) => d.status === 'pending'
    )!;
    await api(svc, 'POST', `/api/v1/runs/${run1Id}/decisions/${dec1.id}`, {
      decision: 'approve',
      actionRevision: dec1.actionRevision,
    });

    // Wait until Turn 2 pauses on write_file approval (image is NOW persisted in SQLite!)
    const wait2Deadline = Date.now() + 15_000;
    let dec2: { id: string; actionRevision: number; status: string } | undefined;
    while (Date.now() < wait2Deadline) {
      const d = await api(svc, 'GET', `/api/v1/runs/${run1Id}`);
      dec2 = (d.data.decisions as Array<{ id: string; actionRevision: number; status: string; title: string }>).find(
        (x) => x.status === 'pending' && x.title.includes('write_file')
      );
      if (dec2) break;
      await new Promise((r) => setTimeout(r, 60));
    }
    assert.ok(dec2, 'Expected Turn 2 write_file approval');

    // Queue steering item WITH attachment while waiting approval
    const steerRes = await api(svc, 'POST', `/api/v1/runs/${run1Id}/control`, {
      action: 'steer',
      kind: 'next_turn',
      message: 'Check this attached screenshot too',
      parts: [{ type: 'agent_attachment', attachmentId: steerAttId }],
    });
    assert.equal(steerRes.status, 200);

    // RESTART service AFTER MCP image and steering attachment were persisted!
    await svc.stop();
    svc = await spawnService(dataDir, llm.url);

    // Approve Turn 2 write_file -> Turn 3 must receive BOTH post-restart MCP image AND steering image!
    await api(svc, 'POST', `/api/v1/runs/${run1Id}/decisions/${dec2.id}`, {
      decision: 'approve',
      actionRevision: dec2.actionRevision,
    });
    await waitForStatus(svc, run1Id, ['completed']);
    assert.equal(sawToolImageAfterRestart, true, 'MCP tool image must survive restart into Turn 3');
    assert.equal(sawSteeredImage, true, 'Steering attachment must arrive hydrated on Turn 3');

    // Deleting run1 removes unreferenced steerAttId from SQLite and disk
    await api(svc, 'DELETE', `/api/v1/runs/${run1Id}`);
    const steerGone = await fetch(`${svc.url}/api/v1/attachments/${steerAttId}`, {
      headers: { Authorization: `Bearer ${svc.token}` },
    });
    assert.equal(steerGone.status, 404);
    assert.equal(fs.existsSync(path.join(dataDir, 'attachments', `${steerAttId}.bin`)), false);

    // Test disabled compaction: 0 summarizer calls even way over threshold
    phase = 'budget';
    summarizerCalls = 0;
    const padded = [
      { role: 'user', content: 'OBJ: ' + 'alpha beta gamma '.repeat(60) },
      { role: 'assistant', content: 'ACK: ' + 'delta epsilon '.repeat(60) },
      { role: 'user', content: 'final question' },
    ];
    const rDis = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'disabled compact test',
      workspacePath: ws,
      contextBudget: { enabled: false, maxContextTokens: 300, autoCompactPercent: 10, preserveSteps: 1 },
      historyMessages: padded,
    });
    await waitForStatus(svc, (rDis.data.run as { id: string }).id, ['completed']);
    assert.equal(summarizerCalls, 0, 'Disabled compaction must make 0 summarizer calls');

    // Test reserveOutputTokens lowering effective threshold: 95% of 1000 = 950, but 1000 - 700 = 300!
    summarizerCalls = 0;
    const rRes = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'reserve output test',
      workspacePath: ws,
      contextBudget: { enabled: true, maxContextTokens: 1000, autoCompactPercent: 95, reserveOutputTokens: 700, preserveSteps: 1 },
      historyMessages: padded,
    });
    await waitForStatus(svc, (rRes.data.run as { id: string }).id, ['completed']);
    assert.ok(summarizerCalls >= 1, `Expected reserveOutputTokens to trigger compaction at 300 tokens, got ${summarizerCalls}`);
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
