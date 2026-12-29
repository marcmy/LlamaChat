import { installationPath } from '../src/runtime-paths.ts';
import assert from 'node:assert/strict';
import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

const NODE_EXE = process.execPath;
const SERVICE_ENTRY = installationPath('agent-service', 'src', 'index.ts');

interface FakeLlmServer {
  url: string;
  requestCount(): number;
  setOffline(offline: boolean): void;
  setHandler(
    fn: (
      body: { messages: Array<Record<string, unknown>>; tools?: unknown[] },
      reqIndex: number,
      res: http.ServerResponse
    ) => Promise<void> | void
  ): void;
  close(): Promise<void>;
}

function writeSseChunk(res: http.ServerResponse, payload: unknown): void {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

async function startFakeLlm(): Promise<FakeLlmServer> {
  let count = 0;
  let offline = false;
  let handler: (
    body: { messages: Array<Record<string, unknown>>; tools?: unknown[] },
    reqIndex: number,
    res: http.ServerResponse
  ) => Promise<void> | void = (_body, _idx, res) => {
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    writeSseChunk(res, {
      id: 'cmpl-default',
      choices: [{ delta: { content: 'Done.' }, finish_reason: 'stop' }],
    });
    res.write('data: [DONE]\n\n');
    res.end();
  };

  const server = http.createServer(async (req, res) => {
    if (req.url === '/health') {
      if (offline) {
        res.writeHead(503);
        res.end('offline');
        return;
      }
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
      return;
    }

    if (req.url === '/tools' && req.method === 'GET') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify([
          {
            tool: 'offline_mcp_probe',
            type: 'mcp',
            description: 'Simulated MCP tool whose upstream is down',
            parameters: { type: 'object', properties: {} },
          },
        ])
      );
      return;
    }

    if (req.url === '/tools' && req.method === 'POST') {
      res.writeHead(503, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ error: 'MCP server unavailable: offline_mcp' }));
      return;
    }

    if (req.url === '/v1/chat/completions' && req.method === 'POST') {
      if (offline) {
        res.writeHead(503, { 'Content-Type': 'application/json' });
        res.end(JSON.stringify({ error: { message: 'Model server offline' } }));
        return;
      }
      const chunks: Buffer[] = [];
      for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      const idx = count++;
      await handler(body, idx, res);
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
    requestCount: () => count,
    setOffline: (v) => {
      offline = v;
    },
    setHandler: (fn) => {
      handler = fn;
    },
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

interface RunningService {
  proc: ChildProcess;
  url: string;
  port: number;
  token: string;
  dataDir: string;
  waitForExit(): Promise<number | null>;
  stop(): Promise<void>;
}

async function spawnAgentService(opts: {
  dataDir: string;
  llamaUrl: string;
  env?: Record<string, string>;
}): Promise<RunningService> {
  const proc = spawn(
    NODE_EXE,
    [SERVICE_ENTRY, '--port', '0', '--data-dir', opts.dataDir, '--llama-url', opts.llamaUrl],
    {
      env: { ...process.env, ...opts.env },
      stdio: ['ignore', 'pipe', 'pipe'],
      windowsHide: true,
    }
  );

  let stderrBuf = '';
  proc.stderr?.on('data', (chunk: Buffer) => {
    stderrBuf += chunk.toString('utf8');
  });

  const readyInfo = await new Promise<{ port: number }>((resolve, reject) => {
    let stdoutBuf = '';
    const timer = setTimeout(() => {
      reject(new Error(`Service startup timed out. stderr=${stderrBuf}`));
    }, 10_000);

    proc.on('exit', (code) => {
      clearTimeout(timer);
      reject(new Error(`Service exited early (${code}). stderr=${stderrBuf}`));
    });

    proc.stdout?.on('data', (chunk: Buffer) => {
      stdoutBuf += chunk.toString('utf8');
      const nl = stdoutBuf.indexOf('\n');
      if (nl !== -1) {
        const line = stdoutBuf.slice(0, nl).trim();
        try {
          const parsed = JSON.parse(line) as { ready?: boolean; port?: number };
          if (parsed.ready && parsed.port) {
            clearTimeout(timer);
            resolve({ port: parsed.port });
          }
        } catch {
          // ignore non-JSON line
        }
      }
    });
  });

  const token = fs.readFileSync(path.join(opts.dataDir, 'session.token'), 'utf8').trim();
  const exitPromise = new Promise<number | null>((resolve) => {
    if (proc.exitCode !== null) resolve(proc.exitCode);
    else proc.once('exit', (code) => resolve(code));
  });

  return {
    proc,
    port: readyInfo.port,
    url: `http://127.0.0.1:${readyInfo.port}`,
    token,
    dataDir: opts.dataDir,
    waitForExit: () => exitPromise,
    async stop() {
      if (proc.exitCode === null) {
        proc.kill('SIGTERM');
        const done = await Promise.race([
          exitPromise.then(() => true),
          new Promise<boolean>((r) => setTimeout(() => r(false), 3000)),
        ]);
        if (!done && proc.exitCode === null) {
          proc.kill('SIGKILL');
          await exitPromise;
        }
      }
    },
  };
}

async function apiJson(
  svc: RunningService,
  method: string,
  route: string,
  body?: unknown,
  extraHeaders?: Record<string, string>
): Promise<{ status: number; data: Record<string, unknown> }> {
  const resp = await fetch(`${svc.url}${route}`, {
    method,
    headers: {
      Authorization: `Bearer ${svc.token}`,
      ...(body !== undefined ? { 'Content-Type': 'application/json' } : {}),
      ...extraHeaders,
    },
    body: body !== undefined ? JSON.stringify(body) : undefined,
  });
  const text = await resp.text();
  return { status: resp.status, data: text ? (JSON.parse(text) as Record<string, unknown>) : {} };
}

async function waitForRunStatus(
  svc: RunningService,
  runId: string,
  targetStatuses: string[],
  timeoutMs = 15_000
): Promise<Record<string, unknown>> {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const { status, data } = await apiJson(svc, 'GET', `/api/v1/runs/${runId}`);
    if (status === 200) {
      const run = data.run as { status: string };
      if (targetStatuses.includes(run.status)) return data;
    }
    await new Promise((r) => setTimeout(r, 80));
  }
  const last = await apiJson(svc, 'GET', `/api/v1/runs/${runId}`);
  throw new Error(
    `Timed out waiting for status ${targetStatuses.join('|')}; last=${JSON.stringify(last.data.run)}`
  );
}

function createFailingProjectFixture(rootDir: string): string {
  const proj = path.join(rootDir, 'demo-proj');
  fs.mkdirSync(proj, { recursive: true });
  fs.writeFileSync(
    path.join(proj, 'math.mjs'),
    'export function add(a, b) {\n  return a - b; // BUG: should be +\n}\n',
    'utf8'
  );
  fs.writeFileSync(
    path.join(proj, 'math.test.mjs'),
    `import assert from 'node:assert/strict';\nimport { add } from './math.mjs';\nassert.equal(add(2, 3), 5);\nconsole.log('MATH_TEST_PASS');\n`,
    'utf8'
  );
  return proj;
}

function makeDiagnosisFixHandler() {
  return (body: { messages: Array<Record<string, unknown>> }, _idx: number, res: http.ServerResponse) => {
    const toolMessages = body.messages.filter((m) => m.role === 'tool');
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });

    if (toolMessages.length === 0) {
      // Turn 1: Read math.mjs
      writeSseChunk(res, {
        id: 'c1',
        choices: [
          {
            delta: {
              content: 'Inspecting math.mjs first.',
              tool_calls: [
                {
                  index: 0,
                  id: 'call_read_1',
                  type: 'function',
                  function: { name: 'read_file', arguments: JSON.stringify({ path: 'math.mjs' }) },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else if (toolMessages.length === 1) {
      // Turn 2: Propose edit_file (requires approval!)
      writeSseChunk(res, {
        id: 'c2',
        choices: [
          {
            delta: {
              content: 'Found subtraction bug in add(). Proposing fix.',
              tool_calls: [
                {
                  index: 0,
                  id: 'call_edit_2',
                  type: 'function',
                  function: {
                    name: 'edit_file',
                    arguments: JSON.stringify({
                      path: 'math.mjs',
                      target: 'return a - b; // BUG: should be +',
                      replacement: 'return a + b;',
                    }),
                  },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else if (toolMessages.length === 2) {
      const prevContent = String(toolMessages[1]?.content ?? '');
      if (prevContent.includes('Stale file detected')) {
        writeSseChunk(res, {
          id: 'c3-stale',
          choices: [
            {
              delta: { content: 'Stopped because math.mjs was modified externally after approval.' },
              finish_reason: 'stop',
            },
          ],
        });
      } else {
        // Turn 3: Run test via allowed read-only or explicit shell check (we allow node math.test.mjs via policyOverride)
        writeSseChunk(res, {
          id: 'c3',
          choices: [
            {
              delta: {
                content: 'Verifying the fix by running math.test.mjs.',
                tool_calls: [
                  {
                    index: 0,
                    id: 'call_test_3',
                    type: 'function',
                    function: {
                      name: 'exec_shell_command',
                      arguments: JSON.stringify({ command: 'node math.test.mjs' }),
                    },
                  },
                ],
              },
              finish_reason: 'tool_calls',
            },
          ],
        });
      }
    } else {
      // Turn 4: Final verified answer
      const testOut = String(toolMessages[2]?.content ?? '');
      writeSseChunk(res, {
        id: 'c4',
        choices: [
          {
            delta: {
              content: `Fixed add() in math.mjs and verified tests (${testOut.includes('MATH_TEST_PASS') ? 'PASS' : 'FAIL'}).`,
            },
            finish_reason: 'stop',
          },
        ],
      });
    }

    res.write('data: [DONE]\n\n');
    res.end();
  };
}

test('Scenario 1 & 2: browser disconnect, service restart, duplicate tab approval, and SSE replay', async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-agent-p1-'));
  const dataDir = path.join(tmpRoot, 'data');
  const workspace = createFailingProjectFixture(tmpRoot);
  const llm = await startFakeLlm();
  llm.setHandler(makeDiagnosisFixHandler());

  let svc = await spawnAgentService({ dataDir, llamaUrl: llm.url });
  try {
    // 1. Create run with clientRequestId and verify idempotent deduplication
    const clientRequestId = 'req-phase1-demo-001';
    const created1 = await apiJson(svc, 'POST', '/api/v1/runs', {
      goal: 'Diagnose failing math.test.mjs, fix math.mjs, and verify tests pass.',
      workspacePath: workspace,
      clientRequestId,
      policyOverride: { allowedShellPrefixes: ['node math.test.mjs'] },
    });
    assert.equal(created1.status, 201);
    const runId = (created1.data.run as { id: string }).id;

    const createdDup = await apiJson(svc, 'POST', '/api/v1/runs', {
      goal: 'Diagnose failing math.test.mjs, fix math.mjs, and verify tests pass.',
      workspacePath: workspace,
      clientRequestId,
    });
    assert.equal(createdDup.status, 200);
    assert.equal(createdDup.data.deduplicated, true);
    assert.equal((createdDup.data.run as { id: string }).id, runId);

    // 2. Connect SSE briefly (simulating browser tab), then close it immediately mid-run!
    const sseAbort = new AbortController();
    const sseResp = await fetch(`${svc.url}/api/v1/runs/${runId}/events?afterSeq=0`, {
      headers: { Authorization: `Bearer ${svc.token}` },
      signal: sseAbort.signal,
    });
    assert.equal(sseResp.status, 200);
    sseAbort.abort(); // "Browser closed!"

    // 3. Service continues autonomously and pauses at edit_file approval without holding inference slot
    const waiting = await waitForRunStatus(svc, runId, ['waiting_approval']);
    const healthWhileWaiting = await apiJson(svc, 'GET', '/api/v1/health');
    assert.equal(healthWhileWaiting.data.activeInferenceSlots, 0);
    const pendingBeforeRestart = (waiting.decisions as Array<{ id: string; status: string; actionRevision: number; detail: string }>).filter(
      (d) => d.status === 'pending'
    );
    assert.equal(pendingBeforeRestart.length, 1);
    assert.ok(pendingBeforeRestart[0].detail.includes('-  return a - b;'));
    assert.ok(pendingBeforeRestart[0].detail.includes('+  return a + b;'));

    // 4. Restart the Agent Service process cleanly!
    await svc.stop();
    svc = await spawnAgentService({ dataDir, llamaUrl: llm.url });

    // 5. Verify restored state, completed read_file step, and pending diff decision
    const restored = await apiJson(svc, 'GET', `/api/v1/runs/${runId}`);
    assert.equal((restored.data.run as { status: string }).status, 'waiting_approval');
    const restoredAttempts = restored.data.attempts as Array<{ toolName: string; status: string }>;
    assert.equal(restoredAttempts.filter((a) => a.toolName === 'read_file' && a.status === 'completed').length, 1);
    const restoredDec = (restored.data.decisions as Array<{ id: string; status: string; actionRevision: number; detail: string }>).find(
      (d) => d.status === 'pending'
    )!;
    assert.ok(restoredDec);
    assert.equal(restoredDec.id, pendingBeforeRestart[0].id);

    // 6. Submit TWO concurrent approvals (two tabs race!)
    const [rA, rB] = await Promise.all([
      apiJson(svc, 'POST', `/api/v1/runs/${runId}/decisions/${restoredDec.id}`, {
        decision: 'approve',
        actionRevision: restoredDec.actionRevision,
      }),
      apiJson(svc, 'POST', `/api/v1/runs/${runId}/decisions/${restoredDec.id}`, {
        decision: 'approve',
        actionRevision: restoredDec.actionRevision,
      }),
    ]);
    const statuses = [rA.status, rB.status].sort((a, b) => a - b);
    assert.deepEqual(statuses, [200, 409]);

    // 7. Run finishes edit -> reruns math.test.mjs -> completed!
    const finished = await waitForRunStatus(svc, runId, ['completed']);
    assert.equal((finished.run as { status: string }).status, 'completed');
    const fileAfter = fs.readFileSync(path.join(workspace, 'math.mjs'), 'utf8');
    assert.ok(fileAfter.includes('return a + b;'));
    assert.ok(!fileAfter.includes('a - b'));

    const editAttempts = (finished.attempts as Array<{ toolName: string; status: string }>).filter(
      (a) => a.toolName === 'edit_file'
    );
    assert.equal(editAttempts.length, 1);
    assert.equal(editAttempts[0].status, 'completed');

    // 8. Verify SSE replay from seq 0 has strictly contiguous sequences with no gaps/duplicates
    const replayCtrl = new AbortController();
    const replayResp = await fetch(`${svc.url}/api/v1/runs/${runId}/events?afterSeq=0`, {
      headers: { Authorization: `Bearer ${svc.token}` },
      signal: replayCtrl.signal,
    });
    const reader = replayResp.body!.getReader();
    const decoder = new TextDecoder();
    let sseText = '';
    const lastSeq = (finished.run as { lastSeq: number }).lastSeq;
    const seqs: number[] = [];
    while (seqs.length < lastSeq) {
      const { value, done } = await reader.read();
      if (done) break;
      sseText += decoder.decode(value, { stream: true });
      for (const m of sseText.matchAll(/^id:\s*(\d+)$/gm)) {
        const s = Number(m[1]);
        if (!seqs.includes(s)) seqs.push(s);
      }
    }
    replayCtrl.abort();
    assert.equal(seqs.length, lastSeq);
    for (let i = 0; i < seqs.length; i++) {
      assert.equal(seqs[i], i + 1, 'SSE event sequence must be strictly contiguous');
    }
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('Scenario 3: crash-after-write reconciles by SHA-256 without replaying the edit', async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-agent-crash-'));
  const dataDir = path.join(tmpRoot, 'data');
  const workspace = createFailingProjectFixture(tmpRoot);
  const llm = await startFakeLlm();
  llm.setHandler(makeDiagnosisFixHandler());

  let svc = await spawnAgentService({
    dataDir,
    llamaUrl: llm.url,
    env: { AGENT_FAULT_INJECT: 'crash_after_write' },
  });

  try {
    const created = await apiJson(svc, 'POST', '/api/v1/runs', {
      goal: 'Fix math.mjs',
      workspacePath: workspace,
      policyOverride: { allowedShellPrefixes: ['node math.test.mjs'] },
    });
    const runId = (created.data.run as { id: string }).id;
    const waiting = await waitForRunStatus(svc, runId, ['waiting_approval']);
    const dec = (waiting.decisions as Array<{ id: string; status: string; actionRevision: number }>).find(
      (d) => d.status === 'pending'
    )!;

    // Approving triggers edit_file write -> immediate process.exit(99) BEFORE completion recorded!
    await fetch(`${svc.url}/api/v1/runs/${runId}/decisions/${dec.id}`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${svc.token}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ decision: 'approve', actionRevision: dec.actionRevision }),
    }).catch(() => {});

    const exitCode = await svc.waitForExit();
    assert.equal(exitCode, 99, 'Expected injected crash exit code 99');
    // File was indeed written on disk before crash
    assert.ok(fs.readFileSync(path.join(workspace, 'math.mjs'), 'utf8').includes('return a + b;'));

    // Restart cleanly without fault injection: service must reconcile without replaying edit!
    svc = await spawnAgentService({ dataDir, llamaUrl: llm.url });
    const completed = await waitForRunStatus(svc, runId, ['completed']);
    assert.equal((completed.run as { status: string }).status, 'completed');

    const editAttempts = (completed.attempts as Array<{ toolName: string; status: string; resultSummary: string }>).filter(
      (a) => a.toolName === 'edit_file'
    );
    assert.equal(editAttempts.length, 1, 'Edit must NOT be replayed after crash');
    assert.equal(editAttempts[0].status, 'completed');
    assert.ok(editAttempts[0].resultSummary.includes('Reconciled'));
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('Scenario 4: stale file modified after approval request is refused safely', async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-agent-stale-'));
  const dataDir = path.join(tmpRoot, 'data');
  const workspace = createFailingProjectFixture(tmpRoot);
  const llm = await startFakeLlm();
  llm.setHandler(makeDiagnosisFixHandler());

  const svc = await spawnAgentService({ dataDir, llamaUrl: llm.url });
  try {
    const created = await apiJson(svc, 'POST', '/api/v1/runs', {
      goal: 'Fix math.mjs',
      workspacePath: workspace,
    });
    const runId = (created.data.run as { id: string }).id;
    const waiting = await waitForRunStatus(svc, runId, ['waiting_approval']);
    const dec = (waiting.decisions as Array<{ id: string; status: string; actionRevision: number }>).find(
      (d) => d.status === 'pending'
    )!;

    // External user edit lands while approval is pending!
    const externalContent = 'export function add(a, b) {\n  return a - b; // BUG: should be +\n}\n// external edit\n';
    fs.writeFileSync(path.join(workspace, 'math.mjs'), externalContent, 'utf8');

    const res = await apiJson(svc, 'POST', `/api/v1/runs/${runId}/decisions/${dec.id}`, {
      decision: 'approve',
      actionRevision: dec.actionRevision,
    });
    assert.equal(res.status, 200);

    const finalState = await waitForRunStatus(svc, runId, ['completed', 'failed']);
    const editAtt = (finalState.attempts as Array<{ toolName: string; status: string; resultSummary: string }>).find(
      (a) => a.toolName === 'edit_file'
    )!;
    assert.equal(editAtt.status, 'failed');
    assert.ok(editAtt.resultSummary.includes('Stale file detected'));
    // External content was preserved untouched!
    assert.equal(fs.readFileSync(path.join(workspace, 'math.mjs'), 'utf8'), externalContent);
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});

test('Scenario 5: denial, cancellation, model outage, unavailable MCP, quota full, origin & traversal security', async () => {
  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-agent-edge-'));
  const dataDir = path.join(tmpRoot, 'data');
  const workspace = createFailingProjectFixture(tmpRoot);
  const llm = await startFakeLlm();

  // Quota set small (256 bytes) to verify quota enforcement cleanly on large output
  const svc = await spawnAgentService({
    dataDir,
    llamaUrl: llm.url,
    env: { AGENT_STORAGE_QUOTA_BYTES: '256' },
  });

  try {
    // A. Security: evil Origin rejected with 403
    const evilResp = await fetch(`${svc.url}/api/v1/health`, {
      headers: { Origin: 'https://evil.example' },
    });
    assert.equal(evilResp.status, 403);

    // B. Security: browser session handshake + CSRF protection
    const sessResp = await fetch(`${svc.url}/api/v1/auth/session`, {
      method: 'POST',
      headers: {
        Origin: 'http://localhost:8080',
        'X-Llama-Agent-Client': '1',
      },
    });
    assert.equal(sessResp.status, 200);
    const cookie = sessResp.headers.get('set-cookie') ?? '';
    assert.ok(cookie.includes('HttpOnly') && cookie.includes('SameSite=Strict'));
    const sessData = (await sessResp.json()) as { csrfToken: string };
    assert.ok(sessData.csrfToken.length >= 32);

    // Cookie mutation WITHOUT X-CSRF-Token must fail 401
    const noCsrf = await fetch(`${svc.url}/api/v1/workspaces`, {
      method: 'POST',
      headers: {
        Origin: 'http://localhost:8080',
        Cookie: cookie.split(';')[0],
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ rootPath: workspace }),
    });
    assert.equal(noCsrf.status, 401);

    // C. Denied approval + path traversal rejection
    llm.setHandler((body, _idx, res) => {
      const tools = body.messages.filter((m) => m.role === 'tool');
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      if (tools.length === 0) {
        writeSseChunk(res, {
          choices: [
            {
              delta: {
                tool_calls: [
                  {
                    index: 0,
                    id: 'call_trav',
                    type: 'function',
                    function: { name: 'read_file', arguments: JSON.stringify({ path: '../../outside.txt' }) },
                  },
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
                    id: 'call_deny',
                    type: 'function',
                    function: {
                      name: 'edit_file',
                      arguments: JSON.stringify({
                        path: 'math.mjs',
                        target: 'return a - b; // BUG: should be +',
                        replacement: 'return a + b;',
                      }),
                    },
                  },
                ],
              },
              finish_reason: 'tool_calls',
            },
          ],
        });
      } else {
        writeSseChunk(res, {
          choices: [{ delta: { content: 'Handled traversal error and denial.' }, finish_reason: 'stop' }],
        });
      }
      res.write('data: [DONE]\n\n');
      res.end();
    });

    const r1 = await apiJson(svc, 'POST', '/api/v1/runs', { goal: 'Test deny & traversal', workspacePath: workspace });
    const runId1 = (r1.data.run as { id: string }).id;
    const wait1 = await waitForRunStatus(svc, runId1, ['waiting_approval']);
    const attTrav = (wait1.attempts as Array<{ toolName: string; isError: boolean; resultSummary: string }>).find(
      (a) => a.toolName === 'read_file'
    )!;
    assert.equal(attTrav.isError, true);
    assert.ok(attTrav.resultSummary.includes('escapes workspace boundary'));

    const decDeny = (wait1.decisions as Array<{ id: string; status: string; actionRevision: number }>).find(
      (d) => d.status === 'pending'
    )!;
    await apiJson(svc, 'POST', `/api/v1/runs/${runId1}/decisions/${decDeny.id}`, {
      decision: 'deny',
      actionRevision: decDeny.actionRevision,
      reason: 'Do not edit yet',
    });
    const done1 = await waitForRunStatus(svc, runId1, ['completed']);
    assert.ok(fs.readFileSync(path.join(workspace, 'math.mjs'), 'utf8').includes('a - b'));
    assert.equal((done1.attempts as Array<{ status: string }>).some((a) => a.status === 'denied'), true);

    // D. Cancellation mid-run while waiting for approval
    const rCancel = await apiJson(svc, 'POST', '/api/v1/runs', { goal: 'Cancel me', workspacePath: workspace });
    const runCancelId = (rCancel.data.run as { id: string }).id;
    await waitForRunStatus(svc, runCancelId, ['waiting_approval']);
    const cancelResp = await apiJson(svc, 'POST', `/api/v1/runs/${runCancelId}/control`, { action: 'cancel' });
    assert.equal(cancelResp.status, 200);
    assert.equal((cancelResp.data.run as { status: string }).status, 'cancelled');

    // E. Unavailable MCP tool surfaces clean tool error without crashing run
    llm.setHandler((body, _idx, res) => {
      const tools = body.messages.filter((m) => m.role === 'tool');
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      if (tools.length === 0) {
        writeSseChunk(res, {
          choices: [
            {
              delta: {
                tool_calls: [
                  {
                    index: 0,
                    id: 'call_mcp_down',
                    type: 'function',
                    function: { name: 'offline_mcp_probe', arguments: '{}' },
                  },
                ],
              },
              finish_reason: 'tool_calls',
            },
          ],
        });
      } else {
        writeSseChunk(res, {
          choices: [{ delta: { content: 'Recovered from offline MCP.' }, finish_reason: 'stop' }],
        });
      }
      res.write('data: [DONE]\n\n');
      res.end();
    });

    const rMcp = await apiJson(svc, 'POST', '/api/v1/runs', {
      goal: 'Probe offline MCP',
      workspacePath: workspace,
      enableMcpTools: true,
    });
    const runMcpId = (rMcp.data.run as { id: string }).id;
    const waitMcp = await waitForRunStatus(svc, runMcpId, ['waiting_approval']);
    const decMcp = (waitMcp.decisions as Array<{ id: string; status: string; actionRevision: number }>).find(
      (d) => d.status === 'pending'
    )!;
    await apiJson(svc, 'POST', `/api/v1/runs/${runMcpId}/decisions/${decMcp.id}`, {
      decision: 'approve',
      actionRevision: decMcp.actionRevision,
    });
    const doneMcp = await waitForRunStatus(svc, runMcpId, ['completed']);
    const mcpAtt = (doneMcp.attempts as Array<{ toolName: string; isError: boolean; resultSummary: string }>).find(
      (a) => a.toolName === 'offline_mcp_probe'
    )!;
    assert.equal(mcpAtt.isError, true);
    assert.ok(mcpAtt.resultSummary.includes('MCP'));

    // F. Full storage quota error when reading huge file (>16KB tries to create artifact >256B quota)
    fs.writeFileSync(path.join(workspace, 'huge.txt'), 'X'.repeat(20_000), 'utf8');
    llm.setHandler((body, _idx, res) => {
      const tools = body.messages.filter((m) => m.role === 'tool');
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      if (tools.length === 0) {
        writeSseChunk(res, {
          choices: [
            {
              delta: {
                tool_calls: [
                  {
                    index: 0,
                    id: 'call_huge',
                    type: 'function',
                    function: { name: 'read_file', arguments: JSON.stringify({ path: 'huge.txt' }) },
                  },
                ],
              },
              finish_reason: 'tool_calls',
            },
          ],
        });
      } else {
        writeSseChunk(res, { choices: [{ delta: { content: 'Saw quota error.' }, finish_reason: 'stop' }] });
      }
      res.write('data: [DONE]\n\n');
      res.end();
    });
    const rQuota = await apiJson(svc, 'POST', '/api/v1/runs', { goal: 'Read huge file', workspacePath: workspace });
    const runQuotaId = (rQuota.data.run as { id: string }).id;
    const doneQuota = await waitForRunStatus(svc, runQuotaId, ['completed', 'failed']);
    const hugeAtt = (doneQuota.attempts as Array<{ isError: boolean; resultSummary: string }>).find(
      (a) => a.resultSummary?.includes('quota')
    );
    assert.ok(hugeAtt && hugeAtt.isError, 'Expected storage quota failure recorded');

    // G. Model server outage: run fails with model_unavailable while service /health stays ok!
    llm.setOffline(true);
    const rOutage = await apiJson(svc, 'POST', '/api/v1/runs', { goal: 'Run during outage', workspacePath: workspace });
    const runOutageId = (rOutage.data.run as { id: string }).id;
    const failedOutage = await waitForRunStatus(svc, runOutageId, ['failed']);
    assert.equal((failedOutage.run as { status: string }).status, 'failed');
    const hOutage = await apiJson(svc, 'GET', '/api/v1/health');
    assert.equal(hOutage.status, 200);
    assert.equal(hOutage.data.ok, true);
    assert.equal((hOutage.data.llamaServer as { status: string }).status, 'http_503');
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
