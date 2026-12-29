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

function writeSseChunk(res: http.ServerResponse, payload: unknown): void {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

async function startFakeLlm() {
  let handler: (
    body: { messages: Array<Record<string, unknown>> },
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
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(
        JSON.stringify([
          {
            tool: 'rea_execute',
            type: 'mcp',
            description: 'REA proxy execute',
            parameters: { type: 'object', properties: { name: { type: 'string' }, input: { type: 'object' } } },
          },
        ])
      );
      return;
    }
    if (req.url === '/v1/chat/completions' && req.method === 'POST') {
      const chunks: Buffer[] = [];
      for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8'));
      handler(body, res);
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
    setHandler: (fn: typeof handler) => {
      handler = fn;
    },
    close: () => new Promise<void>((resolve) => server.close(() => resolve())),
  };
}

interface RunningService {
  proc: ChildProcess;
  url: string;
  token: string;
  stop(): Promise<void>;
}

async function spawnService(dataDir: string, llamaUrl: string): Promise<RunningService> {
  const proc = spawn(
    NODE_EXE,
    [SERVICE_ENTRY, '--port', '0', '--data-dir', dataDir, '--llama-url', llamaUrl],
    {
      env: { ...process.env, AGENT_DISABLE_NATIVE_NOTIFY: '1' },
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
  const exitPromise = new Promise<void>((resolve) => {
    if (proc.exitCode !== null) resolve();
    else proc.once('exit', () => resolve());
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

test('Phase 2 Test 1: ask_user_question survives restart and never auto-submits recommended option', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-p2-q-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });
  const llm = await startFakeLlm();

  let sawAnswer = '';
  llm.setHandler((body, res) => {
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
                  id: 'call_q1',
                  type: 'function',
                  function: {
                    name: 'ask_user_question',
                    arguments: JSON.stringify({
                      questions: [
                        {
                          id: 'fmt',
                          question: 'Which output format?',
                          options: [
                            { label: 'JSON', recommended: true },
                            { label: 'YAML' },
                          ],
                          depends_on_note: 'Determines file generator template.',
                        },
                      ],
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
      sawAnswer = String(tools[0].content);
      writeSseChunk(res, { choices: [{ delta: { content: 'Using your chosen format.' }, finish_reason: 'stop' }] });
    }
    res.write('data: [DONE]\n\n');
    res.end();
  });

  let svc = await spawnService(dataDir, llm.url);
  try {
    const c = await api(svc, 'POST', '/api/v1/runs', { goal: 'Generate config', workspacePath: ws });
    const runId = (c.data.run as { id: string }).id;
    const waiting = await waitForStatus(svc, runId, ['waiting_input']);
    const health = await api(svc, 'GET', '/api/v1/health');
    assert.equal(health.data.activeInferenceSlots, 0);

    const decBefore = (waiting.decisions as Array<{ id: string; kind: string; status: string; actionRevision: number }>).find(
      (d) => d.status === 'pending'
    )!;
    assert.equal(decBefore.kind, 'clarification');

    // Restart service while waiting for clarification!
    await svc.stop();
    svc = await spawnService(dataDir, llm.url);

    const restored = await api(svc, 'GET', `/api/v1/runs/${runId}`);
    assert.equal((restored.data.run as { status: string }).status, 'waiting_input');
    const decAfter = (restored.data.decisions as Array<{ id: string; status: string; actionRevision: number }>).find(
      (d) => d.status === 'pending'
    )!;
    assert.equal(decAfter.id, decBefore.id);

    // Choose non-recommended option "YAML" to confirm recommendation was never auto-submitted
    const ans = await api(svc, 'POST', `/api/v1/runs/${runId}/decisions/${decAfter.id}`, {
      decision: 'answer',
      actionRevision: decAfter.actionRevision,
      answer: { answers: [{ questionId: 'fmt', selected: ['YAML'] }] },
    });
    assert.equal(ans.status, 200);

    await waitForStatus(svc, runId, ['completed']);
    assert.ok(sawAnswer.includes('YAML'));
    assert.ok(!sawAnswer.includes('JSON'));
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Phase 2 Test 2: Plan Mode blocks edit_file and nested live REA tool, enforces revision on approve_plan, and records verification', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-p2-plan-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });
  fs.writeFileSync(path.join(ws, 'app.mjs'), 'export const val = 1;\n', 'utf8');
  fs.writeFileSync(
    path.join(ws, 'app.test.mjs'),
    "import assert from 'node:assert/strict'; import { val } from './app.mjs'; assert.equal(val, 2); console.log('OK');\n",
    'utf8'
  );

  const llm = await startFakeLlm();
  llm.setHandler((body, res) => {
    const tools = body.messages.filter((m) => m.role === 'tool');
    const sawApproved = body.messages.some(
      (m) => m.role === 'user' && String(m.content).includes('approved')
    );
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });

    if (tools.length === 0) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'p1',
                  type: 'function',
                  function: {
                    name: 'update_plan',
                    arguments: JSON.stringify({
                      summary: 'Update val to 2 and test',
                      steps: [
                        { title: 'Edit app.mjs', status: 'pending' },
                        { title: 'Run app.test.mjs', status: 'pending' },
                      ],
                    }),
                  },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else if (tools.length === 1) {
      // Attempt edit_file during Plan Mode (must be blocked!)
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'p2',
                  type: 'function',
                  function: {
                    name: 'edit_file',
                    arguments: JSON.stringify({ path: 'app.mjs', target: '1', replacement: '2' }),
                  },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else if (tools.length === 2) {
      // Attempt nested side-effect rea_execute during Plan Mode (must be blocked!)
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'p3',
                  type: 'function',
                  function: {
                    name: 'rea_execute',
                    arguments: JSON.stringify({ name: 'start_frida_session', input: {} }),
                  },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else if (!sawApproved) {
      writeSseChunk(res, {
        choices: [{ delta: { content: 'Plan ready for approval.' }, finish_reason: 'stop' }],
      });
    } else if (tools.length === 3) {
      // Now in execute mode after approve_plan! Edit still requires approval.
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'e1',
                  type: 'function',
                  function: {
                    name: 'edit_file',
                    arguments: JSON.stringify({ path: 'app.mjs', target: '1', replacement: '2' }),
                  },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else if (tools.length === 4) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: 'e2',
                  type: 'function',
                  function: { name: 'exec_shell_command', arguments: JSON.stringify({ command: 'node app.test.mjs' }) },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else {
      writeSseChunk(res, { choices: [{ delta: { content: 'Executed and verified.' }, finish_reason: 'stop' }] });
    }
    res.write('data: [DONE]\n\n');
    res.end();
  });

  const svc = await spawnService(dataDir, llm.url);
  try {
    const created = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'Change val to 2 safely',
      workspacePath: ws,
      mode: 'plan',
      enableMcpTools: true,
      policyOverride: { allowedShellPrefixes: ['node app.test.mjs'] },
    });
    const runId = (created.data.run as { id: string }).id;
    const planned = await waitForStatus(svc, runId, ['completed']);
    assert.equal((planned.run as { mode: string }).mode, 'plan');
    assert.equal((planned.run as { planRevision: number }).planRevision, 1);
    assert.equal(fs.readFileSync(path.join(ws, 'app.mjs'), 'utf8'), 'export const val = 1;\n');

    const blocked = (planned.attempts as Array<{ toolName: string; status: string; resultSummary: string }>).filter(
      (a) => a.resultSummary?.includes('Blocked by Plan Mode')
    );
    assert.equal(blocked.length, 2, 'Both edit_file and nested rea_execute must be blocked in Plan Mode');

    // Stale plan revision rejected with 409
    const staleApprove = await api(svc, 'POST', `/api/v1/runs/${runId}/control`, {
      action: 'approve_plan',
      expectedPlanRevision: 99,
    });
    assert.equal(staleApprove.status, 409);

    // Valid approval switches to execute mode
    const okApprove = await api(svc, 'POST', `/api/v1/runs/${runId}/control`, {
      action: 'approve_plan',
      expectedPlanRevision: 1,
    });
    assert.equal(okApprove.status, 200);

    // edit_file still asks for explicit permission in execute mode!
    const waiting = await waitForStatus(svc, runId, ['waiting_approval']);
    const editDec = (waiting.decisions as Array<{ id: string; status: string; actionRevision: number }>).find(
      (d) => d.status === 'pending'
    )!;
    await api(svc, 'POST', `/api/v1/runs/${runId}/decisions/${editDec.id}`, {
      decision: 'approve',
      actionRevision: editDec.actionRevision,
    });

    const final = await waitForStatus(svc, runId, ['completed']);
    assert.ok(fs.readFileSync(path.join(ws, 'app.mjs'), 'utf8').includes('val = 2'));
    const ver = (final.run as { timings: { verification: { filesModified: string[]; verifiedChecks: string[]; unverifiedChanges: boolean } } }).timings.verification;
    assert.deepEqual(ver.filesModified, ['app.mjs']);
    assert.equal(ver.verifiedChecks.length, 1);
    assert.equal(ver.unverifiedChanges, false);
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Phase 2 Test 3: Steering queue edit/reorder + follow-up + budget exhaustion', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-p2-steer-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(ws, { recursive: true });
  fs.writeFileSync(path.join(ws, 'a.txt'), 'hello\n', 'utf8');

  const llm = await startFakeLlm();
  const seenFollowUps: string[] = [];
  llm.setHandler((body, res) => {
    const tools = body.messages.filter((m) => m.role === 'tool');
    for (const m of body.messages) {
      if (m.role === 'user' && String(m.content).includes('[Follow-up]')) {
        seenFollowUps.push(String(m.content));
      }
    }
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    if (tools.length < 3) {
      writeSseChunk(res, {
        choices: [
          {
            delta: {
              tool_calls: [
                {
                  index: 0,
                  id: `r_${tools.length}`,
                  type: 'function',
                  function: { name: 'read_file', arguments: JSON.stringify({ path: 'a.txt' }) },
                },
              ],
            },
            finish_reason: 'tool_calls',
          },
        ],
      });
    } else {
      writeSseChunk(res, { choices: [{ delta: { content: 'Done.' }, finish_reason: 'stop' }] });
    }
    res.write('data: [DONE]\n\n');
    res.end();
  });

  const svc = await spawnService(dataDir, llm.url);
  try {
    // A. Budget exhaustion pauses cleanly at maxToolCalls: 2
    const c = await api(svc, 'POST', '/api/v1/runs', {
      goal: 'Read a.txt repeatedly',
      workspacePath: ws,
      budget: { maxToolCalls: 2 },
    });
    const runId = (c.data.run as { id: string }).id;
    const paused = await waitForStatus(svc, runId, ['paused']);
    assert.ok(String((paused.run as { currentAction: string }).currentAction).includes('Tool call budget'));

    // B. Edit & reorder steering items while paused
    await api(svc, 'POST', `/api/v1/runs/${runId}/control`, {
      action: 'steer',
      kind: 'follow_up',
      message: 'first draft',
    });
    const s2 = await api(svc, 'POST', `/api/v1/runs/${runId}/control`, {
      action: 'steer',
      kind: 'follow_up',
      message: 'second item',
    });
    const items = s2.data.steering as Array<{ id: string; content: string }>;
    assert.equal(items.length, 2);

    await api(svc, 'POST', `/api/v1/runs/${runId}/control`, {
      action: 'steer_update',
      steeringId: items[0].id,
      message: 'first edited',
    });
    const reordered = await api(svc, 'POST', `/api/v1/runs/${runId}/control`, {
      action: 'steer_reorder',
      orderedIds: [items[1].id, items[0].id],
    });
    const ord = reordered.data.steering as Array<{ id: string; content: string }>;
    assert.deepEqual(
      ord.map((x) => x.content),
      ['second item', 'first edited']
    );

    // Delete one item cleanly
    await api(svc, 'POST', `/api/v1/runs/${runId}/control`, {
      action: 'steer_delete',
      steeringId: items[1].id,
    });
    const afterDel = await api(svc, 'GET', `/api/v1/runs/${runId}`);
    assert.equal((afterDel.data.steering as unknown[]).length, 1);
    assert.equal((afterDel.data.steering as Array<{ content: string }>)[0].content, 'first edited');
  } finally {
    await svc.stop();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
