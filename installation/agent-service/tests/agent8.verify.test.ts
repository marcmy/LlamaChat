import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { createLogger } from '../src/config.ts';
import { AgentDatabase } from '../src/db.ts';
import { RunManager } from '../src/runner.ts';
import { SCHEMA_VERSION, type ServiceConfig } from '../src/types.ts';
import {
  classifyVerificationOutcome,
  createInitialVerificationState,
  isRepairBudgetExhausted,
  isRepositoryCommand,
  recordFileMutation,
  recordVerificationCheck,
} from '../src/verify.ts';

function writeSse(res: http.ServerResponse, payload: unknown): void {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

function makeConfig(dataDir: string, llamaUrl: string): ServiceConfig {
  const artifactsDir = path.join(dataDir, 'artifacts');
  const proxyArtifactsDir = path.join(dataDir, 'proxy-artifacts');
  const attachmentsDir = path.join(dataDir, 'attachments');
  const logsDir = path.join(dataDir, 'logs');
  for (const d of [dataDir, artifactsDir, proxyArtifactsDir, attachmentsDir, logsDir]) {
    fs.mkdirSync(d, { recursive: true });
  }
  return {
    host: '127.0.0.1',
    port: 0,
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
    allowedOrigins: ['http://127.0.0.1:8080'],
    instanceId: crypto.randomUUID(),
  };
}

async function startFakeLlm(
  onChat: (body: Record<string, unknown>, turn: number, res: http.ServerResponse) => void
) {
  let turn = 0;
  const requests: Array<Record<string, unknown>> = [];
  const server = http.createServer(async (req, res) => {
    const urlPath = (req.url || '/').split('?')[0];
    if (urlPath === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end('{"status":"ok"}');
      return;
    }
    if (urlPath === '/v1/chat/completions' && req.method === 'POST') {
      const chunks: Buffer[] = [];
      for await (const c of req) chunks.push(Buffer.isBuffer(c) ? c : Buffer.from(c));
      const body = JSON.parse(Buffer.concat(chunks).toString('utf8')) as Record<string, unknown>;
      requests.push(body);
      onChat(body, turn++, res);
      return;
    }
    res.writeHead(404);
    res.end();
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()));
  const addr = server.address() as { port: number };
  return {
    url: `http://127.0.0.1:${addr.port}`,
    requests,
    close: () =>
      new Promise<void>((r) => {
        server.closeAllConnections?.();
        server.close(() => r());
      }),
  };
}

function sendToolTurn(
  res: http.ServerResponse,
  calls: Array<{ id: string; name: string; args: Record<string, unknown> }>
) {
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

async function waitForStatuses(db: AgentDatabase, runId: string, targets: string[], timeoutMs = 10_000) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    const r = db.getRun(runId);
    if (r && targets.includes(r.status)) return r;
    await new Promise((r) => setTimeout(r, 25));
  }
  throw new Error(`Timed out waiting for ${targets.join('|')}, got ${db.getRun(runId)?.status}`);
}

test('Verify unit: outcome classification distinguishes pass, exit-zero-unverified, assertion fail, timeout, missing dep, denied', () => {
  assert.equal(
    classifyVerificationOutcome({
      toolName: 'exec_shell_command',
      rawArgs: '{"command":"node --test a.test.mjs"}',
      content: 'Exit code: 0\n\nSTDOUT:\npass 3\nfail 0',
      isError: false,
    }).outcome,
    'passed'
  );
  assert.equal(
    classifyVerificationOutcome({
      toolName: 'exec_shell_command',
      rawArgs: '{"command":"node script.mjs"}',
      content: 'Exit code: 0\n\nSTDOUT:\ndone',
      isError: false,
    }).outcome,
    'exit_zero_unverified'
  );
  assert.equal(
    classifyVerificationOutcome({
      toolName: 'exec_shell_command',
      rawArgs: '{"command":"node script.mjs"}',
      content: 'Exit code: 0',
      isError: false,
    }).outcome,
    'exit_zero_unverified'
  );
  assert.equal(
    classifyVerificationOutcome({
      toolName: 'exec_shell_command',
      rawArgs: '{"command":"node test.mjs"}',
      content: 'Exit code: 1\n\nSTDERR:\nAssertionError: 1 !== 2',
      isError: true,
    }).outcome,
    'assertion_failed'
  );
  assert.equal(
    classifyVerificationOutcome({
      toolName: 'exec_shell_command',
      rawArgs: '{"command":"python check.py"}',
      content: 'Exit code: -1 (timed out after 5000ms)',
      isError: true,
    }).outcome,
    'timeout'
  );
  assert.equal(
    classifyVerificationOutcome({
      toolName: 'exec_shell_command',
      rawArgs: '{"command":"python check.py"}',
      content: 'Exit code: 1\n\nSTDERR:\nModuleNotFoundError: No module named \'sympy\'',
      isError: true,
    }).outcome,
    'missing_dependency'
  );
  assert.equal(
    classifyVerificationOutcome({
      toolName: 'exec_shell_command',
      rawArgs: '{"command":"node test.mjs"}',
      content: 'Tool "exec_shell_command" denied by user.',
      isError: true,
      denied: true,
    }).outcome,
    'denied'
  );
});

test('Verify unit: stale evidence invalidation, duplicate detection, and 2-repair limit', () => {
  let st = createInitialVerificationState(true, 2);
  // Baseline fail (0 repairs used)
  const r1 = recordVerificationCheck(st, {
    toolName: 'exec_shell_command',
    commandOrInput: 'node test.mjs',
    rawArgs: '{"command":"node test.mjs"}',
    content: 'Exit code: 1\n\nSTDERR:\nIndexError: no such group',
    isError: true,
    cwd: 'C:\\ws',
    fileHashes: { 'a.py': 'aaa' },
    evidenceArtifactId: 'art_1',
    summary: 'fail 1',
  });
  st = r1.state;
  assert.equal(st.status, 'failed');
  assert.equal(st.repairsUsed, 0);
  assert.equal(st.remainingRepairs, 2);

  // Duplicate identical check on same revision
  const dup = recordVerificationCheck(st, {
    toolName: 'exec_shell_command',
    commandOrInput: 'node test.mjs',
    rawArgs: '{"command":"node test.mjs"}',
    content: 'Exit code: 1\n\nSTDERR:\nIndexError: no such group',
    isError: true,
    cwd: 'C:\\ws',
    fileHashes: { 'a.py': 'aaa' },
    evidenceArtifactId: 'art_2',
    summary: 'fail dup',
  });
  assert.equal(dup.duplicate, true);
  assert.equal(dup.state.repairsUsed, 0);

  // Edit invalidates prior check
  st = recordFileMutation(st, 'a.py', 'bbb');
  assert.equal(st.status, 'unverified');
  assert.equal(st.candidateRevision, 1);
  assert.ok(st.checks.every((c) => c.stale));

  // Repair attempt 1 fails with same error -> noProgress + repairsUsed=1
  const r2 = recordVerificationCheck(st, {
    toolName: 'exec_shell_command',
    commandOrInput: 'node test.mjs',
    rawArgs: '{"command":"node test.mjs"}',
    content: 'Exit code: 1\n\nSTDERR:\nIndexError: no such group',
    isError: true,
    cwd: 'C:\\ws',
    fileHashes: { 'a.py': 'bbb' },
    evidenceArtifactId: 'art_3',
    summary: 'fail 2',
  });
  st = r2.state;
  assert.equal(r2.noProgress, true);
  assert.equal(st.repairsUsed, 1);
  assert.equal(st.remainingRepairs, 1);

  // Repair attempt 2 fails -> repairExhausted!
  st = recordFileMutation(st, 'a.py', 'ccc');
  const r3 = recordVerificationCheck(st, {
    toolName: 'exec_shell_command',
    commandOrInput: 'node test.mjs',
    rawArgs: '{"command":"node test.mjs"}',
    content: 'Exit code: 1\n\nSTDERR:\nAssertionError: wrong value',
    isError: true,
    cwd: 'C:\\ws',
    fileHashes: { 'a.py': 'ccc' },
    evidenceArtifactId: 'art_4',
    summary: 'fail 3',
  });
  assert.equal(r3.repairExhausted, true);
  assert.equal(r3.state.repairsUsed, 2);
  assert.equal(r3.state.remainingRepairs, 0);
  assert.equal(r3.state.status, 'failed');
  assert.ok(r3.guidanceMessage?.includes('repair limit reached'));
  assert.equal(isRepairBudgetExhausted(r3.state), true);
  assert.equal(isRepairBudgetExhausted(st), false);

  // Initial implementation edit after only a denied check (SemVer replay pattern) stays repairsUsed=0
  let replayState = createInitialVerificationState(true, 2);
  replayState = recordVerificationCheck(replayState, {
    toolName: 'sympy_compute',
    commandOrInput: 'sympy_compute',
    rawArgs: '{}',
    content: 'Tool "sympy_compute" denied by user.',
    isError: true,
    denied: true,
    cwd: 'C:\\ws',
    fileHashes: { 'candidate.py': 'aaa' },
    evidenceArtifactId: 'art_d',
    summary: 'denied',
  }).state;
  replayState = recordFileMutation(replayState, 'candidate.py', 'bbb');
  assert.equal(isRepairBudgetExhausted(replayState), false);
  const replayPass = recordVerificationCheck(replayState, {
    toolName: 'exec_shell_command',
    commandOrInput: 'python check_visible.py',
    rawArgs: '{"command":"python check_visible.py"}',
    content: 'Exit code: 0\n\nSTDOUT:\n8/8 passed',
    isError: false,
    cwd: 'C:\\ws',
    fileHashes: { 'candidate.py': 'bbb' },
    evidenceArtifactId: 'art_p',
    summary: '8/8 passed',
  });
  assert.equal(replayPass.state.repairsUsed, 0);
  assert.equal(replayPass.state.status, 'passed');
  assert.equal(isRepairBudgetExhausted(replayPass.state), false);
});

test('Verify unit: a repaired failure does not count against the rest of a long job', () => {
  let st = createInitialVerificationState(true, 2);
  const check = (command: string, ok: boolean) => {
    const { state } = recordVerificationCheck(st, {
      toolName: 'exec_shell_command', commandOrInput: command, rawArgs: JSON.stringify({ command }),
      content: ok ? 'Exit code: 0\n\nSTDOUT:\n8 passed' : 'Exit code: 1\n\nSTDERR:\nAssertionError: wrong value',
      isError: !ok, cwd: 'C:\\ws', fileHashes: {}, evidenceArtifactId: null, summary: command,
    });
    st = state;
  };
  const edit = () => (st = recordFileMutation(st, 'a.py', 'x'));

  check('cargo test', false);
  edit(); check('cargo test', false);
  edit(); check('cargo test', true);
  assert.equal(st.repairsUsed, 2);
  // the tests pass; now a text for the pull request is written, and then another file
  edit();
  assert.equal(isRepairBudgetExhausted(st), false);
  edit();
  assert.equal(isRepairBudgetExhausted(st), false);
  // a new failure has repairs of its own
  check('cargo test', false);
  assert.equal(st.repairsUsed, 0);
  assert.equal(isRepairBudgetExhausted(st), false);

  // another check that passes in between does not start the count again
  edit(); check('cargo check', true); check('cargo test', false);
  assert.equal(st.repairsUsed, 1);
  edit(); check('cargo check', true); check('cargo test', false);
  assert.equal(st.repairsUsed, 2);
  edit();
  assert.equal(isRepairBudgetExhausted(st), true);
});

test('Verify unit: the repair limit is about edits, not about recording and publishing the work', () => {
  const is = (command: string) => isRepositoryCommand(JSON.stringify({ command }));
  for (const command of [
    'gh pr create --repo a/b --base main --title "Add the fork\'s installer > now & here" --body-file pr-body.md 2>&1',
    'gh api repos/a/b/pulls -X POST --input payload.json --jq ".html_url + \\" #\\""'.replaceAll('\\"', "'"),
    'git remote -v', 'git status --short & echo done & where gh', 'git add -A && git commit -m "x" && git push -u origin b',
  ]) assert.equal(is(command), true, command);
  for (const command of [
    'git checkout -- a.py', 'git restore a.py', 'git apply fix.patch', 'git reset --hard', 'git diff --output=a.py', 'git show HEAD:a.py > a.py',
    'echo x > a.py', 'git status & del a.py', 'gh pr checkout 4', 'gh release download', 'sed -i s/a/b/ a.py', 'powershell -c "Set-Content a.py x"', 'git push "', '', 'git status\ndel a.py',
  ]) assert.equal(is(command), false, command);
});

test('Verify integration: repair limit hard-blocks further file writes before disk edit, including after restart', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-a81-cap-'));
  const ws = path.join(tmp, 'ws');
  const dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws, { recursive: true });
  const calcPath = path.join(ws, 'calc.mjs');
  fs.writeFileSync(calcPath, 'export const add = (a, b) => a - b;\n', 'utf8');
  fs.writeFileSync(
    path.join(ws, 'check.mjs'),
    "import assert from 'node:assert/strict'; import { add } from './calc.mjs'; assert.equal(add(2,3), 5); console.log('PASS: 1/1 passed');\n",
    'utf8'
  );

  const toolMessages: string[] = [];
  let step = 0;
  const llm = await startFakeLlm((body, _turn, res) => {
    const msgs = (body.messages ?? []) as Array<{ role: string; content?: string }>;
    const lastTool = [...msgs].reverse().find((m) => m.role === 'tool');
    if (lastTool?.content) toolMessages.push(String(lastTool.content));

    const current = step++;
    if (current === 0) sendToolTurn(res, [{ id: 't0', name: 'exec_shell_command', args: { command: 'node check.mjs' } }]);
    else if (current === 1) sendToolTurn(res, [{ id: 't1', name: 'edit_file', args: { path: 'calc.mjs', target: 'a - b', replacement: 'a * b' } }]);
    else if (current === 2) sendToolTurn(res, [{ id: 't2', name: 'exec_shell_command', args: { command: 'node check.mjs' } }]);
    else if (current === 3) sendToolTurn(res, [{ id: 't3', name: 'edit_file', args: { path: 'calc.mjs', target: 'a * b', replacement: 'a / b' } }]);
    else if (current === 4) sendToolTurn(res, [{ id: 't4', name: 'exec_shell_command', args: { command: 'node check.mjs' } }]);
    else if (current === 5) sendToolTurn(res, [{ id: 't5', name: 'edit_file', args: { path: 'calc.mjs', target: 'a / b', replacement: 'a + b' } }]);
    else if (current === 6) sendToolTurn(res, [{ id: 't6', name: 'exec_shell_command', args: { command: 'node gate.mjs' } }]);
    else if (current === 7) sendToolTurn(res, [{ id: 't7', name: 'edit_file', args: { path: 'calc.mjs', target: 'a / b', replacement: 'a + b' } }]);
    else sendTextTurn(res, 'Stopped after repair limit.');
  });

  const cfg = makeConfig(dataDir, llm.url);
  const logger = createLogger(cfg.logsDir, []);
  let db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  let runner = new RunManager(cfg, db, logger);
  try {
    const created = runner.createAndStartRun({
      goal: 'Fix calc.mjs with strict 2-repair cap',
      workspacePath: ws,
      verifyEnabled: true,
      policyOverride: { allowedShellPrefixes: ['node check.mjs'], autoAllowWritesInCwd: true },
    });
    await waitForStatuses(db, created.run.id, ['waiting_approval']);
    assert.ok(fs.readFileSync(calcPath, 'utf8').includes('a / b'));
    assert.equal(isRepairBudgetExhausted(db.getRun(created.run.id)?.verificationState), true);

    const gateDec = db.getDecisions(created.run.id, true)[0];
    await runner.shutdown();
    db.close();

    db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
    runner = new RunManager(cfg, db, logger);
    runner.recoverOnStartup();
    assert.equal(isRepairBudgetExhausted(db.getRun(created.run.id)?.verificationState), true);

    await runner.resolveDecision(created.run.id, gateDec.id, {
      decision: 'deny',
      actionRevision: gateDec.actionRevision,
      reason: 'resume after restart check',
    });
    const done = await waitForStatuses(db, created.run.id, ['completed']);
    assert.equal((done.timings?.verification as { repairsUsed: number }).repairsUsed, 2);
    assert.ok(fs.readFileSync(calcPath, 'utf8').includes('a / b'));
    assert.ok(!fs.readFileSync(calcPath, 'utf8').includes('a + b'));
    const blockedCount = toolMessages.filter((m) =>
      m.includes('Further file edits are blocked')
    ).length;
    assert.equal(blockedCount, 2);
  } finally {
    await runner.shutdown();
    db.close();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Verify integration: failed assertion -> targeted repair -> pass, plus exit-zero-unverified stays partially_checked', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-a8-ver-'));
  const ws = path.join(tmp, 'ws');
  const dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws, { recursive: true });
  fs.writeFileSync(path.join(ws, 'calc.mjs'), 'export const add = (a, b) => a - b;\n', 'utf8');
  fs.writeFileSync(
    path.join(ws, 'check.mjs'),
    "import assert from 'node:assert/strict'; import { add } from './calc.mjs'; assert.equal(add(2,3), 5); console.log('PASS_CHECK: 1/1 passed');\n",
    'utf8'
  );
  fs.writeFileSync(path.join(ws, 'silent.mjs'), "console.log('done');\n", 'utf8');

  const llm = await startFakeLlm((_body, turn, res) => {
    if (turn === 0) sendToolTurn(res, [{ id: 'c1', name: 'exec_shell_command', args: { command: 'node check.mjs' } }]);
    else if (turn === 1) sendToolTurn(res, [{ id: 'c2', name: 'edit_file', args: { path: 'calc.mjs', target: 'a - b', replacement: 'a + b' } }]);
    else if (turn === 2) sendToolTurn(res, [{ id: 'c3', name: 'exec_shell_command', args: { command: 'node check.mjs' } }]);
    else if (turn === 3) sendTextTurn(res, 'Fixed and verified.');
    else if (turn === 4) sendToolTurn(res, [{ id: 's1', name: 'exec_shell_command', args: { command: 'node silent.mjs' } }]);
    else sendTextTurn(res, 'Ran silent script.');
  });

  const cfg = makeConfig(dataDir, llm.url);
  const logger = createLogger(cfg.logsDir, []);
  const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  const runner = new RunManager(cfg, db, logger);
  try {
    const r1 = runner.createAndStartRun({
      goal: 'Fix calc.mjs so check.mjs passes',
      workspacePath: ws,
      verifyEnabled: true,
      policyOverride: { allowedShellPrefixes: ['node check.mjs', 'node silent.mjs'], autoAllowWritesInCwd: true },
    });
    const done1 = await waitForStatuses(db, r1.run.id, ['completed']);
    const ver1 = done1.timings?.verification as Record<string, unknown>;
    assert.equal(ver1.status, 'passed');
    assert.equal(ver1.repairsUsed, 1);
    assert.equal(ver1.remainingRepairs, 1);
    assert.equal((ver1.checks as Array<{ stale: boolean }>)[0].stale, true);
    assert.equal((ver1.checks as Array<{ passed: boolean }>)[1].passed, true);
    assert.ok(String((llm.requests[0].messages as Array<{ content: string }>)[0].content).includes('VERIFY WORKFLOW ACTIVE'));
    assert.ok(db.listArtifacts(r1.run.id).some((a) => a.kind === 'verification_evidence'));

    const r2 = runner.createAndStartRun({
      goal: 'Run silent.mjs check',
      workspacePath: ws,
      verifyEnabled: true,
      policyOverride: { allowedShellPrefixes: ['node silent.mjs'] },
    });
    const done2 = await waitForStatuses(db, r2.run.id, ['completed']);
    const ver2 = done2.timings?.verification as Record<string, unknown>;
    assert.equal(ver2.status, 'partially_checked');
  } finally {
    await runner.shutdown();
    db.close();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('Verify integration: denial blocks cleanly, restart preserves verification state, Plan ignores verify, budget warns & persists verified work, Emergency Stop halts', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-a8-ctrl-'));
  const ws = path.join(tmp, 'ws');
  const dataDir = path.join(tmp, 'data');
  fs.mkdirSync(ws, { recursive: true });
  fs.writeFileSync(path.join(ws, 'f.mjs'), 'export const x = 1;\n', 'utf8');
  fs.writeFileSync(
    path.join(ws, 't.mjs'),
    "import assert from 'node:assert/strict'; import { x } from './f.mjs'; assert.equal(x, 1); console.log('ok 1/1 passed');\n",
    'utf8'
  );

  let mode: 'deny' | 'plan' | 'budget' | 'restart' = 'deny';
  let toolMessagesSeen: string[] = [];
  const llm = await startFakeLlm((body, _turn, res) => {
    const tools = ((body.messages ?? []) as Array<{ role: string; content?: string }>).filter((m) => m.role === 'tool');
    toolMessagesSeen = tools.map((m) => String(m.content ?? ''));
    if (mode === 'deny') {
      if (tools.length === 0) sendToolTurn(res, [{ id: 'd1', name: 'exec_shell_command', args: { command: 'node t.mjs' } }]);
      else sendTextTurn(res, 'Blocked by permission denial.');
    } else if (mode === 'plan') {
      sendTextTurn(res, 'Plan only.');
    } else if (mode === 'budget') {
      if (tools.length === 0) sendToolTurn(res, [{ id: 'b1', name: 'read_file', args: { path: 'f.mjs' } }]);
      else if (tools.length === 1) sendToolTurn(res, [{ id: 'b2', name: 'read_file', args: { path: 't.mjs' } }]);
      else if (tools.length === 2) sendToolTurn(res, [{ id: 'b3', name: 'exec_shell_command', args: { command: 'node t.mjs' } }]);
      else if (tools.length === 3) sendToolTurn(res, [{ id: 'b4', name: 'read_file', args: { path: 'f.mjs' } }]);
      else sendToolTurn(res, [{ id: 'b5', name: 'read_file', args: { path: 'f.mjs' } }]);
    } else {
      if (tools.length === 0) sendToolTurn(res, [{ id: 'rs1', name: 'exec_shell_command', args: { command: 'node t.mjs' } }]);
      else sendTextTurn(res, 'After restart check.');
    }
  });

  const cfg = makeConfig(dataDir, llm.url);
  const logger = createLogger(cfg.logsDir, []);
  let db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  let runner = new RunManager(cfg, db, logger);
  try {
    assert.equal(SCHEMA_VERSION, 7);

    // 1. Denied shell action -> blocked status & guidance
    mode = 'deny';
    const dRun = runner.createAndStartRun({
      goal: 'Run test',
      workspacePath: ws,
      verifyEnabled: true,
      permissionMode: 'ask',
    });
    await waitForStatuses(db, dRun.run.id, ['waiting_approval']);
    const dDec = db.getDecisions(dRun.run.id, true)[0];
    await runner.resolveDecision(dRun.run.id, dDec.id, {
      decision: 'deny',
      actionRevision: dDec.actionRevision,
      reason: 'User denied test run',
    });
    const dDone = await waitForStatuses(db, dRun.run.id, ['completed']);
    assert.equal((dDone.timings?.verification as { status: string }).status, 'blocked');
    assert.ok(toolMessagesSeen[0]?.includes('Do NOT try a workaround'));

    // 2. Plan mode forces verifyEnabled = false
    mode = 'plan';
    const pRun = runner.createAndStartRun({
      goal: 'Plan changes',
      workspacePath: ws,
      mode: 'plan',
      verifyEnabled: true,
    });
    assert.equal(pRun.run.verifyEnabled, false);
    await waitForStatuses(db, pRun.run.id, ['completed']);

    // 3. Budget warnings & persisted verified work on pause
    mode = 'budget';
    const bRun = runner.createAndStartRun({
      goal: 'Inspect and verify with cap 4',
      workspacePath: ws,
      verifyEnabled: true,
      budget: { maxToolCalls: 4 },
      policyOverride: { allowedShellPrefixes: ['node t.mjs'] },
    });
    const bPaused = await waitForStatuses(db, bRun.run.id, ['paused']);
    assert.equal((bPaused.timings?.verification as { status: string }).status, 'passed');
    assert.ok(toolMessagesSeen.some((t) => t.includes('Budget notice: 2 tool call(s) remaining')));
    assert.ok(toolMessagesSeen.some((t) => t.includes('Budget notice: 0 tool calls remaining')));

    // 4. Restart during approval recovers verification state without replaying
    mode = 'restart';
    const rRun = runner.createAndStartRun({
      goal: 'Verify after restart',
      workspacePath: ws,
      verifyEnabled: true,
      permissionMode: 'ask',
    });
    await waitForStatuses(db, rRun.run.id, ['waiting_approval']);
    const pendingDec = db.getDecisions(rRun.run.id, true)[0];
    await runner.shutdown();
    db.close();

    db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
    runner = new RunManager(cfg, db, logger);
    runner.recoverOnStartup();
    assert.equal(db.getRun(rRun.run.id)?.status, 'waiting_approval');
    assert.equal(db.getRun(rRun.run.id)?.verifyEnabled, true);
    await runner.resolveDecision(rRun.run.id, pendingDec.id, {
      decision: 'approve',
      actionRevision: pendingDec.actionRevision,
    });
    const rDone = await waitForStatuses(db, rRun.run.id, ['completed']);
    assert.equal((rDone.timings?.verification as { status: string }).status, 'passed');

    // 5. Emergency stop halts active/new verify runs
    await runner.triggerEmergencyStop('unit test estop');
    assert.throws(() =>
      runner.createAndStartRun({ goal: 'Blocked run', workspacePath: ws, verifyEnabled: true })
    );
    runner.clearEmergencyStop();
  } finally {
    await runner.shutdown();
    db.close();
    await llm.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
