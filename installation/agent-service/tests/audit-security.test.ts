import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import {
  createDefaultToolAutoApprovalPolicy,
  evaluateShellCommand,
  evaluateToolAutoApproval,
  matchesSensitivePath,
} from '../../../ui/apps/chat/src/lib/utils/tool-permission-policy.ts';
import { shellGuiInputReason } from '../../../ui/apps/chat/src/lib/utils/gui-input-guard.ts';
import { redactSensitiveText, setDynamicSecretProvider } from '../src/artifacts.ts';
import { buildMinimalSubprocessEnv } from '../src/config.ts';
import { AgentDatabase } from '../src/db.ts';
import { grantsCover, grantOffers } from '../src/desktop-grants.ts';
import { startHttpServer } from '../src/http-server.ts';
import { ProviderManager } from '../src/providers.ts';
import { RunManager } from '../src/runner.ts';
import { SecretStore } from '../src/secrets.ts';
import { resolveWorkspacePath } from '../src/tools.ts';
import { classifyVerificationOutcome } from '../src/verify.ts';

test('SEC-001: cmd.exe parser differentials rejected for auto-allow', () => {
  const policy = createDefaultToolAutoApprovalPolicy();
  const bypasses = [
    "echo 'hi & whoami'",
    'echo \\" & calc',
    'w^h^o^a^m^i',
    'echo %BRAVE_API_KEY%',
    'echo !SECRET!',
    'echo (test)',
    'git status\nwhoami',
  ];
  for (const cmd of bypasses) {
    const res = evaluateShellCommand(cmd, policy);
    assert.equal(res.action, 'ask', `Expected ask for bypass: ${cmd}`);
  }
  // Safe read-only commands must still pass cleanly
  assert.equal(evaluateShellCommand('git status', policy).action, 'allow');
  assert.equal(evaluateShellCommand('git diff --stat', policy).action, 'allow');
  assert.equal(evaluateShellCommand('rg "hello" src', policy).action, 'allow');
});

test('SEC-006 / CHAT-002 / SEC-014 / SEC-016: dangerous flags, pipes, and mutating REA tools blocked', () => {
  const policy = createDefaultToolAutoApprovalPolicy();
  policy.allowedShellPrefixes = ['git status'];

  const dangerous = [
    'git diff --output=out.txt',
    'git diff --ext-diff',
    'git branch new-branch',
    'rg --pre=cmd foo .',
    'fd -x cmd',
    'sort -o out.txt in.txt',
    'find . -fprint out.txt',
    'node --check -r evil.js x.js',
    'xxd in.bin out.txt',
    'git status | evil_binary',
  ];
  for (const cmd of dangerous) {
    const res = evaluateShellCommand(cmd, policy);
    assert.equal(res.action, 'ask', `Expected ask for dangerous command: ${cmd}`);
  }

  // Piped safe segment after allowed prefix remains allowed
  assert.equal(evaluateShellCommand('git status | head -n 5', policy).action, 'allow');

  // SEC-016: mutating/import REA subtools require approval
  for (const sub of ['reset_investigation', 'open_binary', 'import_evidence_bundle', 'comment']) {
    const r = evaluateToolAutoApproval({
      toolName: 'rea_execute',
      rawArgs: JSON.stringify({ name: sub, input: {} }),
      policy,
    });
    assert.equal(r.action, 'ask', `Expected ask for REA subtool: ${sub}`);
  }

  // CHAT-014: NTFS ADS suffix on .env detected
  assert.equal(matchesSensitivePath('.env::$DATA', 'C:\\work', policy.sensitivePathPatterns), '.env');
});

test('SEC-024: gui-input-guard handles single quotes and multiple encoded flags', () => {
  assert.ok(shellGuiInputReason("rg '[SendKeys]::SendWait' & calc") !== null);
  const b64Safe = Buffer.from('Write-Host hi', 'utf16le').toString('base64');
  const b64Bad = Buffer.from('Add-Type; [SendKeys]::SendWait("x")', 'utf16le').toString('base64');
  assert.ok(shellGuiInputReason(`cmd -enc ${b64Safe} -enc ${b64Bad}`) !== null);
});

test('SEC-004: redactSensitiveText masks dynamic secrets, prefixed keys, and modern tokens', () => {
  const dyn = `tok_${crypto.randomBytes(12).toString('hex')}`;
  setDynamicSecretProvider(() => [dyn]);
  try {
    const sample = `BRAVE_SEARCH_API_KEY=BSA1234567890abcdef token=${dyn} gh=github_pat_11ABCDEF0123456789abcdef hf=hf_abcdefghijklmnopqrstuv`;
    const { text, redactedCount } = redactSensitiveText(sample);
    assert.ok(redactedCount >= 4);
    assert.ok(!text.includes(dyn));
    assert.ok(!text.includes('BSA1234567890abcdef'));
    assert.ok(!text.includes('github_pat_11ABCDEF0123456789abcdef'));
    assert.ok(!text.includes('hf_abcdefghijklmnopqrstuv'));
  } finally {
    setDynamicSecretProvider(null);
  }
});

test('SEC-008: buildMinimalSubprocessEnv strips API keys and tokens', () => {
  const prev = { ...process.env };
  process.env.BRAVE_API_KEY = 'secret_brave';
  process.env.HF_TOKEN = 'secret_hf';
  process.env.EXA_API_KEY = 'secret_exa';
  process.env.AGENT_TOKEN = 'secret_agent';
  try {
    const env = buildMinimalSubprocessEnv();
    assert.equal(env.BRAVE_API_KEY, undefined);
    assert.equal(env.HF_TOKEN, undefined);
    assert.equal(env.EXA_API_KEY, undefined);
    assert.equal(env.AGENT_TOKEN, undefined);
    assert.ok(env.PATH || env.Path);
  } finally {
    for (const k of ['BRAVE_API_KEY', 'HF_TOKEN', 'EXA_API_KEY', 'AGENT_TOKEN']) {
      if (prev[k] === undefined) delete process.env[k];
      else process.env[k] = prev[k];
    }
  }
});

test('SEC-005 / SEC-017: resolveWorkspacePath blocks ADS, reserved names, and dangling symlinks', () => {
  const ws = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-sec005-'));
  try {
    assert.throws(() => resolveWorkspacePath(ws, 'file.txt:stream', { allowMissingLeaf: true }));
    assert.throws(() => resolveWorkspacePath(ws, 'CON', { allowMissingLeaf: true }));
    assert.throws(() => resolveWorkspacePath(ws, 'C:relative.txt', { allowMissingLeaf: true }));
    assert.throws(() => resolveWorkspacePath(ws, '\\\\?\\C:\\Windows\\win.ini'));
    assert.throws(() => resolveWorkspacePath(ws, 'trailing. ', { allowMissingLeaf: true }));

    // Dangling symlink pointing outside workspace (skip gracefully if symlink privilege unavailable)
    const linkPath = path.join(ws, 'dangling-out.txt');
    let created = false;
    try {
      fs.symlinkSync(path.join(os.tmpdir(), 'nonexistent-outside-target-999.txt'), linkPath, 'file');
      created = true;
    } catch {
      created = false;
    }
    if (created) {
      assert.throws(() => resolveWorkspacePath(ws, 'dangling-out.txt', { allowMissingLeaf: true }));
    }
  } finally {
    fs.rmSync(ws, { recursive: true, force: true });
  }
});

test('SEC-002: duckdb_query blocks read_text() and getenv()', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-sec002-'));
  const ws = path.join(tmp, 'ws');
  const data = path.join(tmp, 'data');
  fs.mkdirSync(ws, { recursive: true });
  fs.mkdirSync(data, { recursive: true });
  fs.writeFileSync(path.join(ws, 'sample.csv'), 'a,b\n1,2\n', 'utf8');
  try {
    const pm = new ProviderManager(data, new SecretStore(data));
    const r1 = await pm.executeAdapterTool('duckdb_query', { path: 'sample.csv', sql: "SELECT * FROM read_text('C:/Windows/win.ini')" }, ws);
    assert.equal(r1.isError, true);
    const r2 = await pm.executeAdapterTool('duckdb_query', { path: 'sample.csv', sql: "SELECT getenv('PATH')" }, ws);
    assert.equal(r2.isError, true);
    const r3 = await pm.executeAdapterTool('duckdb_query', { path: 'sample.csv', sql: 'SELECT a, b FROM t' }, ws);
    assert.equal(r3.isError, false);
    assert.ok(r3.content.includes('"rowCount": 1'));
  } finally {
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});

test('SEC-011 / SEC-029: rawArgs cannot fake PASS_EVIDENCE_RX; desktop grants fail closed & exclude launch_app', () => {
  const v = classifyVerificationOutcome({
    toolName: 'exec_shell_command',
    rawArgs: '{"command":"echo hello # pass ok verified"}',
    content: 'Exit code: 0\n\nSTDOUT:\nhello world',
    isError: false,
  });
  assert.equal(v.passed, false);
  assert.equal(v.outcome, 'exit_zero_unverified');

  const grants = { desktop: true, apps: new Map<string, string>() };
  // Sensitive apps are never covered by blanket desktop grants and never receive a 'desktop' grant offer
  assert.equal(grantsCover(grants, [{ key: 'exe:term', name: 'Terminal', sensitive: true }]), false);
  assert.deepEqual(grantOffers(undefined, [{ key: 'exe:term', name: 'Terminal', sensitive: true }]).map((o) => o.scope), ['app']);
  // Agent9.2 contract preserved for non-sensitive apps
  assert.equal(grantsCover(grants, [{ key: 'exe:foo', name: 'Foo', sensitive: false }]), true);
  assert.deepEqual(grantOffers(undefined, [{ key: 'exe:foo', name: 'Foo', sensitive: false }]).map((o) => o.scope), ['app', 'desktop']);
});

test('SEC-012 / SEC-003 / SEC-022 / SEC-023: dataDir boundary, auth/session Origin, provider secret scoping, nosniff', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-sec-http-'));
  const dataDir = path.join(tmp, 'agent-data');
  const ws = path.join(tmp, 'ws');
  fs.mkdirSync(dataDir, { recursive: true });
  fs.mkdirSync(ws, { recursive: true });
  const db = new AgentDatabase(path.join(dataDir, 'agent.db'), path.join(dataDir, 'artifacts'), 10 << 20, path.join(dataDir, 'attachments'));
  const apiToken = crypto.randomBytes(32).toString('hex');
  const cfg = {
    host: '127.0.0.1',
    port: 0,
    llamaUrl: 'http://127.0.0.1:19999',
    dataDir,
    artifactsDir: path.join(dataDir, 'artifacts'),
    proxyArtifactsDir: path.join(dataDir, 'proxy-artifacts'),
    attachmentsDir: path.join(dataDir, 'attachments'),
    logsDir: path.join(dataDir, 'logs'),
    dbPath: path.join(dataDir, 'agent.db'),
    tokenPath: path.join(dataDir, 'session.token'),
    lockPath: path.join(dataDir, 'service.lock'),
    storageQuotaBytes: 10 << 20,
    allowedOrigins: ['http://127.0.0.1:8080'],
    instanceId: 'test-sec',
  };
  const logger = { info() {}, warn() {}, error() {} };
  const pm = new ProviderManager(dataDir, new SecretStore(dataDir));
  const runner = new RunManager(cfg, db, logger, pm);
  const httpSvc = await startHttpServer({ cfg, db, runner, apiToken, logger, startedAt: Date.now() });
  const base = `http://127.0.0.1:${httpSvc.port}`;

  try {
    // SEC-012
    assert.throws(() => db.ensureWorkspace(dataDir));
    assert.throws(() => db.ensureWorkspace(tmp));
    assert.throws(() => db.ensureWorkspace('C:\\'));
    assert.ok(db.ensureWorkspace(ws).id);

    // SEC-023: nosniff + health hides latchPath
    const health = await fetch(`${base}/api/v1/health`);
    assert.equal(health.headers.get('x-content-type-options'), 'nosniff');
    const hJson = (await health.json()) as { emergencyStop: Record<string, unknown> };
    assert.equal(hJson.emergencyStop.latchPath, undefined);

    // SEC-003: /auth/session without Origin and without token rejected
    const noOrig = await fetch(`${base}/api/v1/auth/session`, {
      method: 'POST',
      headers: { 'X-Llama-Agent-Client': '1' },
    });
    assert.equal(noOrig.status, 403);

    // SEC-003: cookie session cannot create bypass run
    const sResp = await fetch(`${base}/api/v1/auth/session`, {
      method: 'POST',
      headers: { Origin: 'http://127.0.0.1:8080', 'X-Llama-Agent-Client': '1' },
    });
    assert.equal(sResp.status, 200);
    const cookie = (sResp.headers.get('set-cookie') ?? '').split(';')[0];
    const { csrfToken } = (await sResp.json()) as { csrfToken: string };
    const bypass = await fetch(`${base}/api/v1/runs`, {
      method: 'POST',
      headers: {
        Origin: 'http://127.0.0.1:8080',
        Cookie: cookie,
        'X-CSRF-Token': csrfToken,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ goal: 'test', workspacePath: ws, permissionMode: 'bypass' }),
    });
    assert.equal(bypass.status, 403);

    // SEC-022: wrong secret key for provider rejected
    const badSec = await fetch(`${base}/api/v1/providers/exa/secret`, {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${apiToken}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ key: 'ARBITRARY_KEY', value: '1234567890' }),
    });
    assert.equal(badSec.status, 403);
  } finally {
    await httpSvc.close();
    db.close();
    fs.rmSync(tmp, { recursive: true, force: true });
  }
});
