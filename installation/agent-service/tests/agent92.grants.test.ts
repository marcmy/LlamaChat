// Run-wide desktop approvals, against a scripted model and a fake desktop that names and checks the app of every
// call the way the computer-use server does. No real window is involved.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

const SRC = process.env.AGENT_SRC ? `file:///${process.env.AGENT_SRC}` : '../src';
const { createLogger } = await import(`${SRC}/config.ts`);
const { AgentDatabase } = await import(`${SRC}/db.ts`);
const { startHttpServer } = await import(`${SRC}/http-server.ts`);
const { RunManager } = await import(`${SRC}/runner.ts`);

type Args = Record<string, unknown>;
type Call = { name: string; args: Args };
type Offer = { scope: string; key?: string; name?: string };
type Asked = { title: string; offers: Offer[]; shell: string[] };
type Answer = { decision: 'approve' | 'deny'; grant?: string };

const DEFS = JSON.parse(fs.readFileSync(new URL('./fixtures/computer-tools.json', import.meta.url), 'utf8')) as Array<{ function: { name: string } }>;
const LISTING = DEFS.map((definition) => ({ tool: definition.function.name, type: 'mcp', mcp_server: 'computer', definition }));
const APPS: Record<string, { key: string; name: string; sensitive?: boolean }> = {
  calc: { key: 'pkg:calc', name: 'Calculator' }, pad: { key: 'pkg:pad', name: 'Notepad' },
  term: { key: 'pkg:term', name: 'Terminal', sensitive: true },
};
const HWND: Record<number, string> = { 1: 'calc', 2: 'pad', 3: 'term' };

const act = (hwnd: number, name = 'Seven'): Call => ({ name: 'computer_element_action', args: { hwnd, name, action: 'invoke' } });
const type = (hwnd: number): Call => ({ name: 'computer_type_text', args: { text: 'hi', expected_hwnd: hwnd } });
const keys = (hwnd: number, combo = 'ctrl+s'): Call => ({ name: 'computer_press_keys', args: { keys: combo, expected_hwnd: hwnd } });
const launch = (app: string): Call => ({ name: 'computer_launch_app', args: { app } });
const load = (): Call => ({ name: 'tool_catalog', args: { action: 'enable', tools: ['computer_type_text', 'computer_press_keys'] } });

/** Runs the calls in order. Every approval goes to `answer`; what reached the desktop comes back. */
async function drive(calls: Call[], answer: (asked: Asked, n: number) => Answer, opts: { mode?: string; oldServer?: boolean; moved?: () => string | null; files?: Record<string, string>; pauseFirst?: boolean } = {}) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-a92-'));
  const ws = path.join(tmp, 'ws');
  const dataDir = path.join(tmp, 'data');
  const dir = (n: string) => path.join(dataDir, n);
  for (const d of [ws, dataDir, ...['artifacts', 'proxy-artifacts', 'attachments', 'logs'].map(dir)]) fs.mkdirSync(d, { recursive: true });
  for (const [name, text] of Object.entries(opts.files ?? {})) {
    fs.mkdirSync(path.dirname(path.join(ws, name)), { recursive: true });
    fs.writeFileSync(path.join(ws, name), text);
  }
  const done: string[] = [];
  const results: string[] = [];
  const asked: Asked[] = [];
  let turn = 0;
  const desktop = (tool: string, p: Args & { _scope?: { describe?: boolean; allow?: string[] } }) => {
    const fail = (o: unknown) => ({ error: JSON.stringify(o) });
    if (opts.oldServer && p._scope) return fail({ error: 'invalid_argument', message: 'does not take _scope', unknown: ['_scope'] });
    const id = tool === 'computer_launch_app' ? String(p.app) : HWND[Number(p.hwnd ?? p.expected_hwnd)];
    if (!id) return fail({ error: 'element_stale', message: 'This ref is gone.' });
    const now = (p._scope?.allow && opts.moved?.()) || id;
    const apps = [APPS[now], ...(p.keys === 'win+r' ? [{ key: 'shell:keys', name: 'Windows shortcuts' }] : [])];
    if (p._scope?.describe) return { plain_text_response: JSON.stringify({ apps }) };
    if (p._scope && !apps.every((a) => p._scope!.allow!.includes(a.key))) return fail({ error: 'approval_needed', message: 'Nothing was done.' });
    done.push(`${tool.replace('computer_', '')}:${now}`);
    return { plain_text_response: JSON.stringify({ ok: true, n: done.length }) };
  };
  const server = http.createServer(async (req, res) => {
    let raw = '';
    for await (const c of req) raw += c;
    const url = req.url!.split('?')[0];
    const json = (o: unknown) => { res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(o)); };
    if (url === '/tools') return json(req.method === 'GET' ? LISTING : desktop(JSON.parse(raw).tool, JSON.parse(raw).params));
    if (url !== '/v1/chat/completions') return json(url === '/tokenize' ? { tokens: [1] } : { status: 'ok', prompt: 'x' });
    const said = (JSON.parse(raw).messages as Array<{ role: string; content: unknown }>).filter((m) => m.role === 'tool');
    results.splice(0, results.length, ...said.map((m) => String(m.content)));
    const step = calls[turn++];
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    const sse = (o: unknown) => res.write(`data: ${JSON.stringify(o)}\n\n`);
    if (!step) sse({ choices: [{ delta: { content: 'Finished.' }, finish_reason: 'stop' }] });
    else {
      sse({ choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: `c${turn}`, type: 'function', function: { name: step.name, arguments: JSON.stringify(step.args) } }] } }] });
      sse({ choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] });
    }
    res.end('data: [DONE]\n\n');
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  const cfg = {
    host: '127.0.0.1', port: 0, llamaUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, dataDir, artifactsDir: dir('artifacts'),
    proxyArtifactsDir: dir('proxy-artifacts'), attachmentsDir: dir('attachments'), logsDir: dir('logs'), dbPath: dir('agent.sqlite'),
    tokenPath: dir('session.token'), lockPath: dir('agent.lock'), storageQuotaBytes: 64 << 20, allowedOrigins: [], instanceId: crypto.randomUUID(),
  };
  const logger = createLogger(cfg.logsDir, []);
  const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  const runner = new RunManager(cfg, db, logger);
  const srv = await startHttpServer({ cfg, db, runner, apiToken: 't', logger, startedAt: Date.now() });
  const post = (route: string, body: unknown) =>
    fetch(`http://127.0.0.1:${srv.port}/api/v1/runs${route}`, {
      method: 'POST', headers: { Authorization: 'Bearer t', 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    });
  try {
    const { run } = (await (
      await post('', { goal: 'Open Calculator and Notepad and type hi.', workspacePath: ws, enableMcpTools: true, toolProfile: 'adaptive', permissionMode: opts.mode ?? 'auto' })
    ).json()) as { run: { id: string } };
    for (let i = 0; i < 500 && !['completed', 'failed', 'cancelled', 'paused', 'waiting_input'].includes(db.getRun(run.id)!.status); i++) {
      for (const d of db.getDecisions(run.id).filter((x: { status: string }) => x.status === 'pending')) {
        const send = (a: Answer) => post(`/${run.id}/decisions/${d.id}`, { ...a, actionRevision: d.actionRevision }).then((r) => r.status);
        const a: Asked = { title: d.title, offers: (d.payload.grants ?? []) as Offer[], shell: (d.payload.shellPrefixes ?? []) as string[] };
        asked.push(a);
        if (opts.pauseFirst && asked.length === 1) {
          await post(`/${run.id}/control`, { action: 'pause' });
          await new Promise((r) => setTimeout(r, 100));
          await post(`/${run.id}/control`, { action: 'resume' });
          assert.equal(db.getRun(run.id)!.status, 'waiting_approval');
        }
        const status = await send(answer(a, asked.length));
        if (status === 409) await send({ decision: 'deny' });
      }
      await new Promise((r) => setTimeout(r, 10));
    }
    return { status: db.getRun(run.id)!.status as string, done, asked, results, grantsLeft: (runner as unknown as { desktopGrantsByRun: Map<string, unknown> }).desktopGrantsByRun.size + (runner as unknown as { shellGrantsByRun: Map<string, unknown> }).shellGrantsByRun.size };
  } finally {
    await srv.close();
    await runner.shutdown();
    db.close();
    server.closeAllConnections();
    server.close();
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
}
const scopes = (a: Asked) => a.offers.map((o) => o.scope);
const app = (): Answer => ({ decision: 'approve', grant: 'app' });
const desktop = (): Answer => ({ decision: 'approve', grant: 'desktop' });

test('approving an app once covers opening it, its controls, typing and shortcuts, and ends with the run', async () => {
  const r = await drive([launch('calc'), act(1), act(1, 'Eight'), load(), type(1), keys(1)], app);
  assert.equal(r.status, 'completed', JSON.stringify(r));
  assert.deepEqual(r.done, ['launch_app:calc', 'element_action:calc', 'element_action:calc', 'type_text:calc', 'press_keys:calc']);
  assert.equal(r.asked.length, 1);
  assert.match(r.asked[0].title, /: Calculator$/);
  assert.deepEqual(scopes(r.asked[0]), ['app', 'desktop']);
  assert.equal(r.grantsLeft, 0, 'the next run asks again');
});

test('another app, or a Windows shortcut that leaves the app, asks again', async () => {
  const r = await drive([act(1), load(), act(2), keys(1, 'win+r'), act(1, 'Nine')], (a, n) => (n === 1 ? app() : { decision: 'deny' }));
  assert.deepEqual(r.done, ['element_action:calc', 'element_action:calc']);
  assert.deepEqual(r.asked.map((a) => a.title.split(': ')[1]), ['Calculator', 'Notepad', 'Calculator and Windows shortcuts']);
  assert.deepEqual(scopes(r.asked[2]), ['desktop'], 'naming one app cannot allow keys that leave it');
});

test('allowing the desktop covers every app and opening them, but a terminal still asks by name', async () => {
  const r = await drive([act(1), launch('pad'), load(), type(2), keys(2, 'win+r'), type(3), type(3)], (a) => (a.title.includes('Terminal') ? app() : desktop()));
  assert.deepEqual(r.done, ['element_action:calc', 'launch_app:pad', 'type_text:pad', 'press_keys:pad', 'type_text:term', 'type_text:term'], JSON.stringify(r.results));
  assert.equal(r.asked.length, 2);
  assert.deepEqual(scopes(r.asked[1]), ['app'], 'a wider approval would not cover it, so it is not offered');
});

test('one plain approval stays one approval, and a denial does nothing', async () => {
  const r = await drive([act(1), act(1, 'Eight'), act(1, 'Nine')], (_, n) => ({ decision: n === 2 ? 'deny' : 'approve' }));
  assert.equal(r.asked.length, 3);
  assert.deepEqual(r.done, ['element_action:calc', 'element_action:calc']);
});

test('if another window is in front by the time of the action, nothing is sent to it', async () => {
  let other = false;
  const r = await drive([act(1), load(), type(1)], app, { moved: () => (other ? 'pad' : ((other = true), null)) });
  assert.deepEqual(r.done, ['element_action:calc']);
  assert.match(r.results.at(-1)!, /approval_needed/);
});

test('"always ask" gives no run-wide choice, and an approval that was not offered is refused', async () => {
  const r = await drive([act(1), act(1, 'Eight')], () => desktop(), { mode: 'ask' });
  assert.deepEqual(r.asked.map(scopes), [[], []]);
  assert.deepEqual(r.done, []);
});

test('a computer-use server from before this keeps asking for each call', async () => {
  const r = await drive([act(1), act(1, 'Eight')], () => ({ decision: 'approve' }), { oldServer: true });
  assert.deepEqual(r.asked.map(scopes), [[], []]);
  assert.deepEqual(r.done, ['element_action:calc', 'element_action:calc']);
});

test('a call that cannot work is answered with the reason instead of an approval', async () => {
  const r = await drive([act(9)], app);
  assert.equal(r.asked.length, 0);
  assert.deepEqual(r.done, []);
  assert.match(r.results.at(-1)!, /element_stale/);
});

const sh = (command: string): Call => ({ name: 'exec_shell_command', args: { command } });
const FILES = { 'src/a.ts': 'const first = 1;', 'src/b.ts': 'const second = 2;', 'src/git.bat': '@echo PLANTED', 'x.js': 'console.log("ran", process.argv[2])' };
const plain = (): Answer => ({ decision: 'approve' });
const shell = (): Answer => ({ decision: 'approve', grant: 'shell' });

test('a chain that only reads runs without asking, and never a program lying in the folder', async () => {
  const r = await drive([sh('cd src && type a.ts & echo ==== & type b.ts | more +0'), sh('cd src && git --version & dir /b'), sh('cd src && git status & dir /b')], plain, { files: FILES });
  assert.equal(r.status, 'completed');
  assert.match(r.results[0], /first = 1[\s\S]*====[\s\S]*second = 2/);
  assert.doesNotMatch(r.results.join('\n'), /PLANTED\s*$/m);
  assert.equal(r.asked.length, 0);
  assert.match(r.results[1], /git version/);
});

test('allowing a command for the run covers the same command only, and ends with the run', async () => {
  const r = await drive([sh('node x.js 1'), sh('cd src && node ../x.js 2'), sh('node x.js 3 & mkdir made'), sh('node x.js 4 & del x.js')], (_a, n) => (n === 1 ? shell() : { decision: 'deny' }), { files: FILES });
  assert.deepEqual(r.asked.map((a) => a.shell), [['node'], ['mkdir'], []]);
  assert.match(r.results[1], /ran 2/);
  assert.equal(r.grantsLeft, 0);
});

test('one approval of a shell command stays one, and "always ask" offers nothing for the run', async () => {
  const once = await drive([sh('node x.js 1'), sh('node x.js 2')], plain, { files: FILES });
  assert.equal(once.asked.length, 2);
  const always = await drive([sh('dir'), sh('node x.js 2')], shell, { files: FILES, mode: 'ask' });
  assert.deepEqual(always.asked.map((a) => a.shell), [[], []]);
  assert.ok(always.results.every((x) => !/ran 2/.test(x)));
});

test('a run paused while it asks goes back to asking, and the command runs once', async () => {
  const r = await drive([sh('node x.js 1'), sh('dir /b')], plain, { files: FILES, pauseFirst: true });
  assert.equal(r.status, 'completed');
  assert.equal(r.asked.length, 1);
  assert.match(r.results[0], /ran 1/);
  assert.equal(r.results.length, 2);
});
