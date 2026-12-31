// "Open Calculator and calculate 47 x 36": the run that failed in real use, with a scripted model and a fake
// desktop. The tool listing has the shape llama-server really sends, and the model is bound by the schema it is
// given, as llama-server's grammar binds it: an argument the schema does not declare cannot be written.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { shellGuiInputReason } from '../../../ui/apps/chat/src/lib/utils/gui-input-guard.ts';

const SRC = process.env.AGENT_SRC ? `file:///${process.env.AGENT_SRC}` : '../src';
const { createLogger } = await import(`${SRC}/config.ts`);
const { AgentDatabase } = await import(`${SRC}/db.ts`);
const { startHttpServer } = await import(`${SRC}/http-server.ts`);
const { RunManager } = await import(`${SRC}/runner.ts`);
const { argumentProblem, discoverLlamaMcpTools } = await import(`${SRC}/tools.ts`);

type Def = { type: 'function'; function: { name: string; description: string; parameters: { properties: Record<string, unknown>; required?: string[] } } };
type Call = { name: string; args: Record<string, unknown> };
type Reply = { error?: string; plain_text_response?: string };

const DEFS = JSON.parse(fs.readFileSync(new URL('./fixtures/computer-tools.json', import.meta.url), 'utf8')) as Def[];
const LISTING = DEFS.map((definition) => ({
  display_name: definition.function.name, tool: definition.function.name, type: 'mcp', permissions: { write: false },
  uses_cwd: false, mcp_server: 'computer', definition,
}));
const GOAL = 'Open Calculator and calculate 47 × 36 using the application.';
const ok = (o: unknown): Reply => ({ plain_text_response: JSON.stringify(o) });
const fail = (o: unknown): Reply => ({ error: JSON.stringify(o) });

/** Runs `script` as the model's turns. A turn sees the tool results so far. */
async function drive(
  script: Array<(results: string[]) => Call | string>,
  desktop: (tool: string, args: Record<string, unknown>) => Reply,
  opts: { permissionMode?: string; files?: Record<string, string>; until?: string[] } = {}
) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-a91-calc-'));
  const ws = path.join(tmp, 'ws');
  const dataDir = path.join(tmp, 'data');
  const dir = (n: string) => path.join(dataDir, n);
  for (const d of [ws, dataDir, ...['artifacts', 'proxy-artifacts', 'attachments', 'logs'].map(dir)]) fs.mkdirSync(d, { recursive: true });
  for (const [f, text] of Object.entries(opts.files ?? {})) fs.writeFileSync(path.join(ws, f), text);
  const sent: Array<{ tool: string; params: Record<string, unknown> }> = [];
  const offered: string[][] = [];
  let results: string[] = [];
  let turn = 0;
  const server = http.createServer(async (req, res) => {
    let raw = '';
    for await (const c of req) raw += c;
    const url = req.url!.split('?')[0];
    const json = (o: unknown) => { res.writeHead(200, { 'Content-Type': 'application/json' }); res.end(JSON.stringify(o)); };
    if (url === '/tools' && req.method === 'GET') return json(LISTING);
    if (url === '/tools') {
      const { tool, params } = JSON.parse(raw);
      delete params._host; // the service's own settings, checked in agent93
      sent.push({ tool, params });
      return json(desktop(tool, params));
    }
    if (url !== '/v1/chat/completions') return json(url === '/tokenize' ? { tokens: [1] } : { status: 'ok', prompt: 'x' });
    const body = JSON.parse(raw) as { messages: Array<{ role: string; content: unknown }>; tools?: Def[] };
    offered.push((body.tools ?? []).map((t) => t.function.name));
    results = body.messages.filter((m) => m.role === 'tool').map((m) => String(m.content));
    const step = script[turn++]?.(results) ?? 'I could not do it.';
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    const sse = (o: unknown) => res.write(`data: ${JSON.stringify(o)}\n\n`);
    if (typeof step === 'string') sse({ choices: [{ delta: { content: step }, finish_reason: 'stop' }] });
    else {
      const props = body.tools?.find((t) => t.function.name === step.name)?.function.parameters.properties ?? step.args;
      const args = Object.fromEntries(Object.entries(step.args).filter(([k]) => k in props));
      sse({ choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: `c${turn}`, type: 'function', function: { name: step.name, arguments: JSON.stringify(args) } }] } }] });
      sse({ choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] });
    }
    res.write('data: [DONE]\n\n');
    res.end();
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
  try {
    const resp = await fetch(`http://127.0.0.1:${srv.port}/api/v1/runs`, {
      method: 'POST', headers: { Authorization: 'Bearer t', 'Content-Type': 'application/json' },
      body: JSON.stringify({ goal: GOAL, workspacePath: ws, enableMcpTools: true, toolProfile: 'adaptive', permissionMode: opts.permissionMode ?? 'bypass' }),
    });
    const { run } = (await resp.json()) as { run: { id: string } };
    const until = opts.until ?? ['completed', 'failed', 'cancelled', 'paused'];
    for (let i = 0; i < 400 && !until.includes(db.getRun(run.id)!.status); i++) await new Promise((r) => setTimeout(r, 20));
    const status = db.getRun(run.id)!.status as string;
    const context = status === 'completed' ? await runner.getRunContextBreakdown(run.id) : null;
    if (status !== 'completed') runner.cancelRun?.(run.id);
    return { sent, offered, results, status, context, ran: (tool: string) => sent.filter((s) => s.tool === tool) };
  } finally {
    await srv.close();
    await runner.shutdown();
    db.close();
    server.closeAllConnections();
    server.close();
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
}

const KEYS: Record<string, string> = { Four: '4', Seven: '7', 'Multiply by': '*', Three: '3', Six: '6' };
function calculator() {
  let open = false;
  let typed = '';
  let shown = '0';
  return (tool: string, a: Record<string, unknown>): Reply => {
    if (tool === 'computer_find_apps') return ok({ total: 1, apps: [{ id: 'calculator~1', name: 'Calculator' }] });
    if (tool === 'computer_launch_app') {
      if (a.app === undefined) return fail({ error: 'invalid_argument', type: 'KeyError', message: "'app'" });
      open = true;
      return ok({ ok: true, status: 'launched', window: { hwnd: 77, title: 'Calculator' } });
    }
    if (!open || a.hwnd !== 77) return fail({ error: 'invalid_argument', message: 'Give hwnd or window_title.' });
    if (tool === 'computer_find_elements') return ok({ elements: [{ ref: 'e1', role: 'Text', name: `Display is ${shown}` }] });
    if (a.name === 'Equals') shown = String(eval(typed));
    else typed += KEYS[String(a.name)] ?? '?';
    return ok({ ok: true, outcome: 'dispatched' });
  };
}
const press = (name: string) => () => ({ name: 'computer_element_action', args: { hwnd: 77, name, role: 'Button', action: 'invoke' } });
const look = () => ({ name: 'computer_find_apps', args: { query: 'calculator' } });
const launch = () => ({ name: 'computer_launch_app', args: { app: 'calculator~1' } });

test('Calculator: every argument reaches the desktop and the result is read back', async () => {
  const r = await drive(
    [
      look, launch, ...['Four', 'Seven', 'Multiply by', 'Three', 'Six', 'Equals'].map(press),
      () => ({ name: 'computer_find_elements', args: { hwnd: 77, name: 'Display' } }),
      (results) => /Display is (\d+)/.exec(results.at(-1)!)?.[1] ?? 'no result',
    ],
    calculator()
  );
  assert.equal(r.status, 'completed');
  assert.deepEqual(r.ran('computer_launch_app').map((s) => s.params), [{ app: 'calculator~1' }]);
  assert.match(r.results.at(-1)!, /Display is 1692/);
  assert.equal(r.ran('exec_shell_command').length, 0);
  assert.ok(r.context!.toolSchemas!.providers.some((p: { provider: string; tokens: number }) => p.provider === 'computer' && p.tokens > 100));
});

test('discovery reads the listing llama-server sends, and names tools that come without a schema', async () => {
  const bare = [{ tool: 'x_y', type: 'mcp', mcp_server: 'x' }];
  const flat = [{ tool: 'a_b', type: 'mcp', mcp_server: 'a', description: 'd', parameters: { type: 'object', properties: { q: {} } } }];
  const server = http.createServer((_req, res) => res.end(JSON.stringify([...LISTING, ...bare, ...flat])));
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  try {
    const found = await discoverLlamaMcpTools(`http://127.0.0.1:${(server.address() as AddressInfo).port}`, { retries: 1 });
    for (const d of DEFS) assert.deepEqual(found.tools.find((t: Def) => t.function.name === d.function.name), d);
    assert.deepEqual(found.withoutSchema, ['x_y']);
    assert.deepEqual(found.tools.at(-1).function.parameters.properties, { q: {} });
  } finally {
    server.closeAllConnections();
    server.close();
  }
});

test('an empty launch is never sent or put up for approval, says what to send, and pauses after five', async () => {
  const empty = () => ({ name: 'computer_launch_app', args: {} });
  const r = await drive([look, empty, look, empty, look, empty, look, empty, look, empty, look], calculator(), {
    permissionMode: 'auto', until: ['waiting_input', 'completed', 'waiting_approval'],
  });
  assert.equal(r.status, 'waiting_input', 'the user is asked how to go on, not to approve an empty launch');
  assert.equal(r.ran('computer_launch_app').length, 0);
  const said = r.results.find((t) => t.includes('Invalid arguments'))!;
  assert.match(said, /missing app\. The call had no arguments\. Nothing was sent.*app \(string, required\)/);
});

test('a launch that keeps failing is sent twice, however often the model looks around in between', async () => {
  const broken = (tool: string) => (tool === 'computer_launch_app' ? fail({ error: 'launch_failed', message: 'No.' }) : ok({ apps: [] }));
  const r = await drive([look, launch, look, launch, look, launch, look, launch, () => 'Calculator does not start.'], broken);
  assert.equal(r.status, 'completed');
  assert.equal(r.ran('computer_launch_app').length, 2);
  assert.match(r.results.at(-1)!, /Not sent: this exact computer_launch_app call already failed 2 times/);
});

test('one tool failing with ever new arguments stops at five, and a success elsewhere lifts it', async () => {
  let works = false;
  const flaky = (tool: string) => {
    if (tool === 'computer_element_action') works = true;
    return tool === 'computer_find_elements' && !works ? fail({ error: 'window_unavailable' }) : ok({ ok: true });
  };
  const find = (n: number) => () => ({ name: 'computer_find_elements', args: { hwnd: n, name: 'x' } });
  const r = await drive([...[1, 2, 3, 4, 5, 6].map(find), press('Four'), find(7), () => 'done'], flaky);
  assert.deepEqual(r.ran('computer_find_elements').map((s) => s.params.hwnd), [1, 2, 3, 4, 5, 7]);
});

test('typing through the shell is refused in every permission mode, also from a script or an encoded command', async () => {
  const marker = 'ran.txt';
  const keys = `Add-Type -A System.Windows.Forms; [System.Windows.Forms.SendKeys]::SendWait('47*36')`;
  const shell = (command: string) => () => ({ name: 'exec_shell_command', args: { command } });
  const r = await drive(
    [
      shell(`echo x> ${marker} & powershell -c "${keys}"`),
      shell(`echo x> ${marker} & powershell -File type.ps1`),
      shell(`echo x> ${marker} & powershell -EncodedCommand ${Buffer.from(keys, 'utf16le').toString('base64')}`),
      shell(`if exist ${marker} (echo LEAK) else (echo CLEAN)`),
      () => 'stopped',
    ],
    calculator(),
    { files: { 'type.ps1': keys } }
  );
  for (const text of r.results.slice(0, 3)) assert.match(text, /^Blocked: this command would send keystrokes/);
  assert.match(r.results[3], /CLEAN/);
});

test('a tool that was not offered is not sent, and the catalog shows loaded tools as active', async () => {
  const r = await drive(
    [
      () => ({ name: 'computer_drag', args: { x1: 1, y1: 1, x2: 2, y2: 2 } }),
      () => ({ name: 'tool_catalog', args: { action: 'search', query: 'launch app' } }),
      () => 'done',
    ],
    calculator()
  );
  assert.ok(!r.offered[0].includes('computer_drag') && r.offered[0].includes('computer_launch_app'));
  assert.equal(r.sent.length, 0);
  assert.match(r.results[0], /Unknown tool: computer_drag/);
  const found = JSON.parse(r.results[1].slice(0, r.results[1].lastIndexOf('}') + 1)) as { items?: Array<{ name: string; active: boolean }>; results?: Array<{ name: string; active: boolean }> };
  const item = (found.items ?? found.results)!.find((i) => i.name === 'computer_launch_app');
  assert.equal(item?.active, true, r.results[1].slice(0, 300));
});

test('argument checks follow the schema, and shell checks leave ordinary commands alone', () => {
  const def = DEFS.find((d) => d.function.name === 'computer_launch_app');
  assert.equal(argumentProblem(def, '{"app":"calculator"}'), null);
  assert.match(argumentProblem(def, '{"app":null}')!, /missing app/);
  assert.match(argumentProblem(def, '{"application":"calculator"}')!, /missing app\. unknown application/);
  assert.match(argumentProblem(def, '[1]')!, /not a JSON object/);
  assert.equal(argumentProblem(undefined, '{}'), null);
  for (const c of [
    'rg "SendKeys\\(" src', 'git log -S "SetForegroundWindow"', 'git commit -m "Remove [SendKeys]::SendWait fallback"', 'npm test', 'type notes\\SendKeys.md',
    'python -m pytest tests', 'node server.mjs', 'curl -X POST https://example.com/sendMessage', 'echo keyboard', 'powershell -NoProfile -Command "Get-Process"',
  ]) assert.equal(shellGuiInputReason(c), null, c);
  for (const c of [
    `powershell "$w=New-Object -ComObject WScript.Shell; $w.AppActivate('Calculator')"`, `powershell "$w.SendKeys('47*36=')"`,
    'python -c "import pyautogui; pyautogui.write(\'47\')"', 'nircmd sendkey 0x41 press', '"C:\\Program Files\\AutoHotkey\\AutoHotkey.exe" a.txt', 'run.ahk',
    `powershell "[W.U]::SetForegroundWindow($h)"`, `powershell "[W.U]::keybd_event(0x34,0,0,0)"`, 'git status & powershell "$w.SendKeys(1)"',
    `powershell "[System.Windows.Forms.Cursor]::Position = '1,1'"`, 'powershell "Add-Type -AssemblyName UIAutomationClient"',
  ]) assert.ok(shellGuiInputReason(c), c);
});
