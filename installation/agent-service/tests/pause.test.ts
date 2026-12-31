// Pausing waits for the step at work, against a scripted model and real commands in a folder of the test's own.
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

type Msg = { role: string; content?: unknown; reasoning_content?: string; tool_calls?: unknown[] };
type Step = { think?: string; say?: string; run?: string[] };

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
async function until(what: string, check: () => boolean | Promise<boolean>, ms = 15_000): Promise<void> {
  for (const end = Date.now() + ms; Date.now() < end; await sleep(15)) if (await check()) return;
  assert.fail(`never happened: ${what}`);
}
/** Writes `name.on`, waits for the file `name.go`, writes `name.done`. */
const waitFor = (name: string) => `node wait.mjs ${name}`;
const WAIT = `import fs from 'node:fs';
const n = process.argv[2]; fs.writeFileSync(n + '.on', '');
for (let i = 0; i < 400 && !fs.existsSync(n + '.go'); i++) await new Promise((r) => setTimeout(r, 25));
fs.appendFileSync(n + '.done', 'x'); console.log('result of ' + n);`;

async function world(steps: Step[], opts: { hold?: 'reading' | 'thinking'; mode?: string; context?: number } = {}) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-pause-'));
  const ws = path.join(tmp, 'ws');
  const dataDir = path.join(tmp, 'data');
  const dir = (n: string) => path.join(dataDir, n);
  for (const d of [ws, dataDir, ...['artifacts', 'proxy-artifacts', 'attachments', 'logs'].map(dir)]) fs.mkdirSync(d, { recursive: true });
  fs.writeFileSync(path.join(ws, 'wait.mjs'), WAIT);
  const model = { asked: [] as Msg[][], at: '', counted: 0, release: () => {} };
  let next = 0;
  let hold = opts.hold;
  const server = http.createServer(async (req, res) => {
    let raw = '';
    for await (const c of req) raw += c;
    const url = req.url!.split('?')[0];
    // as the model's template does it: thoughts from before the last thing the user said are left out
    if (opts.context && url === '/apply-template') {
      const asked = JSON.parse(raw).messages as Msg[];
      const last = asked.findLastIndex((m) => m.role === 'user');
      const prompt = asked.map((m, i) => `${m.content ?? ''}${i > last ? (m.reasoning_content ?? '') : ''}`).join('');
      return void res.end(JSON.stringify({ prompt }));
    }
    if (opts.context && url === '/tokenize') {
      model.counted = Math.ceil(JSON.parse(raw).content.length / 4);
      return void res.end(JSON.stringify({ tokens: Array(model.counted).fill(1) }));
    }
    if (url !== '/v1/chat/completions') {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      return void res.end(JSON.stringify(url === '/tools' ? [] : url === '/tokenize' ? { tokens: [1] } : { status: 'ok', prompt: 'x' }));
    }
    model.asked.push(JSON.parse(raw).messages);
    const gate = async (at: 'reading' | 'thinking') => {
      if (hold !== at) return;
      hold = undefined;
      model.at = at;
      await new Promise<void>((r) => { model.release = r; res.on('close', r); });
    };
    res.writeHead(200, { 'Content-Type': 'text/event-stream' });
    res.flushHeaders();
    const sse = (o: unknown) => res.write(`data: ${JSON.stringify(o)}\n\n`);
    if (hold === 'reading') sse({ choices: [], prompt_progress: { total: 100, cache: 0, processed: 10, time_ms: 1 } });
    await gate('reading');
    if (res.destroyed) return;
    const step = steps[next++] ?? { say: 'Finished.' };
    if (step.think) sse({ choices: [{ delta: { reasoning_content: step.think.slice(0, 4) } }] });
    await gate('thinking');
    if (res.destroyed) return;
    if (step.think) sse({ choices: [{ delta: { reasoning_content: step.think.slice(4) } }] });
    if (step.say) sse({ choices: [{ delta: { content: step.say } }] });
    step.run?.forEach((command, index) => sse({ choices: [{ index: 0, delta: { tool_calls: [{ index, id: `c${next}_${index}`, type: 'function', function: { name: 'exec_shell_command', arguments: JSON.stringify({ command }) } }] } }] }));
    sse({ choices: [{ index: 0, delta: {}, finish_reason: step.run ? 'tool_calls' : 'stop' }] });
    res.end('data: [DONE]\n\n');
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', r));
  const cfg = {
    host: '127.0.0.1', port: 0, llamaUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, dataDir, artifactsDir: dir('artifacts'),
    proxyArtifactsDir: dir('proxy-artifacts'), attachmentsDir: dir('attachments'), logsDir: dir('logs'), dbPath: dir('agent.sqlite'),
    tokenPath: dir('session.token'), lockPath: dir('agent.lock'), storageQuotaBytes: 64 << 20, allowedOrigins: [], instanceId: crypto.randomUUID(),
  };
  const logger = createLogger(cfg.logsDir, []);
  const open = async () => {
    const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
    const runner = new RunManager(cfg, db, logger);
    runner.recoverOnStartup();
    return { db, runner, srv: await startHttpServer({ cfg, db, runner, apiToken: 't', logger, startedAt: Date.now() }) };
  };
  let live = await open();
  const close = async () => { await live.srv.close(); await live.runner.shutdown(); live.db.close(); };
  const call = async (method: string, route: string, body?: unknown) => {
    const r = await fetch(`http://127.0.0.1:${live.srv.port}/api/v1/runs${route}`, { method, headers: { Authorization: 'Bearer t', 'Content-Type': 'application/json' }, ...(body ? { body: JSON.stringify(body) } : {}) });
    return { status: r.status, body: (await r.json()) as any };
  };
  const { run } = (await call('POST', '', { goal: 'Do it.', conversationId: 'c1', workspacePath: ws, enableMcpTools: false, permissionMode: opts.mode ?? 'bypass', ...(opts.context ? { contextBudget: { maxContextTokens: opts.context, autoCompactPercent: 80 } } : {}) })).body;
  const file = (n: string) => path.join(ws, n);
  const w = {
    model,
    runId: run.id as string,
    /** Another run of the same chat, the way the page asks for it. */
    startNext: async (goal: string, more: object = {}) => {
      const said = [{ role: 'user', content: goal }];
      const body = {
        goal, conversationId: 'c1', workspacePath: ws, enableMcpTools: false, permissionMode: 'bypass',
        historyMessages: [{ role: 'user', content: 'Do it.' }, { role: 'assistant', content: 'Visible text.' }, ...said],
        continueFrom: { runId: run.id, messages: said }, ...more,
      };
      const next = (await call('POST', '', body)).body.run;
      await until('next run ended', () => live.db.getRun(next.id)!.status === 'completed');
      return live.db.getRun(next.id)!;
    },
    control: (action: string, more: object = {}) => call('POST', `/${run.id}/control`, { action, ...more }),
    detail: async () => (await call('GET', `/${run.id}`)).body,
    status: () => live.db.getRun(run.id)!.status as string,
    messages: () => live.db.getRun(run.id)!.messages as Msg[],
    eventsOf: (id: string) => live.db.getEventsAfter(id).map((e: { type: string }) => e.type) as string[],
    events: () => live.db.getEventsAfter(run.id).map((e: { type: string }) => e.type) as string[],
    has: (n: string) => fs.existsSync(file(n)),
    read: (n: string) => fs.readFileSync(file(n), 'utf8'),
    go: (n: string) => fs.writeFileSync(file(`${n}.go`), ''),
    cards: () => live.db.getDecisions(run.id, true) as { id: string; actionRevision: number }[],
    approve: (d: { id: string; actionRevision: number }) => call('POST', `/${run.id}/decisions/${d.id}`, { decision: 'approve', actionRevision: d.actionRevision }),
    restart: async () => { await close(); live = await open(); },
    /** The service is gone without a word, as when its window is closed. */
    crash: async () => {
      // the copy is what the disk held at that moment
      const copy = path.join(tmp, 'crashed.sqlite');
      live.db.db.exec(`VACUUM INTO '${copy.replaceAll("'", "''")}'`);
      await close();
      for (const end of ['', '-wal', '-shm']) fs.rmSync(cfg.dbPath + end, { force: true });
      fs.copyFileSync(copy, cfg.dbPath);
      live = await open();
    },
    end: async () => {
      model.release();
      await close();
      server.closeAllConnections();
      server.close();
      fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 20, retryDelay: 100 });
    },
  };
  return w;
}
type World = Awaited<ReturnType<typeof world>>;
const check = (name: string, steps: Step[], opts: Parameters<typeof world>[1], body: (w: World) => Promise<void>) =>
  test(name, { timeout: 60_000 }, async () => {
    const w = await world(steps, opts);
    try { await body(w); } finally { await w.end(); }
  });
const heard = (w: World) => JSON.stringify(w.model.asked.at(-1));
const roles = (w: World) => w.messages().filter((m) => m.role !== 'system').map((m) => m.role);
const toolTexts = (w: World) => w.messages().filter((m) => m.role === 'tool').map((m) => JSON.stringify(m.content));

check('a command at work finishes, its result is kept, and resuming runs nothing twice', [{ think: 'One thing.', run: [waitFor('a')] }], {}, async (w) => {
  await until('command started', () => w.has('a.on'));
  assert.equal((await w.control('pause')).body.run.status, 'running');
  assert.equal((await w.detail()).pausing, true);
  await sleep(150);
  assert.equal(w.status(), 'running', 'it waits for the command');
  w.go('a');
  await until('paused', () => w.status() === 'paused');
  assert.equal((await w.detail()).pausing, false);
  assert.equal(w.read('a.done'), 'x');
  assert.match(toolTexts(w)[0], /result of a/);
  assert.equal(w.model.asked.length, 1, 'no new step began');
  await sleep(100);
  await w.control('resume');
  await until('completed', () => w.status() === 'completed');
  assert.equal(w.read('a.done'), 'x');
  assert.match(JSON.stringify(w.model.asked[1]), /result of a/);
});

check('a thought is finished, with all the commands it leads to', [{ think: 'A long thought.', run: [waitFor('a'), waitFor('b')] }], { hold: 'thinking' }, async (w) => {
  await until('thinking', async () => w.model.at === 'thinking' && (await w.detail()).activity?.stage === 'reasoning');
  w.go('a');
  w.go('b');
  await w.control('pause');
  await sleep(100);
  assert.equal(w.status(), 'running');
  w.model.release();
  await until('paused', () => w.status() === 'paused');
  assert.equal(w.messages().find((m) => m.role === 'assistant')?.reasoning_content, 'A long thought.');
  assert.equal(toolTexts(w).length, 2);
  assert.ok(w.has('a.done') && w.has('b.done'));
});

check('while the model only reads, there is nothing to wait for', [{ say: 'Hi.' }], { hold: 'reading' }, async (w) => {
  await until('reading', async () => (await w.detail()).activity?.stage === 'processing_prompt');
  const before = roles(w);
  assert.equal((await w.control('pause')).body.run.status, 'paused');
  await sleep(150);
  assert.deepEqual(roles(w), before);
  await w.control('resume');
  await until('completed', () => w.status() === 'completed');
});

check('"now" stops the command, also after a pause that waits', [{ run: [waitFor('a')] }], {}, async (w) => {
  await until('command started', () => w.has('a.on'));
  await w.control('pause');
  await w.control('pause');
  assert.equal(w.events().filter((t) => t === 'run.pause_requested').length, 1);
  assert.equal((await w.control('pause', { now: true })).body.run.status, 'paused');
  assert.equal((await w.detail()).pausing, false);
  await sleep(400);
  assert.ok(!w.has('a.done'));
  assert.equal(w.status(), 'paused');
});

check('resuming before the step is finished withdraws the pause', [{ run: [waitFor('a')] }], {}, async (w) => {
  await until('command started', () => w.has('a.on'));
  await w.control('pause');
  assert.equal((await w.control('resume')).body.run.status, 'running');
  assert.equal((await w.detail()).pausing, false);
  w.go('a');
  await until('completed', () => w.status() === 'completed');
  assert.ok(!w.events().includes('run.paused'));
});

check('a last answer ends the run, with nothing left to pause', [{ think: 'Easy.', say: 'All done.' }], { hold: 'thinking' }, async (w) => {
  await until('thinking', async () => (await w.detail()).activity?.stage === 'reasoning');
  await w.control('pause');
  w.model.release();
  await until('completed', () => w.status() === 'completed');
  assert.equal((await w.detail()).pausing, false);
});

check('a message sent meanwhile is read after the pause', [{ run: [waitFor('a')] }], {}, async (w) => {
  await until('command started', () => w.has('a.on'));
  await w.control('pause');
  await w.control('steer', { message: 'Also do this.', kind: 'next_turn' });
  w.go('a');
  await until('paused', () => w.status() === 'paused');
  assert.equal((await w.detail()).steering[0].consumed, false);
  await sleep(100);
  await w.control('resume');
  await until('completed', () => w.status() === 'completed');
  assert.match(JSON.stringify(w.model.asked[1]), /Also do this/);
});

check('a card that comes up in the step is asked again on resuming', [{ think: 'Risky.', run: [waitFor('a')] }], { hold: 'thinking', mode: 'ask' }, async (w) => {
  await until('thinking', async () => (await w.detail()).activity?.stage === 'reasoning');
  await w.control('pause');
  w.model.release();
  await until('paused', () => w.status() === 'paused');
  assert.equal(w.cards().length, 1);
  await sleep(100);
  await w.restart();
  assert.equal(w.status(), 'paused');
  await w.control('resume');
  assert.equal(w.status(), 'waiting_approval');
  w.go('a');
  await w.approve(w.cards()[0]);
  await until('completed', () => w.status() === 'completed');
  assert.equal(w.read('a.done'), 'x');
});

check('at a card it pauses at once', [{ run: [waitFor('a')] }], { mode: 'ask' }, async (w) => {
  await until('card', () => w.status() === 'waiting_approval');
  assert.equal((await w.control('pause')).body.run.status, 'paused');
  assert.equal(w.cards().length, 1);
});

for (const how of ['restart', 'crash'] as const) {
  check(`closed (${how}) while a pause waits, it stays paused and asks about the command`, [{ run: [waitFor('a')] }], {}, async (w) => {
    await until('command started', () => w.has('a.on'));
    await w.control('pause');
    await w[how]();
    assert.equal(w.status(), 'paused');
    await sleep(200);
    assert.equal(w.model.asked.length, 1);
    await w.control('resume');
    await until('card or end', () => ['waiting_approval', 'completed'].includes(w.status()));
    if (how === 'crash') assert.equal(w.cards().length, 1, 'nothing runs a second time unasked');
  });
}

check('a pause that is over does not pause the next start', [{ run: [waitFor('a')] }, { run: [waitFor('b')] }], {}, async (w) => {
  w.go('a');
  w.go('b');
  await until('completed or further', () => w.has('a.on'));
  await w.control('pause');
  await until('paused', () => ['paused', 'completed'].includes(w.status()));
  await sleep(100);
  await w.control('resume');
  await until('completed', () => w.status() === 'completed');
  await w.restart();
  assert.equal(w.status(), 'completed');
});

// after a restart, the approved command runs outside a run loop
/** Not awaited by accident: the approval answers only once its command is finished. */
async function atRestoredCard(w: World) {
  await until('card', () => w.status() === 'waiting_approval');
  await w.restart();
  const done = w.approve(w.cards()[0]);
  await until('command started', () => w.has('a.on'));
  return { done };
}

for (const now of [false, true]) {
  check(`a command approved after a restart is waited for too${now ? ', even with "now"' : ''}`, [{ run: [waitFor('a')] }], { mode: 'ask' }, async (w) => {
    const approved = await atRestoredCard(w);
    await w.control('pause', { now });
    assert.equal((await w.detail()).pausing, true);
    w.go('a');
    await approved.done;
    await until('paused', () => w.status() === 'paused');
    await sleep(200);
    assert.equal(w.status(), 'paused');
    assert.equal(w.model.asked.length, 1);
    assert.match(toolTexts(w)[0], /result of a/);
    await w.control('resume');
    await until('completed', () => w.status() === 'completed');
  });
}
check('a run stopped during such a command stays stopped', [{ run: [waitFor('a')] }], { mode: 'ask' }, async (w) => {
  const approved = await atRestoredCard(w);
  await w.control('cancel');
  assert.equal(w.status(), 'cancelled');
  w.go('a');
  await approved.done;
  await sleep(200);
  assert.equal(w.status(), 'cancelled');
  assert.equal(w.model.asked.length, 1);
});

check('closed during such a command, the next start asks about it', [{ run: [waitFor('a')] }], { mode: 'ask' }, async (w) => {
  const approved = await atRestoredCard(w);
  const settled = approved.done.catch(() => null);
  setTimeout(() => w.go('a'), 300);
  await w.crash();
  await settled;
  assert.equal(w.cards().length, 1);
  assert.equal(w.status(), 'waiting_approval');
});

check('the next run of a chat knows what the finished one read, thought and did', [{ think: 'My plan.', run: ['node wait.mjs a'] }, { say: 'Done a.' }, { say: 'Done b.' }], {}, async (w) => {
  w.go('a');
  await until('first run ended', () => w.status() === 'completed');
  const next = await w.startNext('Now b.');
  assert.match(heard(w), /My plan\./);
  assert.match(heard(w), /result of a/);
  assert.deepEqual((next.messages as Msg[]).map((m) => m.role), ['system', 'user', 'assistant', 'tool', 'assistant', 'user', 'assistant']);
  assert.equal((next.messages as Msg[]).filter((m) => m.role === 'user').at(-1)!.content, 'Now b.');
  assert.equal(next.parentRunId, w.runId);
  assert.equal(w.read('a.done'), 'x');
});

check('after a stop in the middle of a command, the next run knows of it and of a message nobody read', [{ run: [waitFor('a')] }, { say: 'Done.' }], {}, async (w) => {
  await until('command started', () => w.has('a.on'));
  await w.control('steer', { message: 'Use green.' });
  await w.control('cancel');
  w.go('a');
  await until('stopped', () => w.status() === 'cancelled');
  await sleep(300);
  const next = await w.startNext('Go on.');
  const stored = next.messages as Msg[];
  assert.equal(stored.filter((m) => m.role === 'tool').length, 1);
  assert.deepEqual(stored.filter((m) => m.role === 'user').map((m) => m.content), ['Do it.', 'Use green.', 'Go on.']);
});

check('a run of another chat, one still at work or an unknown one is not carried over', [{ run: [waitFor('a')] }, { say: 'x' }, { say: 'x' }, { say: 'x' }], {}, async (w) => {
  await until('command started', () => w.has('a.on'));
  await w.startNext('While it works.');
  assert.doesNotMatch(heard(w), /wait\.mjs a/);
  assert.match(heard(w), /Visible text/);
  w.go('a');
  await until('first run ended', () => w.status() === 'completed');
  await w.startNext('Elsewhere.', { conversationId: 'c2' });
  assert.doesNotMatch(heard(w), /result of a/);
  const next = await w.startNext('Unknown.', { continueFrom: { runId: 'nope', messages: [] } });
  assert.doesNotMatch(heard(w), /result of a/);
  assert.equal(next.parentRunId, null);
});

// With a limit of 8,000 tokens, five steps are 7,000 as the server counts them and 9,400 by the estimate.
const BUDGET = { maxContextTokens: 10_000, autoCompactPercent: 80 };
const thinking = (n: number): Step[] => Array.from({ length: n }, (_, i) => ({ think: `${i} ${'a thought '.repeat(560)}`, run: [`node -e "${i}"`] }));
const compactions = (events: string[]) => events.filter((e) => e.startsWith('run.compact'));
async function approveAll(w: World, n: number) {
  for (let i = 1; i <= n; i++) {
    await until(`card ${i}`, () => w.cards().length === 1);
    await w.approve(w.cards()[0]);
    await until(`card ${i} answered`, () => w.cards().length === 0);
  }
  await until('completed', () => w.status() === 'completed');
}

check('an approval does not make the context look fuller than the server counts it', thinking(5), { mode: 'default', context: BUDGET.maxContextTokens }, async (w) => {
  await approveAll(w, 5);
  assert.deepEqual(compactions(w.events()), []);
  assert.ok(w.model.counted > 6_500 && w.model.counted < 8_000, `counted ${w.model.counted}`);
});

check('a new run is measured without the old thoughts, which are not sent', thinking(5), { context: 30_000 }, async (w) => {
  await until('completed', () => w.status() === 'completed');
  const next = await w.startNext('And now?', { contextBudget: BUDGET });
  assert.deepEqual(compactions(w.eventsOf(next.id)), []);
  assert.ok(w.model.counted > 0 && w.model.counted < 1_500, `counted ${w.model.counted}`);
  assert.ok(heard(w).includes('4 a thought'), 'the history is whole');
});

check('a context that is full by the count is still compacted after an approval', thinking(7), { mode: 'default', context: BUDGET.maxContextTokens }, async (w) => {
  await approveAll(w, 6);
  assert.notDeepEqual(compactions(w.events()), []);
});
