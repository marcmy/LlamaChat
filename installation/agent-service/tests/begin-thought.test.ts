// A model that stopped giving its reasoning gets its thought begun, without having to read anything twice.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { AgentDatabase } from '../src/db.ts';
import { createLogger } from '../src/config.ts';
import { beginThoughts, needsThoughtBegun, THOUGHT_START as START, withoutMadeUpThought } from '../src/begin-thought.ts';
import type { InferenceClient, InferenceEvent } from '../../../ui/lib/harness/dist/index.js';
import { RunManager } from '../src/runner.ts';

type Msg = { role: string; content?: unknown; reasoning_content?: string };
/** One letter per step: r with reasoning, s silent. */
const history = (steps: string): Msg[] => [
  { role: 'system', content: 'x' },
  { role: 'user', content: 'go' },
  ...[...steps].flatMap((k, i): Msg[] => [{ role: 'assistant', content: '', ...(k === 'r' ? { reasoning_content: 'hm' } : {}) }, { role: 'tool', content: `out${i}` }]),
];
const isBegun = (steps: string, before = false) => needsThoughtBegun(history(steps), before);

test('it is done after two silent steps and for as long as many were silent', () => {
  assert.equal(isBegun('rrrrrrrrrrrr'), false);
  assert.equal(isBegun('rrrrrrrrrrrs'), false);
  assert.equal(isBegun('rrrrrrrrrrss'), true);
  assert.equal(isBegun(`${'r'.repeat(6)}${'s'.repeat(24)}rrrrrr`), true, 'one good step does not end the habit');
  assert.equal(isBegun(`${'s'.repeat(24)}${'r'.repeat(36)}`), false, 'forty steps later it is over');
  assert.equal(isBegun(`${'r'.repeat(20)}ss${'r'.repeat(5)}`), false);
});

test('a model that never reasoned in the run is left alone, and an unfinished answer too', () => {
  assert.equal(isBegun('ssssssss'), false);
  assert.equal(isBegun('ssssssss', true), true, 'its reasoning may have been compacted away');
  assert.equal(needsThoughtBegun([...history('rss'), { role: 'user', content: 'hi' }], false), true);
  assert.equal(needsThoughtBegun([...history('rss'), { role: 'assistant', content: 'half' }], false), false);
});

test('the beginning leaves no loose space, and thoughts that came of one are kept from the model', () => {
  assert.equal(START, START.trimEnd(), 'the model writes a space as part of the next word');
  const step = (reasoning_content: string) => ({ role: 'assistant', content: 'x', reasoning_content, tool_calls: [{ id: 'c1' }] });
  assert.deepEqual(withoutMadeUpThought(step('Let me think this through. 2.0.130. Next')), { role: 'assistant', content: 'x', tool_calls: [{ id: 'c1' }] });
  for (const good of [step(`${START} The file is next.`), step('2 files are left.'), { role: 'user', content: `${START} 2` }]) assert.equal(withoutMadeUpThought(good), good);
  const run = [...history('rrrr'), step('Let me think this through. 2025-07-22'), step('Let me think this through. 2025-07-22'), { role: 'tool', content: 'out' }];
  assert.equal(needsThoughtBegun(run, false), false);
  assert.equal(needsThoughtBegun(run.map(withoutMadeUpThought), false), true, 'such a step counts as silent');
});

/** A client that answers with `events`, or throws, and what it was asked. */
function fake(answer: (messages: Msg[]) => InferenceEvent[]) {
  const asked: Msg[][] = [];
  const client: InferenceClient = {
    async *stream(req) {
      asked.push(req.messages as Msg[]);
      yield* answer(req.messages as Msg[]);
    },
  };
  return { asked, client };
}
const collect = async (client: InferenceClient, messages: Msg[]) => {
  const out: InferenceEvent[] = [];
  for await (const ev of client.stream({ messages, tools: [] } as never)) out.push(ev);
  return out;
};

test('the beginning is part of the thought, once, and only if there is one', async () => {
  const thinks = fake(() => [{ type: 'reasoning', delta: ' the ' }, { type: 'reasoning', delta: 'file' }, { type: 'text', delta: 'x' }]);
  const text = (evs: InferenceEvent[]) => evs.map((e) => ('delta' in e ? e.delta : '')).join('');
  assert.equal(text(await collect(beginThoughts(thinks.client, () => true), history('rss'))), `${START} the filex`);
  assert.deepEqual(thinks.asked[0].at(-1), { role: 'assistant', content: '', reasoning_content: START });
  const silent = fake(() => [{ type: 'text', delta: 'x' }]);
  assert.equal(text(await collect(beginThoughts(silent.client, () => true), history('rss'))), 'x');
});

test('a server that refuses it gets the plain request, from then on at once', async () => {
  const { asked, client } = fake((m) => {
    if (m.at(-1)!.role === 'assistant') throw new Error('HTTP 400: no prefill');
    return [{ type: 'text', delta: 'x' }];
  });
  const wrapped = beginThoughts(client, () => true);
  assert.equal((await collect(wrapped, history('rss'))).length, 1);
  await collect(wrapped, history('rss'));
  assert.deepEqual(asked.map((m) => m.at(-1)!.role), ['assistant', 'tool', 'tool']);
  const down = fake(() => { throw new Error('HTTP 503: loading'); });
  await assert.rejects(collect(beginThoughts(down.client, () => true), history('rss')), /503/);
  assert.equal(down.asked.length, 1, 'other errors are left to the run');
});

test('in a run the thought is begun after two silent steps, kept whole, and what the model read before stays the same', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-reminder-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  const dir = (n: string) => path.join(dataDir, n);
  for (const d of [ws, ...['artifacts', 'proxy-artifacts', 'attachments', 'logs'].map(dir)]) fs.mkdirSync(d, { recursive: true });
  fs.writeFileSync(path.join(ws, 'a.txt'), Array.from({ length: 20 }, (_, i) => `line ${i}`).join('\n'));
  const requests: Msg[][] = [];
  const server = http.createServer((req, res) => {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      if (req.url === '/tools') return void res.end('[]');
      if (req.url !== '/v1/chat/completions') return void res.end('{}');
      const { messages } = JSON.parse(body) as { messages: Msg[] };
      requests.push(messages);
      const n = requests.length;
      const send = (delta: object, finish_reason: string | null = null) => res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta, finish_reason }] })}\n\n`);
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      // reasons at first and whenever a thought is begun for it
      if (n <= 2 || messages.at(-1)!.role === 'assistant') send({ reasoning_content: 'hm' });
      if (n <= 7) send({ tool_calls: [{ index: 0, id: `c${n}`, type: 'function', function: { name: 'read_file', arguments: JSON.stringify({ path: 'a.txt', start_line: n, end_line: n }) } }] });
      else send({ content: 'done' });
      send({}, n <= 7 ? 'tool_calls' : 'stop');
      res.end('data: [DONE]\n\n');
    });
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()));
  const cfg = {
    host: '127.0.0.1', port: 0, llamaUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, dataDir, artifactsDir: dir('artifacts'),
    proxyArtifactsDir: dir('proxy-artifacts'), attachmentsDir: dir('attachments'), logsDir: dir('logs'), dbPath: dir('agent.sqlite'),
    tokenPath: dir('session.token'), lockPath: dir('agent.lock'), storageQuotaBytes: 64 << 20, allowedOrigins: [], instanceId: crypto.randomUUID(),
  };
  const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  const manager = new RunManager(cfg as never, db, createLogger(cfg.logsDir, []));
  try {
    const { run } = manager.createAndStartRun({ goal: 'Read the file', workspacePath: ws, permissionMode: 'bypass', enableMcpTools: false } as never);
    const until = Date.now() + 20_000;
    while (!['completed', 'failed', 'cancelled'].includes(db.getRun(run.id)!.status)) {
      assert.ok(Date.now() < until, 'stuck');
      await new Promise((r) => setTimeout(r, 15));
    }
    assert.equal(db.getRun(run.id)!.status, 'completed', db.getRun(run.id)!.errorText ?? '');
    const begun = requests.map((m) => m.at(-1)!.role === 'assistant');
    // steps 3 and 4 are silent, so the fifth request is the first with a thought begun
    assert.deepEqual(begun.slice(0, 5), [false, false, false, false, true]);
    const kept = requests.map((m, i) => (begun[i] ? m.slice(0, -1) : m));
    for (let i = 1; i < kept.length; i++) assert.deepEqual(kept[i].slice(0, kept[i - 1].length), kept[i - 1], `request ${i + 1} changes what was read`);
    const steps = db.getRun(run.id)!.messages.filter((m) => m.role === 'assistant') as Msg[];
    assert.deepEqual(steps.slice(0, 5).map((m) => m.reasoning_content), ['hm', 'hm', undefined, undefined, `${START}hm`]);
  } finally {
    await manager.shutdown();
    db.close();
    server.closeAllConnections();
    server.close();
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});
