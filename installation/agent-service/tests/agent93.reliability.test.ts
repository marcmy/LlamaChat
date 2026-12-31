// What Agent9.3 promises when things go slow or wrong, against a scripted model and a fake desktop:
// the service says what it is doing, never repeats an action that may have happened, and does not make
// the model read a long history again to save a little.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { buildRunExport } from '../src/run-export.ts';
import { estimateMessageTokens, isEarlyPruneWorthwhile, measureContext, pruneStaleToolOutputs, stripObsoleteMedia } from '../src/compaction.ts';
import { createLogger } from '../src/config.ts';
import { AgentDatabase } from '../src/db.ts';
import { PerformanceStats, RunActivity, type RunActivitySnapshot } from '../src/run-activity.ts';
import { RunManager } from '../src/runner.ts';
import { unconfirmedDesktopAction } from '../src/tools.ts';

type Msg = Parameters<typeof stripObsoleteMedia>[0][number];
type Call = { name: string; args: Record<string, unknown> };

const DEFS = JSON.parse(fs.readFileSync(new URL('./fixtures/computer-tools.json', import.meta.url), 'utf8')) as Array<{ function: { name: string } }>;
const LISTING = DEFS.map((definition) => ({ tool: definition.function.name, type: 'mcp', mcp_server: 'computer', definition }));
const CLICK: Call = { name: 'computer_click', args: { x: 1, y: 1, expected_hwnd: 1 } };
const LOOK: Call = { name: 'computer_list_windows', args: {} };

/** Runs the calls one per turn. `desktop` answers each, drops the connection with null, or never answers with undefined. */
async function drive(calls: Call[], desktop: (tool: string, n: number) => unknown, dropModel: (request: number, body: Record<string, unknown>) => boolean | 'midway' = () => false, desktopProfile?: string, listing: unknown = LISTING, more: Record<string, unknown> = {}) {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-a93-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  for (const d of [ws, ...['artifacts', 'proxy-artifacts', 'attachments', 'logs'].map((n) => path.join(dataDir, n))]) fs.mkdirSync(d, { recursive: true });
  const reached: string[] = [];
  const hosts: Array<Record<string, unknown> | undefined> = [];
  const requests: Array<Record<string, unknown>> = [];
  let turn = 0;
  const server = http.createServer((req, res) => {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', () => {
      if (req.url === '/tools' && req.method === 'GET') return void res.end(JSON.stringify(listing));
      if (req.url === '/tools') {
        const { tool, params } = JSON.parse(body) as { tool: string; params: { _host?: Record<string, unknown> } };
        reached.push(tool);
        hosts.push(params._host);
        const answer = desktop(tool, reached.length);
        if (answer === null) return void req.socket.destroy();
        if (answer === undefined) return;
        return void res.end(JSON.stringify(answer));
      }
      if (req.url !== '/v1/chat/completions') return void res.end('{}');
      requests.push(JSON.parse(body));
      const drop = dropModel(requests.length, requests.at(-1)!);
      if (drop === 'midway') {
        res.writeHead(200, { 'Content-Type': 'text/event-stream' });
        res.write(`data: ${JSON.stringify({ choices: [{ delta: { content: 'half an ans' } }] })}\n\n`);
        return void setTimeout(() => req.socket.destroy(), 60);
      }
      if (drop) return void req.socket.destroy();
      const call = calls[turn++];
      const send = (o: unknown) => res.write(`data: ${JSON.stringify(o)}\n\n`);
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      send({ choices: [], prompt_progress: { cache: 900, processed: 950, total: 1000, time_ms: 1 } });
      send({ choices: [{ delta: { reasoning_content: 'hm' } }] });
      if (call) send({ choices: [{ delta: { tool_calls: [{ index: 0, id: `c${turn}`, type: 'function', function: { name: call.name, arguments: JSON.stringify(call.args) } }] } }] });
      else send({ choices: [{ delta: { content: 'done' } }] });
      send({ choices: [{ delta: {}, finish_reason: call ? 'tool_calls' : 'stop' }], timings: { cache_n: 900, prompt_n: 100, predicted_n: 10, prompt_ms: 50, predicted_ms: 20 } });
      res.end('data: [DONE]\n\n');
    });
  });
  await new Promise<void>((r) => server.listen(0, '127.0.0.1', () => r()));
  const dir = (n: string) => path.join(dataDir, n);
  const cfg = {
    host: '127.0.0.1', port: 0, llamaUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, dataDir, artifactsDir: dir('artifacts'),
    proxyArtifactsDir: dir('proxy-artifacts'), attachmentsDir: dir('attachments'), logsDir: dir('logs'), dbPath: dir('agent.sqlite'),
    tokenPath: dir('session.token'), lockPath: dir('agent.lock'), storageQuotaBytes: 64 << 20, allowedOrigins: [], instanceId: crypto.randomUUID(),
  };
  const db = new AgentDatabase(cfg.dbPath, cfg.artifactsDir, cfg.storageQuotaBytes, cfg.attachmentsDir);
  const manager = new RunManager(cfg as never, db, createLogger(cfg.logsDir, []));
  const stages: RunActivitySnapshot[] = [];
  try {
    const { run } = manager.createAndStartRun({ goal: 'Use the computer to click', workspacePath: ws, permissionMode: 'bypass', enableMcpTools: true, toolProfile: 'full', contextBudget: { desktopProfile, ...more } } as never);
    manager.subscribeActivity(run.id, (a) => stages.push(a));
    const until = Date.now() + 20_000;
    while (!['completed', 'failed', 'cancelled'].includes(db.getRun(run.id)!.status)) {
      assert.ok(Date.now() < until, `stuck at ${JSON.stringify(manager.getActivity(run.id))}`);
      await new Promise((r) => setTimeout(r, 15));
    }
    const final = db.getRun(run.id)!;
    const exports = { plain: buildRunExport(db, run.id, { payloads: false, reasoning: false, artifacts: false }), all: buildRunExport(db, run.id, { payloads: true, reasoning: true, artifacts: true }) };
    return {
      exports, final, reached, hosts, requests, stages, metrics: manager.getPerformance(), events: db.getEventsAfter(run.id, 0),
      results: (final.messages as Msg[]).filter((m) => m.role === 'tool').map((m) => String(m.content)),
      idle: manager.getActivity(run.id),
    };
  } finally {
    await manager.shutdown();
    db.close();
    server.closeAllConnections();
    server.close();
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
}

process.env.AGENT_INFERENCE_RETRY_DELAY_MS = '20';

test('an action without an answer is never sent again, and the next one waits for a look', async () => {
  const r = await drive([CLICK, CLICK, LOOK, CLICK], (tool, n) => (n === 1 ? null : { plain_text_response: '{"ok":true}' }));
  assert.equal(r.final.status, 'completed');
  assert.deepEqual(r.reached, ['computer_click', 'computer_list_windows', 'computer_click']);
  assert.match(r.results[0], /outcome_unknown/);
  assert.match(r.results[1], /look_first/);
});

test('a look without an answer is asked for once more', async () => {
  const r = await drive([LOOK], (_tool, n) => (n === 1 ? null : { plain_text_response: '{"ok":true}' }));
  assert.deepEqual(r.reached, ['computer_list_windows', 'computer_list_windows']);
  assert.match(r.results[0], /"ok":true/);
});

test("the server's own timeout counts as no answer; the tool's own error does not", async () => {
  const lost = await drive([CLICK], () => ({ error: 'request timed out' }));
  assert.match(lost.results[0], /outcome_unknown/);
  const refused = await drive([CLICK], () => ({ error: '{"error":"focus_changed","message":"Another window"}' }));
  assert.match(refused.results[0], /focus_changed/);
  assert.doesNotMatch(refused.results[0], /outcome_unknown/);
});

test('a desktop call is given up after its limit', async () => {
  process.env.AGENT_DESKTOP_TOOL_TIMEOUT_MS = '1000';
  try {
    const r = await drive([CLICK], () => undefined);
    assert.match(r.results[0], /outcome_unknown/);
  } finally {
    delete process.env.AGENT_DESKTOP_TOOL_TIMEOUT_MS;
  }
});

test('a lost model connection is retried and leaves no trace in the history', async () => {
  const r = await drive([LOOK], () => ({ plain_text_response: '{"ok":true}' }), (n) => n === 2);
  assert.equal(r.final.status, 'completed');
  assert.equal(r.events.filter((e) => e.type === 'inference.retry').length, 1);
  assert.deepEqual((r.final.messages as Msg[]).slice(2).map((m) => m.role), ['assistant', 'tool', 'assistant']);
});

test('a run says what it is doing and what its context holds', async () => {
  const r = await drive([CLICK], () => ({ plain_text_response: `${JSON.stringify({ ok: true, _timing: { server: 1, capture: 2 } })}` }));
  const seen = r.stages.map((s) => s.stage);
  for (const stage of ['queued', 'processing_prompt', 'reasoning', 'preparing_tool', 'executing_tool', 'processing_result'] as const) assert.ok(seen.includes(stage), stage);
  assert.equal(r.stages.find((s) => s.stage === 'executing_tool')?.toolName, 'computer_click');
  assert.deepEqual(r.stages.at(-1)?.context, { cache_n: 900, prompt_n: 100, predicted_n: 10 });
  assert.equal(r.idle, null);
  assert.equal(r.requests[0].return_progress, true);
  assert.equal((r.final.timings as { totals: { requests: number } }).totals.requests, 2);
  assert.doesNotMatch(r.results[0], /_timing/);
  assert.equal(r.metrics.desktop_capture_ms.last, 2);
  assert.ok(!r.events.some((e) => e.type === 'run.activity'));
});

test('the profile decides how the desktop server looks after an action', async () => {
  const ok = () => ({ plain_text_response: '{"ok":true}' });
  const forged: Call = { name: 'computer_click', args: { ...CLICK.args, _host: { observe: 'none' } } };
  assert.deepEqual((await drive([forged], ok)).hosts, []);
  const usual = await drive([CLICK], ok);
  assert.deepEqual(usual.hosts, [{ timing: true, run: `${usual.final.id}:0`, observe: 'light', max_pixels: 1048576 }]);
  assert.deepEqual((await drive([CLICK], ok, undefined, 'standard')).hosts, [{ timing: true }]);
  assert.equal((await drive([CLICK], ok, undefined, 'precision')).hosts[0]?.precise, true);
  const older = JSON.parse(JSON.stringify(LISTING).replaceAll('"observe_after"', '"later"'));
  assert.deepEqual((await drive([CLICK], ok, undefined, 'turbo', older)).hosts, [undefined]);
});

test('an export holds the whole run in order, and private parts only when asked for', async () => {
  const PNG = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
  const type: Call = { name: 'computer_type_text', args: { text: 'my private words', expected_hwnd: 1 } };
  const { exports: { plain, all }, final } = await drive([type, CLICK, CLICK], (_tool, n) =>
    n === 1 ? { plain_text_response: `{"ok":true,"_timing":{"server":3}}\ndata:image/png;base64,${PNG}` } : null);
  type Step = Record<string, unknown> & { type: string; seq: number };
  const steps = plain!.steps as Step[];
  assert.deepEqual(steps.map((s) => s.seq), steps.map((s) => s.seq).toSorted((a, b) => a - b));
  const tools = steps.filter((s) => s.type === 'tool.result');
  assert.deepEqual(tools.map((s) => s.tool), ['computer_type_text', 'computer_click', 'computer_click']);
  assert.deepEqual(tools[0].argumentNames, ['text', 'expected_hwnd']);
  assert.equal((tools[0].timing as { server: number }).server, 3);
  const [picture] = plain!.attachments as Array<Record<string, unknown>>;
  assert.deepEqual([picture.id, picture.stored, picture.mimeType], [(tools[0].images as string[])[0], true, 'image/png']);
  const text = JSON.stringify(plain);
  assert.doesNotMatch(text, /my private words|"hm"|base64|llama-a93/);
  assert.equal(plain!.complete, true);
  const full = JSON.stringify(all);
  assert.match(full, /my private words/);
  assert.match(full, /"reasoning":"hm"/);
  assert.match(full, /look_first/);
  assert.doesNotMatch(full, /base64/);
  assert.equal(final.status, 'completed');
});

test('an interrupted run can be exported with what it had said so far', async () => {
  const r = await drive([LOOK], () => ({ plain_text_response: '{"ok":true}' }), (n) => n === 2);
  assert.ok((r.exports.plain!.steps as Array<{ type: string }>).some((s) => s.type === 'inference.retry'));
});

test('an export says which calls were refused before they started', async () => {
  const unknown: Call = { name: 'no_such_tool', args: { a: 1 } };
  const { exports: { plain, all } } = await drive([unknown], () => ({ plain_text_response: '{"ok":true}' }));
  const refused = (data: Record<string, unknown> | null) =>
    (data!.steps as Array<{ toolCalls?: Array<Record<string, unknown>> }>).find((s) => s.toolCalls?.length)!.toolCalls![0];
  assert.equal(refused(plain).executed, false);
  assert.equal('result' in refused(plain) || 'arguments' in refused(plain), false);
  assert.match(String(refused(all).result), /no_such_tool/);
  assert.deepEqual(refused(all).arguments, { a: 1 });
});

// a request for a summary has no progress reports, a turn has
const isSummary = (body: Record<string, unknown>) => body.return_progress !== true;
const TYPE: Call = { name: 'computer_type_text', args: { text: 'hello '.repeat(200), expected_hwnd: 1 } };

test('a connection lost while summarising keeps the whole history', async () => {
  let dropped = 0;
  const r = await drive([TYPE, TYPE], () => ({ plain_text_response: '{"ok":true}' }), (_n, body) => isSummary(body) && dropped < 2 && dropped++ >= 0,
    undefined, LISTING, { maxContextTokens: 1100, autoCompactPercent: 80 });
  assert.equal(dropped, 2);
  assert.deepEqual(r.reached, ['computer_type_text', 'computer_type_text']);
  for (const q of r.requests.filter((b) => !isSummary(b))) {
    const messages = q.messages as Array<{ role: string }>;
    assert.equal(messages[0]?.role, 'system');
    assert.ok(messages.some((m) => m.role === 'user'));
  }
  const updates = r.events.filter((e) => e.type === 'inference.retry').length;
  assert.ok(updates >= 1);
  assert.equal(r.final.status, 'completed');
});

test('the context is as full as the server counted, not as the cautious estimate says', async () => {
  const compacted = async (maxContextTokens: number) => {
    const r = await drive(Array.from({ length: 9 }, (_, i): Call => ({ name: TYPE.name, args: { text: `word${i} `.repeat(200), expected_hwnd: i + 1 } })), () => ({ plain_text_response: '{"ok":true}' }), undefined, undefined, LISTING, { maxContextTokens, autoCompactPercent: 80 });
    assert.equal(r.final.status, 'completed');
    return r.events.filter((e) => /^run\.(compact|context_pruned)/.test(e.type)).length;
  };
  // the server counts 1010 tokens each time, the estimate comes to more than 3200
  assert.equal(await compacted(4000), 0);
  assert.ok((await compacted(1200)) > 0);
});

test('only what came after the counted answer is estimated', () => {
  const answer = { role: 'assistant', content: 'x'.repeat(4000) } as const;
  const added = { role: 'tool', tool_call_id: 'c', content: 'y'.repeat(300) } as const;
  const estimate = estimateMessageTokens([answer, added]);
  assert.deepEqual(measureContext([answer, added], null), { isCounted: false, scale: 1, tokens: estimate });
  const { scale, tokens } = measureContext([answer, added], { cache_n: 900, prompt_n: 90, predicted_n: 10 });
  assert.equal(tokens, 1000 + estimateMessageTokens([added]));
  assert.ok(scale > 0.7 && scale < 0.8);
});

test('a cut-off answer is dropped and its predecessor not counted again', async () => {
  const r = await drive([LOOK], () => ({ plain_text_response: '{"ok":true}' }), (n) => (n === 2 ? 'midway' : false));
  assert.equal(r.final.status, 'completed');
  assert.doesNotMatch(JSON.stringify(r.final.messages), /half an ans/);
  assert.equal((r.final.timings as { totals: { requests: number } }).totals.requests, 2);
});

test('a failed run keeps its numbers', async () => {
  const r = await drive([LOOK], () => ({ plain_text_response: '{"ok":true}' }), (n) => n >= 2);
  assert.equal(r.final.status, 'failed');
  assert.equal((r.final.timings as { totals: { requests: number } }).totals.requests, 1);
});

test('an unanswered action is remembered over a pause or restart until somebody looked', () => {
  const at = (toolName: string, resultSummary: string, isError = false) => ({ toolName, resultSummary, isError, finishedAt: 'x' });
  const lost = at('computer_click', 'Outcome unknown (computer_click): no answer', true);
  assert.equal(unconfirmedDesktopAction([lost]), 'computer_click');
  assert.equal(unconfirmedDesktopAction([lost, at('computer_screenshot', 'failed', true)]), 'computer_click');
  assert.equal(unconfirmedDesktopAction([lost, at('computer_screenshot', 'ok')]), null);
  assert.equal(unconfirmedDesktopAction([at('computer_click', 'ok')]), null);
});

test('a secret under its name is not exported, tool contents or not', async () => {
  const leak: Call = { name: 'no_such_tool', args: { password: 'hunter2 hunter2', nested: [{ api_key: 'abcdef123456' }], user: 'sam' } };
  const { exports: { all } } = await drive([leak], () => null);
  const text = JSON.stringify(all!.steps);
  assert.match(text, /"password":"\[REDACTED\]"/);
  assert.match(text, /"user":"sam"/);
  assert.doesNotMatch(text, /hunter2|abcdef123456/);
});

test('a notice comes with silence, not with time', () => {
  let now = 0;
  let last: RunActivitySnapshot | null = null;
  const activity = new RunActivity({ runId: 'r', now: () => now, publish: (s) => (last = s) });
  activity.enter('processing_prompt');
  for (now = 0; now < 600_000; now += 30_000) activity.promptProgress({ cache: 0, processed: now, total: 600_000 });
  activity.tick();
  assert.equal(last!.notice, null);
  now += 100_000;
  activity.tick();
  assert.equal(last!.notice?.code, 'prompt_slow');
});

test('percentiles are over the recent values', () => {
  const stats = new PerformanceStats();
  for (let i = 1; i <= 100; i++) stats.record('x', i);
  stats.record('x', Number.NaN);
  assert.deepEqual(stats.summary().x, { count: 100, last: 100, avg: 50.5, p50: 51, p95: 96 });
});

const shot = (id: string): Msg => ({ role: 'tool', tool_call_id: id, content: [{ type: 'text', text: 'shot' }, { type: 'agent_attachment', attachmentId: id }] }) as never;
const history = (images: number): Msg[] => [
  { role: 'system', content: 's' },
  { role: 'user', content: 'go' },
  { role: 'assistant', content: '', tool_calls: [{ id: 'old', type: 'function', function: { name: 'computer_ui_tree', arguments: '{}' } }] },
  { role: 'tool', tool_call_id: 'old', content: 'x'.repeat(16_000) },
  ...Array.from({ length: images }, (_, i) => shot(`s${i}`)),
  { role: 'assistant', content: 'a' }, { role: 'assistant', content: 'b' }, { role: 'assistant', content: 'c' },
] as Msg[];
const plan = (messages: Msg[]) => pruneStaleToolOutputs({ messages, storeArtifact: () => ({ id: 'art_1', byteSize: 1 }) });

test('an early prune does not make the model read 36 screenshots again', () => {
  const long = history(36);
  assert.equal(plan(long).firstPrunedIndex, 3);
  assert.equal(isEarlyPruneWorthwhile(long, plan(long)), false);
  const plain = [...history(0), { role: 'tool', tool_call_id: 'n1', content: 'n' }, { role: 'tool', tool_call_id: 'n2', content: 'n' }, { role: 'assistant', content: 'd' }] as Msg[];
  assert.equal(isEarlyPruneWorthwhile(plain, plan(plain)), true);
});

test('reducing the context drops old screenshots, never the pictures of the user', () => {
  const mine = { role: 'user', content: [{ type: 'agent_attachment', attachmentId: 'mine' }] } as never as Msg;
  const kept = JSON.stringify(stripObsoleteMedia([mine, shot('a'), shot('b'), shot('c')], 2));
  assert.match(kept, /"mine"/);
  assert.doesNotMatch(kept, /"attachmentId":"a"/);
  assert.match(kept, /"attachmentId":"c"/);
});
