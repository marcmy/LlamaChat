// Suggestions after a finished run, and questions with choices as the model asks and reads them.
import assert from 'node:assert/strict';
import crypto from 'node:crypto';
import fs from 'node:fs';
import http from 'node:http';
import type { AddressInfo } from 'node:net';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';
import { createLogger } from '../src/config.ts';
import { AgentDatabase } from '../src/db.ts';
import { FOLLOW_UPS_ASKED_BY, FollowUps } from '../src/follow-ups.ts';
import { RunManager } from '../src/runner.ts';
import { clarificationResult, validateClarificationQuestions } from '../src/tools.ts';

const tick = () => new Promise((r) => setTimeout(r, 5));

test('one request serves everyone who looks at a run, and ends when nobody does', async () => {
  const all = new FollowUps();
  const asked: AbortSignal[] = [];
  const ask = (signal: AbortSignal) => {
    asked.push(signal);
    return new Promise<string>((resolve, reject) => {
      signal.addEventListener('abort', () => reject(new Error('stopped')));
      setTimeout(() => resolve('text'), 40);
    });
  };
  const [pc, phone] = [new AbortController(), new AbortController()];
  const both = [all.get('a', pc.signal, ask), all.get('a', phone.signal, ask)];
  await tick();
  pc.abort();
  assert.equal(asked[0].aborted, false, 'the phone still waits');
  assert.equal((await Promise.all(both))[1], 'text');
  assert.equal(await all.get('a', new AbortController().signal, ask), 'text');
  assert.equal(asked.length, 1, 'kept for the next one who looks');

  const gone = new AbortController();
  const left = all.get('b', gone.signal, ask);
  gone.abort();
  assert.equal(await left, '');
  assert.equal(asked[1].aborted, true);

  const stopped = all.get('c', new AbortController().signal, ask);
  all.stopAll();
  assert.equal(await stopped, '', 'a run comes first');
  assert.equal(await all.get('c', new AbortController().signal, ask), 'text', 'and it can be asked again');
  assert.equal(await all.get('a', new AbortController().signal, ask), 'text');
  assert.equal(asked.length, 4, 'what was answered before stays');

  await assert.rejects(all.get('d', new AbortController().signal, async () => { throw new Error('down'); }), /down/);
  assert.equal(all.has('d'), false);
});

test('a finished run is asked with the very request it ended with, and nothing of it is kept in the run', async () => {
  const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-follow-ups-'));
  const dataDir = path.join(tmp, 'data');
  const ws = path.join(tmp, 'ws');
  const dir = (n: string) => path.join(dataDir, n);
  for (const d of [ws, ...['artifacts', 'proxy-artifacts', 'attachments', 'logs'].map(dir)]) fs.mkdirSync(d, { recursive: true });
  type Body = Record<string, unknown> & { messages: { role: string; content?: unknown }[] };
  const requests: Body[] = [];
  let status: string | null = null;
  let refusesResults = false;
  const server = http.createServer((req, res) => {
    let body = '';
    req.on('data', (c) => (body += c));
    req.on('end', async () => {
      if (req.url === '/tools') return void res.end('[]');
      if (req.url !== '/v1/chat/completions') return void res.end('{}');
      requests.push(JSON.parse(body));
      if (requests.length === 1) status = await runStatus();
      if (refusesResults && requests.at(-1)!.messages.at(-1)!.role === 'tool') return void res.writeHead(400).end('{"error":{"message":"no call for this result"}}');
      res.writeHead(200, { 'Content-Type': 'text/event-stream' });
      const content = requests.length === 1 ? 'All done.' : 'Run the tests\nShow the diff';
      res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta: { content }, finish_reason: null }] })}\n\n`);
      res.write(`data: ${JSON.stringify({ choices: [{ index: 0, delta: {}, finish_reason: 'stop' }] })}\n\n`);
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
  const signal = new AbortController().signal;
  let runId = '';
  const runStatus = () => manager.getFollowUps(runId, signal);
  try {
    const { run } = manager.createAndStartRun({
      goal: 'Say done', workspacePath: ws, permissionMode: 'bypass', enableMcpTools: false,
      inferenceParams: { reasoning_effort: 'high', chat_template_kwargs: { enable_thinking: true } },
    } as never);
    runId = run.id;
    const until = Date.now() + 20_000;
    while (db.getRun(runId)!.status !== 'completed') {
      assert.ok(Date.now() < until, `stuck: ${db.getRun(runId)!.status}`);
      await tick();
    }
    assert.equal(status, '', 'nothing is suggested while the run works');
    const before = JSON.stringify(db.getRun(runId)!.messages);
    assert.equal(await manager.getFollowUps(runId, signal), 'Run the tests\nShow the diff');
    assert.equal(await manager.getFollowUps(runId, signal), 'Run the tests\nShow the diff');
    assert.equal(requests.length, 2, 'the second look asks nothing');
    const [own, asked] = requests;
    assert.deepEqual(asked.messages.slice(0, own.messages.length), own.messages);
    assert.deepEqual(asked.messages.at(-1), FOLLOW_UPS_ASKED_BY[0], 'not as the user, which would drop the thoughts from the prompt');
    for (const key of ['tools', 'model', 'reasoning_effort', 'chat_template_kwargs']) assert.deepEqual(asked[key], own[key], key);
    assert.equal(asked.thinking_budget_tokens, 0);
    assert.equal(JSON.stringify(db.getRun(runId)!.messages), before);
    assert.equal(await manager.getFollowUps('run_none', signal), null);

    // another look later, with a model whose template takes no result without a call
    refusesResults = true;
    db.transitionRun(runId, { messages: [...db.getRun(runId)!.messages, { role: 'user', content: 'More.' }] } as never, 'run.messages_updated', {});
    assert.equal(await manager.getFollowUps(runId, signal), 'Run the tests\nShow the diff');
    assert.deepEqual(requests.slice(2).map((r) => r.messages.at(-1)!.role), ['tool', 'user']);
  } finally {
    await manager.shutdown();
    db.close();
    server.closeAllConnections();
    server.close();
    fs.rmSync(tmp, { recursive: true, force: true, maxRetries: 5, retryDelay: 50 });
  }
});

test('questions: options and ids that are alike are told apart, and the answer carries the question', () => {
  const questions = validateClarificationQuestions(JSON.stringify({
    questions: [
      { id: 'a', question: 'Which one?', options: ['X', 'X', { label: 'Y', recommended: true }, { label: 'X' }] },
      { id: 'a', question: 'And how?' },
    ],
  }));
  assert.deepEqual(questions.map((q) => q.id), ['a', 'q_2']);
  assert.deepEqual(questions[0].options, [{ label: 'X' }, { label: 'Y', recommended: true }]);
  assert.deepEqual(JSON.parse(clarificationResult(questions, { answers: [{ questionId: 'a', selected: ['Y'] }] })), {
    answers: [{ question: 'Which one?', selected: ['Y'] }, { question: 'And how?', skipped: true }],
  });
  assert.equal(clarificationResult(questions, null), '{"skipped":true}');
});
