// The user's dictation key: one page gets it, and it is given back as soon as no page wants it.
// The listener is a small stand-in; the real one is tested in mcp-computer-use/test_hotkey.py.
import assert from 'node:assert/strict';
import { spawn, type ChildProcess } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test from 'node:test';

import { createLogger } from '../src/config.ts';
import { DICTATION_KEY_PATTERN, DictationKey, type DictationKeyEvent } from '../src/dictation-key.ts';
import { startHttpServer } from '../src/http-server.ts';

const STAND_IN = `
  const say = (o) => console.log(JSON.stringify(o)), key = process.argv[1];
  if (key === 'f1') { say({ event: 'failed', reason: 'taken' }); process.exit(1); }
  if (key === 'f2') process.exit(3);
  say({ event: 'ready', key, marked: true }); say({ event: 'nonsense' }); console.log('not json');
  say({ event: 'press' }); say({ event: 'release' });
  process.stdin.on('end', () => process.exit(0)).resume();`;

function fakes() {
  const children: ChildProcess[] = [];
  const dictationKey = new DictationKey((key) => {
    const child = spawn(process.execPath, ['-e', STAND_IN, key], { stdio: ['pipe', 'pipe', 'ignore'] });
    children.push(child);
    return child;
  });
  return { children, dictationKey };
}
async function until(what: () => boolean, label: string) {
  for (let i = 0; i < 200 && !what(); i++) await new Promise((r) => setTimeout(r, 25));
  assert.ok(what(), label);
}
const names = (events: DictationKeyEvent[]) => events.map((e) => e.event);

test('a press reaches the page, and closing the page gives the key back', async () => {
  const { children, dictationKey } = fakes();
  const got: DictationKeyEvent[] = [];
  const leave = dictationKey.subscribe('f8', (e) => got.push(e));
  await until(() => got.length >= 3, 'events');
  assert.deepEqual(got, [{ event: 'ready', key: 'f8' }, { event: 'press' }, { event: 'release' }]);
  leave();
  await until(() => children[0].exitCode === 0, 'listener ended');
  assert.deepEqual(names(got), ['ready', 'press', 'release'], 'leaving is no failure');
});

test('the page that asks last has the key, and the first one leaving does not take it away', async () => {
  const { children, dictationKey } = fakes();
  const a: DictationKeyEvent[] = [], b: DictationKeyEvent[] = [];
  const leaveA = dictationKey.subscribe('f8', (e) => a.push(e));
  await until(() => a.length >= 3, 'first page');
  dictationKey.subscribe('f9', (e) => b.push(e));
  await until(() => b.length >= 3, 'second page');
  leaveA();
  await until(() => children[0].exitCode === 0, 'first listener ended');
  assert.equal(names(a).at(-1), 'replaced');
  assert.equal(children[1].exitCode, null);
  assert.deepEqual(names(b), ['ready', 'press', 'release']);
  dictationKey.stop();
  await until(() => children[1].exitCode === 0, 'second listener ended');
});

test('a key that is taken and a listener that dies are both told, once', async () => {
  const { dictationKey } = fakes();
  for (const [key, reason] of [['f1', 'taken'], ['f2', 'stopped']]) {
    const got: DictationKeyEvent[] = [];
    dictationKey.subscribe(key, (e) => got.push(e));
    await until(() => got.length > 0, key);
    await new Promise((r) => setTimeout(r, 150));
    assert.deepEqual(got, [{ event: 'failed', reason }]);
  }
});

test('only keys that write nothing are accepted', () => {
  for (const key of ['f1', 'f8', 'f11', 'f13', 'f20', 'f24', 'insert', 'pause', 'scrolllock']) assert.match(key, DICTATION_KEY_PATTERN);
  for (const key of ['f12', 'f0', 'f25', 'a', 'enter', 'ctrl+f8', 'f8 --x', '']) assert.doesNotMatch(key, DICTATION_KEY_PATTERN);
});

test('over HTTP: signed in only, and the key ends with the connection', async () => {
  const dataDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-key-'));
  const { children, dictationKey } = fakes();
  const cfg = { host: '127.0.0.1', port: 0, llamaUrl: 'http://127.0.0.1:9', allowedOrigins: [], dataDir };
  const svc = await startHttpServer({ cfg, db: {}, runner: {}, apiToken: 'test-token-of-this-test-only-0123456789', logger: createLogger(dataDir, () => []), startedAt: 0, dictationKey } as unknown as Parameters<typeof startHttpServer>[0]);
  const url = `http://127.0.0.1:${svc.port}/api/v1/dictation-key/events?key=`;
  const headers = { Authorization: 'Bearer test-token-of-this-test-only-0123456789' };
  try {
    assert.equal((await fetch(url + 'f8')).status, 401);
    assert.equal((await fetch(url + 'f8', { headers: { ...headers, Origin: 'http://evil.example' } })).status, 403);
    assert.equal((await fetch(url + 'a', { headers })).status, 400);
    assert.equal(children.length, 0);
    const page = new AbortController();
    const res = await fetch(url + 'F8', { headers, signal: page.signal });
    let text = '';
    const reader = res.body!.pipeThrough(new TextDecoderStream()).getReader();
    while (!text.includes('release')) text += (await reader.read()).value ?? '';
    assert.match(text, /data: \{"event":"press"\}\n\n/);
    page.abort();
    await until(() => children[0].exitCode === 0, 'listener ended with the page');
  } finally {
    await svc.close();
    fs.rmSync(dataDir, { recursive: true, force: true });
  }
});
