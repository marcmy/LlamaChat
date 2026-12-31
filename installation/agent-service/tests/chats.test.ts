// The chats the user's devices share. All of them here are made up.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import test, { type TestContext } from 'node:test';

import { ChatStore, type PushRow, type WriteOp } from '../src/chats/chat-store.ts';
import { createLogger } from '../src/config.ts';
import { startHttpServer } from '../src/http-server.ts';
import { PHONE_HEADER, phoneMayUse } from '../src/phone/gate.ts';

function folder(t: TestContext, first?: () => unknown) {
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'chats-test-'));
  t.after(async () => {
    await first?.();
    fs.rmSync(dir, { force: true, recursive: true });
  });
  return dir;
}
function open(t: TestContext, first?: () => unknown) {
  const dir = folder(t, async () => {
    await first?.();
    store.close();
  });
  const store = new ChatStore(dir);
  store.setEnabled(true);
  return { dir, id: store.state().store!, store };
}
const chat = (id: string, base = 0, name = id): PushRow => ({ base, body: { id, name }, id, k: 'c' });
const message = (conv: string, id: string, base = 0, content = id): PushRow => ({ base, body: { content, convId: conv, id }, conv, id, k: 'm' });

test('off until it is turned on, and nothing is written before', (t) => {
  const dir = folder(t);
  const store = new ChatStore(dir);
  assert.deepEqual(store.state(), { bytes: 0, chats: 0, enabled: false, seq: 0, store: null });
  assert.deepEqual(fs.readdirSync(dir), []);
  assert.throws(() => store.changes(0), /off/);
  store.setEnabled(true);
  const { store: id } = store.state();
  store.close();
  const again = new ChatStore(dir);
  assert.equal(again.state().store, id);
  assert.equal(again.state().enabled, true);
  again.close();
});

test('a device gets what another one wrote, once', (t) => {
  const { id, store } = open(t);
  const { results, seq } = store.push(id, [chat('a'), message('a', 'm1'), message('a', 'm2'), { base: 0, body: { id: 'g', name: 'G' }, id: 'g', k: 'g' }]);
  assert.deepEqual(results, [{ rev: 1 }, { rev: 2, was: 0 }, { rev: 3, was: 2 }, { rev: 4 }]);
  const seen = store.changes(0);
  assert.equal(seen.seq, seq);
  assert.deepEqual(seen.rows.map(({ id, k, msgRev, rev }) => ({ id, k, msgRev, rev })), [
    { id: 'a', k: 'c', msgRev: 3, rev: 1 },
    { id: 'g', k: 'g', msgRev: undefined, rev: 4 },
  ]);
  assert.deepEqual(store.changes(seq).rows, []);
  assert.deepEqual(store.messages('a', 0).rows.map((row) => row.id), ['m1', 'm2']);
  assert.deepEqual(store.messages('a', 2).rows.map((row) => row.id), ['m2']);

  store.push(id, [message('a', 'm1', 2, 'changed')]);
  const [again] = store.changes(seq).rows;
  assert.equal(again.id, 'a', 'a changed message brings its chat up again');
  assert.deepEqual(store.messages('a', 3).rows.map((row) => row.body), [{ content: 'changed', convId: 'a', id: 'm1' }]);
});

test('a write that has not seen the newest version changes nothing and gets that version', (t) => {
  const { id, store } = open(t);
  store.push(id, [chat('a'), message('a', 'm1')]);
  store.push(id, [chat('a', 1, 'renamed')]);
  const { results } = store.push(id, [chat('a', 1, 'other'), message('a', 'm1', 0, 'other'), message('a', 'm2')]);
  const bytes = JSON.stringify(message('a', 'm1').body).length;
  assert.deepEqual(results[0], { conflict: { body: { id: 'a', name: 'renamed' }, bytes, id: 'a', k: 'c', msgRev: 2, rev: 3 } });
  assert.ok('conflict' in results[1] && results[1].conflict.rev === 2);
  assert.ok('rev' in results[2], 'the rest is written');
});

test('a deleted chat leaves a mark, and its words are gone from the disk', (t) => {
  const { dir, id, store } = open(t);
  store.push(id, [chat('a', 0, 'Zebrafink'), message('a', 'm1', 0, 'Zebrafink'.repeat(50)), chat('b')]);
  const { results } = store.push(id, [{ base: 1, del: 1, id: 'a', k: 'c' }, message('a', 'm9')]);
  assert.deepEqual(results, [{ rev: 4 }, { gone: true }]);
  assert.equal(store.changes(3).rows[0].del, 1);
  assert.equal(store.messages('a', 0).gone, true);
  assert.equal(store.state().chats, 1);
  store.close();
  for (const file of fs.readdirSync(path.join(dir, 'chats'))) {
    assert.ok(!fs.readFileSync(path.join(dir, 'chats', file)).includes('Zebrafink'), file);
  }
});

test('a chat can come back, or be taken back by the user', (t) => {
  const { id, store } = open(t);
  store.push(id, [chat('a'), message('a', 'm1'), { base: 1, del: 2, id: 'a', k: 'c' }]);
  assert.equal(store.changes(0).rows[0].del, 2);
  const { results } = store.push(id, [chat('a', 3), message('a', 'm1')]);
  assert.deepEqual(results, [{ rev: 4 }, { rev: 5, was: 0 }]);
  assert.equal(store.messages('a', 0).rows.length, 1);
});

test('long lists come in parts and none is lost', (t) => {
  const { id, store } = open(t);
  for (let part = 0; part < 3; part++) store.push(id, Array.from({ length: 400 }, (_, i) => chat(`c${part * 400 + i}`)));
  store.push(id, [chat('big'), ...Array.from({ length: 5 }, (_, i) => message('big', `m${i}`, 0, 'x'.repeat(3_000_000)))]);
  const seen = new Set<string>();
  let after = 0, more = true, parts = 0;
  while (more) {
    const answer = store.changes(after);
    for (const row of answer.rows) seen.add(row.id);
    ({ more, seq: after } = answer);
    parts++;
  }
  assert.equal(seen.size, 1201);
  assert.equal(parts, 3);
  const got: string[] = [];
  for (after = 0, more = true; more; ) {
    const answer = store.messages('big', after);
    got.push(...answer.rows.map((row) => row.id));
    ({ more, rev: after } = answer);
  }
  assert.deepEqual(got, ['m0', 'm1', 'm2', 'm3', 'm4']);
});

test('one unreadable change stops the whole push', (t) => {
  const { id, store } = open(t);
  for (const bad of [
    { ...chat('b'), id: '../x' }, { ...chat('b'), base: -1 }, { ...chat('b'), body: { id: 'other' } }, { ...message('a', 'm'), conv: undefined },
    { ...message('a', 'm'), del: 2 as const }, { ...chat('b'), k: 'x' as 'c' }, { base: 0, id: 'b', k: 'c' as const },
  ]) {
    assert.throws(() => store.push(id, [chat('a'), bad]), /not readable/);
  }
  assert.throws(() => store.push('another', [chat('a')]), /anew/);
  assert.equal(store.state().chats, 0);
});

test('deleting the shared copy needs it off, and starts anew', (t) => {
  const { dir, id, store } = open(t);
  store.push(id, [chat('a')]);
  assert.throws(() => store.deleteAll(), /Turn off/);
  const told: unknown[] = [];
  const leave = store.subscribe((state) => told.push(state.enabled));
  store.setEnabled(false);
  store.deleteAll();
  assert.deepEqual(fs.readdirSync(path.join(dir, 'chats')), []);
  store.setEnabled(true);
  leave();
  assert.notEqual(store.state().store, id);
  assert.deepEqual(told, [true, false, false, true]);
});

test('over HTTP: a page syncs, a phone cannot set it up, and an error quotes no chat', async (t) => {
  const { dir, id, store } = open(t, () => service.close());
  const logger = createLogger(dir, () => []);
  const service = await startHttpServer({
    apiToken: 't'.repeat(64),
    cfg: { allowedOrigins: [], dataDir: dir, host: '127.0.0.1', llamaUrl: 'http://127.0.0.1:1', port: 0 } as never,
    chatStore: store,
    db: {} as never,
    logger,
    runner: {} as never,
    startedAt: Date.now(),
  });
  const ask = (route: string, method = 'GET', body?: unknown, headers: Record<string, string> = {}) =>
    fetch(`http://127.0.0.1:${service.port}/api/v1/chats${route}`, {
      body: body === undefined ? undefined : typeof body === 'string' ? body : JSON.stringify(body),
      headers: { authorization: `Bearer ${'t'.repeat(64)}`, ...headers },
      method,
    });

  assert.equal((await fetch(`http://127.0.0.1:${service.port}/api/v1/chats`)).status, 401);
  const phone = { [PHONE_HEADER]: 'phone' };
  assert.equal((await ask('/setup', 'POST', { enabled: false }, phone)).status, 403);
  assert.equal((await ask('/setup', 'DELETE', undefined, phone)).status, 403);
  assert.equal((await ask('/changes?after=0', 'GET', undefined, phone)).status, 200);
  assert.ok(phoneMayUse('/api/v1/chats/push') && !phoneMayUse('/api/v1/chats/%73etup'));

  const events = await ask('/events');
  const reader = events.body!.getReader();
  const line = async () => new TextDecoder().decode((await reader.read()).value);
  assert.match(await line(), /"seq":0.*"direct":true/);
  assert.equal((await (await ask('', 'GET', undefined, phone)).json()).direct, true);
  assert.equal((await ask('/write', 'POST', { id: 'w', ops: [], store: id }, phone)).status, 200);
  assert.equal((await ask('/write', 'POST', { id: 'w', ops: [{ id: 'a', k: 'c', set: 'Zebra' }], store: id }, phone)).status, 400);
  assert.deepEqual((await (await ask('/texts', 'POST', { find: 'x' }, phone)).json()).rows, []);
  assert.equal((await ask('/texts', 'POST', { find: 7 }, phone)).status, 400);
  const picture = 'P'.repeat(10 * 1024 * 1024);
  const pushed = await ask('/push', 'POST', { rows: [chat('a'), message('a', 'm', 0, picture)], store: id });
  assert.deepEqual((await pushed.json()).results, [{ rev: 1 }, { rev: 2, was: 0 }]);
  assert.match(await line(), /"seq":2/);
  assert.equal((await (await ask('/a/messages?after=0')).json()).rows[0].body.content.length, picture.length);
  await reader.cancel();

  const broken = await ask('/push', 'POST', '{"store": Zebrafink');
  assert.equal(broken.status, 400);
  assert.ok(!(await broken.text()).includes('Zebra'));
  assert.equal((await ask('/changes?after=x')).status, 400);
  assert.equal((await ask('/nothing')).status, 404);
  for (const file of fs.readdirSync(dir)) if (file !== 'chats') assert.ok(!fs.readFileSync(path.join(dir, file), 'utf8').includes('Zebra'), file);
});

const put = (k: 'c' | 'm', id: string, more: Record<string, unknown> = {}, conv?: string): WriteOp => ({ conv, id, k, put: { id, ...(conv ? { convId: conv } : {}), ...more } });

test('a device without a copy writes fields, and the others get them', (t) => {
  const { id, store } = open(t);
  const first = store.write(id, 'w1', [put('c', 'a', { name: 'A' }), put('m', 'm1', { content: 'one' }, 'a'), { id: 'a', k: 'c', set: { currNode: 'm1' } }]);
  assert.deepEqual(first, { chats: { a: { rev: 2, was: 0 } }, from: 0, seq: 3, store: id });
  store.write(id, 'w2', [{ conv: 'a', id: 'm1', k: 'm', set: { content: 'two', model: 'x' } }, { id: 'a', k: 'c', set: { pinned: true }, unset: ['currNode'] }]);
  assert.deepEqual(store.messages('a', 2).rows[0].body, { content: 'two', convId: 'a', id: 'm1', model: 'x' });
  assert.deepEqual(store.changes(3).rows[0].body, { id: 'a', name: 'A', pinned: true });
  // a page with a copy that has not seen it is told, as with any other write
  assert.ok('conflict' in store.push(id, [message('a', 'm1', 2)]).results[0]);
});

test('a write whose answer was lost is not done twice', (t) => {
  const { id, store } = open(t);
  store.write(id, 'w1', [put('c', 'a'), put('m', 'm1', { content: 'one' }, 'a')]);
  store.write(id, 'w2', [{ conv: 'a', id: 'm1', k: 'm', set: { content: 'two' } }]);
  const { seq } = store.state();
  assert.deepEqual(store.write(id, 'w1', [put('c', 'a'), put('m', 'm1', { content: 'one' }, 'a')]), { chats: {}, from: seq, seq, store: id });
  assert.equal((store.messages('a', 0).rows[0].body as { content: string }).content, 'two');
});

test('a write into a deleted chat does not bring it back, and a bad one changes nothing', (t) => {
  const { id, store } = open(t);
  store.write(id, 'w1', [put('c', 'a'), put('m', 'm1', {}, 'a')]);
  store.write(id, 'w2', [{ del: 1, id: 'a', k: 'c' }]);
  const { seq } = store.state();
  store.write(id, 'w3', [put('m', 'm2', {}, 'a'), { conv: 'a', id: 'm1', k: 'm', set: { content: 'x' } }, { id: 'a', k: 'c', set: { name: 'x' } }]);
  assert.equal(store.state().seq, seq);
  assert.equal(store.state().chats, 0);
  assert.throws(() => store.write(id, 'w4', [put('c', 'b'), { id: 'c', k: 'c', put: { id: 'other' } }]), /not readable/);
  assert.throws(() => store.write('else', 'w5', []), /anew/);
  assert.equal(store.state().chats, 0);
});

test('search finds text and leaves the files out', (t) => {
  const { id, store } = open(t);
  const extra = [{ base64Url: 'data:NEEDLE', name: 'cat.png', type: 'IMAGE' }];
  store.write(id, 'w1', [
    put('c', 'a'), put('m', 'm1', { content: 'A Needle here', timestamp: 10 }, 'a'), put('m', 'm2', { content: 'needle again', timestamp: 11 }, 'a'),
    put('c', 'd'), put('m', 'm5', { agentSteps: [{ text: 'an earlier haystack' }], content: 'done', timestamp: 40 }, 'd'),
    put('c', 'b'), put('m', 'm3', { content: 'nothing', extra, timestamp: 20 }, 'b'),
    put('c', 'c'), put('m', 'm4', { content: '', timestamp: 30, toolCalls: JSON.stringify([{ function: { arguments: '{"q":"needle"}', name: 'find' } }]) }, 'c'),
  ]);
  const ids = (query: Parameters<ChatStore['texts']>[0]) => store.texts(query).rows.map((row) => row.id);
  assert.deepEqual(ids({ convs: ['c', 'b', 'a'], find: 'NEEDLE' }), ['m4', 'm1']);
  assert.deepEqual(ids({ convs: ['c', 'b', 'a'], find: 'needle', limit: 1 }), ['m4']);
  assert.deepEqual(ids({ find: 'haystack' }), ['m5']);
  assert.deepEqual(ids({ from: 11, to: 30 }), ['m1', 'm2', 'm3']);
  assert.deepEqual(store.texts({ convs: ['b'] }).rows[0].extra, [{ name: 'cat.png', type: 'IMAGE' }]);
});
