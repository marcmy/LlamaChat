import assert from 'node:assert/strict';
import { test } from 'node:test';
import { createHfProvider } from '../src/hf-provider.ts';
import { createHfVault } from '../src/hf-vault.ts';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const token = 'hf_fixture_only_123456';
const credential = { id: 'fixture-id', kind: 'pat' as const, accessToken: token, user: { name: 'tester' } };
const json = (input: unknown, status = 200) => new Response(JSON.stringify(input), { status, headers: { 'content-type': 'application/json' } });

test('fixed Hugging Face OAuth and Hub endpoints, least-privilege scopes, no authenticated redirects', async () => {
  const calls: { url: string; init?: RequestInit }[] = [];
  const provider = createHfProvider(async (url, init) => {
    calls.push({ url: String(url), init });
    if (String(url).endsWith('/oauth/register')) return json({ client_id: 'fixture-client' });
    if (String(url).endsWith('/oauth/token')) return json({ access_token: token, refresh_token: 'synthetic-refresh', expires_in: 300 });
    if (String(url).includes('/api/whoami-v2')) return json({ name: 'tester', fullname: 'Fixture', auth: { accessToken: { role: 'write' } } });
    return json([{ id: 'tester/trace', private: true }]);
  });
  assert.equal(await provider.register('http://127.0.0.1:8081/api/v1/hf/oauth/callback'), 'fixture-client');
  assert.equal(JSON.parse(String(calls[0].init?.body)).scope, 'openid profile contribute-repos read-mcp');
  assert.equal((await provider.exchange('fixture-client', 'code', 'verifier', 'http://127.0.0.1:8081/api/v1/hf/oauth/callback')).accessToken, token);
  assert.equal((await provider.whoAmI(token))?.name, 'tester');
  assert.deepEqual(await provider.listDatasets(token, 'tester'), [{ id: 'tester/trace', isPrivate: true }]);
  assert.ok(calls.every(c => new URL(c.url).origin === 'https://huggingface.co' && c.init?.redirect === 'error'));
  assert.equal(new Headers(calls[2].init?.headers).get('authorization'), 'Bearer ' + token);
  assert.equal(new Headers(calls[0].init?.headers).has('authorization'), false);
});

test('invalid repo/path and oversized upload are rejected before outbound request', async () => {
  let calls = 0;
  const provider = createHfProvider(async () => { calls++; return json({}); });
  const valid = { repoId: 'tester/trace', path: 'trace.jsonl', content: '{}', commitMessage: 'Trace', isPrivate: true };
  for (const bad of [
    { ...valid, repoId: 'tester/..' },
    { ...valid, repoId: '../trace' },
    { ...valid, repoId: 'https://evil.invalid/trace' },
    { ...valid, path: '../trace.jsonl' },
    { ...valid, path: '/trace.jsonl' },
    { ...valid, path: 'foo\\bar' },
    { ...valid, content: 'x'.repeat(10 * 1024 * 1024 + 1) }
  ]) await assert.rejects(provider.uploadTrace(token, bad));
  assert.equal(calls, 0);
});

test('valid dataset create/preupload/commit preserves privacy and encoded file contents; returned link fixed', async () => {
  const calls: { url: string; init?: RequestInit }[] = [];
  const provider = createHfProvider(async (url, init) => {
    calls.push({ url: String(url), init });
    if (String(url).endsWith('/api/datasets/tester/trace')) return json({}, 404);
    if (String(url).endsWith('/preupload/main')) return json({ files: [{ uploadMode: 'regular' }] });
    return json({});
  });
  const link = await provider.uploadTrace(token, { repoId: 'tester/trace', path: 'traces/foo.jsonl', content: '{"hi":1}', commitMessage: 'Trace', isPrivate: true });
  assert.equal(link, 'https://huggingface.co/datasets/tester/trace/blob/main/traces%2Ffoo.jsonl');
  assert.equal(calls.length, 4);
  assert.equal(JSON.parse(String(calls[1].init?.body)).private, true);
  const commit = String(calls[3].init?.body).split('\n').map(line => JSON.parse(line));
  assert.equal(Buffer.from(commit[1].value.content, 'base64').toString(), '{"hi":1}');
  assert.ok(calls.every(c => c.init?.redirect === 'error'));
});

test('upstream error payload does not echo synthetic credentials and rejects redirects', async () => {
  const provider = createHfProvider(async () => json({ error: token }, 403));
  await assert.rejects(provider.whoAmI(token), error => error instanceof Error && !error.message.includes(token));
  const redirect = createHfProvider(async () => new Response(null, { status: 302, headers: { location: 'https://evil.invalid/' } }));
  await assert.rejects(redirect.whoAmI(token));
});

test('vault never falls back to cleartext or environment; Windows ciphertext roundtrip', () => {
  const dir = mkdtempSync(join(tmpdir(), 'hf-broker-vault-'));
  try {
    const v = createHfVault(dir);
    if (process.platform !== 'win32') {
      assert.equal(v.available, false);
      assert.equal(v.read(), null);
      assert.throws(() => v.write(credential));
    } else {
      assert.equal(v.available, true);
      v.write(credential);
      const raw = readFileSync(join(dir, 'hf-credentials.dpapi'), 'utf8');
      assert.ok(raw.length > 10);
      assert.equal(raw.includes(token), false);
      assert.equal(raw.includes(Buffer.from(token).toString('base64')), false);
      assert.deepEqual(createHfVault(dir).read(), credential);
      v.clear();
      assert.equal(createHfVault(dir).read(), null);
    }
  } finally { rmSync(dir, { recursive: true, force: true }); }
});

test('MCP credential transport validates exact endpoint and rejects arbitrary redirects and methods', async () => {
  const calls: { url: string; init?: RequestInit }[] = [];
  const provider = createHfProvider(async (url, init) => {
    calls.push({ url: String(url), init });
    return new Response('{"jsonrpc":"2.0","id":1,"result":{}}', { headers: { 'content-type': 'application/json', 'mcp-session-id': 'fixture-upstream-id' } });
  });
  const valid = { endpoint: 'https://huggingface.co/mcp?login=1', method: 'POST' as const, body: '{"jsonrpc":"2.0","id":1,"method":"tools/list"}', headers: { Accept: 'application/json, text/event-stream', 'Content-Type': 'application/json' } };
  for (const endpoint of ['https://evil.invalid/mcp','http://huggingface.co/mcp','https://huggingface.co:444/mcp','https://huggingface.co/mcp?gradio=bad','https://user@huggingface.co/mcp','https://huggingface.co/mcp#x','https://huggingface.co/mcp/../api']) {
    await assert.rejects(provider.mcp!(token, { ...valid, endpoint }));
  }
  await assert.rejects(provider.mcp!(token, { ...valid, body: '{"jsonrpc":"2.0","id":1,"method":"shell/execute"}' }));
  assert.equal(calls.length, 0);
  const response = await provider.mcp!(token, valid);
  assert.equal(response.status, 200);
  assert.equal(calls.length, 1);
  assert.equal(new Headers(calls[0].init?.headers).get('authorization'), 'Bearer ' + token);
  assert.equal(calls[0].init?.redirect, 'error');
});

test('registration reuses one public client for the same local callback, including concurrent starts', async () => {
  let registrations = 0;
  const provider = createHfProvider(async () => { registrations++; return json({ client_id: 'fixture-client' }); });
  const local = 'http://127.0.0.1:8081/api/v1/hf/oauth/callback';
  assert.deepEqual(await Promise.all([provider.register(local), provider.register(local)]), ['fixture-client', 'fixture-client']);
  assert.equal(await provider.register(local), 'fixture-client');
  assert.equal(registrations, 1);
});
