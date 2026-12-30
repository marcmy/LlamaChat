import assert from 'node:assert/strict';
import http from 'node:http';
import { test } from 'node:test';
import { HfBroker, type HfProvider } from '../src/hf-broker.ts';
import { createHfHttpHandler } from '../src/hf-http.ts';

const origin = 'http://127.0.0.1:8080';
const pat = 'hf_synthetic_http_pat_123456';
const fakeProvider: HfProvider = {
  async register() { return 'fixture-client'; },
  async exchange() { return { accessToken: 'hf_synthetic_http_oauth_123456', refreshToken: 'hf_synthetic_http_refresh_123456' }; },
  async refresh() { throw new Error('unexpected'); },
  async whoAmI() { return { name: 'fixture-user', tokenRole: 'write' }; },
  async listDatasets() { return [{ id: 'fixture-user/test', isPrivate: true }]; },
  async uploadTrace() { return 'https://huggingface.co/datasets/fixture-user/test'; },
  async mcp(_token, req) {
    if (req.headers['mcp-session-id']) assert.equal(req.headers['mcp-session-id'], 'fixture-upstream');
    return new Response('{"jsonrpc":"2.0","id":1,"result":{}}', { headers: { 'content-type': 'application/json', 'mcp-session-id': 'fixture-upstream' } });
  }
};
async function fixture() {
  let handle: ReturnType<typeof createHfHttpHandler>;
  const server = http.createServer((req, res) => { void handle(req, res); });
  await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
  const port = (server.address() as { port: number }).port;
  const url = 'http://127.0.0.1:' + port;
  const broker = new HfBroker({
    provider: fakeProvider, callbackUrl: url + '/api/v1/hf/oauth/callback',
    vault: { available: false, read: () => null, write: () => { throw Error('no vault'); }, clear: () => {} }
  });
  handle = createHfHttpHandler({
    broker, port, trustedOrigin: origin,
    authenticateBootstrap: req => req.headers.cookie === 'agent=fixture' && req.headers['x-csrf-token'] === 'fixture-agent-csrf'
      || typeof req.headers.cookie === 'string' && req.headers.cookie.includes('agent=fixture;') && req.headers['x-csrf-token'] === 'fixture-agent-csrf'
  });
  const request = async (path: string, headers: Record<string, string> = {}, body?: unknown, method = 'POST') => {
    const response = await fetch(url + '/api/v1/hf' + path, {
      method, headers: { ...(body === undefined ? {} : { 'content-type': 'application/json' }), ...headers },
      ...(body === undefined ? {} : { body: JSON.stringify(body) })
    });
    const raw = await response.text();
    assert.equal(raw.includes(pat), false);
    assert.equal(raw.includes('hf_synthetic_http_oauth_123456'), false);
    assert.equal(raw.includes('hf_synthetic_http_refresh_123456'), false);
    return { status: response.status, headers: response.headers, raw, data: raw.startsWith('{') ? JSON.parse(raw) : null };
  };
  const bootstrap = async (selection = 'tab-fixture-a', cookie = '') => {
    const response = await request('/session', {
      origin, cookie: ['agent=fixture', cookie].filter(Boolean).join('; '), 'x-csrf-token': 'fixture-agent-csrf',
      'x-llama-agent-client': '1'
    }, { tabId: selection });
    assert.equal(response.status, 200);
    const sessionCookie = response.headers.get('set-cookie');
    if (sessionCookie) {
      assert.ok(sessionCookie.includes('HttpOnly'));
      assert.ok(sessionCookie.includes('SameSite=Strict'));
      assert.ok(!sessionCookie.includes('Max-Age'));
    }
    return { cookie: sessionCookie?.split(';')[0] ?? cookie, csrf: response.data.csrfToken, tabId: selection };
  };
  const auth = (session: { cookie: string; csrf: string; tabId: string }) => ({
    origin, cookie: session.cookie, 'x-hf-csrf-token': session.csrf, 'x-hf-tab': session.tabId
  });
  return { request, bootstrap, auth, close: async () => { broker.close(); await new Promise<void>(r => server.close(() => r())); } };
}

test('broker denies untrusted origin, missing agent bootstrap, wrong CSRF, cookie or tab', async () => {
  const f = await fixture();
  try {
    assert.equal((await f.request('/session', { origin }, { tabId: 'abcd' })).status, 403);
    assert.equal((await f.request('/session', { origin: 'http://127.0.0.1:9999', cookie: 'agent=fixture', 'x-csrf-token': 'fixture-agent-csrf', 'x-llama-agent-client': '1' }, { tabId: 'abcd' })).status, 403);
    const a = await f.bootstrap();
    assert.equal((await f.request('/pat', { ...f.auth(a), 'x-hf-csrf-token': 'bad' }, { token: pat })).status, 403);
    assert.equal((await f.request('/pat', { ...f.auth(a), cookie: '' }, { token: pat })).status, 401);
    assert.equal((await f.request('/pat', { ...f.auth(a), 'x-hf-tab': 'tab-fixture-b' }, { token: pat })).status, 403);
    assert.equal((await f.request('/pat', { ...f.auth(a), origin: 'http://127.0.0.1:9999' }, { token: pat })).status, 403);
    assert.equal((await f.request('/pat', f.auth(a), { token: pat, remember: false })).status, 200);
    const got = await f.request('/status', f.auth(a), undefined, 'GET');
    assert.equal(got.data.user.name, 'fixture-user');
    assert.equal(got.headers.get('cache-control'), 'no-store');
    const b = await f.bootstrap('tab-fixture-b', a.cookie);
    assert.equal((await f.request('/status', f.auth(b), undefined, 'GET')).data.user, null);
    const reloaded = await f.bootstrap(a.tabId, a.cookie);
    assert.equal((await f.request('/status', f.auth(reloaded), undefined, 'GET')).data.user.name, 'fixture-user');
  } finally { await f.close(); }
});

test('callback works without Strict cookie but only initiating tab can claim; replay rejected', async () => {
  const f = await fixture();
  try {
    const a = await f.bootstrap();
    const b = await f.bootstrap('tab-fixture-b', a.cookie);
    const flow = await f.request('/oauth/start', f.auth(a), { remember: false });
    const state = new URL(flow.data.authorizationUrl).searchParams.get('state');
    assert.equal((await f.request('/oauth/pending', f.auth(a), undefined, 'GET')).data.flow.id, flow.data.id);
    assert.equal((await f.request('/oauth/pending', f.auth(b), undefined, 'GET')).data.flow, null);
    const callback = await f.request('/oauth/callback?state=' + encodeURIComponent(state) + '&code=fixture-code', {}, undefined, 'GET');
    assert.equal(callback.status, 200);
    assert.equal(callback.headers.get('referrer-policy'), 'no-referrer');
    assert.equal(callback.headers.get('cache-control'), 'no-store');
    assert.equal(callback.raw.includes('fixture-code'), false);
    assert.equal((await f.request('/status', f.auth(a), undefined, 'GET')).data.user, null);
    assert.notEqual((await f.request('/oauth/claim', f.auth(b), { id: flow.data.id })).status, 200);
    const claim = await f.request('/oauth/claim', f.auth(a), { id: flow.data.id });
    assert.equal(claim.data.state, 'complete');
    assert.equal(claim.data.status.user.name, 'fixture-user');
    assert.notEqual((await f.request('/oauth/claim', f.auth(a), { id: flow.data.id })).status, 200);
    assert.notEqual((await f.request('/oauth/callback?state=' + state + '&code=fixture-code', {}, undefined, 'GET')).status, 200);
    await f.request('/signout', f.auth(a), {});
    assert.equal((await f.request('/status', f.auth(a), undefined, 'GET')).data.user, null);
  } finally { await f.close(); }
});

test('strict Origin preflight and no generic bearer credential API', async () => {
  const f = await fixture();
  try {
    const allowed = await f.request('/session', { origin, 'access-control-request-method': 'POST' }, undefined, 'OPTIONS');
    assert.equal(allowed.status, 204);
    assert.equal(allowed.headers.get('access-control-allow-origin'), origin);
    assert.equal((await f.request('/session', { origin: 'https://example.invalid', 'access-control-request-method': 'POST' }, undefined, 'OPTIONS')).status, 403);
    assert.notEqual((await f.request('/status', { origin, authorization: 'Bearer fixture-agent' }, undefined, 'GET')).status, 200);
    const a = await f.bootstrap();
    assert.equal((await f.request('/token', f.auth(a), undefined, 'GET')).status, 404);
  } finally { await f.close(); }
});

test('Hub MCP uses an owner-bound opaque session, never returns upstream session id', async () => {
  const f = await fixture();
  try {
    const a = await f.bootstrap();
    const b = await f.bootstrap('tab-fixture-b', a.cookie);
    await f.request('/pat', f.auth(a), { token: pat, remember: false });
    await f.request('/pat', f.auth(b), { token: pat, remember: false });
    const path = '/mcp?endpoint=' + encodeURIComponent('https://huggingface.co/mcp');
    const message = { jsonrpc: '2.0', id: 1, method: 'initialize', params: {} };
    const started = await f.request(path, { ...f.auth(a), accept: 'application/json, text/event-stream' }, message);
    assert.equal(started.status, 200);
    const sid = started.headers.get('mcp-session-id')!;
    assert.ok(sid && sid !== 'fixture-upstream');
    assert.equal(started.raw.includes('fixture-upstream'), false);
    assert.notEqual((await f.request(path, { ...f.auth(b), 'mcp-session-id': sid }, undefined, 'GET')).status, 200);
    assert.equal((await f.request(path, { ...f.auth(a), 'mcp-session-id': sid }, undefined, 'GET')).status, 200);
    await f.request('/signout', f.auth(a), {});
    assert.notEqual((await f.request(path, { ...f.auth(a), 'mcp-session-id': sid }, undefined, 'GET')).status, 200);
  } finally { await f.close(); }
});

test('actual agent service route requires authenticated browser bootstrap (not generic bearer)', async () => {
  const { startHttpServer } = await import('../src/http-server.ts');
  const { parseServiceConfig } = await import('../src/config.ts');
  const { mkdtempSync, rmSync } = await import('node:fs');
  const { tmpdir } = await import('node:os');
  const { join } = await import('node:path');
  const dir = mkdtempSync(join(tmpdir(), 'hf-agent-route-'));
  const cfg = parseServiceConfig(['--port', '0', '--data-dir', dir, '--llama-url', origin], {});
  const service = await startHttpServer({
    cfg, db: {} as never, runner: {} as never,
    apiToken: 'fixture-agent-token', startedAt: Date.now(),
    logger: { error() {}, warn() {}, info() {} } as never
  });
  try {
    const base = 'http://127.0.0.1:' + service.port;
    const agent = await fetch(base + '/api/v1/auth/session', { method: 'POST', headers: { origin, 'X-Llama-Agent-Client': '1' } });
    assert.equal(agent.status, 200);
    const agentCookie = agent.headers.get('set-cookie')!.split(';')[0];
    const { csrfToken: agentCsrf } = await agent.json();
    const body = JSON.stringify({ tabId: 'fixture-tab-a' });
    const broker = await fetch(base + '/api/v1/hf/session', {
      method: 'POST', headers: { origin, cookie: agentCookie, 'X-Llama-Agent-Client': '1', 'X-CSRF-Token': agentCsrf, 'Content-Type': 'application/json' }, body
    });
    assert.equal(broker.status, 200);
    const hfCookie = broker.headers.get('set-cookie')!.split(';')[0];
    const { csrfToken: hfCsrf } = await broker.json();
    const status = await fetch(base + '/api/v1/hf/status', { headers: { origin, cookie: hfCookie, 'X-HF-Tab': 'fixture-tab-a', 'X-HF-CSRF-Token': hfCsrf } });
    assert.equal(status.status, 200);
    assert.equal((await status.json()).user, null);
    const bearer = await fetch(base + '/api/v1/hf/session', { method: 'POST', headers: { origin, Authorization: 'Bearer fixture-agent-token', 'X-Llama-Agent-Client': '1', 'Content-Type': 'application/json' }, body });
    assert.equal(bearer.status, 403);
  } finally { await service.close(); rmSync(dir, { recursive: true, force: true }); }
});
