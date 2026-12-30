import { describe, expect, it, vi } from 'vitest';
import { HfBrokerClient } from '../src/broker-client.js';

function fixture() {
  const tabStorage = new Map<string, string>();
  const calls: Array<{ url: string; init: RequestInit }> = [];
  const bootstrap = vi.fn(async (_tab: string, _base: string) => ({ csrfToken: 'csrf-fixture' }));
  const fetcher = vi.fn(async (url: string, init?: RequestInit) => {
    calls.push({ url, init: init ?? {} });
    return new Response(JSON.stringify({ user: { name: 'fixture' }, kind: 'pat', scopes: [], scopesKnown: false, remembered: false, rememberAvailable: true, generation: 1 }));
  });
  const storage = { getItem: (k: string) => tabStorage.get(k) ?? null, setItem: (k: string, v: string) => { tabStorage.set(k, v); }, removeItem: (k: string) => { tabStorage.delete(k); } };
  const client = new HfBrokerClient({ baseUrl: () => 'http://127.0.0.1:8081', bootstrap, storage, fetcher });
  return { tabStorage, calls, bootstrap, fetcher, storage, client };
}
describe('Hugging Face browser broker client', () => {
  it('submits a PAT once, default session-only, and never stores it or returns credentials', async () => {
    const f = fixture();
    const token = 'hf_synthetic_browser_pat';
    const result = await f.client.signInPat(token);
    expect(result.user?.name).toBe('fixture');
    expect(f.bootstrap).toHaveBeenCalledTimes(1);
    expect(JSON.parse(String(f.calls[0].init.body))).toEqual({ token, remember: false });
    expect(f.calls[0].init.credentials).toBe('include');
    expect(new Headers(f.calls[0].init.headers).get('X-HF-CSRF-Token')).toBe('csrf-fixture');
    expect(JSON.stringify([...f.tabStorage])).not.toContain(token);
    expect(JSON.stringify(result)).not.toContain(token);
  });
  it('same-tab client reload reuses only the opaque selector and obtains new CSRF', async () => {
    const f = fixture();
    await f.client.status();
    const first = f.bootstrap.mock.calls[0][0];
    const newClient = new HfBrokerClient({ baseUrl: () => 'http://127.0.0.1:8081', bootstrap: f.bootstrap, storage: f.storage, fetcher: f.fetcher });
    await newClient.status();
    expect(f.bootstrap.mock.calls[1][0]).toBe(first);
    expect([...f.tabStorage.values()]).toEqual([first]);
  });
  it('rejects non-loopback service destinations before any auth request', async () => {
    const f = fixture();
    const bad = new HfBrokerClient({ baseUrl: () => 'https://example.invalid', bootstrap: f.bootstrap, storage: f.storage, fetcher: f.fetcher });
    await expect(bad.status()).rejects.toThrow();
    expect(f.bootstrap).not.toHaveBeenCalled();
    expect(f.fetcher).not.toHaveBeenCalled();
  });
});

describe('authenticated MCP transport', () => {
  it('uses local broker, discards browser Authorization and denies non-matching URL', async () => {
    const f = fixture();
    const scoped = f.client.mcpFetch('https://huggingface.co/mcp');
    await scoped('https://huggingface.co/mcp', { method: 'POST', body: '{"jsonrpc":"2.0","id":1,"method":"tools/list"}', headers: { Authorization: 'Bearer synthetic-should-not-be-forwarded', 'Content-Type': 'application/json' } });
    expect(f.calls[0].url).toBe('http://127.0.0.1:8081/api/v1/hf/mcp?endpoint=https%3A%2F%2Fhuggingface.co%2Fmcp');
    expect(new Headers(f.calls[0].init.headers).has('authorization')).toBe(false);
    expect((await scoped('https://evil.invalid/')).status).toBe(403);
    expect(f.calls).toHaveLength(1);
  });
});
