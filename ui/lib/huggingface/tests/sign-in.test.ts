import { describe, expect, it, vi } from 'vitest';
import { HfBrokerClient } from '../src/index.js';
import type { HfBrokerStatus } from '../src/index.js';

const empty: HfBrokerStatus = { user: null, kind: null, scopes: [], scopesKnown: false, remembered: false, rememberAvailable: true, generation: 1 };
const signed: HfBrokerStatus = { ...empty, user: { name: 'fixture' }, kind: 'oauth', scopesKnown: true, scopes: ['openid', 'profile', 'read-mcp'], generation: 2 };
function setup() {
	const calls: { route: string; data: unknown }[] = [];
	const handler = vi.fn(async (url: string, init?: RequestInit) => {
		const route = new URL(url).pathname;
		const body = init?.body ? JSON.parse(String(init.body)) : null;
		calls.push({ route, data: body });
		if (route.endsWith('/oauth/start')) return Response.json({ id: 'fixture-opaque-flow', authorizationUrl: 'https://huggingface.co/oauth/authorize?state=fixture' });
		if (route.endsWith('/oauth/claim')) return Response.json({ state: 'complete', status: signed });
		if (route.endsWith('/oauth/cancel')) return Response.json({ ok: true });
		if (route.endsWith('/status')) return Response.json(empty);
		if (route.endsWith('/restore')) return Response.json(signed);
		if (route.endsWith('/signout')) return Response.json(empty);
		return Response.json({}, { status: 404 });
	});
	const storage = new Map<string, string>();
	const broker = new HfBrokerClient({
		baseUrl: () => 'http://127.0.0.1:8081', bootstrap: async () => ({ csrfToken: 'fixture-csrf' }),
		fetcher: handler,
		storage: { getItem: key => storage.get(key) ?? null, setItem: (key, value) => { storage.set(key, value); }, removeItem: key => { storage.delete(key); } }
	});
	return { broker, calls, handler, storage };
}

describe('OAuth sign-in through the local credential broker', () => {
	it('starts without remember by default; the URL and non-authorizing flow ID are the only result', async () => {
		const { broker, calls, storage } = setup();
		const result = await broker.startOAuth();
		expect(Object.keys(result).sort()).toEqual(['authorizationUrl', 'id']);
		expect(calls[0].data).toEqual({ remember: false });
		expect(new URL(result.authorizationUrl).origin).toBe('https://huggingface.co');
		expect([...storage.values()]).toHaveLength(1);
		expect(JSON.stringify([...storage])).not.toContain('fixture-opaque-flow');
	});
	it('passes explicit remember consent only when selected', async () => {
		const { broker, calls } = setup();
		await broker.startOAuth(true);
		expect(calls[0].data).toEqual({ remember: true });
	});
	it('does not exchange a callback code in the browser; only asks the broker to claim its flow', async () => {
		const { broker, calls } = setup();
		const flow = await broker.startOAuth();
		const result = await broker.claimOAuth(flow.id);
		expect(result.status?.user?.name).toBe('fixture');
		expect(result.status?.scopes).toContain('read-mcp');
		expect(calls[1].data).toEqual({ id: flow.id });
		expect(JSON.stringify(calls)).not.toContain('codeVerifier');
		expect(JSON.stringify(result)).not.toContain('accessToken');
	});
	it('cancels the exact pending broker flow', async () => {
		const { broker, calls } = setup();
		const flow = await broker.startOAuth();
		await broker.cancelOAuth(flow.id);
		expect(calls[1].data).toEqual({ id: flow.id });
	});
	it('surfaces registration refusal without exposing upstream error details', async () => {
		const { broker, handler } = setup();
		handler.mockResolvedValueOnce(Response.json({ code: 'provider_rejected', error: 'hf_fixture_secret' }, { status: 400 }));
		await expect(broker.startOAuth()).rejects.toThrow('Hugging Face refused');
	});
	it('restores profile only and signs out without receiving tokens', async () => {
		const { broker, calls } = setup();
		expect((await broker.restore()).user?.name).toBe('fixture');
		expect((await broker.signOut()).user).toBeNull();
		expect(calls.map(call => call.route)).toEqual(['/api/v1/hf/restore', '/api/v1/hf/signout']);
	});
	it('rejects expired/replayed claim instead of retrying a mutation', async () => {
		const { broker, handler } = setup();
		handler.mockResolvedValueOnce(Response.json({ code: 'expired' }, { status: 409 }));
		await expect(broker.claimOAuth('fixture-opaque-flow')).rejects.toThrow('expired');
		expect(handler).toHaveBeenCalledTimes(1);
	});
});
