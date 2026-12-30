import { expect, test } from '@playwright/test';
import { createServer, type ViteDevServer } from 'vite';
import { fileURLToPath } from 'node:url';
import http from 'node:http';
import { HfBroker, type HfCredential, type HfProvider } from '../../../../../installation/agent-service/src/hf-broker.ts';
import { createHfHttpHandler } from '../../../../../installation/agent-service/src/hf-http.ts';
import type { HfBrokerClient } from '../../../../lib/huggingface/src/index.js';

declare global { interface Window { broker: HfBrokerClient; ready: boolean; flow: string | null } }
let vite: ViteDevServer;
let server: http.Server;
let closeBroker: () => void;
let origin: string;
let brokerOrigin: string;
let stored: HfCredential | null = null;
let exchanges = 0;
const access = 'hf_synthetic_browser_access';
const refresh = 'hf_synthetic_browser_refresh';
let holdExchange: Promise<void> | null = null;
let exchangeStarted: (() => void) | null = null;

test.beforeAll(async () => {
	vite = await createServer({
		configFile: false, root: fileURLToPath(new URL('../../../../lib/huggingface', import.meta.url)),
		server: { host: '127.0.0.1', port: 0, headers: { 'Cross-Origin-Opener-Policy': 'same-origin' } }
	});
	await vite.listen();
	const addr = vite.httpServer!.address() as { port: number };
	origin = 'http://127.0.0.1:' + addr.port;
	let handler: ReturnType<typeof createHfHttpHandler>;
	server = http.createServer((req,res) => { void handler(req,res); });
	await new Promise<void>(r => server.listen(0, '127.0.0.1', r));
	const port = (server.address() as { port: number }).port;
	brokerOrigin = 'http://127.0.0.1:' + port;
	const provider: HfProvider = {
		async register() { return 'synthetic-client'; },
		async exchange() {
			exchanges++;
			exchangeStarted?.();
			if (holdExchange) await holdExchange;
			return { accessToken: access, refreshToken: refresh, expiresAt: Date.now() + 360000, scope: 'openid profile read-mcp' };
		},
		async refresh() { throw new Error('unexpected'); },
		async whoAmI() { return { name: 'fixture' }; },
		async listDatasets() { return []; },
		async uploadTrace() { throw new Error('unexpected'); }
	};
	const broker = new HfBroker({ provider, callbackUrl: brokerOrigin + '/api/v1/hf/oauth/callback', vault: {
		available: true, read: () => stored ? structuredClone(stored) : null, write: r => { stored = structuredClone(r); }, clear: () => { stored = null; }
	}});
	handler = createHfHttpHandler({ broker, port, trustedOrigin: origin, authenticateBootstrap: req => req.headers['x-csrf-token'] === 'fixture-agent' });
	closeBroker = () => handler.close();
});
test.afterAll(async () => { closeBroker?.(); await new Promise<void>(r => server.close(() => r())); await vite.close(); });

test('real COOP popup, per-tab memory, explicit broker remember and late cancel', async ({ context }) => {
	await context.route('**/*', async route => {
		const url = new URL(route.request().url());
		if (url.origin === origin || url.origin === brokerOrigin) return route.continue();
		if (url.origin === 'https://huggingface.co' && url.pathname === '/oauth/authorize') {
			const callback = new URL(url.searchParams.get('redirect_uri')!);
			callback.searchParams.set('state', url.searchParams.get('state')!);
			callback.searchParams.set('code', 'fixture-code');
			return route.fulfill({ contentType: 'text/html', headers: { 'Cross-Origin-Opener-Policy': 'same-origin' }, body: '<script>location.replace(' + JSON.stringify(callback.href) + ')</script>' });
		}
		return route.abort();
	});
	async function open() {
		const page = await context.newPage();
		await page.goto(origin + '/tests/fixtures/broker-browser.html?broker=' + encodeURIComponent(brokerOrigin));
		await page.waitForFunction(() => window.ready);
		return page;
	}
	async function begin(page: Awaited<ReturnType<typeof open>>, remember: boolean) {
		const waiting = page.waitForEvent('popup');
		await page.click(remember ? '#remember' : '#session');
		const popup = await waiting;
		await page.waitForFunction(() => !!window.flow);
		return popup;
	}
	const page = await open();
	const other = await open();
	const popup = await begin(page, false);
	await popup.waitForURL(brokerOrigin + '/api/v1/hf/oauth/callback');
	expect(await popup.evaluate(() => window.opener === null)).toBe(true);
	const pendingId = await page.evaluate(() => window.flow);
	expect((await page.evaluate(() => window.broker.pendingOAuth()))?.id).toBe(pendingId);
	expect(await other.evaluate(() => window.broker.pendingOAuth())).toBeNull();
	expect(await page.evaluate(() => JSON.stringify({ ...sessionStorage }))).not.toContain(pendingId!);
	await page.reload(); await page.waitForFunction(() => window.ready);
	const recovered = await page.evaluate(() => window.broker.pendingOAuth());
	expect(recovered?.id).toBe(pendingId);
	await page.evaluate(id => { window.flow = id; }, recovered!.id);

	await expect.poll(() => page.evaluate(async () => window.broker.claimOAuth(window.flow!))).toMatchObject({ state: 'complete', status: { user: { name: 'fixture' }, remembered: false } });
	expect(stored).toBeNull();
	expect((await other.evaluate(() => window.broker.status())).user).toBeNull();
	const storage = await page.evaluate(() => JSON.stringify({ local: { ...localStorage }, session: { ...sessionStorage } }));
	expect(storage).not.toContain(access); expect(storage).not.toContain(refresh); expect(storage).not.toContain('codeVerifier');
	await popup.close();
	await page.reload(); await page.waitForFunction(() => window.ready);
	expect((await page.evaluate(() => window.broker.status())).user?.name).toBe('fixture');

	const remembered = await begin(page, true);
	await remembered.waitForURL(brokerOrigin + '/api/v1/hf/oauth/callback');
	await expect.poll(() => page.evaluate(async () => window.broker.claimOAuth(window.flow!))).toMatchObject({ state: 'complete', status: { remembered: true } });
	expect(stored?.accessToken).toBe(access);
	expect((await other.evaluate(() => window.broker.restore())).remembered).toBe(true);
	await page.evaluate(() => window.broker.forget());
	expect(stored).toBeNull(); expect((await other.evaluate(() => window.broker.status())).user).toBeNull();
	await remembered.close();
	await page.evaluate(() => window.broker.signOut());
	let release!: () => void;
	const started = new Promise<void>(r => { exchangeStarted = r; });
	holdExchange = new Promise<void>(r => { release = r; });
	const late = await begin(page, true);
	await started;
	await page.evaluate(() => window.broker.cancelOAuth(window.flow!));
	release();
	await late.waitForURL(url => url.origin === brokerOrigin);
	expect(stored).toBeNull();
	expect((await page.evaluate(() => window.broker.status())).user).toBeNull();
	expect(exchanges).toBe(3);
	await late.close();
});
