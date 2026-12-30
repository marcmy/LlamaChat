// Exercise actual browser storage and a popup whose opener is severed by COOP.
// The fixture serves the same TypeScript OAuth class as the app and intercepts
// all non-local network requests, including the synthetic provider.
import { expect, test } from '@playwright/test';
import { createServer, type ViteDevServer } from 'vite';
import { fileURLToPath } from 'node:url';
import type {
	HfOAuthSignIn,
	HfOAuthCallbackOutcome,
	HfOAuthResult
} from '../../../../lib/huggingface/src/index.js';

declare global {
	interface Window {
		signin: HfOAuthSignIn;
		ready: boolean;
		received?: HfOAuthResult;
		outcome?: HfOAuthCallbackOutcome;
	}
}

let server: ViteDevServer;
let origin: string;
let fixture: string;

test.beforeAll(async () => {
	server = await createServer({
		configFile: false,
		root: fileURLToPath(new URL('../../../../lib/huggingface', import.meta.url)),
		server: { host: '127.0.0.1', port: 0, headers: { 'Cross-Origin-Opener-Policy': 'same-origin' } }
	});
	await server.listen();
	const address = server.httpServer?.address();
	if (!address || typeof address === 'string') throw new Error('Fixture server did not start');
	origin = `http://127.0.0.1:${address.port}`;
	fixture = origin + '/tests/fixtures/credential-browser.html';
});

test.afterAll(async () => {
	await server?.close();
});

test('session credentials survive a reload, not independent tabs; remember and opt-out are explicit', async ({
	context
}) => {
	const cors = {
		'access-control-allow-origin': origin,
		'access-control-allow-methods': 'POST,OPTIONS',
		'access-control-allow-headers': 'content-type'
	};
	let exchanges = 0;
	let holdExchange: Promise<void> | null = null;
	let exchangeStarted: (() => void) | null = null;
	await context.route('**/*', async (route) => {
		const url = new URL(route.request().url());
		if (url.origin === origin) return route.continue();
		if (url.origin !== 'https://huggingface.co') return route.abort();
		if (route.request().method() === 'OPTIONS')
			return route.fulfill({ status: 204, headers: cors });
		if (url.pathname === '/oauth/register')
			return route.fulfill({ status: 201, headers: cors, json: { client_id: 'synthetic-client' } });
		if (url.pathname === '/oauth/token') {
			exchanges++;
			if (holdExchange) {
				exchangeStarted?.();
				await holdExchange;
			}
			return route.fulfill({
				status: 200,
				headers: cors,
				json: {
					access_token: 'synthetic-access',
					refresh_token: 'synthetic-refresh',
					expires_in: 3600,
					scope: 'openid profile'
				}
			});
		}
		if (url.pathname === '/oauth/authorize') {
			const callback = new URL(url.searchParams.get('redirect_uri') ?? '');
			callback.searchParams.set('code', 'synthetic-code');
			callback.searchParams.set('state', url.searchParams.get('state') ?? '');
			return route.fulfill({
				contentType: 'text/html',
				body:
					'<meta charset=utf-8><script>location.replace(' +
					JSON.stringify(callback.href) +
					')</script>'
			});
		}
		return route.abort();
	});

	async function openPage() {
		const page = await context.newPage();
		await page.goto(fixture);
		await page.waitForFunction(() => window.ready);
		return page;
	}

	const page = await openPage();
	await page.evaluate(() => {
		sessionStorage.setItem('fixture.pat', 'synthetic-pat');
		sessionStorage.setItem('unrelated', 'safe');
	});
	const unrelated = await openPage();
	const waiting = page.waitForEvent('popup');
	await page.click('#session');
	const popup = await waiting;
	await popup.waitForFunction(() => window.outcome?.result?.ok === true);
	await page.waitForFunction(() => window.received?.ok === true);
	expect(await popup.evaluate(() => window.opener === null)).toBe(true);
	expect(
		await popup.evaluate(() => ({
			pat: sessionStorage.getItem('fixture.pat'),
			oauth: sessionStorage.getItem('fixture.oauth'),
			pending: sessionStorage.getItem('fixture.oauth.pending'),
			unrelated: sessionStorage.getItem('unrelated'),
			token: !!window.signin.accessToken
		}))
	).toEqual({ pat: null, oauth: null, pending: null, unrelated: 'safe', token: false });

	const retention = () => ({
		token: !!window.signin.accessToken,
		remembered: window.signin.remembersSignIn,
		persisted: !!localStorage.getItem('fixture.oauth.remembered'),
		pkcePersisted: (localStorage.getItem('fixture.oauth') ?? '').includes('codeVerifier'),
		session: !!sessionStorage.getItem('fixture.oauth')
	});
	const sessionOnly = {
		token: true,
		remembered: false,
		persisted: false,
		pkcePersisted: false,
		session: true
	};
	expect(await page.evaluate(retention)).toEqual(sessionOnly);
	expect((await unrelated.evaluate(retention)).token).toBe(false);
	await popup.close();
	await page.reload();
	await page.waitForFunction(() => window.ready);
	expect(await page.evaluate(retention)).toEqual(sessionOnly);
	expect((await (await openPage()).evaluate(retention)).token).toBe(false);
	await page.close();
	expect((await (await openPage()).evaluate(retention)).token).toBe(false);

	const opted = await openPage();
	const waiting2 = opted.waitForEvent('popup');
	await opted.click('#remember');
	const pop = await waiting2;
	await pop.waitForFunction(() => window.outcome?.result?.ok === true);
	expect(await opted.evaluate(retention)).toEqual({
		token: true,
		remembered: true,
		persisted: true,
		pkcePersisted: false,
		session: false
	});
	const stored = await openPage();
	expect((await stored.evaluate(retention)).token).toBe(true);
	await opted.evaluate(() => window.signin.setRemember(false));
	await stored.waitForFunction(() => !window.signin.accessToken);
	expect(await opted.evaluate(retention)).toEqual(sessionOnly);
	await opted.evaluate(() => window.signin.signOut());
	expect((await opted.evaluate(retention)).token).toBe(false);
	expect(exchanges).toBe(2);

	// The callback may finish its exchange after the initiating user cancels.
	// It must not remember tokens, even with a severed opener and opted-in flag.
	let releaseExchange!: () => void;
	let started!: () => void;
	holdExchange = new Promise<void>((resolve) => {
		releaseExchange = resolve;
	});
	const reached = new Promise<void>((resolve) => {
		started = resolve;
	});
	exchangeStarted = started;
	const waitCanceled = opted.waitForEvent('popup');
	await opted.click('#remember');
	const canceled = await waitCanceled;
	await reached;
	try {
		await opted.evaluate(() => window.signin.cancel());
	} finally {
		releaseExchange();
	}
	if (!canceled.isClosed()) {
		await canceled
			.waitForFunction(() => window.outcome?.result?.ok === false)
			.catch((error) => {
				if (!canceled.isClosed()) throw error;
			});
	}
	expect((await opted.evaluate(retention)).token).toBe(false);
	expect((await opted.evaluate(retention)).persisted).toBe(false);
	expect((await (await openPage()).evaluate(retention)).token).toBe(false);
	expect(exchanges).toBe(3);
});
