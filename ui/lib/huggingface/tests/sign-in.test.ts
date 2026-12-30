import { HfOAuthSignIn, type HfOAuthResult } from '../src/index.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const APP_URL = 'http://localhost:8080/';
const STORAGE_KEY = 'test.hfOAuth';
const SCOPE = 'openid profile contribute-repos';

let requests: { body?: string; url: string }[];
let instances: HfOAuthSignIn[];
let results: HfOAuthResult[];
let storage: Map<string, string>;
let session: Map<string, string>;
let tokenResponse: () => Response;
let registerResponse: () => Response;

function json(body: unknown, status = 200): Response {
	return new Response(JSON.stringify(body), { status });
}

function createSignIn(logoUrl?: string): HfOAuthSignIn {
	const instance = new HfOAuthSignIn({
		callbackUrl: () => APP_URL,
		clientName: 'Test app',
		logoUrl,
		onResult: (result) => results.push(result),
		requiredScope: 'contribute-repos',
		scopes: SCOPE.split(' '),
		storageKey: STORAGE_KEY
	});
	instances.push(instance);
	return instance;
}

function fakePopup() {
	return { close: vi.fn(), location: { href: '' }, sessionStorage: storageApi(new Map()) };
}

function storageApi(map: Map<string, string>) {
	return {
		getItem: (key: string) => map.get(key) ?? null,
		setItem: (key: string, value: string) => void map.set(key, value),
		removeItem: (key: string) => void map.delete(key)
	};
}

function stored() {
	return JSON.parse(
		session.get(STORAGE_KEY) ??
			storage.get(STORAGE_KEY + '.remembered') ??
			storage.get(STORAGE_KEY) ??
			'{}'
	);
}

/** Starts a sign-in in a popup and returns the address Hugging Face would send it back to. */
async function start(signIn: HfOAuthSignIn, popup = fakePopup(), remember = false): Promise<URL> {
	await signIn.start(popup as unknown as Window, remember);

	const callback = new URL(signIn.redirectUrl);

	callback.searchParams.set('code', 'code-1');
	callback.searchParams.set('state', new URL(popup.location.href).searchParams.get('state') ?? '');

	return callback;
}

beforeEach(() => {
	requests = [];
	instances = [];
	results = [];
	storage = new Map();
	session = new Map();
	registerResponse = () => json({ client_id: 'client-1' }, 201);
	tokenResponse = () =>
		json({
			access_token: 'hf_oauth_a',
			expires_in: 3600,
			refresh_token: 'r1',
			scope: SCOPE
		});

	vi.stubGlobal('localStorage', storageApi(storage));
	vi.stubGlobal('sessionStorage', storageApi(session));
	vi.stubGlobal('window', {
		history: { replaceState: vi.fn(), state: null },
		location: { assign: vi.fn(), href: APP_URL, replace: vi.fn() }
	});
	vi.stubGlobal(
		'fetch',
		vi.fn(async (url: string, init?: RequestInit) => {
			requests.push({ body: init?.body as string | undefined, url });

			return url.endsWith('/oauth/register') ? registerResponse() : tokenResponse();
		})
	);
});

afterEach(() => {
	for (const instance of instances) instance.cancel();
	vi.unstubAllGlobals();
});

describe('HfOAuthSignIn', () => {
	it('does not retain default tokens or PKCE in localStorage, but reloads in the same tab', async () => {
		const signIn = createSignIn();
		const callback = await start(signIn);
		expect([...storage.values()].join(' ')).not.toContain('codeVerifier');
		await signIn.complete(callback);
		expect([...storage.values()].join(' ')).not.toContain('hf_oauth_a');
		expect([...storage.values()].join(' ')).not.toContain('refreshToken');
		expect(createSignIn().accessToken).toBe('hf_oauth_a');
		session.clear();
		expect(createSignIn().accessToken).toBeNull();
	});

	it('downgrades legacy persisted tokens into the current tab only', () => {
		storage.set(
			STORAGE_KEY,
			JSON.stringify({
				clientId: 'client-1',
				redirectUrl: APP_URL,
				scope: SCOPE,
				tokens: { accessToken: 'legacy-access', refreshToken: 'legacy-refresh' }
			})
		);
		expect(createSignIn().accessToken).toBe('legacy-access');
		expect([...storage.values()].join(' ')).not.toContain('legacy-access');
		expect([...storage.values()].join(' ')).not.toContain('legacy-refresh');
		session.clear();
		expect(createSignIn().accessToken).toBeNull();
	});

	it('remembers credentials only when selected and downgrades on opt-out', async () => {
		const signIn = createSignIn();
		await signIn.complete(await start(signIn, fakePopup(), true));
		expect(signIn.remembersSignIn).toBe(true);
		expect(storage.has(STORAGE_KEY + '.remembered')).toBe(true);
		session.clear();
		const newTab = createSignIn();
		expect(newTab.accessToken).toBe('hf_oauth_a');
		newTab.setRemember(false);
		expect(newTab.remembersSignIn).toBe(false);
		expect(storage.has(STORAGE_KEY + '.remembered')).toBe(false);
		expect(createSignIn().accessToken).toBe('hf_oauth_a');
		newTab.signOut();
		expect(createSignIn().accessToken).toBeNull();
	});

	it.each([false, true])(
		'newer remembered OAuth survives a pending local sign-in (remember=%s)',
		async (remember) => {
			const signIn = createSignIn();
			const callback = await start(signIn, fakePopup(), remember);
			const key = STORAGE_KEY + '.remembered';
			const newer = JSON.stringify({
				clientId: 'other-client',
				redirectUrl: APP_URL,
				scope: SCOPE,
				id: 'newer-identity',
				version: signIn.version,
				tokens: { accessToken: 'hf_other' }
			});
			tokenResponse = () => {
				storage.set(key, newer);
				return json({ access_token: 'hf_local', scope: SCOPE });
			};
			expect((await signIn.complete(callback))?.result?.ok).toBe(true);
			expect(signIn.accessToken).toBe('hf_local');
			expect(signIn.remembersSignIn).toBe(false);
			expect(storage.get(key)).toBe(newer);
		}
	);

	it('never adopts a different remembered sign-in before its storage notification', async () => {
		const signIn = createSignIn();
		await signIn.complete(await start(signIn, fakePopup(), true));
		const remembered = stored();
		storage.set(
			STORAGE_KEY + '.remembered',
			JSON.stringify({
				...remembered,
				id: 'another-sign-in',
				tokens: { accessToken: 'hf_other' }
			})
		);
		expect(signIn.accessToken).toBeNull();
		expect(await signIn.freshToken()).toBeNull();
	});

	it('does not stamp a previously authorized response with a newer invalidation epoch', async () => {
		const signIn = createSignIn();
		const callback = await start(signIn, fakePopup(), true);
		const epochKey = STORAGE_KEY + '.invalidation';
		tokenResponse = () => {
			let changed = false;
			vi.stubGlobal('localStorage', {
				...storageApi(storage),
				getItem(key: string) {
					const value = storage.get(key) ?? null;
					if (key === epochKey && !changed) {
						changed = true;
						storage.set(epochKey, 'other-tab-invalidated');
					}
					return value;
				}
			});
			return json({ access_token: 'hf_late', refresh_token: 'r1', scope: SCOPE });
		};
		await signIn.complete(callback);
		expect(createSignIn().accessToken).toBeNull();
		expect(storage.has(STORAGE_KEY + '.remembered')).toBe(false);
	});

	it('a receiver with an invalid callback can deliberately start a fresh sign-in', async () => {
		const signIn = createSignIn();
		const popup = fakePopup();
		const callback = await start(signIn, popup);
		signIn.cancel();
		vi.stubGlobal('sessionStorage', popup.sessionStorage);
		const receiver = createSignIn();
		callback.searchParams.set('state', 'wrong-state');
		expect((await receiver.complete(callback))?.result).toBeNull();
		expect(receiver.accessToken).toBeNull();
		// The popup's current page can now initiate its own fresh sign-in.
		const next = await start(receiver);
		expect((await receiver.complete(next))?.result?.ok).toBe(true);
		expect(receiver.accessToken).toBe('hf_oauth_a');
	});

	it('falls back to session-only if the invalidation marker cannot be written', async () => {
		vi.stubGlobal('localStorage', {
			...storageApi(storage),
			setItem(key: string, value: string) {
				if (key === STORAGE_KEY + '.invalidation') throw new Error('quota');
				storage.set(key, value);
			}
		});
		const signIn = createSignIn();
		await signIn.complete(await start(signIn, fakePopup(), true));
		expect(signIn.accessToken).toBe('hf_oauth_a');
		expect(signIn.remembersSignIn).toBe(false);
		expect(storage.has(STORAGE_KEY + '.remembered')).toBe(false);
	});

	it('ignores a callback after the active flow is canceled', async () => {
		const signIn = createSignIn();
		const callback = await start(signIn, fakePopup(), true);
		signIn.cancel();
		expect((await signIn.complete(callback))?.result).toBeNull();
		expect(requests.filter((request) => request.url.endsWith('/oauth/token'))).toHaveLength(0);
		expect(storage.has(STORAGE_KEY + '.remembered')).toBe(false);
	});

	it('cannot revive remembered credentials when signout overtakes a refresh', async () => {
		tokenResponse = () =>
			json({ access_token: 'hf_oauth_a', expires_in: 0, refresh_token: 'r1', scope: SCOPE });
		const signIn = createSignIn();
		await signIn.complete(await start(signIn, fakePopup(), true));
		tokenResponse = () => {
			signIn.signOut();
			return json({ access_token: 'hf_late', expires_in: 3600 });
		};
		expect(await signIn.freshToken()).toBeNull();
		expect(signIn.accessToken).toBeNull();
		expect(storage.has(STORAGE_KEY + '.remembered')).toBe(false);
	});

	it('cannot revive a saved session after invalidation in another tab', async () => {
		const signIn = createSignIn();
		await signIn.complete(await start(signIn));
		const closedSession = new Map(session);
		signIn.signOut();
		session = closedSession;
		vi.stubGlobal('sessionStorage', storageApi(session));
		expect(createSignIn().accessToken).toBeNull();
	});

	it('does not navigate when session storage cannot retain the PKCE flow', async () => {
		vi.stubGlobal('sessionStorage', {
			getItem: () => null,
			setItem: () => {
				throw new Error('blocked');
			},
			removeItem: () => {
				throw new Error('blocked');
			}
		});
		const signIn = createSignIn();
		await expect(signIn.start(null)).rejects.toThrow('session storage');
		expect(window.location.assign).not.toHaveBeenCalled();
		expect([...storage.values()].join(' ')).not.toContain('codeVerifier');
	});

	it('signs in through a popup', async () => {
		const signIn = createSignIn();
		const popup = fakePopup();
		const callback = await start(signIn, popup);
		const authorization = new URL(popup.location.href);

		expect(authorization.origin + authorization.pathname).toBe(
			'https://huggingface.co/oauth/authorize'
		);
		expect(authorization.searchParams.get('redirect_uri')).toBe(`${APP_URL}?hf_oauth=1`);

		expect(await signIn.complete(callback)).toEqual({
			closeWindow: true,
			result: { ok: true }
		});
		expect(results).toEqual([{ ok: true }]);
		expect(signIn.accessToken).toBe('hf_oauth_a');
		expect(await signIn.freshToken()).toBe('hf_oauth_a');

		const exchange = new URLSearchParams(requests.at(-1)?.body);

		expect(exchange.get('code')).toBe('code-1');
		expect(exchange.get('code_verifier')).toMatch(/^[\w-]{43}$/);
	});

	it('sends this tab to the authorization page without a popup, then back', async () => {
		const signIn = createSignIn();

		window.location.href = `${APP_URL}#/chat/1`;
		await signIn.start(null);

		const authorization = new URL(vi.mocked(window.location.assign).mock.calls[0][0] as string);
		const callback = new URL(signIn.redirectUrl);

		callback.searchParams.set('code', 'code-1');
		callback.searchParams.set('state', authorization.searchParams.get('state') ?? '');

		expect(await signIn.complete(callback)).toEqual({
			closeWindow: false,
			result: { ok: true }
		});
		expect(window.location.replace).toHaveBeenCalledWith(`${APP_URL}#/chat/1`);
	});

	it('ignores page loads that are not a callback, and callbacks it did not start', async () => {
		const signIn = createSignIn();
		const callback = await start(signIn);

		callback.searchParams.set('state', 'forged');

		expect(await signIn.complete(new URL(APP_URL))).toBeNull();
		expect(await signIn.complete(callback)).toEqual({
			closeWindow: false,
			result: null
		});
		expect(requests.some((request) => request.url.endsWith('/oauth/token'))).toBe(false);
	});

	it('reuses the registered client on the next sign-in', async () => {
		const signIn = createSignIn();

		await signIn.complete(await start(signIn));
		signIn.signOut();
		await start(signIn);

		expect(requests.filter((request) => request.url.endsWith('/oauth/register'))).toHaveLength(1);
		expect(stored().tokens).toBeUndefined();
	});

	it('registers again when the app gets a logo', async () => {
		await start(createSignIn());
		await start(createSignIn('https://example.com/logo.svg'));

		const registrations = requests.filter((request) => request.url.endsWith('/oauth/register'));

		expect(registrations).toHaveLength(2);
		expect(JSON.parse(registrations[1].body ?? '{}').logo_uri).toBe('https://example.com/logo.svg');
	});

	it('says so on a page that is not secure, and registers nothing', async () => {
		vi.stubGlobal('crypto', { getRandomValues: crypto.getRandomValues.bind(crypto) });

		const popup = fakePopup();

		await expect(createSignIn().start(popup as unknown as Window)).rejects.toThrow('secure page');
		expect(popup.close).toHaveBeenCalled();
		expect(requests).toEqual([]);
	});

	it('closes the popup when Hugging Face will not register the app', async () => {
		registerResponse = () => json({ error: 'invalid_redirect_uri' }, 400);

		const popup = fakePopup();

		await expect(createSignIn().start(popup as unknown as Window)).rejects.toThrow(
			'does not allow signing in from'
		);
		expect(popup.close).toHaveBeenCalled();
	});

	it('refuses tokens without the scope the app needs', async () => {
		tokenResponse = () => json({ access_token: 'hf_oauth_a', scope: 'openid profile' });

		const signIn = createSignIn();
		const outcome = await signIn.complete(await start(signIn));

		expect(outcome?.result?.ok).toBe(false);
		expect(signIn.accessToken).toBeNull();
	});

	it('says when the user turned the sign-in down', async () => {
		const signIn = createSignIn();
		const callback = await start(signIn);

		callback.searchParams.delete('code');
		callback.searchParams.set('error', 'access_denied');

		expect((await signIn.complete(callback))?.result).toEqual({
			error: 'The sign-in was cancelled.',
			ok: false
		});
	});

	it('renews an expired token with its refresh token', async () => {
		tokenResponse = () =>
			json({
				access_token: 'hf_oauth_a',
				expires_in: 0,
				refresh_token: 'r1',
				scope: SCOPE
			});

		const signIn = createSignIn();

		await signIn.complete(await start(signIn));
		tokenResponse = () => json({ access_token: 'hf_oauth_b', expires_in: 3600 });

		expect(await signIn.freshToken()).toBe('hf_oauth_b');
		expect(new URLSearchParams(requests.at(-1)?.body).get('grant_type')).toBe('refresh_token');
		expect(stored().tokens).toMatchObject({
			accessToken: 'hf_oauth_b',
			refreshToken: 'r1'
		});
	});

	it('takes the token another tab renewed when its own refresh is refused', async () => {
		tokenResponse = () =>
			json({
				access_token: 'hf_oauth_a',
				expires_in: 0,
				refresh_token: 'r1',
				scope: SCOPE
			});

		const signIn = createSignIn();

		await signIn.complete(await start(signIn, fakePopup(), true));
		tokenResponse = () => {
			const record = stored();

			storage.set(
				STORAGE_KEY + '.remembered',
				JSON.stringify({
					...record,
					tokens: { accessToken: 'hf_oauth_c', refreshToken: 'r2' }
				})
			);

			return json({ error: 'invalid_grant' }, 400);
		};

		expect(await signIn.freshToken()).toBe('hf_oauth_c');
	});

	it('forgets a sign-in whose refresh token Hugging Face turned down for good', async () => {
		tokenResponse = () =>
			json({ access_token: 'hf_oauth_a', expires_in: 0, refresh_token: 'r1', scope: SCOPE });

		const signIn = createSignIn();

		await signIn.complete(await start(signIn));
		tokenResponse = () => json({ error: 'invalid_grant' }, 400);

		expect(await signIn.freshToken()).toBeNull();
		expect(stored().tokens).toBeUndefined();
		// the registered client stays for the next sign-in
		expect(stored().clientId).toBe('client-1');
	});

	it('keeps a sign-in it could not renew because Hugging Face failed', async () => {
		tokenResponse = () =>
			json({ access_token: 'hf_oauth_a', expires_in: 0, refresh_token: 'r1', scope: SCOPE });

		const signIn = createSignIn();

		await signIn.complete(await start(signIn));
		tokenResponse = () => json({ error: 'unavailable' }, 503);

		await expect(signIn.freshToken()).rejects.toThrow('Renewing the sign-in failed');
		expect(stored().tokens).toMatchObject({ accessToken: 'hf_oauth_a', refreshToken: 'r1' });
	});
});
