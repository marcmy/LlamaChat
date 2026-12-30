import {
	HF_OAUTH_SCOPE_SEPARATOR,
	HF_STORAGE_KEY_OAUTH,
	HF_STORAGE_KEY_SEPARATOR,
	HF_STORAGE_KEY_TOKEN
} from '@ggml-org/llama-huggingface';
import { HfAccount, HfAccountPanel } from '@ggml-org/llama-huggingface/svelte';
import { page, userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';
import { HUGGING_FACE_SCOPES } from '#lib/constants/huggingface-account.constants.ts';
import { STORAGE_APP_NAME } from '#lib/constants/index.ts';
import { huggingFace } from '#lib/stores/huggingface.svelte.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

// the sign-in itself is tested in ui/lib/huggingface; these cover what the account does around
// it, as Llama Chat sets it up

const HF_OAUTH_LOCALSTORAGE_KEY = [STORAGE_APP_NAME, HF_STORAGE_KEY_OAUTH].join(
	HF_STORAGE_KEY_SEPARATOR
);
const HF_TOKEN_LOCALSTORAGE_KEY = [STORAGE_APP_NAME, HF_STORAGE_KEY_TOKEN].join(
	HF_STORAGE_KEY_SEPARATOR
);

interface HubMock {
	/** The datasets the account lists; one of them by default. */
	datasets?: { id: string; private: boolean }[];
	/** Status a share's preupload answers with, instead of accepting the file. */
	preupload?: number;
	register?: () => Response;
	whoami?: () => Response;
}

// the Hub's lookup of one dataset: /api/datasets/<owner>/<name>
const DATASET_LOOKUP_URL = /\/api\/datasets\/[^/]+\/[^/?]+$/;

function json(body: unknown, status = 200): Response {
	return new Response(JSON.stringify(body), { status });
}

function mockHub({ datasets, preupload, register, whoami }: HubMock = {}) {
	vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
		const url = String(input instanceof Request ? input.url : input);

		if (url.endsWith('/oauth/register')) {
			return register ? register() : json({ client_id: 'client-1' }, 201);
		}

		if (url.endsWith('/oauth/token')) {
			// the Hub grants what the app asks for, which leaves out `write-repos`
			return json({
				access_token: 'hf_oauth_a',
				expires_in: 3600,
				refresh_token: 'r1',
				scope: HUGGING_FACE_SCOPES.join(HF_OAUTH_SCOPE_SEPARATOR)
			});
		}

		if (url.endsWith('/api/whoami-v2')) return whoami ? whoami() : json({ name: 'me' });

		if (url.includes('/api/datasets?')) {
			return json(datasets ?? [{ id: 'me/traces', private: false }]);
		}

		// a share to a dataset that exists: look it up, check the file, commit it
		if (DATASET_LOOKUP_URL.test(url)) return json({});

		if (url.endsWith('/preupload/main')) {
			return preupload
				? json({ error: 'Forbidden' }, preupload)
				: json({ files: [{ uploadMode: 'regular' }] });
		}

		if (url.endsWith('/commit/main')) return json({});

		throw new Error(`unexpected request: ${url}`);
	});
}

function fakePopup() {
	return {
		close: vi.fn(),
		location: { href: '' },
		sessionStorage: { removeItem: vi.fn(), setItem: vi.fn() }
	};
}

/** Signs in through a popup, up to Hugging Face sending the browser back. */
async function signInWithHuggingFace(remember = false) {
	const popup = fakePopup();

	await huggingFace.signInWithHuggingFace(popup as unknown as Window, remember);

	const authorization = new URL(popup.location.href);
	const callback = new URL(authorization.searchParams.get('redirect_uri') ?? '');

	callback.searchParams.set('code', 'code-1');
	callback.searchParams.set('state', authorization.searchParams.get('state') ?? '');

	return huggingFace.completeSignInFromLocation(callback);
}

beforeEach(() => {
	localStorage.removeItem(HF_OAUTH_LOCALSTORAGE_KEY);
	huggingFace.signOut();
	huggingFace.oauthError = null;
	// the callback clears its parameters from the address; leave the test page's own alone
	vi.spyOn(window.history, 'replaceState').mockImplementation(() => {});
});

afterEach(() => {
	huggingFace.cancelSignInWithHf();
	vi.restoreAllMocks();
	// other tests share this browser's storage: leave no sign-in behind
	huggingFace.signOut();
});

describe('the Hugging Face account of Llama Chat', () => {
	it('signs in with Hugging Face, then checks who signed in and lists their datasets', async () => {
		mockHub();

		const outcome = await signInWithHuggingFace();

		expect(outcome).toEqual({ closeWindow: true, result: { ok: true } });
		await vi.waitFor(() => expect(huggingFace.datasets).toHaveLength(1));
		expect(huggingFace.user?.name).toBe('me');
		expect(huggingFace.isSigningInWithHf).toBe(false);
	});

	it('keeps pasted tokens session-only unless explicitly remembered and removes them on opt-out', async () => {
		mockHub();
		await huggingFace.signIn('hf_synthetic');
		expect(huggingFace.remembersSignIn).toBe(false);
		expect(huggingFace.accessToken).toBe('hf_synthetic');
		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY)).toBeNull();
		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY + '.remembered')).toBeNull();
		expect(sessionStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY)).not.toBeNull();

		huggingFace.setRemember(true);
		expect(huggingFace.remembersSignIn).toBe(true);
		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY + '.remembered')).not.toBeNull();
		expect(sessionStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY)).toBeNull();
		huggingFace.setRemember(false);
		expect(huggingFace.remembersSignIn).toBe(false);
		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY + '.remembered')).toBeNull();
		expect(huggingFace.accessToken).toBe('hf_synthetic');
		huggingFace.signOut();
		expect(huggingFace.accessToken).toBeNull();
		expect(sessionStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY)).toBeNull();
	});

	it('does not resurrect a pasted token when signout overtakes validation', async () => {
		mockHub({
			whoami: () => {
				huggingFace.signOut();
				return json({ name: 'me' });
			}
		});
		await huggingFace.signIn('hf_late', true);
		expect(huggingFace.accessToken).toBeNull();
		expect(huggingFace.user).toBeNull();
		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY + '.remembered')).toBeNull();
	});

	it('legacy PAT is downgraded to the current tab; a new storage session is signed out', () => {
		const storagePrefix = 'hf-legacy-fixture';
		const key = [storagePrefix, HF_STORAGE_KEY_TOKEN].join(HF_STORAGE_KEY_SEPARATOR);
		const newAccount = () =>
			new HfAccount({
				callbackUrl: () => window.location.origin + '/',
				clientName: 'Synthetic fixture',
				defaultDatasetName: 'traces',
				scopes: HUGGING_FACE_SCOPES,
				storagePrefix
			});
		localStorage.setItem(key, 'hf_legacy_fixture');
		let account = newAccount();
		expect(account.accessToken).toBe('hf_legacy_fixture');
		expect(localStorage.getItem(key)).toBeNull();
		expect(account.remembersSignIn).toBe(false);
		account = newAccount();
		expect(account.accessToken).toBe('hf_legacy_fixture');
		sessionStorage.removeItem(key);
		account = newAccount();
		expect(account.accessToken).toBeNull();
		account.signOut();
	});

	it('restores a replaced remembered PAT while an earlier account lookup is still pending', async () => {
		const storagePrefix = 'hf-race-fixture';
		const key =
			[storagePrefix, HF_STORAGE_KEY_TOKEN].join(HF_STORAGE_KEY_SEPARATOR) + '.remembered';
		const version = 'fixture-epoch';
		const epochKey =
			[storagePrefix, HF_STORAGE_KEY_OAUTH].join(HF_STORAGE_KEY_SEPARATOR) + '.invalidation';
		localStorage.setItem(epochKey, version);
		localStorage.setItem(key, JSON.stringify({ token: 'hf_before', version, id: 'before-id' }));
		const account = new HfAccount({
			callbackUrl: () => window.location.origin + '/',
			clientName: 'Synthetic fixture',
			defaultDatasetName: 'traces',
			scopes: HUGGING_FACE_SCOPES,
			storagePrefix
		});
		let releaseOld!: (response: Response) => void;
		let whoamiRequests = 0;
		const oldLookup = new Promise<Response>((resolve) => {
			releaseOld = resolve;
		});
		vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
			const url = String(input instanceof Request ? input.url : input);
			if (url.endsWith('/api/whoami-v2')) {
				whoamiRequests++;
				return whoamiRequests === 1 ? oldLookup : json({ name: 'new-account' });
			}
			if (url.includes('/api/datasets?')) return json([]);
			throw new Error('unexpected fake provider request');
		});
		const first = account.restoreSession();
		try {
			await vi.waitFor(() => expect(whoamiRequests).toBe(1));
			localStorage.setItem(key, JSON.stringify({ token: 'hf_after', version, id: 'after-id' }));
			window.dispatchEvent(new StorageEvent('storage', { key, storageArea: localStorage }));
			await vi.waitFor(() => expect(account.user?.name).toBe('new-account'));
			expect(account.isCheckingToken).toBe(false);
			releaseOld(json({ name: 'old-account' }));
			await first;
			expect(account.user?.name).toBe('new-account');
			expect(account.isCheckingToken).toBe(false);
		} finally {
			releaseOld(json({ name: 'old-account' }));
			await first;
			account.signOut();
		}
	});

	it.each([false, true])(
		'a pending PAT sign-in does not erase a newer remembered OAuth (remember=%s)',
		async (remember) => {
			const version = localStorage.getItem(HF_OAUTH_LOCALSTORAGE_KEY + '.invalidation');
			const key = HF_OAUTH_LOCALSTORAGE_KEY + '.remembered';
			const newer = JSON.stringify({
				clientId: 'other-client',
				redirectUrl: window.location.origin + '/',
				scope: 'openid profile',
				id: 'newer-oauth',
				version,
				tokens: { accessToken: 'hf_other_oauth' }
			});
			mockHub({
				whoami: () => {
					localStorage.setItem(key, newer);
					return json({ name: 'local-pat' });
				}
			});
			await huggingFace.signIn('hf_local_pat', remember);
			expect(huggingFace.accessToken).toBe('hf_local_pat');
			expect(huggingFace.remembersSignIn).toBe(false);
			expect(localStorage.getItem(key)).toBe(newer);
		}
	);

	it.each([false, true])(
		'a pending PAT sign-in does not erase a newer remembered PAT (remember=%s)',
		async (remember) => {
			const version = localStorage.getItem(HF_OAUTH_LOCALSTORAGE_KEY + '.invalidation');
			const key = HF_TOKEN_LOCALSTORAGE_KEY + '.remembered';
			const newer = JSON.stringify({ token: 'hf_other_pat', version, id: 'newer-pat' });
			mockHub({
				whoami: () => {
					localStorage.setItem(key, newer);
					return json({ name: 'local-pat' });
				}
			});
			await huggingFace.signIn('hf_local_pat', remember);
			expect(huggingFace.accessToken).toBe('hf_local_pat');
			expect(huggingFace.remembersSignIn).toBe(false);
			expect(localStorage.getItem(key)).toBe(newer);
		}
	);

	it('a pending local OAuth sign-in does not erase a newer remembered PAT', async () => {
		const version = localStorage.getItem(HF_OAUTH_LOCALSTORAGE_KEY + '.invalidation');
		const key = HF_TOKEN_LOCALSTORAGE_KEY + '.remembered';
		const newer = JSON.stringify({ token: 'hf_other_pat', version, id: 'newer-pat' });
		vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
			const url = String(input instanceof Request ? input.url : input);
			if (url.endsWith('/oauth/register')) return json({ client_id: 'fixture' }, 201);
			if (url.endsWith('/oauth/token')) {
				localStorage.setItem(key, newer);
				return json({
					access_token: 'hf_local_oauth',
					scope: HUGGING_FACE_SCOPES.join(HF_OAUTH_SCOPE_SEPARATOR)
				});
			}
			if (url.endsWith('/api/whoami-v2')) return json({ name: 'local-oauth' });
			if (url.includes('/api/datasets?')) return json([]);
			throw new Error('unexpected fake provider request');
		});
		await signInWithHuggingFace();
		await vi.waitFor(() => expect(huggingFace.user?.name).toBe('local-oauth'));
		expect(huggingFace.accessToken).toBe('hf_local_oauth');
		expect(localStorage.getItem(key)).toBe(newer);
	});

	it.each(['PAT', 'OAuth'])(
		'a local PAT session does not treat an observed remembered OAuth as held when switching to %s',
		async (method) => {
			mockHub();
			await huggingFace.signIn('hf_first_pat');
			const version = localStorage.getItem(HF_OAUTH_LOCALSTORAGE_KEY + '.invalidation');
			const key = HF_OAUTH_LOCALSTORAGE_KEY + '.remembered';
			const unrelated = JSON.stringify({
				clientId: 'other-client',
				redirectUrl: window.location.origin + '/',
				scope: 'openid profile',
				id: 'observed-oauth',
				version,
				tokens: { accessToken: 'hf_other_oauth' }
			});
			localStorage.setItem(key, unrelated);
			window.dispatchEvent(
				new StorageEvent('storage', { key, newValue: unrelated, storageArea: localStorage })
			);
			expect(huggingFace.accessToken).toBe('hf_first_pat');
			if (method === 'PAT') await huggingFace.signIn('hf_second_pat');
			else await signInWithHuggingFace();
			expect(localStorage.getItem(key)).toBe(unrelated);
			expect(huggingFace.remembersSignIn).toBe(false);
		}
	);
	it('explicit remembered OAuth replaces the known remembered PAT', async () => {
		mockHub();
		await huggingFace.signIn('hf_old_pat', true);
		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY + '.remembered')).not.toBeNull();
		await signInWithHuggingFace(true);
		await vi.waitFor(() => expect(huggingFace.user?.name).toBe('me'));
		expect(huggingFace.remembersSignIn).toBe(true);
		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY + '.remembered')).toBeNull();
		expect(localStorage.getItem(HF_OAUTH_LOCALSTORAGE_KEY + '.remembered')).not.toBeNull();
	});

	it('switching a held remembered OAuth to a local PAT retires the known old credential', async () => {
		mockHub();
		await signInWithHuggingFace(true);
		await vi.waitFor(() => expect(huggingFace.user?.name).toBe('me'));
		expect(localStorage.getItem(HF_OAUTH_LOCALSTORAGE_KEY + '.remembered')).not.toBeNull();
		await huggingFace.signIn('hf_local_pat');
		expect(huggingFace.accessToken).toBe('hf_local_pat');
		expect(huggingFace.remembersSignIn).toBe(false);
		expect(localStorage.getItem(HF_OAUTH_LOCALSTORAGE_KEY + '.remembered')).toBeNull();
	});
	it('never returns another remembered PAT before processing its storage notification', async () => {
		mockHub();
		await huggingFace.signIn('hf_before', true);
		const key = HF_TOKEN_LOCALSTORAGE_KEY + '.remembered';
		const before = localStorage.getItem(key) ?? '';
		localStorage.setItem(
			key,
			before.startsWith('{')
				? JSON.stringify({ ...JSON.parse(before), token: 'hf_other' })
				: 'hf_other'
		);
		expect(huggingFace.accessToken).toBeNull();
		expect(await huggingFace.freshToken()).toBeNull();
		await expect(
			huggingFace.uploadTrace({
				repoId: 'me/traces',
				path: 'trace.jsonl',
				content: '{}',
				commitMessage: 'fixture',
				isPrivate: false
			})
		).rejects.toThrow('Sign in');
	});

	it('discards a remembered PAT write when invalidation changes the captured epoch', async () => {
		const key = HF_TOKEN_LOCALSTORAGE_KEY + '.remembered';
		const epochKey = HF_OAUTH_LOCALSTORAGE_KEY + '.invalidation';
		mockHub({
			whoami: () => {
				const set = Storage.prototype.setItem;
				vi.spyOn(Storage.prototype, 'setItem').mockImplementation(function (
					this: Storage,
					name,
					value
				) {
					set.call(this, name, value);
					if (this === localStorage && name === key)
						set.call(this, epochKey, 'concurrent-invalidation');
				});
				return json({ name: 'stale-account' });
			}
		});
		await huggingFace.signIn('hf_late', true);
		expect(huggingFace.accessToken).toBeNull();
		expect(huggingFace.user).toBeNull();
		expect(localStorage.getItem(key)).toBeNull();
	});

	it('ignores an outdated invalidation event after a newer sign-in', async () => {
		mockHub();
		await huggingFace.signIn('hf_current');
		window.dispatchEvent(
			new StorageEvent('storage', {
				key: HF_OAUTH_LOCALSTORAGE_KEY + '.invalidation',
				newValue: 'obsolete-epoch',
				storageArea: localStorage
			})
		);
		expect(huggingFace.accessToken).toBe('hf_current');
		expect(huggingFace.user?.name).toBe('me');
	});

	it('new OAuth action cannot be canceled by an earlier PAT validation', async () => {
		let release!: (response: Response) => void;
		const lookup = new Promise<Response>((resolve) => {
			release = resolve;
		});
		let whoami = 0;
		vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
			const url = String(input instanceof Request ? input.url : input);
			if (url.endsWith('/api/whoami-v2')) {
				whoami++;
				return whoami === 1 ? lookup : json({ name: 'oauth-account' });
			}
			if (url.endsWith('/oauth/register')) return json({ client_id: 'fixture-client' }, 201);
			if (url.endsWith('/oauth/token'))
				return json({
					access_token: 'hf_oauth',
					scope: HUGGING_FACE_SCOPES.join(HF_OAUTH_SCOPE_SEPARATOR)
				});
			if (url.includes('/api/datasets?')) return json([]);
			throw new Error('unexpected fake provider request');
		});
		const first = huggingFace.signIn('hf_old_pat', true);
		await vi.waitFor(() => expect(whoami).toBe(1));
		const popup = fakePopup();
		await huggingFace.signInWithHuggingFace(popup as unknown as Window);
		release(json({ name: 'stale-pat-account' }));
		await first;
		const auth = new URL(popup.location.href);
		const callback = new URL(auth.searchParams.get('redirect_uri') ?? '');
		callback.searchParams.set('code', 'fixture-code');
		callback.searchParams.set('state', auth.searchParams.get('state') ?? '');
		expect((await huggingFace.completeSignInFromLocation(callback))?.result?.ok).toBe(true);
		await vi.waitFor(() => expect(huggingFace.user?.name).toBe('oauth-account'));
	});
	it('keeps a pasted token in memory if session storage is unavailable', async () => {
		mockHub();
		const setItem = Storage.prototype.setItem;
		vi.spyOn(Storage.prototype, 'setItem').mockImplementation(function (this: Storage, key, value) {
			if (this === sessionStorage) throw new Error('Storage blocked');
			setItem.call(this, key, value);
		});
		await huggingFace.signIn('hf_synthetic');
		expect(huggingFace.accessToken).toBe('hf_synthetic');
		expect(sessionStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY)).toBeNull();
		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY + '.remembered')).toBeNull();
		huggingFace.signOut();
		expect(huggingFace.accessToken).toBeNull();
	});

	it('shows an unchecked remember control and passes only the explicit choice to PAT sign-in', async () => {
		const signIn = vi.spyOn(huggingFace, 'signIn').mockResolvedValue();
		await render(HfAccountPanel, { account: huggingFace });
		const remember = page.getByRole('checkbox', { name: 'Remember sign-in on this browser' });
		await expect.element(remember).toHaveAttribute('aria-checked', 'false');
		await userEvent.click(remember);
		await expect.element(remember).toHaveAttribute('aria-checked', 'true');
		await userEvent.fill(page.getByLabelText('Hugging Face access token'), 'hf_synthetic');
		await userEvent.click(page.getByRole('button', { name: 'Sign in', exact: true }));
		expect(signIn).toHaveBeenCalledWith('hf_synthetic', true);
	});
	it('says when the datasets of the signed-in account are listed, so a share can wait for them', async () => {
		mockHub();
		expect(huggingFace.hasListedDatasets).toBe(false);

		await signInWithHuggingFace();
		await vi.waitFor(() => expect(huggingFace.hasListedDatasets).toBe(true));
		expect(huggingFace.datasets).toHaveLength(1);

		huggingFace.signOut();

		expect(huggingFace.hasListedDatasets).toBe(false);
	});

	it('points back to token sign-in when Hugging Face will not register the app', async () => {
		mockHub({ register: () => json({ error: 'invalid_redirect_uri' }, 400) });

		await huggingFace.signInWithHuggingFace(fakePopup() as unknown as Window);

		expect(huggingFace.isSigningInWithHf).toBe(false);
		expect(huggingFace.oauthError).toContain('does not allow signing in from');
		expect(huggingFace.oauthError).toContain('Sign in with an access token instead.');
	});

	it('signs in with a pasted token and refuses one the Hub rejects', async () => {
		mockHub({ whoami: () => json({ error: 'Invalid credentials' }, 401) });
		await expect(huggingFace.signIn('hf_bad')).rejects.toThrow('did not accept this token');
		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY)).toBeNull();

		vi.restoreAllMocks();
		mockHub();
		await huggingFace.signIn(' hf_good ');

		expect(huggingFace.user?.name).toBe('me');
		expect(huggingFace.accessToken).toBe('hf_good');
		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY)).toBeNull();
	});

	it('keeps a remembered token when the Hub cannot be reached, forgets one it rejects', async () => {
		mockHub();
		await huggingFace.signIn('hf_good', true);
		huggingFace.user = null;

		vi.restoreAllMocks();
		mockHub({ whoami: () => json({ error: 'Down' }, 503) });
		await huggingFace.restoreSession();

		expect(
			JSON.parse(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY + '.remembered') ?? '{}').token
		).toBe('hf_good');

		vi.restoreAllMocks();
		mockHub({ whoami: () => json({ error: 'Invalid credentials' }, 401) });
		await huggingFace.restoreSession();

		expect(localStorage.getItem(HF_TOKEN_LOCALSTORAGE_KEY + '.remembered')).toBeNull();
	});

	it('forgets the account and its last dataset on sign-out', async () => {
		mockHub();
		await signInWithHuggingFace();
		await vi.waitFor(() => expect(huggingFace.user?.name).toBe('me'));
		huggingFace.lastDataset = 'me/traces';
		huggingFace.signOut();

		expect(huggingFace.user).toBeNull();
		expect(huggingFace.suggestedDataset).toBe('');
		expect(
			JSON.parse(localStorage.getItem(HF_OAUTH_LOCALSTORAGE_KEY) ?? '{}').tokens
		).toBeUndefined();
	});

	describe('the datasets a share can go to', () => {
		const TRACE = { commitMessage: 'Add trace', content: '{}', isPrivate: false, path: 't.jsonl' };

		// the account remembers what each account shared to, so every test signs in as another one
		let owner = '';
		let datasets: { id: string; private: boolean }[] = [];
		let accountNumber = 0;

		const writableIds = () => huggingFace.writableDatasets.map((dataset) => dataset.id);
		const whoamiAs = (role?: string) => () =>
			json({ auth: role ? { accessToken: { role } } : undefined, name: owner });

		beforeEach(() => {
			owner = `account-${accountNumber++}`;
			datasets = [
				{ id: `${owner}/notes`, private: true },
				{ id: `${owner}/traces`, private: false },
				{ id: `${owner}/images`, private: false }
			];
		});

		it('offers every one to a sign-in with Hugging Face, and starts on none it has not shared to', async () => {
			mockHub({ datasets, whoami: whoamiAs() });
			await signInWithHuggingFace();
			await vi.waitFor(() => expect(huggingFace.datasets).toHaveLength(3));

			expect(huggingFace.writableDatasets).toHaveLength(3);
			expect(huggingFace.defaultDataset).toBeNull();
		});

		it('offers the ones it shared to first, the last one leading, and remembers them', async () => {
			mockHub({ datasets, whoami: whoamiAs() });
			await signInWithHuggingFace();
			await vi.waitFor(() => expect(huggingFace.datasets).toHaveLength(3));

			await huggingFace.uploadTrace({ ...TRACE, repoId: `${owner}/images` });
			await huggingFace.uploadTrace({ ...TRACE, repoId: `${owner}/notes` });

			expect(writableIds()).toEqual([`${owner}/notes`, `${owner}/images`, `${owner}/traces`]);
			expect(huggingFace.defaultDataset).toBe(`${owner}/notes`);

			// the same account signing in again still has them first
			huggingFace.signOut();
			await signInWithHuggingFace();
			await vi.waitFor(() => expect(huggingFace.datasets).toHaveLength(3));

			expect(writableIds().slice(0, 2).sort()).toEqual([`${owner}/images`, `${owner}/notes`]);
		});

		it('stops offering one the Hub turns down', async () => {
			mockHub({ datasets, whoami: whoamiAs() });
			await signInWithHuggingFace();
			await vi.waitFor(() => expect(huggingFace.datasets).toHaveLength(3));
			await huggingFace.uploadTrace({ ...TRACE, repoId: `${owner}/images` });

			vi.restoreAllMocks();
			mockHub({ datasets, preupload: 403, whoami: whoamiAs() });

			await expect(
				huggingFace.uploadTrace({ ...TRACE, repoId: `${owner}/images` })
			).rejects.toThrow(`cannot add traces to ${owner}/images`);
			expect(writableIds()).not.toContain(`${owner}/images`);
			expect(writableIds()).toHaveLength(2);
		});

		it('offers every one to a pasted token, and none to a token that only reads', async () => {
			mockHub({ datasets, whoami: whoamiAs('write') });
			await huggingFace.signIn('hf_good');
			await vi.waitFor(() => expect(huggingFace.datasets).toHaveLength(3));

			expect(huggingFace.writableDatasets).toHaveLength(3);

			huggingFace.signOut();
			vi.restoreAllMocks();
			mockHub({ datasets, whoami: whoamiAs('read') });
			await huggingFace.signIn('hf_read');
			await vi.waitFor(() => expect(huggingFace.datasets).toHaveLength(3));

			expect(huggingFace.isReadOnly).toBe(true);
			expect(huggingFace.writableDatasets).toEqual([]);
		});

		it('starts a new name with the usual dataset, unless it exists', async () => {
			mockHub({ datasets, whoami: whoamiAs('write') });
			await huggingFace.signIn('hf_good');
			await vi.waitFor(() => expect(huggingFace.datasets).toHaveLength(3));

			expect(huggingFace.newDatasetStart).toBe(`${owner}/llama-chat-traces`);

			huggingFace.datasets = [
				...huggingFace.datasets,
				{ id: `${owner}/llama-chat-traces`, isPrivate: false }
			];

			expect(huggingFace.newDatasetStart).toBe(`${owner}/`);
		});
	});
});
