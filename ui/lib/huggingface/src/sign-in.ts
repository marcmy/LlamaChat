/**
 * A sign-in with Hugging Face, start to finish, in the browser.
 *
 * start() sends a popup (or, without one, this tab) to the authorization page. Hugging Face
 * sends the browser back to the app with a code, and complete(), called on that page load,
 * trades it for tokens. The popup may not be able to reach the tab that opened it (an app
 * served with COOP same-origin), so the result goes to the initiating tab over a BroadcastChannel.
 * Public client registration is reusable. Credentials and PKCE state stay in the tab's
 * sessionStorage unless the user expressly remembers credentials. A popup returns its result
 * over a channel named by the one-time OAuth state, even if COOP severs its opener.
 */

import {
	authorizationUrl,
	createCodeChallenge,
	createRandomString,
	exchangeCode,
	hasScope,
	refreshTokens,
	registerClient
} from './client.js';
import {
	HF_OAUTH_CALLBACK_PARAM,
	HF_OAUTH_CALLBACK_VALUE,
	HF_OAUTH_EXPIRY_MARGIN_MS,
	HF_OAUTH_PENDING_TTL_MS,
	HF_OAUTH_SCOPE_SEPARATOR
} from './constants.js';
import { HfOAuthErrorCode, HfOAuthFlowMode, HfOAuthParam } from './enums.js';
import { HfTokenRejectedError } from './errors.js';
import { HF_MESSAGE, scopesGrantedMessage } from './messages.js';
import {
	parseJson,
	readJsonStorage,
	readSession,
	readStorage,
	rememberedKey,
	rememberedIdentity,
	removeRemembered,
	sameIdentity,
	type RememberedIdentity,
	writeJsonStorage,
	writeSession,
	writeStorage
} from './storage.js';
import type {
	HfOAuthCallbackOutcome,
	HfOAuthRecord,
	HfOAuthPendingFlow,
	HfOAuthTokens,
	HfOAuthResult,
	HfOAuthSignInOptions
} from './types.js';
import { errorMessage } from './util.js';

/** The callback's own query parameters, cleared from the address once read. */
const CALLBACK_PARAMS = [
	HF_OAUTH_CALLBACK_PARAM,
	HfOAuthParam.CODE,
	HfOAuthParam.STATE,
	HfOAuthParam.ERROR,
	HfOAuthParam.ERROR_DESCRIPTION
];

type Client = Omit<HfOAuthRecord, 'tokens' | 'pending'>;
type Credential = Client & { tokens: HfOAuthTokens; id: string; version?: string | null };
type Flow = HfOAuthPendingFlow & {
	client: Client;
	remember: boolean;
	receiver: boolean;
	version: string | null;
	rememberedBefore: RememberedIdentity | null;
	pastedBefore: RememberedIdentity | null;
};

function clientOf(record: HfOAuthRecord): Client {
	const { clientId, redirectUrl, scope, logoUrl } = record;
	return { clientId, redirectUrl, scope, logoUrl };
}

function credentialOf(value: unknown): Credential | null {
	const record = value as Credential | null;
	return record?.tokens?.accessToken && record.clientId ? record : null;
}

const HANDOFF_TIMEOUT_MS = 5000;
type Handoff = { result: HfOAuthResult; credential?: Credential; state: string };
type Ack = { accepted: true; state: string; result: HfOAuthResult };

export class HfOAuthSignIn {
	#channel: BroadcastChannel | null = null;
	#options: HfOAuthSignInOptions;
	#session: Credential | null;
	#flow: Flow | null;
	#revision = 0;
	#popup: Window | null = null;
	#isCallbackReceiver: boolean;
	#rememberedId: string | null = null;
	#invalidationChannel: BroadcastChannel | null = null;

	constructor(options: HfOAuthSignInOptions) {
		this.#options = options;
		// Allocate the nonsecret epoch before retaining credentials, so a blocked store
		// cannot create a remembered credential without an invalidation marker.
		if (typeof window !== 'undefined' && this.version === null) {
			writeStorage(this.invalidationKey, createRandomString());
		}
		this.#rememberedId = this.#storedRemembered()?.id ?? null;
		this.#session = credentialOf(parseJson(readSession(options.storageKey)));
		if (this.#session && this.#session.version !== this.version) this.#clearSession();
		this.#flow = parseJson(readSession(this.#pendingKey)) as Flow | null;
		this.#isCallbackReceiver = !!this.#flow?.receiver;
		// Older builds saved credentials and PKCE together with the public client. Downgrade
		// the credentials into this tab, not into a newly remembered record; discard old PKCE.
		const legacy = readJsonStorage(options.storageKey) as HfOAuthRecord | null;
		if (legacy && (legacy.tokens || legacy.pending)) {
			if (
				legacy.clientId &&
				!this.#session &&
				legacy.tokens?.accessToken &&
				!this.#flow?.receiver
			) {
				this.#session = {
					...clientOf(legacy),
					tokens: legacy.tokens,
					id: createRandomString(),
					version: this.version
				};
				writeSession(options.storageKey, JSON.stringify(this.#session));
			}
			this.#sanitizeRegistration();
		}
		if (this.#flow && !this.#validFlow(this.#flow)) this.cancel();
		if (this.#flow && !this.#flow.receiver && this.#flow.mode === HfOAuthFlowMode.POPUP) {
			this.#listen(this.#flow);
		}
		if (typeof window !== 'undefined' && window.addEventListener) {
			window.addEventListener('storage', (event) => {
				if (event.key === this.invalidationKey) {
					// Storage events are delivered asynchronously; a delayed event must
					// not invalidate credentials established under a newer epoch.
					if (event.newValue === this.version) this.#remoteInvalidation();
				} else if (
					event.key === rememberedKey(options.storageKey) &&
					!this.#session &&
					!this.#flow
				) {
					this.#rememberedId = this.#storedRemembered()?.id ?? null;
					this.#options.onRememberedChange?.(this.#read() !== null);
				}
			});
			if (typeof BroadcastChannel !== 'undefined') {
				this.#invalidationChannel = new BroadcastChannel(this.invalidationKey);
				this.#invalidationChannel.onmessage = () => this.#remoteInvalidation(true);
			}
		}
	}

	#remoteInvalidation(force = false): void {
		if (!force && (this.#read() || this.#flow?.version === this.version)) return;
		this.#clearSession();
		this.#rememberedId = null;
		this.cancel();
		this.#options.onInvalidated?.(force);
	}

	get #pendingKey(): string {
		return `${this.#options.storageKey}.pending`;
	}

	get invalidationKey(): string {
		return `${this.#options.storageKey}.invalidation`;
	}

	get isCallbackReceiver(): boolean {
		return this.#isCallbackReceiver;
	}

	get version(): string | null {
		return readStorage(this.invalidationKey);
	}

	/** Notify other tabs without putting any credential on the channel or in the marker. */
	invalidate(): string | null {
		this.#revision++;
		const previous = this.version;
		const next = createRandomString();
		if (!writeStorage(this.invalidationKey, next)) {
			this.#invalidationChannel?.postMessage({ invalidated: true });
			return previous;
		}
		// Return our chosen epoch, never whatever another tab may have written later.
		return next;
	}

	get remembersSignIn(): boolean {
		return this.#session?.version !== this.version && this.#read() !== null;
	}

	get heldRememberedIdentity(): RememberedIdentity | null {
		const record = this.remembersSignIn ? this.#read() : null;
		return record ? { id: record.id, version: record.version ?? null } : null;
	}

	setRemember(remember: boolean): void {
		const record = this.#read();
		if (!record || remember === this.remembersSignIn) return;
		const rememberedBefore = rememberedIdentity(this.#options.storageKey);
		const pastedBefore = rememberedIdentity(this.#options.pastedTokenKey);
		const version = remember ? this.version : this.invalidate();
		if (remember) this.#revision++;
		this.#sanitizeRegistration();
		this.#write(record, remember, version, rememberedBefore, pastedBefore);
	}

	#validFlow(flow: Flow): boolean {
		return flow.version === this.version && Date.now() - flow.startedAt <= HF_OAUTH_PENDING_TTL_MS;
	}

	cancel(): void {
		this.#revision++;
		this.#clearFlow();
		try {
			this.#popup?.close();
		} catch {
			/* COOP can sever the popup. */
		}
		this.#popup = null;
	}

	#clearFlow(): void {
		this.#flow = null;
		writeSession(this.#pendingKey, null);
		this.#channel?.close();
		this.#channel = null;
	}

	#saveFlow(flow: Flow): void {
		if (!writeSession(this.#pendingKey, JSON.stringify(flow))) {
			throw new Error('Signing in needs browser session storage. Use an access token instead.');
		}
		this.#flow = flow;
	}

	#listen(flow: Flow): void {
		if (typeof BroadcastChannel === 'undefined') return;
		this.#channel?.close();
		const channel = new BroadcastChannel(`${this.#options.storageKey}.${flow.state}`);
		this.#channel = channel;
		channel.onmessage = ({ data }: MessageEvent<Handoff>) => {
			if (
				data?.state !== flow.state ||
				!data.result ||
				this.#flow !== flow ||
				!this.#validFlow(flow)
			)
				return;
			let result = data.result;
			const record = data.credential;
			if (result.ok && (!record?.tokens?.accessToken || record.clientId !== flow.client.clientId))
				return;
			if (
				result.ok &&
				record &&
				!this.#write(record, flow.remember, flow.version, flow.rememberedBefore, flow.pastedBefore)
			) {
				result = { ok: false, error: HF_MESSAGE.SIGN_IN_CANCELLED };
			}
			channel.postMessage({ accepted: true, state: flow.state, result } satisfies Ack);
			this.#clearFlow();
			this.#popup = null;
			this.#options.onResult?.(result);
		};
	}

	async #handoff(
		flow: Flow,
		result: HfOAuthResult,
		credential?: Credential
	): Promise<HfOAuthResult> {
		if (typeof BroadcastChannel === 'undefined')
			return { ok: false, error: HF_MESSAGE.SIGN_IN_CANCELLED };
		const revision = this.#revision;
		const channel = new BroadcastChannel(`${this.#options.storageKey}.${flow.state}`);
		try {
			return await new Promise<HfOAuthResult>((resolve) => {
				const timeout = setTimeout(() => {
					clearInterval(retry);
					resolve({ ok: false, error: HF_MESSAGE.SIGN_IN_CANCELLED });
				}, HANDOFF_TIMEOUT_MS);
				const send = () => {
					if (this.#revision !== revision || !this.#validFlow(flow)) {
						clearTimeout(timeout);
						clearInterval(retry);
						resolve({ ok: false, error: HF_MESSAGE.SIGN_IN_CANCELLED });
						return;
					}
					channel.postMessage({ result, credential, state: flow.state } satisfies Handoff);
				};
				const retry = setInterval(send, 250);
				channel.onmessage = ({ data }: MessageEvent<Ack>) => {
					if (!data?.accepted || data.state !== flow.state) return;
					clearTimeout(timeout);
					clearInterval(retry);
					resolve(data.result);
				};
				send();
			});
		} finally {
			channel.close();
		}
	}

	/** The stored access token, which may have expired: freshToken() renews it. */
	get accessToken(): string | null {
		return this.#read()?.tokens?.accessToken ?? null;
	}

	/** Whether the stored tokens carry a scope; a sign-in without tokens grants none. */
	grants(scope: string): boolean {
		const tokens = this.#read()?.tokens;

		return tokens ? hasScope(tokens, scope) : false;
	}

	/** The page Hugging Face sends the browser back to: the app's callback page, with a marker. */
	get redirectUrl(): string {
		const url = new URL(this.#options.callbackUrl());

		url.searchParams.set(HF_OAUTH_CALLBACK_PARAM, HF_OAUTH_CALLBACK_VALUE);

		return url.href;
	}

	/**
	 * Finishes a sign-in when this page load is Hugging Face sending the browser back.
	 * Reads and clears the callback's parameters; returns null for any other page load.
	 */
	async complete(
		location: URL = new URL(window.location.href)
	): Promise<HfOAuthCallbackOutcome | null> {
		if (!location.searchParams.has(HF_OAUTH_CALLBACK_PARAM)) return null;

		const params = new URLSearchParams(location.search);
		const cleaned = new URL(location.href);

		for (const name of CALLBACK_PARAMS) cleaned.searchParams.delete(name);

		// a reload must not run the exchange again
		window.history.replaceState(window.history.state, '', cleaned.href);

		const pending = this.#flow;
		const state = params.get(HfOAuthParam.STATE);

		if (!pending || pending.state !== state || !this.#validFlow(pending)) {
			return { closeWindow: false, result: null };
		}

		const revision = this.#revision;
		this.#clearFlow();
		const exchanged = await this.#exchange(pending.client, params, pending.codeVerifier);
		const closeWindow = pending.mode === HfOAuthFlowMode.POPUP;
		let result = exchanged.result;
		if (revision !== this.#revision || !this.#validFlow(pending)) {
			result = { ok: false, error: HF_MESSAGE.SIGN_IN_CANCELLED };
		} else if (pending.receiver) {
			// Only the active initiating tab may retain these tokens. A canceled/closed tab
			// cannot acknowledge, and the popup never stores the resulting credentials.
			result = await this.#handoff(pending, result, exchanged.credential);
		} else {
			if (
				result.ok &&
				exchanged.credential &&
				!this.#write(
					exchanged.credential,
					pending.remember,
					pending.version,
					pending.rememberedBefore,
					pending.pastedBefore
				)
			) {
				result = { ok: false, error: HF_MESSAGE.SIGN_IN_CANCELLED };
			}
			this.#options.onResult?.(result);
		}

		if (!closeWindow && pending.returnUrl !== cleaned.href) {
			window.location.replace(pending.returnUrl);
		}

		return { closeWindow, result };
	}

	/**
	 * The access token to call the Hub with, renewed when it is about to expire.
	 * @returns Null when no one is signed in or the sign-in cannot be renewed
	 * @throws When renewing fails
	 */
	async freshToken(): Promise<string | null> {
		const record = this.#read();
		const tokens = record?.tokens;

		if (!record || !tokens) return null;

		if (!tokens.expiresAt || Date.now() < tokens.expiresAt - HF_OAUTH_EXPIRY_MARGIN_MS) {
			return tokens.accessToken;
		}

		if (!tokens.refreshToken) return null;

		const revision = this.#revision;
		const version = this.version;
		const remember = this.remembersSignIn;
		const rememberedBefore = remember ? this.heldRememberedIdentity : null;
		const currentRecord = () => {
			const current = this.#read();
			return revision === this.#revision && version === this.version && current?.id === record.id
				? current
				: null;
		};
		try {
			const renewed = await refreshTokens(record.clientId, tokens.refreshToken);
			const current = currentRecord();
			if (!current) return null;
			if (
				current.tokens.accessToken !== tokens.accessToken ||
				current.tokens.refreshToken !== tokens.refreshToken
			)
				return current.tokens.accessToken;
			return this.#write(
				{ ...record, tokens: renewed },
				remember,
				version,
				rememberedBefore,
				null,
				false
			)
				? renewed.accessToken
				: null;
		} catch (error) {
			const current = currentRecord();
			if (!current) return null;
			if (
				current.tokens.accessToken !== tokens.accessToken ||
				current.tokens.refreshToken !== tokens.refreshToken
			)
				return current.tokens.accessToken;
			if (error instanceof HfTokenRejectedError) {
				this.signOut();
				return null;
			}
			throw error;
		}
	}

	/** Forgets the tokens and pending flow, not public client registration. */
	signOut(notify = true): void {
		if (notify) this.invalidate();
		this.cancel();
		this.#clearSession();
		this.#rememberedId = null;
		// A credential switch clears only this tab here. The validated replacement
		// conditionally retires the captured remembered identity, if still current.
		if (notify) writeStorage(rememberedKey(this.#options.storageKey), null);
		this.#sanitizeRegistration();
	}

	#sanitizeRegistration(): void {
		const key = this.#options.storageKey;
		const record = readJsonStorage(key) as HfOAuthRecord | null;
		if (!record || (!record.tokens && !record.pending)) return;
		// Preserve only the public client registration; do not retain invalid legacy records.
		writeStorage(key, null);
		if (record.clientId) writeJsonStorage(key, clientOf(record));
	}

	#clearSession(): void {
		this.#session = null;
		writeSession(this.#options.storageKey, null);
	}

	/**
	 * Starts a sign-in. Call it from the click that asks for it, with the popup opened in that
	 * same click (browsers block a popup opened later); without one, this tab goes to the
	 * authorization page.
	 * @throws When Hugging Face will not register the app; the popup is closed
	 */
	async start(
		popup: Window | null,
		remember = false,
		pastedHeld: RememberedIdentity | null = null,
		oauthHeld: RememberedIdentity | null = this.heldRememberedIdentity
	): Promise<void> {
		this.cancel();
		this.#isCallbackReceiver = false;
		const revision = this.#revision;
		const version = this.version;
		const rememberedBefore = remember ? rememberedIdentity(this.#options.storageKey) : oauthHeld;
		const pastedBefore = remember ? rememberedIdentity(this.#options.pastedTokenKey) : pastedHeld;
		if (popup && typeof BroadcastChannel === 'undefined') {
			popup.close();
			popup = null;
		}
		this.#popup = popup;
		const { clientName, logoUrl, scopes } = this.#options;
		const redirectUrl = this.redirectUrl;
		const scope = scopes.join(HF_OAUTH_SCOPE_SEPARATOR);
		this.#sanitizeRegistration();
		const record = readJsonStorage(this.#options.storageKey) as Client | null;
		const known =
			record?.redirectUrl === redirectUrl && record.scope === scope && record.logoUrl === logoUrl
				? record
				: null;

		try {
			const codeVerifier = createRandomString();
			const codeChallenge = await createCodeChallenge(codeVerifier);
			const clientId =
				known?.clientId ?? (await registerClient({ clientName, logoUrl, redirectUrl, scopes }));
			if (revision !== this.#revision || version !== this.version) return;
			const state = createRandomString();
			const client = { clientId, logoUrl, redirectUrl, scope };
			writeJsonStorage(this.#options.storageKey, client);
			const flow: Flow = {
				client,
				codeVerifier,
				remember,
				receiver: false,
				version,
				rememberedBefore,
				pastedBefore,
				mode: popup ? HfOAuthFlowMode.POPUP : HfOAuthFlowMode.REDIRECT,
				returnUrl: window.location.href,
				startedAt: Date.now(),
				state
			};
			this.#saveFlow(flow);
			const { href } = authorizationUrl({ clientId, codeChallenge, redirectUrl, scopes, state });
			if (popup) {
				// about:blank with an opener can initially have a clone of its session storage.
				// Do not carry any prior credential into the callback tab.
				popup.sessionStorage.removeItem(this.#options.storageKey);
				popup.sessionStorage.removeItem(this.#pendingKey);
				if (this.#options.pastedTokenKey)
					popup.sessionStorage.removeItem(this.#options.pastedTokenKey);
				popup.sessionStorage.setItem(this.#pendingKey, JSON.stringify({ ...flow, receiver: true }));
				this.#listen(flow);
				popup.location.href = href;
			} else window.location.assign(href);
		} catch (error) {
			if (revision !== this.#revision) return;
			this.cancel();
			throw error;
		}
	}

	async #exchange(
		record: Client,
		params: URLSearchParams,
		codeVerifier: string
	): Promise<{ result: HfOAuthResult; credential?: Credential }> {
		const failure = params.get(HfOAuthParam.ERROR);
		const code = params.get(HfOAuthParam.CODE);
		const { requiredScope } = this.#options;

		if (failure === HfOAuthErrorCode.ACCESS_DENIED) {
			return { result: { error: HF_MESSAGE.SIGN_IN_CANCELLED, ok: false } };
		}

		if (failure) return { result: { error: HF_MESSAGE.SIGN_IN_REFUSED, ok: false } };

		if (!code) return { result: { error: HF_MESSAGE.CODE_MISSING, ok: false } };

		try {
			const { clientId, redirectUrl } = record;
			const tokens = await exchangeCode({
				clientId,
				code,
				codeVerifier,
				redirectUrl
			});

			if (requiredScope && !hasScope(tokens, requiredScope)) {
				return {
					result: {
						error: `${HF_MESSAGE.SCOPE_NOT_GRANTED} ${scopesGrantedMessage(tokens.scope)}`,
						ok: false
					}
				};
			}

			return { result: { ok: true }, credential: { ...record, tokens, id: createRandomString() } };
		} catch (error) {
			return { result: { error: errorMessage(error), ok: false } };
		}
	}

	#storedRemembered(): Credential | null {
		const remembered = credentialOf(readJsonStorage(rememberedKey(this.#options.storageKey)));
		return remembered?.id && remembered.version !== null && remembered.version === this.version
			? remembered
			: null;
	}

	#read(): Credential | null {
		if (this.#isCallbackReceiver) return null;
		if (this.#session) return this.#session.version === this.version ? this.#session : null;
		const remembered = this.#storedRemembered();
		return remembered?.id === this.#rememberedId ? remembered : null;
	}

	#write(
		record: Credential,
		remember: boolean,
		expectedVersion: string | null,
		rememberedBefore: RememberedIdentity | null,
		pastedBefore: RememberedIdentity | null,
		switchMethod = true
	): boolean {
		if (expectedVersion !== this.version) return false;
		const ownKey = this.#options.storageKey;
		const otherKey = switchMethod ? this.#options.pastedTokenKey : undefined;
		const key = rememberedKey(ownKey);
		record = { ...record, version: expectedVersion };
		const serialized = JSON.stringify(record);
		if (
			remember &&
			expectedVersion !== null &&
			sameIdentity(rememberedIdentity(ownKey), rememberedBefore) &&
			sameIdentity(rememberedIdentity(otherKey), pastedBefore)
		) {
			writeStorage(key, serialized);
			if (expectedVersion !== this.version) {
				if (readStorage(key) === serialized) writeStorage(key, null);
				return false;
			}
			if (readStorage(key) === serialized) {
				if (sameIdentity(rememberedIdentity(otherKey), pastedBefore)) {
					removeRemembered(otherKey, pastedBefore);
					this.#rememberedId = record.id;
					this.#clearSession();
					return true;
				}
				// Another tab established a different remembered method during this
				// write. Do not erase it; fall back to this tab's session.
				if (readStorage(key) === serialized) writeStorage(key, null);
			}
		}
		if (expectedVersion !== this.version) return false;
		if (!remember) {
			removeRemembered(ownKey, rememberedBefore);
			removeRemembered(otherKey, pastedBefore);
		}
		this.#rememberedId = null;
		this.#session = record;
		writeSession(ownKey, serialized);
		if (expectedVersion !== this.version) {
			this.#clearSession();
			return false;
		}
		return true;
	}
}
