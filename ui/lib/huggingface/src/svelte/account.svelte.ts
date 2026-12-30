/**
 * HfAccount - the Hugging Face account an app is signed in with, as reactive state
 *
 * Holds who is signed in, their datasets and the dataset traces went to last. The token is
 * either one the user pasted or one "Sign in with Hugging Face" got; the components read the
 * same state either way. An app makes one HfAccount and passes it to them.
 */

import {
	HF_OAUTH_POPUP_BLANK_URL,
	HF_OAUTH_POPUP_FEATURES,
	HF_OAUTH_POPUP_NAME,
	HF_OAUTH_SCOPE_WRITE_REPOS,
	HF_REFUSED_DATASETS_MAX,
	HF_REPO_ID_SEPARATOR,
	HF_SHARED_DATASETS_MAX,
	HF_STORAGE_KEY_DATASET,
	HF_STORAGE_KEY_OAUTH,
	HF_STORAGE_KEY_REFUSED_DATASETS,
	HF_STORAGE_KEY_SEPARATOR,
	HF_STORAGE_KEY_SHARED_DATASETS,
	HF_STORAGE_KEY_TOKEN
} from '../constants.js';
import { HfTokenRole } from '../enums.js';
import { HfNotWritableError } from '../errors.js';
import { listDatasets, uploadTrace, whoAmI } from '../hub.js';
import { HF_MESSAGE } from '../messages.js';
import { HfOAuthSignIn } from '../sign-in.js';
import { createRandomString } from '../client.js';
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
} from '../storage.js';
import type {
	HfAccountOptions,
	HfDataset,
	HfOAuthCallbackOutcome,
	HfOAuthResult,
	HfTraceUpload,
	HfUser
} from '../types.js';
import { errorMessage } from '../util.js';

/** The datasets each account shared to from this browser, as stored: account name to repo IDs. */
function readDatasetsByAccount(key: string): Record<string, string[]> {
	const parsed = readJsonStorage(key);

	if (!parsed || typeof parsed !== 'object') return {};

	return Object.fromEntries(
		Object.entries(parsed).filter(
			(entry): entry is [string, string[]] =>
				Array.isArray(entry[1]) && entry[1].every((id) => typeof id === 'string')
		)
	);
}

type PastedCredential = RememberedIdentity & { token: string };

export class HfAccount {
	/** Datasets of the account a share can go to, most recently changed first. */
	datasets = $state<HfDataset[]>([]);

	/** Set once the datasets were listed for the account that is signed in, so a share can suggest one of them. */
	hasListedDatasets = $state(false);

	/** Set while the token is being checked against the Hub. */
	isCheckingToken = $state(false);

	/** Set while the account's datasets are being listed. */
	isLoadingDatasets = $state(false);

	/** Set while a sign-in with Hugging Face waits for the authorization page. */
	isSigningInWithHf = $state(false);

	/** Dataset the last share went to, `owner/name`. */
	lastDataset = $state<string | null>(null);

	/** Why the last sign-in with Hugging Face failed. */
	oauthError = $state<string | null>(null);

	/** The account the token belongs to, once checked. */
	user = $state<HfUser | null>(null);

	#datasetKey: string;
	#defaultDatasetName: string;
	#oauth: HfOAuthSignIn;
	/** The pasted access token; a sign-in with Hugging Face keeps its own. */
	#pastedToken = $state<string | null>(null);
	#rememberedPasted = $state<PastedCredential | null>(null);
	#revision = 0;
	#pastedVersion: string | null = null;
	remembersSignIn = $state(false);
	/** The datasets the Hub turned each account's sign-in down for, until it signs in anew. */
	#refused = $state<Record<string, string[]>>({});
	#refusedKey: string;
	/** The datasets each account shared to from this browser, the most recent first. */
	#shared = $state<Record<string, string[]>>({});
	#sharedKey: string;
	#shareScope: string | undefined;
	#tokenKey: string;
	#oauthKey: string;

	constructor(options: HfAccountOptions) {
		const { defaultDatasetName, shareScope, storagePrefix, ...signIn } = options;
		const key = (name: string) => [storagePrefix, name].join(HF_STORAGE_KEY_SEPARATOR);

		this.#datasetKey = key(HF_STORAGE_KEY_DATASET);
		this.#tokenKey = key(HF_STORAGE_KEY_TOKEN);
		this.#oauthKey = key(HF_STORAGE_KEY_OAUTH);
		this.#sharedKey = key(HF_STORAGE_KEY_SHARED_DATASETS);
		this.#refusedKey = key(HF_STORAGE_KEY_REFUSED_DATASETS);
		this.#defaultDatasetName = defaultDatasetName;
		this.#shareScope = shareScope;
		this.#shared = readDatasetsByAccount(this.#sharedKey);
		this.#refused = readDatasetsByAccount(this.#refusedKey);

		this.lastDataset = readStorage(this.#datasetKey);
		this.#oauth = new HfOAuthSignIn({
			...signIn,
			onResult: (result) => this.#settle(result),
			onRememberedChange: (signedIn) => {
				if (this.#hasPasted()) return;
				if (signedIn) this.#settle({ ok: true });
				else this.#invalidated();
			},
			onInvalidated: (force) => {
				if (!force && this.#activePastedToken) return;
				this.#invalidated();
			},
			pastedTokenKey: this.#tokenKey,
			storageKey: this.#oauthKey
		});
		const legacy = readStorage(this.#tokenKey);
		const saved = parseJson(readSession(this.#tokenKey)) as PastedCredential | null;
		const version = this.#oauth.version;
		this.#pastedToken = saved?.version === version ? saved.token : legacy;
		this.#pastedVersion = version;
		if (legacy !== null) {
			writeSession(
				this.#tokenKey,
				JSON.stringify({ token: this.#pastedToken, version, id: createRandomString() })
			);
			writeStorage(this.#tokenKey, null);
		}
		this.#rememberedPasted = this.#storedPasted();
		if (this.#oauth.accessToken && !this.#oauth.remembersSignIn) this.#rememberedPasted = null;
		if (this.#oauth.isCallbackReceiver) {
			this.#pastedToken = null;
			this.#rememberedPasted = null;
			writeSession(this.#tokenKey, null);
		}
		this.#updateRemember();
		if (typeof window !== 'undefined') {
			window.addEventListener('storage', (event) => {
				if (
					event.key !== rememberedKey(this.#tokenKey) ||
					this.#pastedToken ||
					this.#oauth.isCallbackReceiver ||
					(this.#oauth.accessToken && !this.#oauth.remembersSignIn)
				)
					return;
				this.#rememberedPasted = this.#storedPasted();
				this.#revision++;
				this.isCheckingToken = false;
				this.user = null;
				this.datasets = [];
				this.hasListedDatasets = false;
				this.#updateRemember();
				void this.restoreSession().then(() => this.loadDatasets());
			});
		}
	}

	/**
	 * The token held right now, not renewed: the pasted one, else the sign-in's. For where a
	 * request is built without waiting; call freshToken() first to have it current.
	 */
	get accessToken(): string | null {
		return this.#hasPasted() ? this.#activePastedToken : this.#oauth.accessToken;
	}

	#hasPasted(): boolean {
		return this.#pastedToken !== null || this.#rememberedPasted !== null;
	}

	#storedPasted(): PastedCredential | null {
		const record = parseJson(readStorage(rememberedKey(this.#tokenKey))) as PastedCredential | null;
		return record?.token &&
			record.id &&
			record.version !== null &&
			record.version === this.#oauth.version
			? record
			: null;
	}

	get #activePastedToken(): string | null {
		if (this.#pastedToken)
			return this.#pastedVersion === this.#oauth.version ? this.#pastedToken : null;
		const saved = this.#storedPasted();
		return saved?.token === this.#rememberedPasted?.token &&
			sameIdentity(saved, this.#rememberedPasted)
			? (saved?.token ?? null)
			: null;
	}

	#heldPastedIdentity(): RememberedIdentity | null {
		const remembered = this.#rememberedPasted;
		return !this.#pastedToken && this.#activePastedToken && remembered
			? { id: remembered.id, version: remembered.version }
			: null;
	}

	#updateRemember(): void {
		this.remembersSignIn = this.#hasPasted()
			? !!this.#activePastedToken && !this.#pastedToken
			: this.#oauth.remembersSignIn;
	}

	setRemember(remember: boolean): void {
		const token = this.#activePastedToken;
		if (remember === this.remembersSignIn) return;
		this.#revision++;
		if (token) {
			const pastedBefore = rememberedIdentity(this.#tokenKey);
			const oauthBefore = rememberedIdentity(this.#oauthKey);
			const version = remember ? this.#oauth.version : this.#oauth.invalidate();
			if (!this.#storePasted(token, remember, version, pastedBefore, oauthBefore))
				this.#invalidated();
		} else if (!this.#hasPasted()) {
			this.#oauth.setRemember(remember);
		}
		this.#updateRemember();
	}

	#storePasted(
		token: string,
		remember: boolean,
		expectedVersion: string | null,
		pastedBefore: RememberedIdentity | null,
		oauthBefore: RememberedIdentity | null
	): boolean {
		if (expectedVersion !== this.#oauth.version) return false;
		writeStorage(this.#tokenKey, null);
		const key = rememberedKey(this.#tokenKey);
		const record = { token, version: expectedVersion, id: createRandomString() };
		const serialized = JSON.stringify(record);
		if (
			remember &&
			expectedVersion !== null &&
			sameIdentity(rememberedIdentity(this.#tokenKey), pastedBefore) &&
			sameIdentity(rememberedIdentity(this.#oauthKey), oauthBefore)
		) {
			writeStorage(key, serialized);
			if (expectedVersion !== this.#oauth.version) {
				if (readStorage(key) === serialized) writeStorage(key, null);
				return false;
			}
			if (readStorage(key) === serialized) {
				if (sameIdentity(rememberedIdentity(this.#oauthKey), oauthBefore)) {
					removeRemembered(this.#oauthKey, oauthBefore);
					this.#rememberedPasted = record;
					this.#pastedToken = null;
					writeSession(this.#tokenKey, null);
					return true;
				}
				if (readStorage(key) === serialized) writeStorage(key, null);
			}
		}
		if (expectedVersion !== this.#oauth.version) return false;
		if (!remember) {
			removeRemembered(this.#tokenKey, pastedBefore);
			removeRemembered(this.#oauthKey, oauthBefore);
		}
		this.#rememberedPasted = null;
		this.#pastedToken = token;
		this.#pastedVersion = expectedVersion;
		writeSession(this.#tokenKey, serialized);
		if (expectedVersion !== this.#oauth.version) {
			this.#pastedToken = null;
			writeSession(this.#tokenKey, null);
			return false;
		}
		return true;
	}

	#invalidated(): void {
		this.#revision++;
		this.isCheckingToken = false;
		this.#pastedToken = null;
		this.#rememberedPasted = null;
		writeSession(this.#tokenKey, null);
		this.user = null;
		this.datasets = [];
		this.hasListedDatasets = false;
		this.isSigningInWithHf = false;
		this.remembersSignIn = false;
	}

	/**
	 * Whether the token carries a scope. A pasted token does not say which it carries: it is let
	 * through, and the Hub refuses what it cannot do.
	 */
	grants(scope: string): boolean {
		return this.#hasPasted() ? !!this.#activePastedToken : this.#oauth.grants(scope);
	}

	/** Signed in with a pasted access token, not with Hugging Face. */
	get usesAccessToken(): boolean {
		return this.#activePastedToken !== null;
	}

	/**
	 * Signed in, but cannot share: a read-only access token, or a sign-in with Hugging Face that
	 * was not granted the scope a share needs.
	 */
	get isReadOnly(): boolean {
		if (!this.user) return false;

		return (
			this.user.tokenRole === HfTokenRole.READ ||
			(!!this.#shareScope && !this.grants(this.#shareScope))
		);
	}

	/**
	 * What the name of a new dataset starts with: the usual one under the account's name, or only
	 * the account's name when a dataset of that name exists, so the name is left to be typed.
	 */
	get newDatasetStart(): string {
		if (!this.user) return '';

		const owner = `${this.user.name}${HF_REPO_ID_SEPARATOR}`;
		const usual = `${owner}${this.#defaultDatasetName}`;

		return this.datasets.some((dataset) => dataset.id === usual) ? owner : usual;
	}

	/** Dataset a new share suggests: the last one, else one under the account's name. */
	get suggestedDataset(): string {
		if (this.lastDataset) return this.lastDataset;

		return this.user ? [this.user.name, this.#defaultDatasetName].join(HF_REPO_ID_SEPARATOR) : '';
	}

	/** Whether the sign-in writes to every dataset of the account: a pasted token, or `write-repos`. */
	get #reachesAll(): boolean {
		return this.usesAccessToken || this.grants(HF_OAUTH_SCOPE_WRITE_REPOS);
	}

	/**
	 * The datasets a share is offered: the account's own, the ones it shared to first (the last
	 * one leading), without the ones the Hub turned down. A sign-in that reaches only the datasets
	 * the app created cannot tell which those are, so the rest are offered to be tried.
	 */
	get writableDatasets(): HfDataset[] {
		const user = this.user;

		if (!user || this.isReadOnly) return [];

		const refused = this.#refused[user.name] ?? [];
		const known = [this.lastDataset, ...(this.#shared[user.name] ?? [])];
		const rank = (dataset: HfDataset) => {
			const index = known.indexOf(dataset.id);

			return index === -1 ? known.length : index;
		};

		return this.datasets
			.filter((dataset) => !refused.includes(dataset.id))
			.sort((a, b) => rank(a) - rank(b));
	}

	/** The dataset a share starts on: one known to take traces, never one only offered to be tried. */
	get defaultDataset(): string | null {
		const user = this.user;
		const first = this.writableDatasets[0];

		if (!user || !first) return null;

		const isKnown =
			first.id === this.lastDataset || (this.#shared[user.name] ?? []).includes(first.id);

		return this.#reachesAll || isKnown ? first.id : null;
	}

	/** Stop waiting for a sign-in the user gave up on, e.g. by closing the popup. */
	cancelSignInWithHf(): void {
		this.#oauth.cancel();
		this.isSigningInWithHf = false;
	}

	/** Finish a sign-in with Hugging Face when this page load is its callback; null otherwise. */
	completeSignInFromLocation(location?: URL): Promise<HfOAuthCallbackOutcome | null> {
		return this.#oauth.complete(location);
	}

	/**
	 * The token to call the Hub with: the pasted one, else the sign-in's, renewed when due.
	 * @returns Null when no one is signed in
	 */
	freshToken(): Promise<string | null> {
		return this.#hasPasted() ? Promise.resolve(this.#activePastedToken) : this.#oauth.freshToken();
	}

	/** Lists the account's datasets. A failed list leaves it empty, so a new one can be named. */
	async loadDatasets(): Promise<void> {
		const user = this.user;

		if (!user || this.isLoadingDatasets) return;

		this.isLoadingDatasets = true;

		try {
			const token = await this.freshToken();
			const datasets =
				token && this.user === user && token === this.accessToken
					? await listDatasets(token, user.name)
					: [];

			// the account may have changed while the list was on its way
			if (this.user === user) this.datasets = datasets;
		} catch {
			if (this.user === user) this.datasets = [];
		} finally {
			if (this.user === user) this.hasListedDatasets = true;

			this.isLoadingDatasets = false;
		}
	}

	/**
	 * Checks a remembered token once, to know who is signed in. Only a token the Hub rejects is
	 * forgotten: a Hub that cannot be reached leaves it for the next try.
	 */
	async restoreSession(): Promise<void> {
		if (this.user || this.isCheckingToken) return;

		this.isCheckingToken = true;
		const revision = this.#revision;
		const version = this.#oauth.version;

		try {
			const token = await this.freshToken();

			if (!token) return;

			const user = await whoAmI(token);
			if (
				revision !== this.#revision ||
				version !== this.#oauth.version ||
				token !== this.accessToken
			)
				return;

			if (user) {
				this.user = user;
				this.#updateRemember();
			} else this.signOut();
		} catch {
			// offline, or the Hub is down
		} finally {
			if (revision === this.#revision) this.isCheckingToken = false;
		}
	}

	/**
	 * Checks a pasted access token with the Hub and remembers it.
	 * @throws When the Hub rejects the token
	 */
	async signIn(token: string, remember = false): Promise<void> {
		const trimmed = token.trim();
		const revision = ++this.#revision;
		const version = this.#oauth.version;
		const pastedBefore = remember ? rememberedIdentity(this.#tokenKey) : this.#heldPastedIdentity();
		const oauthBefore = remember
			? rememberedIdentity(this.#oauthKey)
			: this.#hasPasted()
				? null
				: this.#oauth.heldRememberedIdentity;
		this.#oauth.cancel();
		this.isSigningInWithHf = false;

		this.isCheckingToken = true;

		try {
			const user = await whoAmI(trimmed);

			if (revision !== this.#revision || version !== this.#oauth.version) return;
			if (!user) throw new Error(HF_MESSAGE.TOKEN_REJECTED);

			// one way of signing in at a time in this tab
			this.#oauth.signOut(false);
			this.#forgetRefused();
			this.hasListedDatasets = false;
			if (!this.#storePasted(trimmed, remember, version, pastedBefore, oauthBefore)) return;
			this.#updateRemember();
			this.user = user;
		} finally {
			if (revision === this.#revision) this.isCheckingToken = false;
		}

		void this.loadDatasets();
	}

	/**
	 * Start a sign-in with Hugging Face. Call it from the click that asks for it, with the popup
	 * opened in that same click; without one, this tab goes to the authorization page.
	 */
	async signInWithHuggingFace(popup: Window | null, remember = false): Promise<void> {
		this.#revision++;
		this.isCheckingToken = false;
		this.oauthError = null;
		this.isSigningInWithHf = true;

		try {
			await this.#oauth.start(
				popup,
				remember,
				this.#heldPastedIdentity(),
				this.#hasPasted() ? null : this.#oauth.heldRememberedIdentity
			);
		} catch (error) {
			this.#settle({ error: errorMessage(error), ok: false });
		}
	}

	/** Signs in with Hugging Face in a popup of its own. For a click: a popup opened later is blocked. */
	signInWithHuggingFacePopup(remember = false): void {
		const popup = window.open(
			HF_OAUTH_POPUP_BLANK_URL,
			HF_OAUTH_POPUP_NAME,
			HF_OAUTH_POPUP_FEATURES
		);

		void this.signInWithHuggingFace(popup, remember);
	}

	signOut(): void {
		// Invalidate first so an in-flight PAT write from another tab can reject
		// its old epoch before (or immediately after) persistent cleanup.
		this.#oauth.signOut();
		this.#forgetAccount(true);
		this.#forgetRefused();
		this.isSigningInWithHf = false;
		this.remembersSignIn = false;
		// the next account has its own datasets
		this.#rememberDataset(null);
	}

	/**
	 * Commits a trace to a dataset of the account, and remembers the dataset for the next one.
	 * @returns The URL of the trace file on the Hub
	 */
	async uploadTrace(upload: HfTraceUpload): Promise<string> {
		const user = this.user;
		const revision = this.#revision;
		const token = await this.freshToken();

		if (
			!token ||
			!user ||
			user !== this.user ||
			token !== this.accessToken ||
			revision !== this.#revision
		) {
			throw new Error(HF_MESSAGE.SIGN_IN_REQUIRED);
		}

		let url: string;

		try {
			url = await uploadTrace(token, upload);
		} catch (error) {
			// the Hub says this dataset is not one the account can write to: stop offering it
			if (
				this.user === user &&
				revision === this.#revision &&
				error instanceof HfNotWritableError
			) {
				this.#rememberShared(upload.repoId, false);
				this.#rememberRefused(upload.repoId);

				if (this.lastDataset === upload.repoId) this.#rememberDataset(null);
			}

			throw error;
		}

		if (this.user !== user || revision !== this.#revision) return url;
		if (!this.datasets.some((dataset) => dataset.id === upload.repoId)) {
			this.datasets = [{ id: upload.repoId, isPrivate: upload.isPrivate }, ...this.datasets];
		}

		this.#rememberDataset(upload.repoId);
		this.#rememberShared(upload.repoId, true);

		return url;
	}

	#rememberDataset(repoId: string | null): void {
		this.lastDataset = repoId;
		writeStorage(this.#datasetKey, repoId);
	}

	/** Forgets who is signed in, their datasets and the pasted token, but not the sign-in's tokens. */
	#forgetAccount(global = false): void {
		this.user = null;
		this.datasets = [];
		this.hasListedDatasets = false;
		this.#revision++;
		this.isCheckingToken = false;
		this.#pastedToken = null;
		this.#rememberedPasted = null;
		writeSession(this.#tokenKey, null);
		writeStorage(this.#tokenKey, null);
		if (global) writeStorage(rememberedKey(this.#tokenKey), null);
	}

	/** Another sign-in may reach what the last one could not: its refusals are forgotten. */
	#forgetRefused(): void {
		this.#refused = {};
		writeJsonStorage(this.#refusedKey, this.#refused);
	}

	/** Remembers that the Hub turned the signed-in account down for a dataset. */
	#rememberRefused(repoId: string): void {
		const user = this.user;

		if (!user) return;

		const ids = [repoId, ...(this.#refused[user.name] ?? []).filter((id) => id !== repoId)];

		this.#refused = { ...this.#refused, [user.name]: ids.slice(0, HF_REFUSED_DATASETS_MAX) };
		writeJsonStorage(this.#refusedKey, this.#refused);
	}

	/** Remembers that a dataset can be written to by the account that is signed in, or that it cannot. */
	#rememberShared(repoId: string, isWritable: boolean): void {
		const user = this.user;

		if (!user) return;

		const others = (this.#shared[user.name] ?? []).filter((id) => id !== repoId);
		const ids = isWritable ? [repoId, ...others].slice(0, HF_SHARED_DATASETS_MAX) : others;

		this.#shared = { ...this.#shared, [user.name]: ids };
		writeJsonStorage(this.#sharedKey, this.#shared);
	}

	/** A sign-in with Hugging Face ended, in this tab or another one. */
	#settle(result: HfOAuthResult): void {
		this.isSigningInWithHf = false;
		this.oauthError = result.ok ? null : `${result.error} ${HF_MESSAGE.SIGN_IN_FAILED_FALLBACK}`;

		if (!result.ok) return;

		// one way of signing in at a time; the tab that came back stored the tokens
		this.#forgetAccount();
		this.#forgetRefused();
		this.#updateRemember();
		void this.restoreSession().then(() => this.loadDatasets());
	}
}
