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
import { HF_MESSAGE } from '../messages.js';
import type { HfBrokerStatus, HfBrokerTransport } from '../broker-client.js';
import { readJsonStorage, readStorage, writeJsonStorage, writeStorage } from '../storage.js';
import type {
	HfAccountOptions,
	HfDataset,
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
	#broker: HfBrokerTransport;
	#kind = $state<'pat' | 'oauth' | null>(null);
	#scopes = $state<string[]>([]);
	#scopesKnown = $state(false);
	#revision = 0;
	#generation = $state(-1);
	get accountGeneration(): number { return this.#generation; }
	#flowId: string | null = null;
	#flowKey: string;
	brokerAvailable = $state<boolean | null>(null);
	rememberAvailable = $state(false);
	remembered = $state(false);
	/** The datasets the Hub turned each account's sign-in down for, until it signs in anew. */
	#refused = $state<Record<string, string[]>>({});
	#refusedKey: string;
	/** The datasets each account shared to from this browser, the most recent first. */
	#shared = $state<Record<string, string[]>>({});
	#sharedKey: string;
	#shareScope: string | undefined;

	constructor(options: HfAccountOptions) {
		const { defaultDatasetName, shareScope, storagePrefix, broker } = options;
		const key = (name: string) => [storagePrefix, name].join(HF_STORAGE_KEY_SEPARATOR);

		this.#datasetKey = key(HF_STORAGE_KEY_DATASET);
		this.#flowKey = key('huggingFaceBrokerFlow');
		this.#broker = broker;
		this.#sharedKey = key(HF_STORAGE_KEY_SHARED_DATASETS);
		this.#refusedKey = key(HF_STORAGE_KEY_REFUSED_DATASETS);
		this.#defaultDatasetName = defaultDatasetName;
		this.#shareScope = shareScope;
		this.#shared = readDatasetsByAccount(this.#sharedKey);
		this.#refused = readDatasetsByAccount(this.#refusedKey);
		// Clear legacy HF account credentials; never promote plaintext to remembered credentials.
		for (const legacy of [key(HF_STORAGE_KEY_TOKEN), key(HF_STORAGE_KEY_OAUTH)]) {
			for (const name of [legacy, legacy + '.remembered', legacy + '.session', legacy + '.pending']) {
				try { localStorage.removeItem(name); } catch {}
				try { sessionStorage.removeItem(name); } catch {}
			}
		}
		this.lastDataset = readStorage(this.#datasetKey);
	}

	grants(scope: string): boolean {
		return !!this.user && (this.#kind === 'pat' || !this.#scopesKnown || this.#scopes.includes(scope));
	}

	get usesAccessToken(): boolean { return this.#kind === 'pat'; }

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

	#applyStatus(status: HfBrokerStatus): void {
		const changed = this.user?.name !== status.user?.name || this.#generation !== status.generation;
		if (changed) {
			this.datasets = [];
			this.hasListedDatasets = false;
			this.isLoadingDatasets = false;
		}
		this.user = status.user;
		this.#kind = status.kind;
		this.#scopes = status.scopes;
		this.#scopesKnown = status.scopesKnown;
		this.#generation = status.generation;
		this.remembered = status.remembered;
		this.rememberAvailable = status.rememberAvailable;
		this.brokerAvailable = true;
	}

	#saveFlow(id: string | null): void {
		this.#flowId = id;
		try {
			if (id) sessionStorage.setItem(this.#flowKey, id);
			else sessionStorage.removeItem(this.#flowKey);
		} catch {}
	}

	cancelSignInWithHf(): void {
		const id = this.#flowId;
		this.#revision++;
		this.isLoadingDatasets = false;
		this.#saveFlow(null);
		this.isSigningInWithHf = false;
		this.isCheckingToken = false;
		if (id) void this.#broker.cancelOAuth(id).catch(() => {});
	}

	async refreshStatus(): Promise<void> {
		const revision = this.#revision;
		try {
			const status = await this.#broker.status();
			if (revision === this.#revision) this.#applyStatus(status);
		} catch {
			if (revision === this.#revision) { this.#forgetAccount(); this.brokerAvailable = false; }
		}
	}

	async loadDatasets(): Promise<void> {
		if (!this.user || this.isLoadingDatasets) return;
		const revision = this.#revision;
		const generation = this.#generation;
		this.isLoadingDatasets = true;
		try {
			const datasets = await this.#broker.listDatasets();
			if (revision === this.#revision && generation === this.#generation) this.datasets = datasets;
		} catch {
			if (revision === this.#revision && generation === this.#generation) this.datasets = [];
		} finally {
			if (revision === this.#revision && generation === this.#generation) {
				this.hasListedDatasets = true;
				this.isLoadingDatasets = false;
			}
		}
	}

	async restoreSession(): Promise<void> {
		if (this.isCheckingToken) return;
		const revision = this.#revision;
		this.isCheckingToken = true;
		try {
			let pending: string | null = null;
			try { pending = sessionStorage.getItem(this.#flowKey); } catch {}
			const validPending = pending && /^[A-Za-z0-9_-]{8,128}$/.test(pending);
			const status = await (validPending ? this.#broker.status() : this.#broker.restore());
			if (revision !== this.#revision) return;
			this.#applyStatus(status);
			if (pending && validPending) {
				this.#flowId = pending;
				this.isSigningInWithHf = true;
				void this.#poll(pending, revision);
			}
		} catch (error) {
			if (revision === this.#revision) {
				this.oauthError = errorMessage(error);
				try {
					const status = await this.#broker.status();
					if (revision === this.#revision) this.#applyStatus(status);
				} catch { if (revision === this.#revision) this.brokerAvailable = false; }
			}
		} finally { if (revision === this.#revision) this.isCheckingToken = false; }
	}

	async signIn(token: string, remember = false): Promise<void> {
		this.cancelSignInWithHf();
		const revision = this.#revision;
		this.isCheckingToken = true;
		try {
			const status = await this.#broker.signInPat(token.trim(), remember);
			if (revision !== this.#revision) return;
			this.#forgetRefused();
			this.#applyStatus(status);
			void this.loadDatasets();
		} finally { if (revision === this.#revision) this.isCheckingToken = false; }
	}

	async #poll(id: string, revision: number): Promise<void> {
		const expires = Date.now() + 10 * 60_000;
		try {
			while (this.#revision === revision && this.#flowId === id && Date.now() < expires) {
				const result = await this.#broker.claimOAuth(id);
				if (this.#revision !== revision || this.#flowId !== id) return;
				if (result.state === 'complete' && result.status) {
					this.#forgetRefused();
					this.#applyStatus(result.status);
					void this.loadDatasets();
					return;
				}
				if (result.state === 'failed') throw new Error('Hugging Face sign-in was not completed.');
				await new Promise(resolve => setTimeout(resolve, 750));
			}
		} catch (error) {
			if (this.#revision === revision) this.oauthError = errorMessage(error);
		} finally {
			if (this.#revision === revision && this.#flowId === id) {
				this.#saveFlow(null);
				this.isSigningInWithHf = false;
			}
		}
	}

	async signInWithHuggingFace(popup: Window | null, remember = false): Promise<void> {
		this.cancelSignInWithHf();
		const revision = this.#revision;
		this.oauthError = null;
		this.isSigningInWithHf = true;
		try {
			const flow = await this.#broker.startOAuth(remember);
			if (revision !== this.#revision) { void this.#broker.cancelOAuth(flow.id).catch(() => {}); return; }
			const authorization = new URL(flow.authorizationUrl);
			if (authorization.origin !== 'https://huggingface.co' || authorization.pathname !== '/oauth/authorize') throw new Error('Invalid authorization URL.');
			this.#saveFlow(flow.id);
			if (popup) { popup.location.href = authorization.href; void this.#poll(flow.id, revision); }
			else if (typeof window !== 'undefined') window.location.assign(authorization.href);
		} catch (error) {
			try { popup?.close(); } catch {}
			if (revision === this.#revision) {
				this.isSigningInWithHf = false;
				this.oauthError = `${errorMessage(error)} ${HF_MESSAGE.SIGN_IN_FAILED_FALLBACK}`;
			}
		}
	}

	signInWithHuggingFacePopup(remember = false): void {
		const popup = window.open(HF_OAUTH_POPUP_BLANK_URL, HF_OAUTH_POPUP_NAME, HF_OAUTH_POPUP_FEATURES);
		void this.signInWithHuggingFace(popup, remember);
	}
	async forgetRemembered(): Promise<void> { const revision = this.#revision; const status = await this.#broker.forget(); if (revision === this.#revision) this.#applyStatus(status); }

	async signOut(): Promise<void> {
		this.cancelSignInWithHf();
		const revision = this.#revision;
		this.#forgetAccount();
		this.#forgetRefused();
		this.#rememberDataset(null);
		try {
			const status = await this.#broker.signOut();
			if (revision === this.#revision) this.#applyStatus(status);
		} catch (error) {
			if (revision === this.#revision) this.oauthError = errorMessage(error);
			throw error;
		}
	}

	/**
	 * Commits a trace to a dataset of the account, and remembers the dataset for the next one.
	 * @returns The URL of the trace file on the Hub
	 */
	async uploadTrace(upload: HfTraceUpload): Promise<string> {
		if (!this.user) throw new Error(HF_MESSAGE.SIGN_IN_REQUIRED);
		const revision = this.#revision;
		const generation = this.#generation;

		let url: string;

		try {
			url = await this.#broker.uploadTrace(upload);
			if (revision !== this.#revision || generation !== this.#generation) throw new Error('Account changed.');
		} catch (error) {
			// the Hub says this dataset is not one the account can write to: stop offering it
			if (revision === this.#revision && generation === this.#generation && error instanceof HfNotWritableError) {
				this.#rememberShared(upload.repoId, false);
				this.#rememberRefused(upload.repoId);

				if (this.lastDataset === upload.repoId) this.#rememberDataset(null);
			}

			throw error;
		}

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
	#forgetAccount(): void {
		this.user = null;
		this.datasets = [];
		this.hasListedDatasets = false;
		this.#kind = null;
		this.#scopes = [];
		this.remembered = false;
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

}
