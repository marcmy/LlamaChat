import { HfNotWritableError } from './errors.js';
import { isHuggingFaceMcpUrl } from './mcp.js';
import type { HfDataset, HfTraceUpload, HfUser } from './types.js';

export interface HfBrokerStatus {
	user: HfUser | null;
	kind: 'pat' | 'oauth' | null;
	scopes: string[];
	scopesKnown: boolean;
	remembered: boolean;
	rememberAvailable: boolean;
	generation: number;
}
export interface HfBrokerTransport {
	status(): Promise<HfBrokerStatus>;
	restore(): Promise<HfBrokerStatus>;
	signInPat(token: string, remember?: boolean): Promise<HfBrokerStatus>;
	startOAuth(remember?: boolean): Promise<{ id: string; authorizationUrl: string }>;
	pendingOAuth(): Promise<{ id: string } | null>;
	claimOAuth(id: string): Promise<{ state: 'pending' | 'complete' | 'failed'; status?: HfBrokerStatus }>;
	cancelOAuth(id: string): Promise<void>;
	forget(): Promise<HfBrokerStatus>;
	signOut(): Promise<HfBrokerStatus>;
	listDatasets(): Promise<HfDataset[]>;
	uploadTrace(upload: HfTraceUpload): Promise<string>;
}
type TabStorage = Pick<Storage, 'getItem' | 'setItem' | 'removeItem'>;
interface ClientOptions {
	baseUrl: () => string;
	bootstrap: (tabId: string, baseUrl: string) => Promise<{ csrfToken: string }>;
	storage?: TabStorage;
	fetcher?: (url: string, init?: RequestInit) => Promise<Response>;
}
const TAB_KEY = 'llama_hf_tab_selector';
const PREFIX = '/api/v1/hf';
function localOrigin(value: string): string {
	const url = new URL(value);
	if (
		!['http:', 'https:'].includes(url.protocol) ||
		!['localhost', '127.0.0.1'].includes(url.hostname) ||
		url.username || url.password || url.pathname !== '/' || url.search || url.hash
	) throw new Error('Hugging Face requires a local agent service.');
	return url.origin;
}
function safeStatus(value: unknown): HfBrokerStatus {
	if (!value || typeof value !== 'object') throw new Error('Invalid Hugging Face broker response.');
	const result = value as HfBrokerStatus;
	if (typeof result.generation !== 'number' || typeof result.rememberAvailable !== 'boolean' ||
		typeof result.remembered !== 'boolean' || typeof result.scopesKnown !== 'boolean' || !Array.isArray(result.scopes)) {
		throw new Error('Invalid Hugging Face broker response.');
	}
	return {
		user: result.user ? { name: result.user.name, fullname: result.user.fullname, tokenRole: result.user.tokenRole } : null,
		kind: result.kind === 'pat' || result.kind === 'oauth' ? result.kind : null,
		scopes: result.scopes.filter((x) => typeof x === 'string'),
		scopesKnown: result.scopesKnown, remembered: result.remembered,
		rememberAvailable: result.rememberAvailable, generation: result.generation
	};
}
export class HfBrokerClient implements HfBrokerTransport {
	#tab: string | null = null;
	#session: { base: string; csrf: string } | null = null;
	#pending: Promise<{ base: string; csrf: string }> | null = null;
	#options: ClientOptions;
	constructor(options: ClientOptions) { this.#options = options; }
	#selector(): string {
		if (this.#tab) return this.#tab;
		try {
			const saved = this.#options.storage?.getItem(TAB_KEY);
			if (saved && /^[A-Za-z0-9_-]{8,128}$/.test(saved)) return (this.#tab = saved);
		} catch {}
		// SessionStorage contains only a selector. It has no authorization without the authenticated
		// HttpOnly broker cookie plus an in-memory CSRF value from an agent-authenticated bootstrap.
		this.#tab = Array.from(crypto.getRandomValues(new Uint8Array(24)), x => x.toString(16).padStart(2, '0')).join('');
		try { this.#options.storage?.setItem(TAB_KEY, this.#tab); } catch {}
		return this.#tab;
	}
	async #authorize(): Promise<{ base: string; csrf: string }> {
		const base = localOrigin(this.#options.baseUrl());
		if (this.#session?.base === base) return this.#session;
		if (this.#pending) {
			const resolved = await this.#pending;
			if (resolved.base === base) return resolved;
		}
		const pending = (async () => {
			const { csrfToken } = await this.#options.bootstrap(this.#selector(), base);
			if (typeof csrfToken !== 'string' || !csrfToken) throw new Error('Hugging Face broker session unavailable.');
			if (localOrigin(this.#options.baseUrl()) !== base) throw new Error('Agent service changed.');
			return (this.#session = { base, csrf: csrfToken });
		})();
		this.#pending = pending;
		try { return await pending; } finally { if (this.#pending === pending) this.#pending = null; }
	}
	async #request<T>(path: string, body?: unknown, retry = true): Promise<T> {
		const { base, csrf } = await this.#authorize();
		const response = await (this.#options.fetcher ?? fetch)(base + PREFIX + path, {
			method: body === undefined ? 'GET' : 'POST', credentials: 'include', redirect: 'error',
			headers: {
				'X-HF-CSRF-Token': csrf, 'X-HF-Tab': this.#selector(),
				...(body === undefined ? {} : { 'Content-Type': 'application/json' })
			},
			...(body === undefined ? {} : { body: JSON.stringify(body) })
		});
		if ((response.status === 401 || response.status === 403) && body === undefined && retry) {
			this.#session = null;
			return this.#request(path, body, false);
		}
		if (localOrigin(this.#options.baseUrl()) !== base) throw new Error('Agent service changed.');
		if (!response.ok) {
			let code: string | undefined;
			try { const payload = await response.json(); code = typeof payload.code === 'string' ? payload.code : undefined; } catch {}
			const messages: Record<string, string> = {
				provider_rejected: 'Hugging Face refused the credential or request.',
				provider_unavailable: 'Hugging Face could not be reached.',
				forbidden: 'This Hugging Face account is not authorized for the operation.',
				vault_unavailable: 'Secure remembering is not available.',
				vault_failed: 'Secure credential storage failed.',
				expired: 'The Hugging Face session expired.',
				conflict: 'A newer sign-in replaced this attempt.'
			};
			const error = new Error(messages[code ?? ''] ?? `Hugging Face broker request failed (HTTP ${response.status}).`) as Error & { code?: string };
			error.code = code;
			throw error;
		}
		return (await response.json()) as T;
	}
	async status() { return safeStatus(await this.#request('/status')); }
	async restore() { return safeStatus(await this.#request('/restore', {})); }
	async signInPat(token: string, remember = false) { return safeStatus(await this.#request('/pat', { token, remember })); }
	startOAuth(remember = false) { return this.#request<{id: string; authorizationUrl: string}>('/oauth/start', { remember }); }
	async pendingOAuth() { return (await this.#request<{ flow: { id: string } | null }>('/oauth/pending')).flow; }
	async claimOAuth(id: string) {
		const result = await this.#request<{state: 'pending' | 'complete' | 'failed'; status?: HfBrokerStatus}>('/oauth/claim', { id });
		return { state: result.state, ...(result.status ? { status: safeStatus(result.status) } : {}) };
	}
	async cancelOAuth(id: string) { await this.#request('/oauth/cancel', { id }); }
	async forget() { return safeStatus(await this.#request('/forget', {})); }
	async signOut() { return safeStatus(await this.#request('/signout', {})); }
	listDatasets() { return this.#request<HfDataset[]>('/datasets'); }
	/** SDK fetch override restricted to one Hub endpoint; no caller-supplied Authorization is forwarded. */
	mcpFetch(endpoint: string): typeof fetch {
		if (!isHuggingFaceMcpUrl(endpoint)) throw new Error('Unapproved Hugging Face MCP endpoint.');
		const expected = new URL(endpoint).href;
		return async (input, init) => {
			const request = new Request(input, init);
			if (new URL(request.url).href !== expected || !['GET', 'POST', 'DELETE'].includes(request.method)) {
				return new Response(null, { status: 403, statusText: 'Unapproved MCP request' });
			}
			const { base, csrf } = await this.#authorize();
			const headers = new Headers({
				'X-HF-CSRF-Token': csrf, 'X-HF-Tab': this.#selector()
			});
			for (const name of ['accept', 'content-type', 'mcp-protocol-version', 'mcp-session-id', 'last-event-id']) {
				const value = request.headers.get(name);
				if (value) headers.set(name, value);
			}
			return (this.#options.fetcher ?? fetch)(base + PREFIX + '/mcp?endpoint=' + encodeURIComponent(expected), {
				method: request.method, headers, credentials: 'include', redirect: 'error', signal: request.signal,
				...(request.method === 'POST' ? { body: await request.text() } : {})
			});
		};
	}

	async uploadTrace(upload: HfTraceUpload) {
		try { return (await this.#request<{url: string}>('/upload', upload)).url; }
		catch (error) {
			if (error && typeof error === 'object' && 'code' in error && error.code === 'forbidden') throw new HfNotWritableError(upload.repoId);
			throw error;
		}
	}
}
