/**
 * huggingFace - the Hugging Face account Llama Chat is signed in with
 *
 * The account, its sign-in and the upload of a trace live in @ggml-org/llama-huggingface;
 * this file says who the app is. The sign-in is in the share dialog, and the Hub's MCP server uses
 * it too when it has no sign-in of its own.
 */

import { HfBrokerClient, isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
import { HfAccount } from '@ggml-org/llama-huggingface/svelte';
import { HUGGING_FACE_ENABLED } from '#lib/constants/app.constants.ts';
import {
	HUGGING_FACE_DEFAULT_DATASET_NAME,
	HUGGING_FACE_SHARE_SCOPE
} from '#lib/constants/huggingface-account.constants.ts';
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { STORAGE_APP_NAME } from '#lib/constants/storage.constants.ts';
import { ToolSource } from '#lib/enums/index.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type { MCPServerSettingsEntry } from '#lib/types/index.ts';
import { parseMcpServerSettings } from '#lib/utils/index.ts';
import { agentServiceStore } from '#lib/stores/agent-service.svelte.ts';

function tabStorage(): Storage | undefined { try { return typeof window !== 'undefined' ? window.sessionStorage : undefined; } catch { return undefined; } }

export const hfBrokerClient = new HfBrokerClient({
	baseUrl: () => agentServiceStore.serviceUrl,
	bootstrap: (tabId, base) => agentServiceStore.bootstrapHuggingFace(tabId, base),
	storage: tabStorage()
});
export const huggingFace = new HfAccount({
	broker: hfBrokerClient,
	defaultDatasetName: HUGGING_FACE_DEFAULT_DATASET_NAME,
	shareScope: HUGGING_FACE_SHARE_SCOPE,
	storagePrefix: STORAGE_APP_NAME
});

let signOutListeners: (() => Promise<void>)[] = [];

/**
 * Hear the user sign out of Hugging Face, to end what else is signed in with it. Returns the
 * function that stops. An account signed out because the Hub refused its token is not heard.
 */
export function onHuggingFaceSignOut(listener: () => Promise<void>): () => void {
	signOutListeners.push(listener);

	return () => {
		signOutListeners = signOutListeners.filter((other) => other !== listener);
	};
}

/** Signs out of Hugging Face as a whole: the account, and what listens for it. */
export async function signOutOfHuggingFace(): Promise<void> {
	try { await huggingFace.signOut(); } finally { await Promise.all(signOutListeners.map((listener) => listener())); }
}

/** Whether the Search Hugging Face models setting is on. */
export function isHuggingFaceModelSearchOn(): boolean {
	return Boolean(settingsStore.getConfig(SETTINGS_KEYS.SEARCH_HUGGING_FACE_MODELS));
}

/**
 * Whether Llama Chat reads from the Hugging Face Hub API: model details and avatars, and
 * Discover. The Search Hugging Face models setting turns it on, and so does the Hub's MCP server
 * while it is added and on, and MCP is on.
 */
export function isHuggingFaceHubOn(): boolean {
	return (
		isHuggingFaceModelSearchOn() ||
		(toolsStore.isSourceEnabled(ToolSource.MCP) &&
			savedHubServers().some((server) => server.enabled))
	);
}

// asked for every model avatar: the saved servers are parsed once per change
let hubServerSettings: unknown;
let hubServers: MCPServerSettingsEntry[] = [];

function savedHubServers(): MCPServerSettingsEntry[] {
	const raw = settingsStore.config[SETTINGS_KEYS.MCP_SERVERS];

	if (raw !== hubServerSettings) {
		hubServerSettings = raw;
		hubServers = parseMcpServerSettings(raw).filter((server) => isHuggingFaceMcpUrl(server.url));
	}

	return hubServers;
}

let started = false;
export function startHuggingFace(): void {
	if (!HUGGING_FACE_ENABLED || started) return;
	started = true;
	void huggingFace.restoreSession();
	if (typeof window !== 'undefined') {
		window.addEventListener('focus', () => { if (huggingFace.user) void huggingFace.refreshStatus(); });
	}
}
