/** The account's authenticated Hub MCP transport. The browser never receives its token. */
import { errorMessage, isHuggingFaceMcpUrl } from '@ggml-org/llama-huggingface';
import { HUGGING_FACE_ENABLED, HUGGING_FACE_MCP_SCOPE } from '#lib/constants/index.ts';
import { bearerTokenOf, hasAuthorizationHeader, withoutBearerToken } from '#lib/extensions/mcp/bearer-token.ts';
import { hfBrokerClient, huggingFace } from '#lib/stores/huggingface.svelte.ts';
import { toast } from 'svelte-sonner';

export interface HuggingFaceAccountServer { headers?: string; url: string; id?: string }
let refused = false;
let lastIdentity: string | undefined;
export function currentHuggingFaceAccountFetch(server: HuggingFaceAccountServer): typeof fetch | undefined {
	if (!HUGGING_FACE_ENABLED || !isHuggingFaceMcpUrl(server.url) || hasAuthorizationHeader(server.headers) ||
		!huggingFace.grants(HUGGING_FACE_MCP_SCOPE)) return undefined;
	const identity = huggingFace.user ? huggingFace.user.name + ':' + huggingFace.accountGeneration : undefined;
	if (lastIdentity !== identity) { lastIdentity = identity; refused = false; }
	if (refused) return undefined;
	return hfBrokerClient.mcpFetch(server.url);
}
export function dropRefusedHuggingFaceAccount(server: HuggingFaceAccountServer, customFetch?: typeof fetch): boolean {
	if (!isHuggingFaceMcpUrl(server.url) || !customFetch) return false;
	refused = true;
	return true;
}
export async function refreshHuggingFaceAccount(server: HuggingFaceAccountServer): Promise<void> {
	if (!HUGGING_FACE_ENABLED || !isHuggingFaceMcpUrl(server.url)) return;
	await huggingFace.refreshStatus();
}
/** Remove only HF bearer credentials; explicit non-bearer Authorization and unrelated servers stay as configured. */
export function sanitizeHubServer<T extends HuggingFaceAccountServer>(server: T): T {
	if (!isHuggingFaceMcpUrl(server.url) || !bearerTokenOf(server.headers)) return server;
	return { ...server, headers: withoutBearerToken(server.headers ?? "") };
}
/** Newly supplied explicit HF token is passed once to the broker, never saved in settings. */
export function signInHuggingFaceAccountWithToken(server: HuggingFaceAccountServer): void {
	if (!HUGGING_FACE_ENABLED || !isHuggingFaceMcpUrl(server.url)) return;
	const token = bearerTokenOf(server.headers);
	if (!token) return;
	refused = false;
	void huggingFace.signIn(token, false).catch((error) => toast.error(errorMessage(error)));
}
export function signOutHuggingFaceAccountOf(server: HuggingFaceAccountServer): void {
	// No server setting holds the account credential; removing a server must not revoke an unrelated login.
	void server;
}
