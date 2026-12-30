/**
 * Llama Hugging Face: browser UI for the local service credential broker. Signing in and
 * sharing a conversation as an agent trace without exposing OAuth credentials to the browser.
 *
 * This entry is plain TypeScript: the broker transport and public metadata. The account as reactive
 * state and the components that show it are in @ggml-org/llama-huggingface/svelte.
 * It knows no app: the app says who it is (HfAccountOptions) and hands over what to share.
 */

export {
	HF_BASE_URL,
	HF_BEARER_PREFIX,
	HF_HEADER_AUTHORIZATION,
	HF_HEADER_CONTENT_TYPE,
	HF_HTTP_FORBIDDEN,
	HF_HTTP_NOT_FOUND,
	HF_HTTP_SERVER_ERROR_MIN,
	HF_HTTP_UNAUTHORIZED,
	HF_MAIN_BRANCH,
	HF_NEW_TOKEN_URL,
	HF_OAUTH_CALLBACK_PARAM,
	HF_OAUTH_SCOPE_SEPARATOR,
	HF_PREVIEW_LINES_MAX,
	HF_PREVIEW_TEXT_MAX,
	HF_REGULAR_FILE_MAX_BYTES,
	HF_REPO_ID_REGEX,
	HF_REPO_ID_SEPARATOR,
	HF_STORAGE_KEY_DATASET,
	HF_STORAGE_KEY_OAUTH,
	HF_STORAGE_KEY_SEPARATOR,
	HF_STORAGE_KEY_TOKEN,
	HF_TRACES_DOCS_URL
} from './constants.js';
export {
	HfOAuthErrorCode,
	HfOAuthFlowMode,
	HfOAuthGrantType,
	HfOAuthParam,
	HfTokenRole
} from './enums.js';
export { HfNotWritableError, HfTokenRejectedError } from './errors.js';
export { isHuggingFaceMcpUrl } from './mcp.js';
export { HF_ACTION, HF_MESSAGE } from './messages.js';
export { HfBrokerClient } from './broker-client.js';
export type { HfBrokerStatus, HfBrokerTransport } from './broker-client.js';
export { errorMessage, splitRepoId } from './util.js';
export type {
	HfAccountOptions,
	HfDataset,
	HfShareScope,
	HfTraceFile,
	HfTracePreviewLine,
	HfTraceUpload,
	HfUser
} from './types.js';
