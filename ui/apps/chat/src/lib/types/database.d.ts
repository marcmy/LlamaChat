import type { ToolActivity } from '@ggml-org/llama-harness';
import { AttachmentType, ReasoningEffort, ToolSource } from '#lib/enums/index.ts';
import type { ChatMessageTimings, ChatMessageType, ChatRole } from '#lib/types/chat.js';
import type { Group } from '#lib/types/groups.js';

/**
 * @deprecated Legacy per-conversation MCP server flags. MCP server enabled
 * state is global now; per-conversation tool policy lives in
 * `disabledTools` / `disabledToolCategories`. Read by the migration only.
 */
export interface McpServerOverride {
	serverId: string;
	enabled: boolean;
}

export interface DatabaseConversation {
	currNode: string | null;
	id: string;
	lastModified: number;
	name: string;
	/** @deprecated See {@link McpServerOverride}. Kept on rows for downgrade compatibility. */
	mcpServerOverrides?: McpServerOverride[];
	thinkingEnabled?: boolean;
	/** Effort for the models without one in `reasoningEfforts`. */
	reasoningEffort?: ReasoningEffort;
	/** Effort picked in this conversation, by model. */
	reasoningEfforts?: Record<string, ReasoningEffort>;
	/** True when new-chat effort defaults were copied onto this row at creation time. */
	reasoningEffortSnapshotted?: boolean;
	cwd?: string;
	/** Tool keys disabled for this conversation, incl. server-scoped MCP group keys (`mcp:<serverId>`) */
	disabledTools?: string[];
	/** Tool categories disabled for this conversation */
	disabledToolCategories?: ToolSource[];
	forkedFromConversationId?: string;
	/** Out of every sidebar section, found through the search dialog, its pin and group kept. */
	archived?: boolean;
	/** Sidebar group the conversation is sorted into. */
	groupId?: string;
	pinned?: boolean;
	/** Kept out of the chats shared with the user's other devices. Never sent anywhere itself. */
	deviceOnly?: boolean;
}

export interface DatabaseMessageExtraAudioFile {
	type: AttachmentType.AUDIO;
	name: string;
	size?: number;
	base64Data: string;
	mimeType: string;
	/** Recorded in the app as a voice message, as opposed to an uploaded audio file. */
	voice?: true;
	/** What was said, for reading; a model without audio input gets it in place of the audio. */
	transcript?: string;
	/** Normalised 0..1 waveform of the clip; computed from the audio when left out. */
	peaks?: number[];
	durationMs?: number;
}

export interface DatabaseMessageExtraVideoFile {
	type: AttachmentType.VIDEO;
	name: string;
	size?: number;
	base64Data: string;
	mimeType: string;
}

export interface DatabaseMessageExtraImageFile {
	type: AttachmentType.IMAGE;
	name: string;
	size?: number;
	base64Url: string;
}

/**
 * Legacy format from the old UI — pasted content was stored as "context" type
 * @deprecated Use DatabaseMessageExtraTextFile instead
 */
export interface DatabaseMessageExtraLegacyContext {
	type: AttachmentType.LEGACY_CONTEXT;
	name: string;
	size?: number;
	content: string;
}

export interface DatabaseMessageExtraPdfFile {
	type: AttachmentType.PDF;
	base64Data: string;
	name: string;
	size?: number;
	content: string;
	images?: string[];
	processedAsImages: boolean;
}

export interface DatabaseMessageExtraTextFile {
	type: AttachmentType.TEXT;
	name: string;
	size?: number;
	content: string;
}

export interface DatabaseMessageExtraMcpPrompt {
	type: AttachmentType.MCP_PROMPT;
	name: string;
	size?: number;
	serverName: string;
	promptName: string;
	content: string;
	arguments?: Record<string, string>;
}

export interface DatabaseMessageExtraMcpResource {
	type: AttachmentType.MCP_RESOURCE;
	name: string;
	size?: number;
	uri: string;
	serverName: string;
	content: string;
	mimeType?: string;
}

export type DatabaseMessageExtra =
	| DatabaseMessageExtraImageFile
	| DatabaseMessageExtraTextFile
	| DatabaseMessageExtraAudioFile
	| DatabaseMessageExtraVideoFile
	| DatabaseMessageExtraPdfFile
	| DatabaseMessageExtraMcpPrompt
	| DatabaseMessageExtraMcpResource
	| DatabaseMessageExtraLegacyContext;

/** One server-reported reading of how full the context is. */
export interface ContextUsage {
	/** Prompt tokens evaluated for the request. */
	prompt_n: number;
	/** Prompt tokens reused from the cache. */
	cache_n: number;
	/** Tokens generated since, reasoning and tool calls included. */
	predicted_n: number;
}

/** A tool call of an Agent Service run as its reply shows it: shortened, without typed text or pictures. */
export interface AgentReplyCall {
	id: string;
	name: string;
	/** JSON, cut when it is long. */
	args: string;
	/** Missing while the call runs, and for one that was stopped. */
	result?: string;
}

/** One step of an Agent Service run: what the model thought, said and called before it went on. */
export interface AgentReplyStep {
	calls?: AgentReplyCall[];
	reasoning?: string;
	text?: string;
}

export interface DatabaseMessage {
	id: string;
	convId: string;
	type: ChatMessageType;
	timestamp: number;
	role: ChatRole;
	content: string;
	parent: string | null;
	/**
	 * @deprecated - left for backward compatibility
	 */
	thinking?: string;
	/** Reasoning content produced by the model (separate from visible content) */
	reasoningContent?: string;
	/** Serialized JSON array of tool calls made by assistant messages */
	toolCalls?: string;
	/** Chat completion id streamed by the server, used to target realtime control (e.g. end reasoning) */
	completionId?: string;
	/** Tool call ID for tool result messages (role: 'tool') */
	toolCallId?: string;
	/** Working directory the tool call ran with (sent via the x-tool-cwd header), stored per call so the UI can show it accurately even after the conversation cwd changes */
	toolCwd?: string;
	/** Internal flag marking a UI-generated message (e.g. a cwd change). The row is sent to the model as a "user" turn so chat templates accept it; the flag is only read by the renderer. */
	isSynthetic?: boolean;
	/** Steps a compaction node keeps as written before it, read by the model after its summary */
	kept?: number;
	/** What the tool calls a compaction node summarizes acted on, its earlier compactions' included */
	toolActivity?: ToolActivity;
	/** Linked durable Agent Service run ID (optional, zero IndexedDB migration needed). */
	agentRunId?: string;
	/** What the linked run thought and said in its steps before the one in `content`, for reading only. */
	agentSteps?: AgentReplyStep[];
	/** What the step in `content` called, for reading only. */
	agentCalls?: AgentReplyCall[];
	/**
	 * For a reply below a message sent to a run at work: the step of the run it goes on with, once the
	 * model has read that message. The steps before belong to the replies above.
	 */
	agentStepsFrom?: number;
	/** Deterministic event key inside a managed run to prevent duplicate message mirroring on SSE replay. */
	agentStepKey?: string;
	/** The user stopped this reply while it streamed. False once it was continued to its end. */
	stopped?: boolean;
	/** The context the linked Agent Service run last measured, so its size survives a reload and the next run. */
	contextUsage?: ContextUsage;
	children: string[];
	extra?: DatabaseMessageExtra[];
	timings?: ChatMessageTimings;
	model?: string;
}

export type ExportedConversation = {
	conv: DatabaseConversation;
	/** The conversation's group, so an import elsewhere can sort it into one of that name. */
	group?: Pick<Group, 'id' | 'name'>;
	messages: DatabaseMessage[];
};

export type ExportedConversations = ExportedConversation | ExportedConversation[];
