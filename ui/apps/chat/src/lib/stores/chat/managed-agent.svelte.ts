import { MessageRole, MessageType, ServerToolType, ToolSource } from '#lib/enums/index.ts';
import {
	AGENT_SERVICE_URL_STORAGE_KEY,
	AgentServiceClient,
	DEFAULT_AGENT_SERVICE_URL,
	type AgentArtifactQueryMode,
	type AgentArtifactQueryResult,
	type AgentClarificationAnswerEntry,
	type AgentContextBreakdown,
	type AgentMcpDiscoveryStatus,
	type AgentGrantOffer,
	type AgentMemoryScope,
	type AgentProviderRecord,
	type AgentRevertResult,
	type AgentRunDetail,
	type AgentRunEvent,
	type AgentServiceHealth,
	type AgentStallAdvisory,
	type AgentSteeringItem,
	type AgentToolProfileName
} from '#lib/services/agent-service.client.ts';
import { ChatService } from '#lib/services/chat.service.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { permissionsStore } from '#lib/stores/permissions.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type { DatabaseMessage } from '#lib/types/index.ts';
import { notifyAgentAttention } from '#lib/utils/agent-notifications.ts';
import {
	buildServiceContextBudget,
	buildServiceInferenceParams,
	type ComposerMode,
	parseImageDataUrl,
	resolveManagedPermissionMode
} from '#lib/utils/managed-agent-params.ts';
import { browser } from '$app/env';
import { SvelteMap } from 'svelte/reactivity';

const COMPOSER_MODE_KEY = 'llama_composer_mode';
const MEMORY_TOGGLE_KEY = 'llama_agent_enable_memory';
const VERIFY_TOGGLE_KEY = 'llama_agent_verify_enabled';
const TOOL_PROFILE_KEY = 'llama_agent_tool_profile';
const PENDING_DELETES_KEY = 'llama_agent_pending_conv_deletes';
const DESKTOP_NOTIFY_KEY = 'llama_agent_desktop_notify';
const CHIME_NOTIFY_KEY = 'llama_agent_chime_notify';
const WORKSPACE_PANEL_WIDTH_KEY = 'llama_workspace_panel_width';

export type WorkspacePanelTab = 'plan' | 'changes' | 'artifacts' | 'activity';

function loadPanelWidth(): number {
	if (!browser) return 420;

	try {
		const raw = Number(localStorage.getItem(WORKSPACE_PANEL_WIDTH_KEY));

		return Number.isFinite(raw) ? Math.max(320, Math.min(680, Math.round(raw))) : 420;
	} catch {
		return 420;
	}
}

export interface ManagedConvState {
	runId: string;
	branchMessageId: string;
	detail: AgentRunDetail | null;
	lastSeq: number;
	disconnected: boolean;
	error: string | null;
	liveText: string;
	liveReasoning: string;
	livePhase: 'inferring' | 'tool' | null;
	mcpWarning: string | null;
	revertConflict: AgentRevertResult | null;
	stallAdvisory: AgentStallAdvisory | null;
	artifactPreview: { id: string; name: string; content: string; meta?: AgentArtifactQueryResult } | null;
}

function isTerminalStatus(status: string): boolean {
	return status === 'completed' || status === 'failed' || status === 'cancelled';
}

function isLiveStatus(status: string): boolean {
	return (
		status === 'queued' ||
		status === 'running' ||
		status === 'waiting_input' ||
		status === 'waiting_approval'
	);
}

class ManagedAgentStore {
	private client: AgentServiceClient;
	private streams = new Map<string, () => void>();
	private reconnectTimers = new Map<string, ReturnType<typeof setTimeout>>();
	private syncedStepKeys = new Map<string, Set<string>>();
	private lastConvIdByRun = new Map<string, string>();
	private deletionRegistered = false;

	composerMode = $state<ComposerMode>('chat');
	enableMemory = $state<boolean>(false);
	verifyEnabled = $state<boolean>(false);
	toolProfile = $state<AgentToolProfileName>('adaptive');
	providers = $state<AgentProviderRecord[]>([]);
	providersLoading = $state<boolean>(false);
	providersError = $state<string | null>(null);
	serviceOnline = $state<boolean | null>(null);
	health = $state<AgentServiceHealth | null>(null);
	mcpStatus = $state<AgentMcpDiscoveryStatus | null>(null);
	panelOpen = $state<boolean>(false);
	panelTab = $state<WorkspacePanelTab>('plan');
	panelWidth = $state<number>(loadPanelWidth());
	contextBreakdownByConv = new SvelteMap<string, AgentContextBreakdown>();
	contextErrorByConv = new SvelteMap<string, string>();
	statesByConv = new SvelteMap<string, ManagedConvState>();
	private flushingDeletes = false;
	private readonly attachEpochByConv = new Map<string, number>();
	private readonly launchingConvs = new Set<string>();

	private bumpAttachEpoch(convId: string): number {
		const next = (this.attachEpochByConv.get(convId) ?? 0) + 1;

		this.attachEpochByConv.set(convId, next);
		return next;
	}

	constructor() {
		let initialUrl = DEFAULT_AGENT_SERVICE_URL;

		if (browser) {
			try {
				initialUrl = localStorage.getItem(AGENT_SERVICE_URL_STORAGE_KEY) || DEFAULT_AGENT_SERVICE_URL;
				const savedMode = localStorage.getItem(COMPOSER_MODE_KEY);

				if (savedMode === 'chat' || savedMode === 'agent' || savedMode === 'plan') {
					this.composerMode = savedMode;
				}

				this.enableMemory = localStorage.getItem(MEMORY_TOGGLE_KEY) === '1';
				this.verifyEnabled = localStorage.getItem(VERIFY_TOGGLE_KEY) === '1';
				const savedProfile = localStorage.getItem(TOOL_PROFILE_KEY);

				if (
					savedProfile === 'full' ||
					savedProfile === 'adaptive' ||
					savedProfile === 'auto' ||
					savedProfile === 'coding' ||
					savedProfile === 'research' ||
					savedProfile === 'writing' ||
					savedProfile === 'desktop' ||
					savedProfile === 'rea'
				) {
					this.toolProfile = savedProfile;
				}
			} catch {
				// ignore storage restrictions
			}
		}

		this.client = new AgentServiceClient(initialUrl);
		this.registerDeletionSync();
		if (browser) void this.flushPendingDeletes();
	}

	private readPendingDeletes(): string[] {
		if (!browser) return [];

		try {
			const raw = localStorage.getItem(PENDING_DELETES_KEY);
			const parsed = raw ? (JSON.parse(raw) as unknown) : [];

			return Array.isArray(parsed) ? parsed.filter((x): x is string => typeof x === 'string') : [];
		} catch {
			return [];
		}
	}

	private writePendingDeletes(ids: string[]): void {
		if (!browser) return;

		try {
			const unique = [...new Set(ids)];

			if (unique.length === 0) localStorage.removeItem(PENDING_DELETES_KEY);
			else localStorage.setItem(PENDING_DELETES_KEY, JSON.stringify(unique));
		} catch {
			// ignore storage restrictions
		}
	}

	private enqueuePendingDeletes(convIds: string[]): void {
		const cur = this.readPendingDeletes();

		this.writePendingDeletes([...cur, ...convIds]);
	}

	async flushPendingDeletes(): Promise<void> {
		if (!browser || this.flushingDeletes) return;

		const pending = this.readPendingDeletes();

		if (pending.length === 0) return;

		this.flushingDeletes = true;
		const remaining: string[] = [];

		try {
			for (const id of pending) {
				try {
					await this.client.deleteConversationRuns(id);
				} catch (err) {
					const status = (err as { status?: number })?.status;

					// 404 means already absent on service; anything else stays queued for retry
					if (status !== 404) {
						remaining.push(id);
					}
				}
			}

			this.writePendingDeletes(remaining);
		} finally {
			this.flushingDeletes = false;
		}
	}

	private registerDeletionSync(): void {
		if (!browser || this.deletionRegistered) return;

		this.deletionRegistered = true;
		conversationsStore.onConversationsDeleted((convIds) => {
			for (const convId of convIds) {
				this.stopConvStream(convId);
				this.statesByConv.delete(convId);
			}

			this.enqueuePendingDeletes(convIds);
			void this.flushPendingDeletes();
		});
	}

	setEnableMemory(enabled: boolean): void {
		this.enableMemory = enabled;

		if (browser) {
			try {
				localStorage.setItem(MEMORY_TOGGLE_KEY, enabled ? '1' : '0');
			} catch {
				// ignore
			}
		}
	}

	setVerifyEnabled(enabled: boolean): void {
		this.verifyEnabled = enabled;

		if (browser) {
			try {
				localStorage.setItem(VERIFY_TOGGLE_KEY, enabled ? '1' : '0');
			} catch {
				// ignore
			}
		}
	}

	setToolProfile(profile: AgentToolProfileName): void {
		this.toolProfile = profile;

		if (browser) {
			try {
				localStorage.setItem(TOOL_PROFILE_KEY, profile);
			} catch {
				// ignore
			}
		}
	}

	setComposerMode(mode: ComposerMode): void {
		this.composerMode = mode;

		if (browser) {
			try {
				localStorage.setItem(COMPOSER_MODE_KEY, mode);
			} catch {
				// ignore
			}
		}

		if (mode !== 'chat') {
			void this.checkHealth();
		}
	}

	shouldHandleMode(): boolean {
		return this.composerMode === 'agent' || this.composerMode === 'plan';
	}

	stateFor(convId: string | undefined | null): ManagedConvState | null {
		if (!convId) return null;

		return this.statesByConv.get(convId) ?? null;
	}

	hasActiveRun(convId: string): boolean {
		const st = this.statesByConv.get(convId);

		if (!st?.detail) return false;

		return !isTerminalStatus(st.detail.run.status);
	}

	async checkHealth(): Promise<AgentServiceHealth | null> {
		try {
			const h = await this.client.getHealth();

			this.health = h;
			this.mcpStatus = h.mcp ?? this.mcpStatus;
			this.serviceOnline = true;
			void this.flushPendingDeletes();

			return h;
		} catch {
			this.health = null;
			this.serviceOnline = false;

			return null;
		}
	}

	private patchConvState(convId: string, patch: Partial<ManagedConvState>): ManagedConvState {
		const existing = this.statesByConv.get(convId);
		const next: ManagedConvState = existing
			? { ...existing, ...patch }
			: {
					artifactPreview: null,
					branchMessageId: '',
					detail: null,
					disconnected: false,
					error: null,
					lastSeq: 0,
					livePhase: null,
					liveReasoning: '',
					liveText: '',
					mcpWarning: null,
					revertConflict: null,
					runId: '',
					stallAdvisory: null,
					...patch
				};

		this.statesByConv.set(convId, next);

		return next;
	}

	private stopConvStream(convId: string): void {
		this.streams.get(convId)?.();
		this.streams.delete(convId);
		const timer = this.reconnectTimers.get(convId);

		if (timer) {
			clearTimeout(timer);
			this.reconnectTimers.delete(convId);
		}
	}

	private async prepareHistoryForService(
		branchMessages: DatabaseMessage[],
		effectiveModel: string | null | undefined,
		workspacePath: string
	): Promise<unknown[]> {
		const normalized = await ChatService.normalizeMessagesForApi(branchMessages, effectiveModel ?? undefined);
		const prepared: unknown[] = [];

		for (const msg of normalized) {
			if (!Array.isArray(msg.content)) {
				prepared.push(msg);
				continue;
			}

			const parts: unknown[] = [];

			for (const part of msg.content) {
				if (part.type === 'image_url' && part.image_url?.url) {
					const parsed = parseImageDataUrl(part.image_url.url);

					if (parsed) {
						const att = await this.client.uploadAttachment({
							dataBase64: parsed.dataBase64,
							mimeType: parsed.mimeType,
							name: 'chat-image',
							workspacePath
						});

						parts.push({ attachmentId: att.id, type: 'agent_attachment' });
						continue;
					}
				}

				parts.push(part);
			}

			prepared.push({ ...msg, content: parts });
		}

		return prepared;
	}

	async sendManagedMessage(params: {
		convId: string;
		assistantMessage: DatabaseMessage;
		branchMessages: DatabaseMessage[];
		effectiveModel: string | null | undefined;
		apiOptions: Record<string, unknown>;
		mode: 'agent' | 'plan';
	}): Promise<void> {
		const { apiOptions, assistantMessage, branchMessages, convId, effectiveModel, mode } = params;

		const desiredRunMode = mode === 'plan' ? 'plan' : 'execute';
		// Single authoritative owner per (conversation, branch, mode): only steer a LIVE run
		// that belongs to the current message branch AND matches the requested mode.
		const existing = this.statesByConv.get(convId);
		const sameBranch =
			Boolean(existing?.branchMessageId) &&
			branchMessages.some((m) => m.id === existing?.branchMessageId);

		if (existing?.detail && sameBranch && isLiveStatus(existing.detail.run.status)) {
			if (existing.detail.run.mode !== desiredRunMode) {
				const errMsg = `Cannot send ${desiredRunMode === 'plan' ? 'Plan' : 'Agent'} instructions into an active ${existing.detail.run.mode === 'plan' ? 'Plan' : 'Agent'} run on this branch. Pause or cancel the active run, or switch to another branch.`;

				// Drop the unused empty placeholder message on refusal
				if (!assistantMessage.content?.trim()) {
					await DatabaseService.deleteMessage(assistantMessage.id).catch(() => {});
					const idx = conversationsStore.findMessageIndex(assistantMessage.id);

					if (idx >= 0) {
						conversationsStore.activeMessages.splice(idx, 1);
					}
				}

				throw new Error(errMsg);
			}

			const lastUser = [...branchMessages].reverse().find((m) => m.role === MessageRole.USER);
			const text = lastUser?.content?.trim() || 'Follow-up instruction with attachment.';
			const convCwd =
				conversationsStore.activeConversation?.id === convId
					? conversationsStore.activeConversation.cwd
					: undefined;
			const wsPath = convCwd?.trim() || existing.detail.run.workspacePath;
			let steerParts: unknown[] | undefined;

			if (lastUser) {
				const prepared = await this.prepareHistoryForService([lastUser], effectiveModel, wsPath);
				const firstPrepared = prepared[0] as { content?: unknown } | undefined;

				if (Array.isArray(firstPrepared?.content)) {
					steerParts = firstPrepared.content;
				}
			}

			await this.steer(convId, text, 'next_turn', steerParts);
			await DatabaseService.updateMessage(assistantMessage.id, {
				agentRunId: existing.runId,
				content: `[Queued as steering instruction on active run ${existing.runId}]`
			});
			const idx = conversationsStore.findMessageIndex(assistantMessage.id);

			if (idx >= 0) {
				conversationsStore.updateMessageAtIndex(idx, {
					agentRunId: existing.runId,
					content: `[Queued as steering instruction on active run ${existing.runId}]`
				});
			}

			return;
		}

		this.launchingConvs.add(convId);
		this.bumpAttachEpoch(convId);

		try {
			const h = await this.checkHealth();

			if (!h) {
				const errMsg =
					'Local Agent Service is offline. Start it via start-router.ps1 (default) or agent-service.ps1 -Action Start, or switch to Chat mode.';

				this.patchConvState(convId, { disconnected: true, error: errMsg });
				throw new Error(errMsg);
			}

			const convCwd = conversationsStore.activeConversation?.id === convId
				? conversationsStore.activeConversation.cwd
				: undefined;
			const resolvedWorkspace =
				convCwd?.trim() || (await toolsStore.resolveServerHome()) || '';

			if (!resolvedWorkspace) {
				throw new Error(
					'Select a working directory (/cwd) before launching an Agent or Plan run.'
				);
			}

			const lastUser = [...branchMessages].reverse().find((m) => m.role === MessageRole.USER);
			const goal = lastUser?.content?.trim() || 'Continue the task.';
			const historyMessages = await this.prepareHistoryForService(
				branchMessages,
				effectiveModel,
				resolvedWorkspace
			);
			const inferenceParams = buildServiceInferenceParams(apiOptions);
			const maxCtx = effectiveModel
				? modelsStore.contextSizeOf(effectiveModel)
				: modelsStore.activeContextSize;
			const contextBudget = buildServiceContextBudget(
				settingsStore.config,
				maxCtx ?? 131072,
				apiOptions
			);
			const disabledTools = [...conversationsStore.preferences.getDisabledTools()];
			const disabledToolCategories = [
				...conversationsStore.preferences.getDisabledToolCategories()
			];
			const permissionMode = resolveManagedPermissionMode(
				permissionsStore.mode,
				conversationsStore.preferences.permissionMode()
			);
			const alwaysAllowedTools = [...permissionsStore.tools];
			const enableMcpTools =
				!disabledToolCategories.includes(ToolSource.MCP) &&
				(conversationsStore.preferences.areServerToolsOn() ||
					toolsStore.enabledProviders.length > 0 ||
					toolsStore.hasServerToolsOfType(ServerToolType.MCP));
			const notifyOnWait = browser && localStorage.getItem(DESKTOP_NOTIFY_KEY) === '1';

			await this.client.ensureSession();
			const res = await this.client.createRun({
				alwaysAllowedTools,
				branchMessageId: assistantMessage.id,
				clientRequestId: `conv_${convId}_${assistantMessage.id}`,
				contextBudget,
				conversationId: convId,
				disabledToolCategories,
				disabledTools,
				enableMcpTools,
				enableMemory: this.enableMemory,
				goal,
				historyMessages,
				inferenceParams,
				mode: desiredRunMode,
				model: effectiveModel ?? undefined,
				notifyOnWait,
				permissionMode,
				policyOverride: { ...permissionsStore.policy },
				toolProfile: this.toolProfile,
				verifyEnabled: desiredRunMode === 'execute' ? this.verifyEnabled : false,
				workspacePath: resolvedWorkspace
			});

			await DatabaseService.updateMessage(assistantMessage.id, {
				agentRunId: res.run.id,
				agentStepKey: `${res.run.id}:root`
			});

			if (conversationsStore.activeConversation?.id === convId) {
				const idx = conversationsStore.findMessageIndex(assistantMessage.id);

				if (idx >= 0) {
					conversationsStore.updateMessageAtIndex(idx, {
						agentRunId: res.run.id,
						agentStepKey: `${res.run.id}:root`
					});
				}
			}

			this.lastConvIdByRun.set(res.run.id, convId);
			this.patchConvState(convId, {
				branchMessageId: assistantMessage.id,
				disconnected: false,
				error: null,
				lastSeq: 0,
				liveReasoning: '',
				liveText: '',
				mcpWarning: null,
				revertConflict: null,
				runId: res.run.id
			});
			await this.reloadAndSync(convId, res.run.id);
			this.startConvStream(convId, res.run.id, 0);
		} finally {
			this.launchingConvs.delete(convId);
		}
	}

	async reattachConversation(convId: string, branchMessageIds?: string[]): Promise<void> {
		if (!convId || this.launchingConvs.has(convId)) return;

		const epoch = this.attachEpochByConv.get(convId) ?? 0;
		const msgs =
			conversationsStore.activeConversation?.id === convId
				? conversationsStore.activeMessages
				: await DatabaseService.getConversationMessages(convId);

		if (this.launchingConvs.has(convId) || (this.attachEpochByConv.get(convId) ?? 0) !== epoch) {
			return;
		}

		const branchSet = new Set(branchMessageIds ?? msgs.map((m) => m.id));
		const branchMsgs = msgs.filter((m) => branchSet.has(m.id));
		const lastLinked = [...branchMsgs].reverse().find((m) => Boolean(m.agentRunId));
		const h = await this.checkHealth();

		if (this.launchingConvs.has(convId) || (this.attachEpochByConv.get(convId) ?? 0) !== epoch) {
			return;
		}

		if (!h) {
			if (lastLinked?.agentRunId) {
				this.patchConvState(convId, {
					branchMessageId: lastLinked.id,
					disconnected: true,
					error: 'Agent Service is offline; reconnect to resume or inspect this managed run.',
					runId: lastLinked.agentRunId
				});
			} else {
				this.stopConvStream(convId);
				this.statesByConv.delete(convId);
			}

			return;
		}

		let targetRunId = lastLinked?.agentRunId ?? null;
		let branchMsgId = lastLinked?.id ?? '';

		if (!targetRunId) {
			try {
				const runs = await this.client.listRuns(20, convId);

				if (
					this.launchingConvs.has(convId) ||
					(this.attachEpochByConv.get(convId) ?? 0) !== epoch
				) {
					return;
				}

				const matching = runs.find(
					(r) => r.branchMessageId && branchSet.has(r.branchMessageId)
				);

				if (matching) {
					targetRunId = matching.id;
					branchMsgId = matching.branchMessageId ?? '';
				}
			} catch {
				return;
			}
		}

		if (!targetRunId) {
			// Branch has no managed run: clear any panel left over from another branch
			this.stopConvStream(convId);
			this.statesByConv.delete(convId);
			return;
		}

		this.lastConvIdByRun.set(targetRunId, convId);
		const current = this.statesByConv.get(convId);

		if (current?.runId === targetRunId && this.streams.has(convId)) return;

		if (
			current?.runId &&
			current.runId !== targetRunId &&
			branchSet.has(current.branchMessageId) &&
			(this.streams.has(convId) || (current.detail && isLiveStatus(current.detail.run.status)))
		) {
			return;
		}

		this.patchConvState(convId, {
			branchMessageId: branchMsgId,
			disconnected: false,
			error: null,
			runId: targetRunId
		});
		await this.reloadAndSync(convId, targetRunId);
		const detail = this.statesByConv.get(convId)?.detail;

		if (detail && !isTerminalStatus(detail.run.status)) {
			this.startConvStream(convId, targetRunId, detail.run.lastSeq);
		}
	}

	private async reloadAndSync(convId: string, runId: string): Promise<void> {
		try {
			const detail = await this.client.getRun(runId);
			const cur = this.statesByConv.get(convId);

			if (cur && cur.runId !== runId) return;

			this.patchConvState(convId, {
				branchMessageId:
					detail.run.branchMessageId || cur?.branchMessageId || '',
				detail,
				disconnected: false,
				error: detail.run.errorText ?? null,
				lastSeq: Math.max(cur?.lastSeq ?? 0, detail.run.lastSeq),
				runId
			});
			await this.syncAssistantMessageFromDetail(convId, detail);
		} catch (err) {
			const cur = this.statesByConv.get(convId);

			if (cur && cur.runId !== runId) return;

			this.patchConvState(convId, {
				disconnected: true,
				error: err instanceof Error ? err.message : 'Unable to fetch managed run'
			});
		}
	}

	private async syncAssistantMessageFromDetail(
		convId: string,
		detail: AgentRunDetail
	): Promise<void> {
		const targetMsgId =
			detail.run.branchMessageId || this.statesByConv.get(convId)?.branchMessageId;

		if (!targetMsgId) return;

		let lastNormalUserIdx = -1;

		for (let i = detail.run.messages.length - 1; i >= 0; i--) {
			const m = detail.run.messages[i];

			if (m.role !== 'user') continue;

			const rawText =
				typeof m.content === 'string'
					? m.content
					: Array.isArray(m.content)
						? m.content
								.map((p) => {
									const rec = p as { type?: string; text?: string };

									return rec.type === 'text' && typeof rec.text === 'string' ? rec.text : '';
								})
								.join(' ')
						: '';
			const trimmed = rawText.trim();

			if (
				trimmed.startsWith('[Steering:') ||
				trimmed.startsWith('[Follow-up]') ||
				trimmed.startsWith('[Loop Guard resolved]') ||
				/^Plan revision \d+ approved\./.test(trimmed)
			) {
				continue;
			}

			lastNormalUserIdx = i;
			break;
		}

		const runMessages =
			lastNormalUserIdx >= 0 ? detail.run.messages.slice(lastNormalUserIdx + 1) : detail.run.messages;
		const assistantMsgs = runMessages.filter((m) => m.role === 'assistant');
		const lastAssistant = assistantMsgs[assistantMsgs.length - 1];
		const textContent =
			typeof lastAssistant?.content === 'string' ? lastAssistant.content : '';
		const reasoningContent =
			typeof (lastAssistant as { reasoning_content?: unknown } | undefined)?.reasoning_content ===
			'string'
				? String((lastAssistant as { reasoning_content?: string }).reasoning_content)
				: undefined;
		const st = this.statesByConv.get(convId);
		const visibleContent =
			textContent ||
			st?.liveText ||
			(detail.run.status === 'waiting_approval'
				? `Waiting for approval (${detail.run.currentAction ?? 'action'}).`
				: detail.run.status === 'waiting_input'
					? 'Waiting for your answer.'
					: detail.run.status === 'failed'
						? `Run failed: ${detail.run.errorText ?? 'unknown error'}`
						: '');
		const updates: Partial<DatabaseMessage> = {
			agentRunId: detail.run.id,
			content: visibleContent
		};

		if (reasoningContent || st?.liveReasoning) {
			updates.reasoningContent = reasoningContent || st?.liveReasoning;
		}

		if (conversationsStore.activeConversation?.id === convId) {
			const idx = conversationsStore.findMessageIndex(targetMsgId);

			if (idx >= 0) {
				conversationsStore.updateMessageAtIndex(idx, updates);
			}
		}

		await DatabaseService.updateMessage(targetMsgId, updates).catch(() => {});
	}

	private startConvStream(convId: string, runId: string, afterSeq: number): void {
		this.stopConvStream(convId);
		const unsub = this.client.subscribeEvents(runId, afterSeq, {
			onError: () => {
				this.stopConvStream(convId);
				this.patchConvState(convId, {
					disconnected: true,
					error: 'Live event stream disconnected. Reconnecting...'
				});
				const timer = setTimeout(() => {
					const st = this.statesByConv.get(convId);

					if (st && st.runId === runId) {
						void this.reloadAndSync(convId, runId).then(() => {
							const d = this.statesByConv.get(convId)?.detail;

							if (d && !isTerminalStatus(d.run.status)) {
								this.startConvStream(convId, runId, this.statesByConv.get(convId)?.lastSeq ?? 0);
							}
						});
					}
				}, 2500);

				this.reconnectTimers.set(convId, timer);
			},
			onEvent: (event: AgentRunEvent) => {
				const st = this.statesByConv.get(convId);

				if (!st || event.seq <= st.lastSeq) return;

				const seen = this.syncedStepKeys.get(runId) ?? new Set<string>();
				const stepKey = `${runId}:${event.seq}:${event.type}`;

				if (seen.has(stepKey)) return;

				seen.add(stepKey);
				this.syncedStepKeys.set(runId, seen);

				if (event.type === 'assistant.text_delta') {
					const liveText = st.liveText + String(event.payload.delta ?? '');

					this.patchConvState(convId, { lastSeq: event.seq, livePhase: 'inferring', liveText });
					const targetMsgId = st.branchMessageId;

					if (targetMsgId && conversationsStore.activeConversation?.id === convId) {
						const idx = conversationsStore.findMessageIndex(targetMsgId);

						if (idx >= 0) conversationsStore.updateMessageAtIndex(idx, { content: liveText });
					}

					return;
				}

				if (event.type === 'assistant.reasoning_delta') {
					const liveReasoning = st.liveReasoning + String(event.payload.delta ?? '');

					this.patchConvState(convId, {
						lastSeq: event.seq,
						livePhase: 'inferring',
						liveReasoning
					});
					const targetMsgId = st.branchMessageId;

					if (targetMsgId && conversationsStore.activeConversation?.id === convId) {
						const idx = conversationsStore.findMessageIndex(targetMsgId);

						if (idx >= 0) {
							conversationsStore.updateMessageAtIndex(idx, { reasoningContent: liveReasoning });
						}
					}

					return;
				}

				if (event.type === 'mcp.discovery_warning') {
					this.patchConvState(convId, {
						lastSeq: event.seq,
						mcpWarning: String(event.payload.message ?? event.payload.error ?? 'MCP unavailable')
					});
					return;
				}

				if (event.type === 'run.stall_advisory') {
					const adv = event.payload.advisory as AgentStallAdvisory | undefined;

					this.patchConvState(convId, {
						lastSeq: event.seq,
						stallAdvisory: adv ?? null
					});
					void this.reloadAndSync(convId, runId);
					return;
				}

				if (event.type === 'run.stall_advisory_dismissed') {
					this.patchConvState(convId, {
						lastSeq: event.seq,
						stallAdvisory: null
					});
					return;
				}

				this.patchConvState(convId, { lastSeq: event.seq });

				if (browser) {
					const desktopEnabled = localStorage.getItem(DESKTOP_NOTIFY_KEY) === '1';
					const chimeEnabled = localStorage.getItem(CHIME_NOTIFY_KEY) === '1';
					const opts = { chimeEnabled, dedupeKey: stepKey, desktopEnabled };

					if (event.type === 'decision.created') {
						const dec = event.payload.decision as { kind?: string } | undefined;

						notifyAgentAttention(
							dec?.kind === 'clarification' ? 'clarification_needed' : 'approval_needed',
							opts
						);
					} else if (event.type === 'run.completed') {
						notifyAgentAttention('completed', opts);
					} else if (event.type === 'run.failed') {
						notifyAgentAttention('failed', opts);
					} else if (event.type === 'guard.loop_paused') {
						notifyAgentAttention('loop_paused', opts);
					} else if (event.type === 'budget.exhausted') {
						notifyAgentAttention('budget_exhausted', opts);
					}
				}

				if (event.type === 'turn.started') {
					this.patchConvState(convId, { livePhase: 'inferring', liveReasoning: '', liveText: '' });
				} else if (event.type === 'tool.dispatched') {
					this.patchConvState(convId, { livePhase: 'tool' });
				} else if (
					event.type === 'assistant.message' ||
					event.type === 'run.completed' ||
					event.type === 'run.failed' ||
					event.type === 'run.cancelled' ||
					event.type === 'run.paused'
				) {
					this.patchConvState(convId, { livePhase: null });
				}

				if (
					event.type === 'assistant.message' ||
					event.type === 'decision.created' ||
					event.type === 'decision.resolved' ||
					event.type === 'plan.updated' ||
					event.type === 'plan.approved' ||
					event.type === 'tool.result' ||
					event.type === 'file.snapshotted' ||
					event.type === 'turn.reverted' ||
					event.type === 'turn.revert_recovered' ||
					event.type === 'run.compacted' ||
					event.type === 'run.context_pruned' ||
					event.type === 'run.compaction_warning' ||
					event.type === 'run.completed' ||
					event.type === 'run.failed' ||
					event.type === 'run.cancelled' ||
					event.type === 'run.paused' ||
					event.type === 'run.resumed' ||
					event.type === 'budget.exhausted' ||
					event.type === 'verification.updated' ||
					event.type === 'tool_catalog.updated'
				) {
					void this.reloadAndSync(convId, runId);
				}

				if (
					event.type === 'run.completed' ||
					event.type === 'run.failed' ||
					event.type === 'run.cancelled'
				) {
					this.stopConvStream(convId);
				}
			},
			onOpen: () => {
				this.serviceOnline = true;
				this.patchConvState(convId, { disconnected: false });
				void this.flushPendingDeletes();
			}
		});

		this.streams.set(convId, unsub);
	}

	async approvePlan(convId: string): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st?.detail) return;

		await this.client.controlRun(st.runId, {
			action: 'approve_plan',
			expectedPlanRevision: st.detail.run.planRevision
		});
		await this.reloadAndSync(convId, st.runId);
		this.startConvStream(convId, st.runId, st.lastSeq);
	}

	async pause(convId: string): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.controlRun(st.runId, { action: 'pause' });
		await this.reloadAndSync(convId, st.runId);
	}

	async resume(convId: string): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.controlRun(st.runId, { action: 'resume' });
		await this.reloadAndSync(convId, st.runId);
		this.startConvStream(convId, st.runId, st.lastSeq);
	}

	async cancelRun(convId: string): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.controlRun(st.runId, { action: 'cancel' }).catch(() => {});
		this.stopConvStream(convId);
		await this.reloadAndSync(convId, st.runId);
	}

	async keepGoing(convId: string): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.controlRun(st.runId, { action: 'keep_going' });
		this.patchConvState(convId, { stallAdvisory: null });
		await this.reloadAndSync(convId, st.runId);
	}

	async retryWithEvidence(convId: string, guidance?: string): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.controlRun(st.runId, {
			action: 'retry_with_evidence',
			...(guidance?.trim() ? { message: guidance.trim() } : {})
		});
		this.patchConvState(convId, { stallAdvisory: null });
		await this.reloadAndSync(convId, st.runId);
		this.startConvStream(convId, st.runId, st.lastSeq);
	}

	async loadProviders(): Promise<AgentProviderRecord[]> {
		this.providersLoading = true;
		this.providersError = null;

		try {
			const list = await this.client.listProviders();

			this.providers = list;

			return list;
		} catch (err) {
			this.providersError = err instanceof Error ? err.message : 'Unable to load providers';

			return [];
		} finally {
			this.providersLoading = false;
		}
	}

	async toggleProvider(providerId: string, enabled: boolean): Promise<boolean> {
		try {
			const updated = await this.client.toggleProvider(providerId, enabled);

			this.providers = this.providers.map((p) => (p.id === providerId ? updated : p));
			this.providersError = null;

			return true;
		} catch (err) {
			this.providersError = err instanceof Error ? err.message : 'Failed to toggle provider';

			return false;
		}
	}

	async testProvider(providerId: string): Promise<AgentProviderRecord | null> {
		try {
			const updated = await this.client.testProvider(providerId);

			this.providers = this.providers.map((p) => (p.id === providerId ? updated : p));
			this.providersError = null;

			return updated;
		} catch (err) {
			this.providersError = err instanceof Error ? err.message : 'Failed to test provider';

			return null;
		}
	}

	async setProviderSecret(providerId: string, key: string, value: string): Promise<boolean> {
		try {
			const res = await this.client.setProviderSecret(providerId, key, value);

			this.providers = res.providers;
			this.providersError = null;

			return res.ok;
		} catch (err) {
			this.providersError = err instanceof Error ? err.message : 'Failed to save secret';

			return false;
		}
	}

	async deleteProviderSecret(providerId: string, key: string): Promise<boolean> {
		try {
			const res = await this.client.deleteProviderSecret(providerId, key);

			this.providers = res.providers;
			this.providersError = null;

			return res.deleted;
		} catch (err) {
			this.providersError = err instanceof Error ? err.message : 'Failed to delete secret';

			return false;
		}
	}

	async steer(
		convId: string,
		message: string,
		kind: AgentSteeringItem['kind'] = 'next_turn',
		parts?: unknown[]
	): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st || !message.trim()) return;

		await this.client.controlRun(st.runId, {
			action: 'steer',
			kind,
			message: message.trim(),
			...(parts && parts.length > 0 ? { parts } : {})
		});
		await this.reloadAndSync(convId, st.runId);
	}

	async resolveDecision(
		convId: string,
		decisionId: string,
		actionRevision: number,
		decision: 'approve' | 'deny',
		opts?: {
			reason?: string;
			acceptedHunks?: number[];
			editedMemory?: { content?: string; scope?: AgentMemoryScope };
			grant?: AgentGrantOffer['scope'];
		}
	): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.resolveDecision(st.runId, decisionId, {
			acceptedHunks: opts?.acceptedHunks,
			actionRevision,
			decision,
			editedMemory: opts?.editedMemory,
			grant: opts?.grant,
			reason: opts?.reason
		});
		await this.reloadAndSync(convId, st.runId);
	}

	async answerClarification(
		convId: string,
		decisionId: string,
		actionRevision: number,
		answers: AgentClarificationAnswerEntry[]
	): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.resolveDecision(st.runId, decisionId, {
			actionRevision,
			answer: { answers },
			decision: 'answer'
		});
		await this.reloadAndSync(convId, st.runId);
	}

	async revertTurn(
		convId: string,
		turnIndex: number,
		mode: 'check' | 'apply' | 'force' = 'apply'
	): Promise<AgentRevertResult | null> {
		const st = this.statesByConv.get(convId);

		if (!st) return null;

		const res = await this.client.revertTurn(st.runId, { mode, turnIndex });

		this.patchConvState(convId, {
			revertConflict: res.hasConflicts && mode !== 'force' ? res : null
		});
		await this.reloadAndSync(convId, st.runId);

		return res;
	}

	clearRevertConflict(convId: string): void {
		this.patchConvState(convId, { revertConflict: null });
	}

	async inspectArtifact(
		convId: string,
		artifactId: string,
		name: string,
		params?: { mode: AgentArtifactQueryMode; query?: string }
	): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		if (!params) {
			const res = await this.client.readArtifact(st.runId, artifactId, 0, 32768);

			this.patchConvState(convId, {
				artifactPreview: { content: res.content, id: artifactId, name }
			});
			return;
		}

		const queryArgs: Parameters<AgentServiceClient['queryArtifact']>[2] = { mode: params.mode };

		if (params.mode === 'search') queryArgs.query = params.query;
		else if (params.mode === 'regex') queryArgs.pattern = params.query;
		else if (params.mode === 'json_path') queryArgs.jsonPath = params.query || '$';
		else if (params.mode === 'symbol') queryArgs.symbol = params.query;
		const res = await this.client.queryArtifact(st.runId, artifactId, queryArgs);

		this.patchConvState(convId, {
			artifactPreview: { content: res.content, id: artifactId, meta: res, name }
		});
	}

	closeArtifactPreview(convId: string): void {
		this.patchConvState(convId, { artifactPreview: null });
	}

	async pinArtifact(convId: string, artifactId: string, pinned: boolean): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.pinArtifact(st.runId, artifactId, pinned);
		await this.reloadAndSync(convId, st.runId);
	}

	async reconnectMcp(convId?: string): Promise<AgentMcpDiscoveryStatus | null> {
		try {
			const mcp = await this.client.reconnectMcp();

			this.mcpStatus = mcp;

			if (this.health) {
				this.health = { ...this.health, mcp };
			}

			if (convId && mcp.status === 'ready') {
				this.patchConvState(convId, { mcpWarning: null });
			}

			return mcp;
		} catch {
			return null;
		}
	}

	async refreshMcpStatus(): Promise<AgentMcpDiscoveryStatus | null> {
		try {
			const mcp = await this.client.getMcpStatus();

			this.mcpStatus = mcp;
			if (this.health) this.health = { ...this.health, mcp };

			return mcp;
		} catch {
			return null;
		}
	}

	toggleWorkspacePanel(open?: boolean): void {
		this.panelOpen = open ?? !this.panelOpen;
	}

	setPanelWidth(width: number): void {
		const clamped = Math.max(320, Math.min(680, Math.round(width)));

		this.panelWidth = clamped;
		if (browser) {
			try {
				localStorage.setItem(WORKSPACE_PANEL_WIDTH_KEY, String(clamped));
			} catch {
				// ignore storage restrictions
			}
		}
	}

	async openWorkspaceTab(
		tab: WorkspacePanelTab,
		opts?: { convId?: string; artifactId?: string; artifactName?: string }
	): Promise<void> {
		this.panelTab = tab;
		this.panelOpen = true;
		if (opts?.convId && opts?.artifactId && opts?.artifactName) {
			await this.inspectArtifact(opts.convId, opts.artifactId, opts.artifactName);
		}
		if (opts?.convId && tab === 'activity') {
			void this.loadContextBreakdown(opts.convId);
		}
	}

	async loadContextBreakdown(convId: string): Promise<AgentContextBreakdown | null> {
		const st = this.statesByConv.get(convId);

		if (!st?.runId) return null;

		try {
			const data = await this.client.getRunContext(st.runId);

			this.contextBreakdownByConv.set(convId, data);
			this.contextErrorByConv.delete(convId);

			return data;
		} catch (err) {
			this.contextErrorByConv.set(
				convId,
				err instanceof Error ? err.message : 'Context breakdown unavailable'
			);

			return null;
		}
	}

	async updateContextItem(
		convId: string,
		action: 'pin' | 'unpin' | 'exclude' | 'restore',
		target: { messageIndex?: number; artifactId?: string }
	): Promise<AgentContextBreakdown | null> {
		const st = this.statesByConv.get(convId);

		if (!st?.runId) return null;

		const data = await this.client.updateRunContext(st.runId, { action, ...target });

		this.contextBreakdownByConv.set(convId, data);

		return data;
	}

	async triggerEmergencyStop(): Promise<void> {
		await this.client.triggerEmergencyStop('Triggered from inline chat panel');
		await this.checkHealth();
		for (const convId of this.statesByConv.keys()) {
			const st = this.statesByConv.get(convId);

			if (st?.runId) await this.reloadAndSync(convId, st.runId);
		}
	}

	async clearEmergencyStop(): Promise<void> {
		await this.client.clearEmergencyStop();
		await this.checkHealth();
	}
}

export const managedAgentStore = new ManagedAgentStore();
export { MessageType };
