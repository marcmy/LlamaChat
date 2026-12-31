import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import {
	MessageRole,
	MessageType,
	ReasoningOutcome,
	ServerToolType,
	ToolSource
} from '#lib/enums/index.ts';
import {
	AGENT_SERVICE_URL_STORAGE_KEY,
	type AgentArtifactQueryMode,
	type AgentArtifactQueryResult,
	type AgentClarificationAnswerEntry,
	type AgentContextBreakdown,
	type AgentGrantOffer,
	type AgentMcpDiscoveryStatus,
	type AgentMemoryScope,
	type AgentProviderRecord,
	type AgentRevertResult,
	type AgentRunActivity,
	type AgentRunDetail,
	type AgentRunEvent,
	AgentServiceClient,
	type AgentServiceHealth,
	type AgentStallAdvisory,
	type AgentSteeringItem,
	type AgentToolProfileName,
	DEFAULT_AGENT_SERVICE_URL,
	type DesktopProfile
} from '#lib/services/agent-service.client.ts';
import { ChatService } from '#lib/services/chat.service.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { followUpsStore } from '#lib/stores/chat/follow-ups.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { permissionsStore } from '#lib/stores/permissions.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import type { AgentReplyStep, ContextUsage } from '#lib/types/database.js';
import type { DatabaseMessage } from '#lib/types/index.ts';
import { notifyAgentAttention } from '#lib/utils/agent-notifications.ts';
import {
	buildServiceContextBudget,
	buildServiceInferenceParams,
	type ComposerMode,
	parseImageDataUrl,
	resolveManagedPermissionMode
} from '#lib/utils/managed-agent-params.ts';
import {
	isManagedNote,
	isSameStep,
	MANAGED_NOTES,
	managedCommand,
	type ManagedReplyState,
	managedReplyState,
	mergeReplySteps,
	pauseNote,
	pauseUpdates,
	replyStep,
	replySteps,
	runContextUsage,
	stepsAfterReading
} from '#lib/utils/managed-reply.ts';
import { normalizeFsPath } from '#lib/utils/tool-permission-policy.ts';
import { browser } from '$app/env';
import { SvelteMap } from 'svelte/reactivity';

const COMPOSER_MODE_KEY = 'llama_composer_mode';
/** How often a visible page asks whether the Agent Service runs, while Agent or Plan mode shows it. */
const HEALTH_CHECK_INTERVAL_MS = 5000;
const MEMORY_TOGGLE_KEY = 'llama_agent_enable_memory';
const VERIFY_TOGGLE_KEY = 'llama_agent_verify_enabled';
const TOOL_PROFILE_KEY = 'llama_agent_tool_profile';
const DESKTOP_PROFILE_KEY = 'llama_agent_desktop_profile';
const PENDING_DELETES_KEY = 'llama_agent_pending_conv_deletes';
const DESKTOP_NOTIFY_KEY = 'llama_agent_desktop_notify';
const CHIME_NOTIFY_KEY = 'llama_agent_chime_notify';
const WORKSPACE_PANEL_WIDTH_KEY = 'llama_workspace_panel_width';
/** Wait before a dropped event stream is opened again. */
const RECONNECT_DELAY_MS = 2500;
/** The service reports a live run's activity every few seconds: this long without any means the stream is dead. */
const STREAM_SILENCE_MS = 25_000;
/** An event older than this was replayed, so it is not worth a notification. */
const NOTIFY_MAX_AGE_MS = 15_000;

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
	/** What the run is doing now, as the service last reported it, and when that arrived here. */
	activity: AgentRunActivity | null;
	activityAt: number;
	detail: AgentRunDetail | null;
	lastSeq: number;
	disconnected: boolean;
	error: string | null;
	/** The step before the live one, until the run's stored messages have it. */
	finishedStep: AgentReplyStep | null;
	liveText: string;
	liveReasoning: string;
	livePhase: 'inferring' | 'tool' | null;
	mcpWarning: string | null;
	revertConflict: AgentRevertResult | null;
	stallAdvisory: AgentStallAdvisory | null;
	artifactPreview: {
		id: string;
		name: string;
		content: string;
		meta?: AgentArtifactQueryResult;
	} | null;
}

function isTerminalStatus(status: string): boolean {
	return status === 'completed' || status === 'failed' || status === 'cancelled';
}

/** A reply showing the steps of a run from `from` on, up to the next one. */
interface ReplyPart {
	from: number;
	id: string;
}

function replyParts(messages: DatabaseMessage[], runId: string, firstMsgId: string): ReplyPart[] {
	const later = messages.flatMap(({ agentRunId, agentStepsFrom, id }) =>
		agentRunId === runId && id !== firstMsgId && agentStepsFrom !== undefined
			? { from: agentStepsFrom, id }
			: []
	);

	return [{ from: 0, id: firstMsgId }, ...later.sort((a, b) => a.from - b.from)];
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
	composerMode = $state<ComposerMode>('chat');
	contextBreakdownByConv = new SvelteMap<string, AgentContextBreakdown>();
	contextErrorByConv = new SvelteMap<string, string>();
	/** Speed and care of Computer Use in new runs. 'standard' is how it worked before profiles. */
	desktopProfile = $state<DesktopProfile>('adaptive');
	enableMemory = $state<boolean>(false);
	health = $state<AgentServiceHealth | null>(null);

	mcpStatus = $state<AgentMcpDiscoveryStatus | null>(null);
	panelOpen = $state<boolean>(false);
	panelTab = $state<WorkspacePanelTab>('plan');
	panelWidth = $state<number>(loadPanelWidth());
	providers = $state<AgentProviderRecord[]>([]);
	providersError = $state<string | null>(null);
	providersLoading = $state<boolean>(false);
	serviceOnline = $state<boolean | null>(null);
	statesByConv = new SvelteMap<string, ManagedConvState>();
	toolProfile = $state<AgentToolProfileName>('adaptive');
	verifyEnabled = $state<boolean>(false);
	private readonly attachEpochByConv = new Map<string, number>();
	private client: AgentServiceClient;
	/** The reply each run writes to now. */
	private currentReplyOf = new SvelteMap<string, string>();
	private deletionRegistered = false;
	private flushingDeletes = false;
	private lastConvIdByRun = new Map<string, string>();
	private readonly launchingConvs = new Set<string>();
	/** Linked replies of a chat that is not open, by run. */
	private linkedOf = new Map<string, DatabaseMessage[]>();
	/** The replies a run's steps are shown in, by its first one: a message the model read begins a new one. */
	private partsOf = new Map<string, ReplyPart[]>();
	private reconnectTimers = new Map<string, ReturnType<typeof setTimeout>>();
	private silenceTimers = new Map<string, ReturnType<typeof setTimeout>>();
	/** By message: the steps of the run that writes it, those it compacted away included. */
	private stepsOf = new Map<string, AgentReplyStep[]>();
	private streams = new Map<string, () => void>();
	/** The steps last written to a reply that is complete. */
	private written = new Map<string, AgentReplyStep[]>();

	get serviceClient(): AgentServiceClient {
		return this.client;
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

	async cancelRun(convId: string): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.controlRun(st.runId, { action: 'cancel' }).catch(() => {});
		this.stopConvStream(convId);
		await this.reloadAndSync(convId, st.runId);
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

	async clearEmergencyStop(): Promise<void> {
		await this.client.clearEmergencyStop();
		await this.checkHealth();
	}

	clearRevertConflict(convId: string): void {
		this.patchConvState(convId, { revertConflict: null });
	}

	closeArtifactPreview(convId: string): void {
		this.patchConvState(convId, { artifactPreview: null });
	}

	constructor() {
		let initialUrl = DEFAULT_AGENT_SERVICE_URL;

		if (browser) {
			try {
				initialUrl =
					localStorage.getItem(AGENT_SERVICE_URL_STORAGE_KEY) || DEFAULT_AGENT_SERVICE_URL;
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

				const savedDesktop = localStorage.getItem(DESKTOP_PROFILE_KEY);

				if (
					savedDesktop === 'standard' ||
					savedDesktop === 'adaptive' ||
					savedDesktop === 'turbo' ||
					savedDesktop === 'precision'
				) {
					this.desktopProfile = savedDesktop;
				}
			} catch {
				// ignore storage restrictions
			}
		}

		this.client = new AgentServiceClient(initialUrl);
		this.registerDeletionSync();

		if (browser) void this.flushPendingDeletes();
	}

	/** How full the context is as run `runId` last measured it; undefined when this page does not know. */
	contextUsageOf(convId: string, runId: string): ContextUsage | undefined {
		return runContextUsage(runId, this.stateFor(convId));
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

	hasActiveRun(convId: string): boolean {
		const st = this.statesByConv.get(convId);

		if (!st?.detail) return false;

		return !isTerminalStatus(st.detail.run.status);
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

	async keepGoing(convId: string): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.controlRun(st.runId, { action: 'keep_going' });
		this.patchConvState(convId, { stallAdvisory: null });
		await this.reloadAndSync(convId, st.runId);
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

	/** Pauses once the step at work is finished, or with `now` at once. */
	async pause(convId: string, now = false): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.controlRun(st.runId, { action: 'pause', ...(now ? { now } : {}) });
		await this.reloadAndSync(convId, st.runId);
	}

	async pinArtifact(convId: string, artifactId: string, pinned: boolean): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.pinArtifact(st.runId, artifactId, pinned);
		await this.reloadAndSync(convId, st.runId);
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

				const matching = runs.find((r) => r.branchMessageId && branchSet.has(r.branchMessageId));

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
			activity: null,
			branchMessageId: branchMsgId,
			...(current?.runId === targetRunId ? {} : { detail: null }),
			disconnected: false,
			error: null,
			finishedStep: null,
			livePhase: null,
			liveReasoning: '',
			liveText: '',
			runId: targetRunId
		});
		await this.reloadAndSync(convId, targetRunId);
		const st = this.statesByConv.get(convId);

		if (st && st.runId === targetRunId && st.detail && !isTerminalStatus(st.detail.run.status)) {
			// from the turn's first event, so what it already streamed is shown again
			const after = st.activity?.turnSeq ? st.activity.turnSeq - 1 : st.detail.run.lastSeq;

			this.patchConvState(convId, { lastSeq: after });
			this.startConvStream(convId, targetRunId, after);
		}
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

	/** The state of a reply an Agent Service run writes, null for any other message. */
	replyStateOf(message: DatabaseMessage): ManagedReplyState | null {
		if (!message.agentRunId) return null;

		const current = this.currentReplyOf.get(message.agentRunId);

		// the run goes on in another reply, further down
		if (current && current !== message.id) {
			return {
				isLive: false,
				isStreaming: false,
				reasoning: ReasoningOutcome.COMPLETED,
				statusText: null
			};
		}

		return managedReplyState(message.agentRunId, this.stateFor(message.convId));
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
			grant?: AgentGrantOffer['scope'] | 'shell';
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

	async resume(convId: string): Promise<void> {
		const st = this.statesByConv.get(convId);

		if (!st) return;

		await this.client.controlRun(st.runId, { action: 'resume' });
		await this.reloadAndSync(convId, st.runId);
		this.startConvStream(convId, st.runId, st.lastSeq);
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

		if (existing?.detail && sameBranch) {
			const lastUser = [...branchMessages].reverse().find((m) => m.role === MessageRole.USER);
			const command = lastUser?.extra?.length ? null : managedCommand(lastUser?.content ?? '');
			const { status } = existing.detail.run;

			// also after the run paused or ended: it would start a new one with this as its task
			if (command === 'pause' || command === 'pause_now') {
				if (isLiveStatus(status)) await this.pause(convId, command === 'pause_now');

				const detail = this.statesByConv.get(convId)?.detail;

				await this.patchMessage(convId, assistantMessage.id, {
					agentRunId: existing.runId,
					agentStepKey: `${existing.runId}:pause`,
					content: detail ? pauseNote(detail) : MANAGED_NOTES.pausing
				});
				await this.reloadAndSync(convId, existing.runId);

				return;
			}

			if (command === 'resume' && existing.detail.pausing) {
				await this.resume(convId);
				await this.patchMessage(convId, assistantMessage.id, {
					agentRunId: existing.runId,
					agentStepKey: `${existing.runId}:resume`,
					agentStepsFrom: this.stepsOf.get(existing.branchMessageId)?.length ?? 0
				});
				await this.reloadAndSync(convId, existing.runId);

				return;
			}

			if (command === 'resume' && (status === 'paused' || status === 'interrupted')) {
				await this.reloadAndSync(convId, existing.runId);
				await this.patchMessage(convId, assistantMessage.id, {
					agentRunId: existing.runId,
					agentStepKey: `${existing.runId}:resume`,
					agentStepsFrom: this.stepsOf.get(existing.branchMessageId)?.length ?? 0
				});
				await this.resume(convId);

				return;
			}
		}

		// a new run would know only the texts of this chat, not what the paused one has read and done
		const chosenFolder =
			conversationsStore.activeConversation?.id === convId
				? conversationsStore.activeConversation.cwd?.trim()
				: undefined;
		const isHeld =
			existing?.detail?.run.mode === desiredRunMode &&
			(!chosenFolder ||
				normalizeFsPath(chosenFolder) === normalizeFsPath(existing.detail.run.workspacePath)) &&
			(existing.detail.run.status === 'paused' || existing.detail.run.status === 'interrupted');

		if (existing?.detail && sameBranch && (isHeld || isLiveStatus(existing.detail.run.status))) {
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

			const itemId = await this.steer(convId, text, 'next_turn', steerParts);

			await this.patchMessage(convId, assistantMessage.id, {
				agentRunId: existing.runId,
				...(itemId ? { agentStepKey: `${existing.runId}:steer:${itemId}` } : {}),
				content: MANAGED_NOTES.queued
			});

			if (isHeld) await this.resume(convId);

			// it may have been read in the meantime
			await this.reloadAndSync(convId, existing.runId);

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

			const convCwd =
				conversationsStore.activeConversation?.id === convId
					? conversationsStore.activeConversation.cwd
					: undefined;
			const resolvedWorkspace = convCwd?.trim() || (await toolsStore.resolveServerHome()) || '';

			if (!resolvedWorkspace) {
				throw new Error('Select a working directory (/cwd) before launching an Agent or Plan run.');
			}

			const lastUser = [...branchMessages].reverse().find((m) => m.role === MessageRole.USER);
			const goal = lastUser?.content?.trim() || 'Continue the task.';
			const historyMessages = await this.prepareHistoryForService(
				branchMessages,
				effectiveModel,
				resolvedWorkspace
			);
			const previous = await this.previousRun(convId, branchMessages, assistantMessage.id);
			const continueFrom = previous && {
				messages: await this.prepareHistoryForService(
					previous.since,
					effectiveModel,
					resolvedWorkspace
				),
				runId: previous.runId
			};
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
				contextBudget: { ...contextBudget, desktopProfile: this.desktopProfile },
				...(continueFrom ? { continueFrom } : {}),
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
			this.stopConvStream(convId);
			this.patchConvState(convId, {
				activity: null,
				branchMessageId: assistantMessage.id,
				// the previous run's details must not pass for this one's while they load
				detail: null,
				disconnected: false,
				error: null,
				finishedStep: null,
				lastSeq: 0,
				livePhase: null,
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

	setDesktopProfile(profile: DesktopProfile): void {
		this.desktopProfile = profile;

		if (browser) {
			try {
				localStorage.setItem(DESKTOP_PROFILE_KEY, profile);
			} catch {
				// ignore
			}
		}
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

	shouldHandleMode(): boolean {
		return this.composerMode === 'agent' || this.composerMode === 'plan';
	}

	stateFor(convId: string | undefined | null): ManagedConvState | null {
		if (!convId) return null;

		return this.statesByConv.get(convId) ?? null;
	}

	async steer(
		convId: string,
		message: string,
		kind: AgentSteeringItem['kind'] = 'next_turn',
		parts?: unknown[]
	): Promise<string | null> {
		const st = this.statesByConv.get(convId);

		if (!st || !message.trim()) return null;

		const { steering } = await this.client.controlRun(st.runId, {
			action: 'steer',
			kind,
			message: message.trim(),
			...(parts && parts.length > 0 ? { parts } : {})
		});

		await this.reloadAndSync(convId, st.runId);

		const sent = (steering ?? []).filter(({ content }) => content === message.trim());

		return sent.sort((a, b) => a.createdAt.localeCompare(b.createdAt)).at(-1)?.id ?? null;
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

	toggleWorkspacePanel(open?: boolean): void {
		this.panelOpen = open ?? !this.panelOpen;
	}

	async triggerEmergencyStop(): Promise<void> {
		await this.client.triggerEmergencyStop('Triggered from inline chat panel');
		await this.checkHealth();
		for (const convId of this.statesByConv.keys()) {
			const st = this.statesByConv.get(convId);

			if (st?.runId) await this.reloadAndSync(convId, st.runId);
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

	/**
	 * Keeps `serviceOnline` true to the service while a page shows it: asks at once, then every few
	 * seconds as long as the page is visible. The mode is remembered between visits, so without this
	 * a page opened in Agent mode called a running service offline until the mode was clicked.
	 */
	watchHealth(): () => void {
		let asking = false;

		const ask = async () => {
			if (asking || document.visibilityState === 'hidden') return;

			asking = true;
			await this.checkHealth();
			asking = false;
		};

		void ask();
		const timer = setInterval(() => void ask(), HEALTH_CHECK_INTERVAL_MS);
		const onVisible = () => void ask();

		document.addEventListener('visibilitychange', onVisible);

		return () => {
			clearInterval(timer);
			document.removeEventListener('visibilitychange', onVisible);
		};
	}

	private bumpAttachEpoch(convId: string): number {
		const next = (this.attachEpochByConv.get(convId) ?? 0) + 1;

		this.attachEpochByConv.set(convId, next);

		return next;
	}

	private enqueuePendingDeletes(convIds: string[]): void {
		const cur = this.readPendingDeletes();

		this.writePendingDeletes([...cur, ...convIds]);
	}

	/** The messages of a chat that belong to a run, with those they answer. */
	private async linkedMessages(convId: string, runId: string): Promise<DatabaseMessage[]> {
		const isOpen = conversationsStore.activeConversation?.id === convId;
		const cached = this.linkedOf.get(runId);

		if (!isOpen && cached) return cached;

		const all = isOpen
			? conversationsStore.activeMessages
			: await DatabaseService.getConversationMessages(convId).catch(() => []);
		const linked = all.filter((m) => m.agentRunId === runId);
		const asked = new Set(linked.map(({ parent }) => parent));
		const kept = all.filter((m) => m.agentRunId === runId || asked.has(m.id));

		this.linkedOf.set(runId, kept);

		return kept;
	}

	private patchConvState(convId: string, patch: Partial<ManagedConvState>): ManagedConvState {
		const existing = this.statesByConv.get(convId);
		const next: ManagedConvState = existing
			? { ...existing, ...patch }
			: {
					activity: null,
					activityAt: 0,
					artifactPreview: null,
					branchMessageId: '',
					detail: null,
					disconnected: false,
					error: null,
					finishedStep: null,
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

	private async patchMessage(
		convId: string,
		messageId: string,
		updates: Partial<DatabaseMessage>
	): Promise<void> {
		if (conversationsStore.activeConversation?.id === convId) {
			const idx = conversationsStore.findMessageIndex(messageId);

			if (idx >= 0) conversationsStore.updateMessageAtIndex(idx, updates);
		}

		await DatabaseService.updateMessage(messageId, updates).catch(() => {});
	}

	private async prepareHistoryForService(
		branchMessages: DatabaseMessage[],
		effectiveModel: string | null | undefined,
		workspacePath: string
	): Promise<unknown[]> {
		// what the page wrote below a message sent to a run at work is no answer of the model
		const said = branchMessages.filter(
			({ agentRunId, content }) => !agentRunId || (content.trim() && !isManagedNote(content))
		);
		const normalized = await ChatService.normalizeMessagesForApi(said, effectiveModel ?? undefined);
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
	/** The last run of this branch, for the next one to go on from, and the messages since then. */
	private async previousRun(
		convId: string,
		branchMessages: DatabaseMessage[],
		newMessageId: string
	): Promise<{ runId: string; since: DatabaseMessage[] } | null> {
		const branch = branchMessages.filter(({ id }) => id !== newMessageId);
		const at = branch.findLastIndex(({ agentRunId }) => agentRunId);
		const runId = branch[at]?.agentRunId;

		if (!runId) return null;

		// after an edit in the middle of a run, it knows things that were never said on this branch
		const ids = new Set(branch.map(({ id }) => id));
		const all = await DatabaseService.getConversationMessages(convId);
		const wentElsewhere = all.some(
			({ agentRunId, id }) => agentRunId === runId && id !== newMessageId && !ids.has(id)
		);

		return wentElsewhere ? null : { runId, since: branch.slice(at + 1) };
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

	/** Reads the run again and follows it from the last event seen, a moment after its stream dropped. */
	private reconnectConvStream(convId: string, runId: string): void {
		this.stopConvStream(convId);
		this.patchConvState(convId, {
			disconnected: true,
			error: 'Live event stream disconnected. Reconnecting...'
		});
		const timer = setTimeout(() => {
			if (this.statesByConv.get(convId)?.runId !== runId) return;

			void this.reloadAndSync(convId, runId).then(() => {
				const st = this.statesByConv.get(convId);

				if (st?.runId !== runId || this.streams.has(convId)) return;

				if (!st.detail || !isTerminalStatus(st.detail.run.status)) {
					this.startConvStream(convId, runId, st.lastSeq);
				}
			});
		}, RECONNECT_DELAY_MS);

		this.reconnectTimers.set(convId, timer);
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

	private async reloadAndSync(convId: string, runId: string): Promise<void> {
		try {
			const asked = this.statesByConv.get(convId)?.finishedStep;
			const detail = await this.client.getRun(runId);
			const cur = this.statesByConv.get(convId);

			if (cur && cur.runId !== runId) return;

			// `lastSeq` stays what the stream delivered: moving it on here would drop the events still
			// on their way, and with them the live text and the start of the next turn
			this.patchConvState(convId, {
				...(detail.activity === undefined
					? {}
					: { activity: detail.activity, activityAt: Date.now() }),
				branchMessageId: detail.run.branchMessageId || cur?.branchMessageId || '',
				detail,
				disconnected: false,
				error: detail.run.errorText ?? null,
				// what was finished when this was asked for is in it
				...(cur?.finishedStep === asked ? { finishedStep: null } : {}),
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

	/** Puts the step being written on screen, below the ones before it. */
	private showLiveStep(convId: string, st: ManagedConvState): void {
		const firstMsgId = st.branchMessageId;

		if (!firstMsgId || conversationsStore.activeConversation?.id !== convId) return;

		const { from, id } = this.partsOf.get(firstMsgId)?.at(-1) ?? { from: 0, id: firstMsgId };
		const idx = conversationsStore.findMessageIndex(id);

		if (idx < 0) return;

		const stored = this.stepsOf.get(firstMsgId) ?? [];
		// its stored message may still be on the way
		const isMissing = st.finishedStep !== null && !isSameStep(stored.at(-1), st.finishedStep);

		conversationsStore.updateMessageAtIndex(idx, {
			agentCalls: undefined,
			agentSteps: (isMissing ? [...stored, st.finishedStep!] : stored).slice(from),
			content: st.liveText,
			reasoningContent: st.liveReasoning || undefined
		});
	}

	private startConvStream(convId: string, runId: string, afterSeq: number): void {
		this.stopConvStream(convId);
		const unsub = this.client.subscribeEvents(runId, afterSeq, {
			onActivity: (activity) => {
				if (activity.runId !== runId || this.statesByConv.get(convId)?.runId !== runId) return;

				// only a service that reports activity can be told to have gone silent
				this.watchForSilence(convId, runId);
				this.patchConvState(convId, { activity, activityAt: Date.now() });
			},
			onError: () => this.reconnectConvStream(convId, runId),
			onEvent: (event: AgentRunEvent) => {
				const st = this.statesByConv.get(convId);

				if (!st || event.seq <= st.lastSeq) return;

				const stepKey = `${runId}:${event.seq}:${event.type}`;

				if (event.type === 'assistant.text_delta') {
					const liveText = st.liveText + String(event.payload.delta ?? '');

					this.showLiveStep(
						convId,
						this.patchConvState(convId, { lastSeq: event.seq, livePhase: 'inferring', liveText })
					);

					return;
				}

				if (event.type === 'assistant.reasoning_delta') {
					const liveReasoning = st.liveReasoning + String(event.payload.delta ?? '');

					this.showLiveStep(
						convId,
						this.patchConvState(convId, {
							lastSeq: event.seq,
							livePhase: 'inferring',
							liveReasoning
						})
					);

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

				// the end of a run seen as it happens, not one read again from the record
				let finishedNow = false;

				if (browser && Date.now() - Date.parse(event.createdAt) < NOTIFY_MAX_AGE_MS) {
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
						finishedNow = true;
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
					this.patchConvState(convId, {
						finishedStep: replyStep(st.liveReasoning, st.liveText),
						livePhase: 'inferring',
						liveReasoning: '',
						liveText: ''
					});

					const { branchMessageId, finishedStep } = this.statesByConv.get(convId)!;

					// normally read by now, as the step was stored a while ago
					if (
						finishedStep &&
						!isSameStep(this.stepsOf.get(branchMessageId)?.at(-1), finishedStep)
					) {
						void this.reloadAndSync(convId, runId);
					}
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
					event.type === 'run.pause_requested' ||
					event.type === 'run.paused' ||
					event.type === 'run.resumed' ||
					event.type === 'budget.exhausted' ||
					event.type === 'verification.updated' ||
					event.type === 'steering.consumed' ||
					event.type === 'tool_catalog.updated'
				) {
					const synced = this.reloadAndSync(convId, runId);

					// the suggestions follow the reply's last message, which is known once it is stored
					if (finishedNow) void synced.then(() => this.suggestFollowUps(convId, runId));
				}

				if (
					event.type === 'run.completed' ||
					event.type === 'run.failed' ||
					event.type === 'run.cancelled'
				) {
					this.patchConvState(convId, { activity: null });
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

	private stopConvStream(convId: string): void {
		this.streams.get(convId)?.();
		this.streams.delete(convId);
		const timer = this.reconnectTimers.get(convId);

		if (timer) {
			clearTimeout(timer);
			this.reconnectTimers.delete(convId);
		}

		clearTimeout(this.silenceTimers.get(convId));
		this.silenceTimers.delete(convId);
	}

	/** The steps saved with a run's replies, which the run may have compacted away since. */
	private async storedSteps(
		convId: string,
		runId: string,
		firstMsgId: string
	): Promise<AgentReplyStep[]> {
		const messages = await DatabaseService.getConversationMessages(convId).catch(() => []);
		const parts = replyParts(messages, runId, firstMsgId);

		return parts.flatMap(({ from, id }, i) => {
			const message = messages.find((m) => m.id === id);
			const steps = message?.agentSteps ?? [];
			const next = parts[i + 1];

			if (!message || !next) return steps;

			// in a reply that is complete, `content` has a step of its own
			const last = replyStep(message.reasoningContent, message.content, message.agentCalls);

			return steps.length < next.from - from && last ? [...steps, last] : steps;
		});
	}

	/** Asks the service what the user might say next to the run that ended, if it is the one shown. */
	private async suggestFollowUps(convId: string, runId: string): Promise<void> {
		const isShown = () =>
			conversationsStore.activeConversation?.id === convId &&
			this.statesByConv.get(convId)?.runId === runId;

		if (settingsStore.config[SETTINGS_KEYS.FOLLOW_UPS] === false || !isShown()) return;

		const last = conversationsStore.activeMessages.at(-1);

		if (last?.role !== MessageRole.ASSISTANT || last.agentRunId !== runId) return;

		await followUpsStore.suggest(convId, last.id, (signal) =>
			this.client.getFollowUps(runId, signal)
		);
	}

	private async syncAssistantMessageFromDetail(
		convId: string,
		detail: AgentRunDetail
	): Promise<void> {
		const firstMsgId = detail.run.branchMessageId || this.statesByConv.get(convId)?.branchMessageId;

		if (!firstMsgId) return;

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
				trimmed.startsWith('[Boundary Advisory]') ||
				trimmed.startsWith('[Loop Guard resolved]') ||
				/^Plan revision \d+ approved\./.test(trimmed)
			) {
				continue;
			}

			lastNormalUserIdx = i;

			break;
		}

		const runMessages =
			lastNormalUserIdx >= 0
				? detail.run.messages.slice(lastNormalUserIdx + 1)
				: detail.run.messages;
		const st = this.statesByConv.get(convId);
		const known =
			this.stepsOf.get(firstMsgId) ?? (await this.storedSteps(convId, detail.run.id, firstMsgId));
		const runSteps = replySteps(runMessages);
		const steps = mergeReplySteps(
			known,
			runSteps.filter((step) => step !== null)
		);

		this.stepsOf.set(firstMsgId, steps);

		const parts = await this.updateParts(convId, detail, firstMsgId, runMessages, steps.length);
		const { from, id: targetMsgId } = parts.at(-1)!;

		this.partsOf.set(firstMsgId, parts);
		this.currentReplyOf.set(detail.run.id, targetMsgId);

		for (const [i, part] of parts.slice(0, -1).entries()) {
			await this.writeCompletePart(
				convId,
				part.id,
				steps.slice(part.from, parts[i + 1].from),
				i > 0
			);
		}

		// while a turn streams, what it wrote so far is newer than the last message the run stored
		const live =
			st?.livePhase === 'inferring' && !isTerminalStatus(detail.run.status)
				? replyStep(st.liveReasoning, st.liveText)
				: null;
		const newest = runSteps.at(-1) ? steps.at(-1)! : null;
		const last = steps.length > from ? newest : null;
		const isLiveNew = live !== null && !isSameStep(newest, live);
		const current = isLiveNew ? live : last;
		const updates: Partial<DatabaseMessage> = {
			agentCalls: isLiveNew ? undefined : last?.calls,
			agentRunId: detail.run.id,
			// the last stored step stays in `content` until the next one says something
			agentSteps: isLiveNew || !last ? steps.slice(from) : steps.slice(from, -1),
			content:
				current?.text ||
				(isLiveNew
					? ''
					: detail.run.status === 'waiting_approval'
						? `Waiting for approval (${detail.run.currentAction ?? 'action'}).`
						: detail.run.status === 'waiting_input'
							? 'Waiting for your answer.'
							: detail.run.status === 'failed'
								? `Run failed: ${detail.run.errorText ?? 'unknown error'}`
								: ''),
			reasoningContent: current?.reasoning
		};
		const contextUsage = runContextUsage(detail.run.id, {
			activity: st?.activity ?? null,
			detail
		});

		if (contextUsage) updates.contextUsage = contextUsage;

		await this.patchMessage(convId, targetMsgId, updates);
	}

	/**
	 * The replies a run's steps are shown in. A message sent to a run at work has a note below it; once the
	 * model has read the message, the steps from there on take the place of the note. The same goes for the
	 * note below a typed pause once the run goes on, whether by a button, an approval or a restart.
	 */
	private async updateParts(
		convId: string,
		detail: AgentRunDetail,
		firstMsgId: string,
		runMessages: AgentRunDetail['run']['messages'],
		total: number
	): Promise<ReplyPart[]> {
		const runId = detail.run.id;
		const messages = await this.linkedMessages(convId, runId);
		const free = [...(detail.steering ?? [])];
		const read: { id: string; item: AgentSteeringItem }[] = [];
		const patchLinked = async (id: string, updates: Partial<DatabaseMessage>) => {
			const known = messages.find((m) => m.id === id);

			await this.patchMessage(convId, id, updates);

			// the list of a chat that is not open is a copy
			if (known) Object.assign(known, updates);
		};

		for (const { agentStepKey, agentStepsFrom, content, id, parent } of messages) {
			if (id === firstMsgId || !(agentStepsFrom !== undefined || isManagedNote(content))) continue;

			if (agentStepKey?.startsWith(`${runId}:pause`)) {
				if (agentStepsFrom === undefined) {
					const isLast = messages.findLast((m) => m.agentRunId === runId)?.id === id;
					const updates = pauseUpdates(detail, { agentStepKey, content }, total, isLast);

					if (updates) await patchLinked(id, updates);
				}

				continue;
			}

			const asked = messages.find((m) => m.id === parent)?.content?.trim();
			const at = agentStepKey
				? free.findIndex((item) => agentStepKey === `${runId}:steer:${item.id}`)
				: free.findIndex((item) => item.content === asked);
			const item = at < 0 ? undefined : free.splice(at, 1)[0];

			if (agentStepsFrom !== undefined || !item) continue;

			if (item.consumed) {
				read.push({ id, item });

				continue;
			}

			const note = isTerminalStatus(detail.run.status) ? MANAGED_NOTES.ended : MANAGED_NOTES.queued;

			if (content !== note) await this.patchMessage(convId, id, { content: note });
		}

		if (read.length > 0) {
			read.sort((a, b) => (a.item.consumedAt ?? '').localeCompare(b.item.consumedAt ?? ''));

			const starts = stepsAfterReading(
				runMessages,
				read.map(({ item }) => item),
				total
			);

			for (const [i, { id, item }] of read.entries()) {
				await patchLinked(id, {
					agentStepKey: `${runId}:steer:${item.id}`,
					agentStepsFrom: starts[i],
					content: ''
				});
			}
		}

		return replyParts(messages, runId, firstMsgId);
	}

	/** Restarted by everything the stream delivers. A stream that goes silent is dead without saying so. */
	private watchForSilence(convId: string, runId: string): void {
		clearTimeout(this.silenceTimers.get(convId));
		this.silenceTimers.set(
			convId,
			setTimeout(() => {
				// a paused run has nothing to say
				if (this.statesByConv.get(convId)?.detail?.run.status === 'paused') return;

				if (this.streams.has(convId)) this.reconnectConvStream(convId, runId);
			}, STREAM_SILENCE_MS)
		);
	}

	/** Writes a reply the run went past, once for the steps it has. */
	private async writeCompletePart(
		convId: string,
		messageId: string,
		steps: AgentReplyStep[],
		isBelowMessage: boolean
	): Promise<void> {
		const before = this.written.get(messageId);

		if (before?.length === steps.length && before.every((step, i) => step === steps[i])) return;

		const last = steps.at(-1);

		this.written.set(messageId, steps);
		await this.patchMessage(convId, messageId, {
			agentCalls: last?.calls,
			agentSteps: steps.slice(0, -1),
			content: last?.text ?? (last || !isBelowMessage ? '' : MANAGED_NOTES.read),
			reasoningContent: last?.reasoning
		});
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
}

export const managedAgentStore = new ManagedAgentStore();
export { MessageType };
