import {
	AGENT_SERVICE_URL_STORAGE_KEY,
	AgentServiceClient,
	DEFAULT_AGENT_SERVICE_URL,
	type AgentArtifactQueryMode,
	type AgentArtifactQueryResult,
	type AgentClarificationAnswerEntry,
	type AgentInstructionsSummary,
	type AgentMemory,
	type AgentMemoryScope,
	type AgentRevertResult,
	type AgentRunActivity,
	type AgentRunBudget,
	type AgentRunDetail,
	type AgentRunEvent,
	type AgentRunMode,
	type AgentRunSummary,
	type AgentServiceHealth,
	type AgentSteeringItem
} from '#lib/services/agent-service.client.ts';
import { notifyAgentAttention } from '#lib/utils/agent-notifications.ts';
import { browser } from '$app/env';

export type AgentConnectionState = 'disconnected' | 'connecting' | 'connected';

const DESKTOP_NOTIFY_KEY = 'llama_agent_desktop_notify';
const CHIME_NOTIFY_KEY = 'llama_agent_chime_notify';

class AgentServiceStore {
	private client: AgentServiceClient;
	private unsubscribeSse: (() => void) | null = null;
	private reconnectTimer: ReturnType<typeof setTimeout> | null = null;
	private lastSeqSeen = 0;

	connectionState = $state<AgentConnectionState>('disconnected');
	serviceUrl = $state<string>(DEFAULT_AGENT_SERVICE_URL);
	health = $state<AgentServiceHealth | null>(null);
	runs = $state<AgentRunSummary[]>([]);
	selectedRunId = $state<string | null>(null);
	selectedDetail = $state<AgentRunDetail | null>(null);
	/** What the selected run is doing now, and when the service said so. */
	selectedActivity = $state<{ activity: AgentRunActivity; at: number } | null>(null);
	events = $state<AgentRunEvent[]>([]);
	liveTextByMessage = $state<Record<string, string>>({});
	desktopNotifications = $state(false);
	chimeNotifications = $state(false);
	workspaceInstructions = $state<AgentInstructionsSummary | null>(null);
	memories = $state<AgentMemory[]>([]);
	memoryPanelOpen = $state(false);
	revertConflict = $state<AgentRevertResult | null>(null);
	artifactQueryResult = $state<AgentArtifactQueryResult | null>(null);
	error = $state<string | null>(null);
	busy = $state(false);

	constructor() {
		let initialUrl = DEFAULT_AGENT_SERVICE_URL;

		if (browser) {
			try {
				initialUrl = localStorage.getItem(AGENT_SERVICE_URL_STORAGE_KEY) || DEFAULT_AGENT_SERVICE_URL;
				this.desktopNotifications = localStorage.getItem(DESKTOP_NOTIFY_KEY) === '1';
				this.chimeNotifications = localStorage.getItem(CHIME_NOTIFY_KEY) === '1';
			} catch {
				// ignore storage restrictions
			}
		}

		this.serviceUrl = initialUrl;
		this.client = new AgentServiceClient(initialUrl);
	}

	bootstrapHuggingFace(tabId: string, base: string): Promise<{ csrfToken: string }> {
		return this.client.bootstrapHuggingFace(tabId, base);
	}

	async setDesktopNotifications(enabled: boolean): Promise<void> {
		if (enabled && browser && typeof Notification !== 'undefined' && Notification.permission === 'default') {
			const perm = await Notification.requestPermission().catch(() => 'denied');

			if (perm !== 'granted') {
				this.desktopNotifications = false;
				return;
			}
		}

		this.desktopNotifications = enabled;

		if (browser) {
			try {
				localStorage.setItem(DESKTOP_NOTIFY_KEY, enabled ? '1' : '0');
			} catch {
				// ignore
			}
		}
	}

	setChimeNotifications(enabled: boolean): void {
		this.chimeNotifications = enabled;

		if (browser) {
			try {
				localStorage.setItem(CHIME_NOTIFY_KEY, enabled ? '1' : '0');
			} catch {
				// ignore
			}
		}
	}

	setServiceUrl(url: string): void {
		const cleaned = url.trim().replace(/\/+$/, '') || DEFAULT_AGENT_SERVICE_URL;

		this.serviceUrl = cleaned;
		this.client.setBaseUrl(cleaned);

		if (browser) {
			try {
				localStorage.setItem(AGENT_SERVICE_URL_STORAGE_KEY, cleaned);
			} catch {
				// ignore
			}
		}
	}

	async connect(): Promise<boolean> {
		this.clearReconnect();
		this.connectionState = 'connecting';
		this.error = null;

		try {
			const health = await this.client.getHealth();

			await this.client.ensureSession();
			this.health = health;
			this.connectionState = 'connected';
			await this.refreshRuns();

			if (this.selectedRunId) {
				await this.selectRun(this.selectedRunId);
			}

			return true;
		} catch (err) {
			this.connectionState = 'disconnected';
			this.health = null;
			this.error = err instanceof Error ? err.message : 'Agent Service unreachable';

			return false;
		}
	}

	async refreshRuns(): Promise<void> {
		if (this.connectionState !== 'connected') return;

		try {
			const [health, runs] = await Promise.all([this.client.getHealth(), this.client.listRuns()]);

			this.health = health;
			this.runs = runs;
		} catch (err) {
			this.markDisconnected(err instanceof Error ? err.message : 'Lost connection to Agent Service');
		}
	}

	async selectRun(runId: string): Promise<void> {
		this.stopStream();
		this.selectedRunId = runId;
		this.selectedActivity = null;
		this.events = [];
		this.liveTextByMessage = {};
		this.lastSeqSeen = 0;

		try {
			const detail = await this.client.getRun(runId);

			this.selectedDetail = detail;
			this.startStream(runId, 0);
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to load run';
		}
	}

	async createRun(input: {
		goal: string;
		workspacePath: string;
		mode?: AgentRunMode;
		notifyOnWait?: boolean;
		model?: string;
		enableMcpTools?: boolean;
		enableMemory?: boolean;
		budget?: AgentRunBudget;
	}): Promise<AgentRunSummary | null> {
		this.busy = true;
		this.error = null;

		try {
			const clientRequestId =
				typeof crypto !== 'undefined' && 'randomUUID' in crypto
					? crypto.randomUUID()
					: `req_${Date.now()}_${Math.random().toString(16).slice(2)}`;
			const res = await this.client.createRun({ ...input, clientRequestId });

			await this.refreshRuns();
			await this.selectRun(res.run.id);

			return res.run;
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to create run';

			return null;
		} finally {
			this.busy = false;
		}
	}

	async controlSelected(
		action: 'pause' | 'resume' | 'cancel' | 'steer' | 'approve_plan',
		opts?: { message?: string; kind?: AgentSteeringItem['kind']; expectedPlanRevision?: number }
	): Promise<void> {
		if (!this.selectedRunId) return;

		this.error = null;

		try {
			await this.client.controlRun(this.selectedRunId, {
				action,
				expectedPlanRevision: opts?.expectedPlanRevision,
				kind: opts?.kind,
				message: opts?.message
			});
			await this.reloadSelectedSnapshot();
			await this.refreshRuns();
		} catch (err) {
			this.error = err instanceof Error ? err.message : `Failed to ${action} run`;
		}
	}

	async updateSteering(
		steeringId: string,
		patch: { content?: string; kind?: AgentSteeringItem['kind'] }
	): Promise<void> {
		if (!this.selectedRunId) return;

		this.error = null;

		try {
			await this.client.controlRun(this.selectedRunId, {
				action: 'steer_update',
				kind: patch.kind,
				message: patch.content,
				steeringId
			});
			await this.reloadSelectedSnapshot();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to update steering item';
		}
	}

	async deleteSteering(steeringId: string): Promise<void> {
		if (!this.selectedRunId) return;

		this.error = null;

		try {
			await this.client.controlRun(this.selectedRunId, {
				action: 'steer_delete',
				steeringId
			});
			await this.reloadSelectedSnapshot();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to delete steering item';
		}
	}

	async reorderSteering(orderedIds: string[]): Promise<void> {
		if (!this.selectedRunId) return;

		this.error = null;

		try {
			await this.client.controlRun(this.selectedRunId, {
				action: 'steer_reorder',
				orderedIds
			});
			await this.reloadSelectedSnapshot();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to reorder steering queue';
		}
	}

	async resolveDecision(
		decisionId: string,
		actionRevision: number,
		decision: 'approve' | 'deny',
		reason?: string,
		opts?: {
			acceptedHunks?: number[];
			editedMemory?: { content?: string; scope?: AgentMemoryScope; category?: string; tags?: string[] };
		}
	): Promise<void> {
		if (!this.selectedRunId) return;

		this.error = null;

		try {
			await this.client.resolveDecision(this.selectedRunId, decisionId, {
				acceptedHunks: opts?.acceptedHunks,
				actionRevision,
				decision,
				editedMemory: opts?.editedMemory,
				reason
			});
			await this.reloadSelectedSnapshot();
			await this.refreshRuns();

			if (this.memoryPanelOpen) {
				await this.loadMemories();
			}
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to submit decision';
		}
	}

	async loadWorkspaceInstructions(workspacePath: string): Promise<void> {
		const trimmed = workspacePath.trim();

		if (!trimmed || this.connectionState !== 'connected') {
			this.workspaceInstructions = null;
			return;
		}

		try {
			this.workspaceInstructions = await this.client.getWorkspaceInstructions(trimmed);
		} catch {
			this.workspaceInstructions = null;
		}
	}

	async queryArtifact(
		runId: string,
		artifactId: string,
		params: {
			mode: AgentArtifactQueryMode;
			query?: string;
			pattern?: string;
			jsonPath?: string;
			symbol?: string;
			startLine?: number;
			endLine?: number;
		}
	): Promise<AgentArtifactQueryResult | null> {
		this.error = null;

		try {
			const res = await this.client.queryArtifact(runId, artifactId, params);

			this.artifactQueryResult = res;

			return res;
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to query artifact';

			return null;
		}
	}

	async pinArtifact(runId: string, artifactId: string, pinned: boolean): Promise<void> {
		this.error = null;

		try {
			await this.client.pinArtifact(runId, artifactId, pinned);
			await this.reloadSelectedSnapshot();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to pin artifact';
		}
	}

	async deleteArtifact(runId: string, artifactId: string, force = false): Promise<void> {
		this.error = null;

		try {
			await this.client.deleteArtifact(runId, artifactId, force);

			if (this.artifactQueryResult?.artifact.id === artifactId) {
				this.artifactQueryResult = null;
			}

			await this.reloadSelectedSnapshot();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to delete artifact';
		}
	}

	async revertTurn(turnIndex: number, mode: 'check' | 'apply' | 'force' = 'apply'): Promise<AgentRevertResult | null> {
		if (!this.selectedRunId) return null;

		this.error = null;

		try {
			const res = await this.client.revertTurn(this.selectedRunId, { mode, turnIndex });

			if (res.hasConflicts && mode !== 'force') {
				this.revertConflict = res;
			} else {
				this.revertConflict = null;
			}

			await this.reloadSelectedSnapshot();

			return res;
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to revert turn';

			return null;
		}
	}

	clearRevertConflict(): void {
		this.revertConflict = null;
	}

	async loadMemories(scope: 'all' | AgentMemoryScope = 'all', query?: string): Promise<void> {
		if (this.connectionState !== 'connected') return;

		try {
			const workspaceId =
				scope === 'workspace' ? this.selectedDetail?.run.workspaceId : undefined;

			this.memories = await this.client.listMemories({ query, scope, workspaceId });
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to load memories';
		}
	}

	async saveMemory(input: {
		content: string;
		scope: AgentMemoryScope;
		workspaceId?: string | null;
		workspacePath?: string;
		category?: string;
		tags?: string[];
		source?: string;
	}): Promise<boolean> {
		this.error = null;

		try {
			await this.client.createMemory(input);
			await this.loadMemories();

			return true;
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to save memory';

			return false;
		}
	}

	async updateMemory(
		id: string,
		patch: { content?: string; scope?: AgentMemoryScope; category?: string; tags?: string[] }
	): Promise<void> {
		this.error = null;

		try {
			await this.client.updateMemory(id, patch);
			await this.loadMemories();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to update memory';
		}
	}

	async deleteMemory(id: string): Promise<void> {
		this.error = null;

		try {
			await this.client.deleteMemory(id);
			await this.loadMemories();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to delete memory';
		}
	}

	async triggerEmergencyStop(reason?: string): Promise<void> {
		this.error = null;

		try {
			await this.client.triggerEmergencyStop(reason);
			await this.refreshRuns();
			await this.reloadSelectedSnapshot();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to trigger emergency stop';
		}
	}

	async clearEmergencyStop(): Promise<void> {
		this.error = null;

		try {
			await this.client.clearEmergencyStop();
			await this.refreshRuns();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to clear emergency stop';
		}
	}

	async answerClarification(
		decisionId: string,
		actionRevision: number,
		answers: AgentClarificationAnswerEntry[]
	): Promise<void> {
		if (!this.selectedRunId) return;

		this.error = null;

		try {
			await this.client.resolveDecision(this.selectedRunId, decisionId, {
				actionRevision,
				answer: { answers },
				decision: 'answer'
			});
			await this.reloadSelectedSnapshot();
			await this.refreshRuns();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to submit answer';
		}
	}

	async deleteRun(runId: string): Promise<void> {
		this.error = null;

		try {
			await this.client.deleteRun(runId);

			if (this.selectedRunId === runId) {
				this.stopStream();
				this.selectedRunId = null;
				this.selectedDetail = null;
				this.events = [];
			}

			await this.refreshRuns();
		} catch (err) {
			this.error = err instanceof Error ? err.message : 'Failed to delete run';
		}
	}

	async readArtifact(runId: string, artifactId: string): Promise<string> {
		const res = await this.client.readArtifact(runId, artifactId, 0, 65536);

		return res.content;
	}

	get serviceClient(): AgentServiceClient {
		return this.client;
	}

	disconnect(): void {
		this.clearReconnect();
		this.stopStream();
	}

	private async reloadSelectedSnapshot(): Promise<void> {
		if (!this.selectedRunId || this.connectionState !== 'connected') return;

		try {
			this.selectedDetail = await this.client.getRun(this.selectedRunId);
		} catch {
			// ignore transient error
		}
	}

	private startStream(runId: string, afterSeq: number): void {
		this.stopStream();
		this.unsubscribeSse = this.client.subscribeEvents(runId, afterSeq, {
			onActivity: (activity) => {
				if (this.selectedRunId === runId) this.selectedActivity = { activity, at: Date.now() };
			},
			onError: () => {
				this.stopStream();
				this.markDisconnected('Event stream disconnected. Reconnecting...');
				this.scheduleReconnect(runId);
			},
			onEvent: (event) => {
				if (event.seq <= this.lastSeqSeen) return;

				this.lastSeqSeen = event.seq;

				if (event.type === 'assistant.text_delta') {
					const msgId = String(event.payload.messageId ?? 'live');
					const delta = String(event.payload.delta ?? '');

					this.liveTextByMessage = {
						...this.liveTextByMessage,
						[msgId]: (this.liveTextByMessage[msgId] ?? '') + delta
					};
				} else {
					this.events = [...this.events.slice(-299), event];
				}

				const notifyOpts = {
					chimeEnabled: this.chimeNotifications,
					dedupeKey: `${runId}:${event.seq}:${event.type}`,
					desktopEnabled: this.desktopNotifications
				};

				if (event.type === 'decision.created') {
					const dec = event.payload.decision as { kind?: string } | undefined;

					notifyAgentAttention(
						dec?.kind === 'clarification' ? 'clarification_needed' : 'approval_needed',
						notifyOpts
					);
				} else if (event.type === 'run.completed') {
					notifyAgentAttention('completed', notifyOpts);
				} else if (event.type === 'run.failed') {
					notifyAgentAttention('failed', notifyOpts);
				} else if (event.type === 'guard.loop_paused') {
					notifyAgentAttention('loop_paused', notifyOpts);
				} else if (event.type === 'budget.exhausted') {
					notifyAgentAttention('budget_exhausted', notifyOpts);
				}

				if (
					event.type === 'decision.created' ||
					event.type === 'decision.resolved' ||
					event.type === 'plan.updated' ||
					event.type === 'plan.approved' ||
					event.type === 'steering.queued' ||
					event.type === 'steering.updated' ||
					event.type === 'steering.deleted' ||
					event.type === 'steering.reordered' ||
					event.type === 'steering.consumed' ||
					event.type === 'tool.result' ||
					event.type === 'tool.reconciled' ||
					event.type === 'assistant.message' ||
					event.type === 'run.status' ||
					event.type === 'run.completed' ||
					event.type === 'run.failed' ||
					event.type === 'run.cancelled' ||
					event.type === 'run.paused' ||
					event.type === 'run.resumed' ||
					event.type === 'budget.exhausted' ||
					event.type === 'file.snapshotted' ||
					event.type === 'turn.reverted' ||
					event.type === 'memory.saved' ||
					event.type === 'memory.deleted'
				) {
					void this.reloadSelectedSnapshot();
					void this.refreshRuns();
				}
			},
			onOpen: () => {
				this.connectionState = 'connected';
				this.error = null;
			}
		});
	}

	private stopStream(): void {
		this.unsubscribeSse?.();
		this.unsubscribeSse = null;
	}

	private markDisconnected(reason: string): void {
		this.connectionState = 'disconnected';
		this.error = reason;
	}

	private clearReconnect(): void {
		if (this.reconnectTimer) {
			clearTimeout(this.reconnectTimer);
			this.reconnectTimer = null;
		}
	}

	private scheduleReconnect(runId: string): void {
		this.clearReconnect();
		this.reconnectTimer = setTimeout(async () => {
			try {
				await this.client.getHealth();
				await this.client.ensureSession();
				this.connectionState = 'connected';
				this.error = null;
				await this.reloadSelectedSnapshot();
				await this.refreshRuns();

				if (this.selectedRunId === runId) {
					this.startStream(runId, this.lastSeqSeen);
				}
			} catch {
				this.scheduleReconnect(runId);
			}
		}, 2500);
	}
}

export const agentServiceStore = new AgentServiceStore();
