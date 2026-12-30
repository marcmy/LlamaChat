/**
 * HTTP + SSE client for the local durable Agent Service (127.0.0.1:8081).
 * Never touches Llama Chat's legacy IndexedDB conversations or browser loop.
 */

export const AGENT_SERVICE_URL_STORAGE_KEY = 'llama_agent_service_url';
export const DEFAULT_AGENT_SERVICE_URL = 'http://127.0.0.1:8081';

export type AgentRunStatus =
	| 'queued'
	| 'running'
	| 'waiting_input'
	| 'waiting_approval'
	| 'paused'
	| 'recovering'
	| 'interrupted'
	| 'completed'
	| 'failed'
	| 'cancelled';

export type AgentRunMode = 'plan' | 'execute';

export type AgentPlanStepStatus = 'pending' | 'active' | 'blocked' | 'verified' | 'skipped';

export interface AgentPlanStep {
	id: string;
	title: string;
	status: AgentPlanStepStatus;
	note?: string;
}

export interface AgentRunPlan {
	revision: number;
	summary: string | null;
	steps: AgentPlanStep[];
	updatedAt: string;
}

export interface AgentClarificationOption {
	label: string;
	description?: string;
	recommended?: boolean;
}

export interface AgentClarificationQuestion {
	id: string;
	question: string;
	options: AgentClarificationOption[];
	multiSelect: boolean;
	allowFreeText: boolean;
	allowSkip: boolean;
	dependsOnNote?: string;
}

export interface AgentClarificationAnswerEntry {
	questionId: string;
	selected?: string[];
	freeText?: string;
	skipped?: boolean;
}

export type AgentVerificationStatus =
	| 'passed'
	| 'partially_checked'
	| 'failed'
	| 'blocked'
	| 'unverified';

export type AgentToolProfileName =
	| 'full'
	| 'adaptive'
	| 'coding'
	| 'research'
	| 'writing'
	| 'desktop'
	| 'rea'
	| 'auto';

export interface AgentVerificationCheckRecord {
	attempt: number;
	checkId: string;
	toolName: string;
	commandOrInput: string;
	candidateRevision: number;
	outcome: string;
	exitCode: number | null;
	passed: boolean;
	summary: string;
	failureSummary: string | null;
	evidenceArtifactId: string | null;
	stale: boolean;
	createdAt: string;
}

export interface AgentVerificationState {
	enabled: boolean;
	status: AgentVerificationStatus;
	candidateRevision: number;
	repairsUsed: number;
	maxRepairs: number;
	remainingRepairs: number;
	checks: AgentVerificationCheckRecord[];
	filesModified: string[];
	verifiedChecks: string[];
	failedChecks: string[];
	unverifiedChanges: boolean;
	blockedReason: string | null;
	uncertaintyNote: string | null;
	pendingDeliverables: string[];
	lastCheckedAt: string | null;
}

export interface AgentVerificationSummary {
	filesModified: string[];
	verifiedChecks: string[];
	failedChecks: string[];
	unverifiedChanges: boolean;
	status?: AgentVerificationStatus;
	candidateRevision?: number;
	repairsUsed?: number;
	maxRepairs?: number;
	remainingRepairs?: number;
	checks?: AgentVerificationCheckRecord[];
	blockedReason?: string | null;
	uncertaintyNote?: string | null;
	pendingDeliverables?: string[];
}

export interface AgentStallMetrics {
	mode: 'observe';
	elapsedMs: number;
	promptTokens: number;
	completionTokens: number;
	reasoningTokens: number;
	firstUsefulToolCallMs: number | null;
	turnCount: number;
	repeatedActionCount: number;
	changedInputCount: number;
	newEvidenceCount: number;
	testDeltaCount: number;
	unresolvedBlockerCount: number;
	inStreamLoopSignals: number;
	boundaryAdvisoriesIssued: number;
	lastProgressTurn: number;
}

export interface AgentStallAdvisory {
	id: string;
	turn: number;
	reason: string;
	suggestion: string;
	streamNote: string;
	createdAt: string;
}

export interface AgentProviderRecord {
	id: string;
	name: string;
	group:
		| 'coding_search'
		| 'testing_compute'
		| 'browser_research'
		| 'documents_knowledge'
		| 'optional_integrations';
	kind: 'mcp' | 'adapter' | 'local_tool';
	locality: 'local' | 'remote' | 'hybrid';
	dataDisclosure: string;
	permissions: Array<'read' | 'write' | 'exec' | 'network' | 'send'>;
	defaultEnabled: boolean;
	enabled: boolean;
	configured: boolean;
	requiredSecrets: Array<{ key: string; optional?: boolean; source: 'dpapi' | 'env' | 'missing' }>;
	setupSteps: string[];
	statusLabel: 'live-tested' | 'fixture-tested' | 'needs-setup' | 'deferred';
	licenseNote: string;
	latencyMs: number | null;
	schemaBytes: number;
	toolCount: number;
	tools: string[];
	lastError: string | null;
	lastCheckedAt: string | null;
}

export interface AgentSteeringItem {
	id: string;
	runId: string;
	kind: 'immediate' | 'next_turn' | 'follow_up';
	content: string;
	position: number;
	consumed: boolean;
	createdAt: string;
	consumedAt: string | null;
}

export interface AgentRunBudget {
	maxWallMs?: number;
	maxToolCalls?: number;
	maxFailedStrategies?: number;
	loopWarnAt?: number;
	loopStrategyAt?: number;
	loopPauseAt?: number;
}

export interface AgentEmergencyStopState {
	active: boolean;
	reason: string | null;
	triggeredAt: string | null;
	latchPath: string;
}

export interface AgentProjectInstructionFile {
	relPath: string;
	byteSize: number;
	sha256: string;
	truncated: boolean;
}

export interface AgentInstructionsSummary {
	workspacePath?: string;
	files: AgentProjectInstructionFile[];
	warnings: string[];
}

export interface AgentDiffHunk {
	index: number;
	oldStart: number;
	oldLines: number;
	newStart: number;
	newLines: number;
	header: string;
	lines: string[];
}

export interface AgentFileSnapshot {
	id: string;
	runId: string;
	attemptId: string | null;
	turnIndex: number;
	relPath: string;
	absPath: string;
	action: 'create' | 'modify' | 'delete';
	existedBefore: boolean;
	encoding: 'utf8' | 'utf8-bom';
	sha256Before: string | null;
	sha256After: string | null;
	beforeArtifactId: string | null;
	afterArtifactId: string | null;
	revertedAt: string | null;
	createdAt: string;
}

export interface AgentRevertFileResult {
	relPath: string;
	status: 'reverted' | 'clean_check' | 'conflict' | 'missing';
	existedBefore: boolean;
	currentSha256: string | null;
	expectedAfterSha256: string | null;
	diffUserVsAgent?: string;
	diffRevertTarget?: string;
	mergedPreview?: string;
	hasConflictMarkers?: boolean;
	message: string;
}

export interface AgentRevertResult {
	runId: string;
	turnIndex: number;
	mode: 'check' | 'apply' | 'force';
	applied: boolean;
	hasConflicts: boolean;
	files: AgentRevertFileResult[];
}

export type AgentMemoryScope = 'workspace' | 'personal';

export interface AgentMemory {
	id: string;
	workspaceId: string | null;
	scope: AgentMemoryScope;
	category: string;
	content: string;
	contentHash: string;
	tags: string[];
	source: string;
	expiresAt: string | null;
	createdAt: string;
	updatedAt: string;
}

export type AgentArtifactQueryMode = 'range' | 'search' | 'regex' | 'json_path' | 'symbol';

export interface AgentArtifactQueryResult {
	artifact: AgentArtifact;
	mode: AgentArtifactQueryMode;
	content: string;
	totalBytes: number;
	totalLines: number;
	startLine?: number;
	endLine?: number;
	offset?: number;
	nextOffset?: number | null;
	matchCount?: number;
	truncated?: boolean;
	error?: string;
}

export interface AgentMcpServerStatus {
	name: string;
	toolCount: number;
	schemaBytes: number;
	tools: string[];
	status: 'ready' | 'error';
}

export interface AgentMcpDiscoveryStatus {
	status: 'uninitialized' | 'ready' | 'degraded' | 'unavailable';
	toolCount: number;
	error: string | null;
	attempts: number;
	lastCheckedAt: string | null;
	lastLatencyMs?: number | null;
	totalSchemaBytes?: number;
	servers?: AgentMcpServerStatus[];
}

export interface AgentContextControls {
	pinnedMessageIndices: number[];
	excludedMessageIndices: number[];
	pinnedArtifactIds: string[];
}

export interface AgentContextItem {
	index: number;
	role: string;
	toolName?: string;
	toolCallId?: string;
	estTokens: number;
	imageCount: number;
	preview: string;
	pinned: boolean;
	excluded: boolean;
	prunable: boolean;
	artifactId?: string | null;
}

export interface AgentContextBreakdown {
	runId: string;
	tokenSource: 'tokenizer' | 'estimate';
	totalTokens: number;
	maxContextTokens: number;
	autoCompactPercent: number;
	reserveOutputTokens: number;
	selectivePruningEnabled: boolean;
	groups: {
		system: number;
		user: number;
		assistant: number;
		tools: number;
		images: number;
		artifacts: number;
	};
	pinnedTokens: number;
	excludedTokens: number;
	estimatedPruningSavingsTokens: number;
	prunableCount: number;
	/** The tool definitions of the run's last step, part of totalTokens. Not sent by an older service. */
	toolSchemas?: {
		toolCount: number;
		tokens: number;
		providers: Array<{ provider: string; toolCount: number; tokens: number }>;
	} | null;
	controls: AgentContextControls;
	items: AgentContextItem[];
}

export interface AgentContextBudget {
	enabled?: boolean;
	maxContextTokens?: number;
	autoCompactPercent?: number;
	preserveSteps?: number;
	reserveOutputTokens?: number;
}

export interface AgentAttachment {
	id: string;
	workspaceId: string;
	name: string;
	mimeType: string;
	relPath: string;
	byteSize: number;
	sha256: string;
	createdAt: string;
}

export interface AgentServiceHealth {
	ok: boolean;
	service: string;
	version: string;
	pid: number;
	port: number;
	llamaUrl?: string;
	uptimeMs: number;
	llamaServer: { reachable: boolean; status: string };
	activeRuns: number;
	activeInferenceSlots: number;
	queuedInference: number;
	waitingDecisions: number;
	storageBytes: number;
	storageQuotaBytes: number;
	emergencyStop?: AgentEmergencyStopState;
	mcp?: AgentMcpDiscoveryStatus;
}

export interface AgentRunSummary {
	id: string;
	parentRunId: string | null;
	clientRequestId: string | null;
	conversationId: string | null;
	branchMessageId: string | null;
	workspaceId: string;
	workspacePath: string;
	goal: string;
	status: AgentRunStatus;
	mode: AgentRunMode;
	planRevision: number;
	plan: AgentRunPlan | null;
	notifyOnWait: boolean;
	model: string | null;
	profile: string;
	toolProfile?: AgentToolProfileName;
	pinnedTools?: string[];
	activeTools?: string[];
	verifyEnabled?: boolean;
	verificationState?: AgentVerificationState | null;
	stallMetrics?: AgentStallMetrics | null;
	enableMcpTools: boolean;
	enableMemory: boolean;
	instructionsInfo: AgentInstructionsSummary | null;
	inferenceParams: Record<string, unknown> | null;
	contextBudget: AgentContextBudget | null;
	disabledTools: string[];
	disabledToolCategories?: string[];
	permissionMode?: 'ask' | 'auto' | 'bypass';
	alwaysAllowedTools?: string[];
	revision: number;
	lastSeq: number;
	priority: number;
	budget: AgentRunBudget | null;
	currentAction: string | null;
	errorText: string | null;
	timings: (Record<string, unknown> & { verification?: AgentVerificationSummary }) | null;
	createdAt: string;
	updatedAt: string;
	completedAt: string | null;
	pendingDecisionCount?: number;
}

export interface AgentToolAttempt {
	id: string;
	runId: string;
	stepSeq: number;
	toolCallId: string;
	toolName: string;
	unwrappedTarget: string | null;
	argsJson: string;
	actionRevision: number;
	status: string;
	resultSummary: string | null;
	artifactId: string | null;
	isError: boolean;
	startedAt: string;
	finishedAt: string | null;
}

export interface AgentDecision {
	id: string;
	runId: string;
	attemptId: string | null;
	kind: string;
	actionRevision: number;
	title: string;
	detail: string | null;
	flaggedReason: string | null;
	payload: Record<string, unknown>;
	status: 'pending' | 'resolved' | 'expired' | 'cancelled';
	resolution: Record<string, unknown> | null;
	createdAt: string;
	resolvedAt: string | null;
}

/** What the user can allow for the rest of a run instead of one desktop action. */
export type AgentGrantOffer =
	| { scope: 'app'; key: string; name: string; sensitive?: boolean }
	| { scope: 'desktop' };

export interface AgentArtifact {
	id: string;
	runId: string;
	kind: string;
	name: string;
	mimeType: string;
	byteSize: number;
	preview: string;
	pinned: boolean;
	createdAt: string;
}

export interface AgentRunDetail {
	run: AgentRunSummary & {
		messages: Array<{ role: string; content?: unknown; tool_calls?: unknown[] }>;
	};
	attempts: AgentToolAttempt[];
	decisions: AgentDecision[];
	artifacts: AgentArtifact[];
	steering: AgentSteeringItem[];
	snapshots: AgentFileSnapshot[];
}

export interface AgentRunEvent {
	id: number;
	runId: string;
	seq: number;
	type: string;
	payload: Record<string, unknown>;
	createdAt: string;
}

function sanitizeAgentServiceUrl(raw: string): string {
	const trimmed = raw.trim().replace(/\/+$/, '');

	if (!trimmed) return DEFAULT_AGENT_SERVICE_URL;

	try {
		const parsed = new URL(trimmed);

		if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
			return DEFAULT_AGENT_SERVICE_URL;
		}

		const host = parsed.hostname.toLowerCase();
		const isLoopback = host === '127.0.0.1' || host === 'localhost' || host === '[::1]';

		if (!isLoopback) {
			return DEFAULT_AGENT_SERVICE_URL;
		}

		return parsed.origin + parsed.pathname.replace(/\/+$/, '');
	} catch {
		return DEFAULT_AGENT_SERVICE_URL;
	}
}

export class AgentServiceClient {
	private baseUrl: string;
	private csrfToken: string | null = null;

	constructor(baseUrl = DEFAULT_AGENT_SERVICE_URL) {
		this.baseUrl = sanitizeAgentServiceUrl(baseUrl);
	}

	getBaseUrl(): string {
		return this.baseUrl;
	}

	setBaseUrl(url: string): void {
		this.baseUrl = sanitizeAgentServiceUrl(url);
		this.csrfToken = null;
	}

	async getHealth(): Promise<AgentServiceHealth> {
		const resp = await fetch(`${this.baseUrl}/api/v1/health`, {
			credentials: 'include'
		});

		if (!resp.ok) throw new Error(`Health check failed (HTTP ${resp.status})`);

		return (await resp.json()) as AgentServiceHealth;
	}

	async ensureSession(): Promise<void> {
		if (this.csrfToken) return;

		const resp = await fetch(`${this.baseUrl}/api/v1/auth/session`, {
			credentials: 'include',
			headers: { 'X-Llama-Agent-Client': '1' },
			method: 'POST'
		});

		if (!resp.ok) {
			throw new Error(`Session handshake failed (HTTP ${resp.status})`);
		}

		const data = (await resp.json()) as { csrfToken?: string };

		this.csrfToken = data.csrfToken ?? null;
	}

	/** Establish a dedicated HF broker session using the existing browser authentication. */
	async bootstrapHuggingFace(tabId: string, expectedBase: string, retried = false): Promise<{ csrfToken: string }> {
		if (new URL(this.baseUrl).origin !== expectedBase) throw new Error('Agent service changed.');
		await this.ensureSession();
		const response = await fetch(`${expectedBase}/api/v1/hf/session`, {
			method: 'POST', credentials: 'include', redirect: 'error',
			headers: {
				'Content-Type': 'application/json', 'X-Llama-Agent-Client': '1',
				'X-CSRF-Token': this.csrfToken ?? ''
			},
			body: JSON.stringify({ tabId })
		});
		if ((response.status === 401 || response.status === 403) && !retried) {
			this.csrfToken = null;
			return this.bootstrapHuggingFace(tabId, expectedBase, true);
		}
		if (!response.ok) throw new Error('Hugging Face requires the local agent service.');
		return (await response.json()) as { csrfToken: string };
	}

	private async request<T>(method: string, path: string, body?: unknown, retried = false): Promise<T> {
		await this.ensureSession();

		const headers: Record<string, string> = {};

		if (body !== undefined) headers['Content-Type'] = 'application/json';

		if (method !== 'GET' && this.csrfToken) {
			headers['X-CSRF-Token'] = this.csrfToken;
		}

		const resp = await fetch(`${this.baseUrl}${path}`, {
			body: body !== undefined ? JSON.stringify(body) : undefined,
			credentials: 'include',
			headers,
			method
		});

		if (resp.status === 401 && !retried) {
			this.csrfToken = null;

			return this.request<T>(method, path, body, true);
		}

		const text = await resp.text();
		const parsed = text ? (JSON.parse(text) as Record<string, unknown>) : {};

		if (!resp.ok) {
			const err = new Error(typeof parsed.error === 'string' ? parsed.error : `HTTP ${resp.status}`) as Error & {
				status?: number;
				body?: Record<string, unknown>;
			};

			err.status = resp.status;
			err.body = parsed;
			throw err;
		}

		return parsed as T;
	}

	async listRuns(limit = 50, conversationId?: string): Promise<AgentRunSummary[]> {
		const qs = new URLSearchParams({ limit: String(limit) });

		if (conversationId) qs.set('conversationId', conversationId);
		const data = await this.request<{ runs: AgentRunSummary[] }>('GET', `/api/v1/runs?${qs.toString()}`);

		return data.runs;
	}

	async getRun(runId: string): Promise<AgentRunDetail> {
		return this.request<AgentRunDetail>('GET', `/api/v1/runs/${encodeURIComponent(runId)}`);
	}

	async createRun(input: {
		goal: string;
		workspacePath: string;
		clientRequestId: string;
		conversationId?: string;
		branchMessageId?: string;
		historyMessages?: unknown[];
		mode?: AgentRunMode;
		notifyOnWait?: boolean;
		model?: string;
		toolProfile?: AgentToolProfileName;
		pinnedTools?: string[];
		verifyEnabled?: boolean;
		verifyMaxRepairs?: number;
		enableMcpTools?: boolean;
		enableMemory?: boolean;
		inferenceParams?: Record<string, unknown>;
		contextBudget?: AgentContextBudget;
		disabledTools?: string[];
		disabledToolCategories?: string[];
		permissionMode?: 'ask' | 'auto' | 'bypass';
		alwaysAllowedTools?: string[];
		policyOverride?: Record<string, unknown>;
		budget?: AgentRunBudget;
	}): Promise<{ run: AgentRunSummary; deduplicated: boolean }> {
		return this.request('POST', '/api/v1/runs', input);
	}

	async uploadAttachment(input: {
		workspacePath: string;
		name: string;
		mimeType: string;
		dataBase64: string;
	}): Promise<AgentAttachment> {
		const res = await this.request<{ attachment: AgentAttachment }>('POST', '/api/v1/attachments', input);

		return res.attachment;
	}

	async deleteConversationRuns(conversationId: string): Promise<number> {
		const res = await this.request<{ deletedCount: number }>(
			'DELETE',
			`/api/v1/conversations/${encodeURIComponent(conversationId)}/runs`
		);

		return res.deletedCount;
	}

	async reconnectMcp(): Promise<AgentMcpDiscoveryStatus> {
		const res = await this.request<{ mcp: AgentMcpDiscoveryStatus }>('POST', '/api/v1/mcp/reconnect');

		return res.mcp;
	}

	async getMcpStatus(): Promise<AgentMcpDiscoveryStatus> {
		const res = await this.request<{ mcp: AgentMcpDiscoveryStatus }>('GET', '/api/v1/mcp/status');

		return res.mcp;
	}

	async listProviders(): Promise<AgentProviderRecord[]> {
		const res = await this.request<{ providers: AgentProviderRecord[] }>('GET', '/api/v1/providers');

		return res.providers;
	}

	async toggleProvider(providerId: string, enabled: boolean): Promise<AgentProviderRecord> {
		const res = await this.request<{ provider: AgentProviderRecord }>(
			'POST',
			`/api/v1/providers/${encodeURIComponent(providerId)}/toggle`,
			{ enabled }
		);

		return res.provider;
	}

	async testProvider(providerId: string): Promise<AgentProviderRecord> {
		const res = await this.request<{ provider: AgentProviderRecord }>(
			'POST',
			`/api/v1/providers/${encodeURIComponent(providerId)}/test`,
			{}
		);

		return res.provider;
	}

	async setProviderSecret(
		providerId: string,
		key: string,
		value: string
	): Promise<{ ok: boolean; key: string; source: 'dpapi'; providers: AgentProviderRecord[] }> {
		return this.request(
			'POST',
			`/api/v1/providers/${encodeURIComponent(providerId)}/secret`,
			{ key, value }
		);
	}

	async deleteProviderSecret(
		providerId: string,
		key: string
	): Promise<{ deleted: boolean; key: string; providers: AgentProviderRecord[] }> {
		return this.request(
			'DELETE',
			`/api/v1/providers/${encodeURIComponent(providerId)}/secret?key=${encodeURIComponent(key)}`
		);
	}

	async getRunContext(runId: string): Promise<AgentContextBreakdown> {
		return this.request<AgentContextBreakdown>(
			'GET',
			`/api/v1/runs/${encodeURIComponent(runId)}/context`
		);
	}

	async updateRunContext(
		runId: string,
		body: {
			action: 'pin' | 'unpin' | 'exclude' | 'restore';
			messageIndex?: number;
			artifactId?: string;
		}
	): Promise<AgentContextBreakdown> {
		return this.request<AgentContextBreakdown>(
			'POST',
			`/api/v1/runs/${encodeURIComponent(runId)}/context`,
			body
		);
	}

	async getWorkspaceInstructions(workspacePath: string): Promise<AgentInstructionsSummary> {
		return this.request<AgentInstructionsSummary>(
			'GET',
			`/api/v1/workspaces/instructions?path=${encodeURIComponent(workspacePath)}`
		);
	}

	async controlRun(
		runId: string,
		body: {
			action:
				| 'pause'
				| 'resume'
				| 'cancel'
				| 'steer'
				| 'steer_update'
				| 'steer_delete'
				| 'steer_reorder'
				| 'reprioritize'
				| 'approve_plan'
				| 'keep_going'
				| 'retry_with_evidence';
			message?: string;
			parts?: unknown[];
			kind?: AgentSteeringItem['kind'];
			steeringId?: string;
			orderedIds?: string[];
			priority?: number;
			expectedRevision?: number;
			expectedPlanRevision?: number;
		}
	): Promise<{ run: AgentRunSummary; steering: AgentSteeringItem[] }> {
		return this.request('POST', `/api/v1/runs/${encodeURIComponent(runId)}/control`, body);
	}

	async resolveDecision(
		runId: string,
		decisionId: string,
		body: {
			decision: 'approve' | 'deny' | 'answer';
			actionRevision: number;
			reason?: string;
			answer?: unknown;
			acceptedHunks?: number[];
			editedMemory?: { content?: string; scope?: AgentMemoryScope; category?: string; tags?: string[] };
			grant?: AgentGrantOffer['scope'];
		}
	): Promise<{ accepted: boolean; decision: AgentDecision | null }> {
		return this.request(
			'POST',
			`/api/v1/runs/${encodeURIComponent(runId)}/decisions/${encodeURIComponent(decisionId)}`,
			body
		);
	}

	async readArtifact(
		runId: string,
		artifactId: string,
		offset = 0,
		limit = 32768
	): Promise<{ artifact: AgentArtifact; content: string; nextOffset: number | null }> {
		return this.request(
			'GET',
			`/api/v1/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(artifactId)}?offset=${offset}&limit=${limit}`
		);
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
	): Promise<AgentArtifactQueryResult> {
		const qs = new URLSearchParams({ mode: params.mode });

		if (params.query) qs.set('query', params.query);
		if (params.pattern) qs.set('pattern', params.pattern);
		if (params.jsonPath) qs.set('jsonPath', params.jsonPath);
		if (params.symbol) qs.set('symbol', params.symbol);
		if (params.startLine !== undefined) qs.set('startLine', String(params.startLine));
		if (params.endLine !== undefined) qs.set('endLine', String(params.endLine));

		return this.request<AgentArtifactQueryResult>(
			'GET',
			`/api/v1/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(artifactId)}?${qs.toString()}`
		);
	}

	async pinArtifact(runId: string, artifactId: string, pinned: boolean): Promise<AgentArtifact> {
		const res = await this.request<{ artifact: AgentArtifact }>(
			'POST',
			`/api/v1/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(artifactId)}/pin`,
			{ pinned }
		);

		return res.artifact;
	}

	async deleteArtifact(runId: string, artifactId: string, force = false): Promise<void> {
		await this.request(
			'DELETE',
			`/api/v1/runs/${encodeURIComponent(runId)}/artifacts/${encodeURIComponent(artifactId)}${force ? '?force=1' : ''}`
		);
	}

	async listSnapshots(runId: string): Promise<AgentFileSnapshot[]> {
		const res = await this.request<{ snapshots: AgentFileSnapshot[] }>(
			'GET',
			`/api/v1/runs/${encodeURIComponent(runId)}/snapshots`
		);

		return res.snapshots;
	}

	async revertTurn(
		runId: string,
		body: { turnIndex?: number; snapshotId?: string; mode: 'check' | 'apply' | 'force' }
	): Promise<AgentRevertResult> {
		try {
			return await this.request<AgentRevertResult>(
				'POST',
				`/api/v1/runs/${encodeURIComponent(runId)}/revert`,
				body
			);
		} catch (err) {
			const e = err as { status?: number; body?: unknown };

			if (e.status === 409 && e.body && typeof e.body === 'object' && 'files' in e.body) {
				return e.body as AgentRevertResult;
			}

			throw err;
		}
	}

	async listMemories(opts: { scope?: 'all' | AgentMemoryScope; workspaceId?: string; query?: string } = {}): Promise<AgentMemory[]> {
		const qs = new URLSearchParams();

		if (opts.scope) qs.set('scope', opts.scope);
		if (opts.workspaceId) qs.set('workspaceId', opts.workspaceId);
		if (opts.query) qs.set('query', opts.query);
		const suffix = qs.toString() ? `?${qs.toString()}` : '';
		const res = await this.request<{ memories: AgentMemory[] }>('GET', `/api/v1/memories${suffix}`);

		return res.memories;
	}

	async createMemory(input: {
		content: string;
		scope: AgentMemoryScope;
		workspaceId?: string | null;
		workspacePath?: string;
		category?: string;
		tags?: string[];
		source?: string;
	}): Promise<AgentMemory> {
		const res = await this.request<{ memory: AgentMemory }>('POST', '/api/v1/memories', input);

		return res.memory;
	}

	async updateMemory(
		id: string,
		patch: { content?: string; scope?: AgentMemoryScope; category?: string; tags?: string[] }
	): Promise<AgentMemory> {
		const res = await this.request<{ memory: AgentMemory }>(
			'PATCH',
			`/api/v1/memories/${encodeURIComponent(id)}`,
			patch
		);

		return res.memory;
	}

	async deleteMemory(id: string): Promise<void> {
		await this.request('DELETE', `/api/v1/memories/${encodeURIComponent(id)}`);
	}

	async triggerEmergencyStop(reason?: string): Promise<{ emergencyStop: AgentEmergencyStopState; cancelledRuns: string[] }> {
		return this.request('POST', '/api/v1/emergency-stop', { reason });
	}

	async clearEmergencyStop(): Promise<{ emergencyStop: AgentEmergencyStopState }> {
		return this.request('DELETE', '/api/v1/emergency-stop');
	}

	async deleteRun(runId: string): Promise<void> {
		await this.request('DELETE', `/api/v1/runs/${encodeURIComponent(runId)}`);
	}

	subscribeEvents(
		runId: string,
		afterSeq: number,
		handlers: {
			onEvent: (event: AgentRunEvent) => void;
			onError: () => void;
			onOpen?: () => void;
		}
	): () => void {
		const url = `${this.baseUrl}/api/v1/runs/${encodeURIComponent(runId)}/events?afterSeq=${Math.max(0, afterSeq)}`;
		const es = new EventSource(url, { withCredentials: true });

		const forward = (raw: MessageEvent) => {
			try {
				const parsed = JSON.parse(String(raw.data)) as AgentRunEvent;

				handlers.onEvent(parsed);
			} catch {
				// ignore malformed frame
			}
		};

		const eventTypes = [
			'run.created',
			'run.status',
			'run.recovered',
			'run.paused',
			'run.resumed',
			'run.cancelled',
			'run.completed',
			'run.failed',
			'run.reprioritized',
			'plan.updated',
			'plan.approved',
			'turn.started',
			'assistant.text_delta',
			'assistant.reasoning_delta',
			'assistant.message',
			'tool.intended',
			'tool.dispatched',
			'tool.retry',
			'tool.result',
			'tool.reconciled',
			'decision.created',
			'decision.resolved',
			'steering.queued',
			'steering.updated',
			'steering.deleted',
			'steering.reordered',
			'steering.consumed',
			'guard.loop_warning',
			'guard.strategy_required',
			'guard.loop_paused',
			'budget.exhausted',
			'file.snapshotted',
			'turn.reverted',
			'turn.revert_recovered',
			'memory.saved',
			'memory.deleted',
			'run.compacted',
			'run.context_pruned',
			'run.compaction_warning',
			'mcp.discovery_warning',
			'verification.updated',
			'run.stall_advisory',
			'run.stall_advisory_dismissed',
			'tool_catalog.updated'
		];

		for (const type of eventTypes) {
			es.addEventListener(type, forward);
		}

		es.onopen = () => handlers.onOpen?.();
		es.onerror = () => handlers.onError();

		return () => es.close();
	}
}
