import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import {
  createHarness,
  createOpenAIClient,
  type InferenceClient,
  type InferenceEvent,
  type Message,
  type Tool,
  type ToolCall,
  type ToolDefinition,
  type ToolResult,
} from '../../../ui/lib/harness/dist/index.js';
import { redactSensitiveText, redactUnknownPayload } from './artifacts.ts';
import {
  applyContextControlsForInference,
  buildContextBreakdown,
  estimateMessageTokens,
  hardTrimForOverflow,
  pruneStaleToolOutputs,
  runServiceCompaction,
} from './compaction.ts';
import { isOnDemandTool } from '../../../ui/apps/chat/src/lib/utils/on-demand-tools.ts';
import type { RedactedLogger } from './config.ts';
import { AgentDatabase, StaleRevisionError, StorageQuotaExceededError } from './db.ts';
import { recoverIncompleteRevertJournals, revertTurnSnapshots } from './diff-snapshots.ts';
import {
  clearEmergencyStopLatch,
  getEmergencyStopState,
  triggerEmergencyStopLatch,
} from './emergency-stop.ts';
import {
  classifyToolError,
  hashOutput,
  normalizeToolSignature,
  RepeatedFailureGuard,
  StuckLoopDetector,
  type LoopGuardResult,
} from './guards.ts';
import { buildEarlyTaskGuidance, type MatchedSkillHint, type WorkspaceSignals } from './guidance.ts';
import { InferenceQueue } from './inference-queue.ts';
import { discoverProjectInstructions } from './instructions.ts';
import { sendNativeNotification } from './notify.ts';
import { ADAPTER_TOOL_DEFINITIONS, ProviderManager } from './providers.ts';
import { SecretStore } from './secrets.ts';
import { StallObserver } from './stall-observer.ts';
import {
  buildToolIndex,
  matchLocalSkills,
  scanWorkspaceSignals,
  searchToolIndex,
  type IndexedToolEntry,
} from './tool-index.ts';
import {
  describeDesktopTarget,
  grantOffers,
  grantsCover,
  type DesktopApp,
  type DesktopGrantOffer,
  type DesktopGrants,
} from './desktop-grants.ts';
import {
  actsOnDesktop,
  argumentProblem,
  authorizeToolCall,
  buildEffectivePolicy,
  BUILTIN_FILE_WRITE_TOOLS,
  BUILTIN_META_TOOLS,
  BUILTIN_SAFE_READ_TOOLS,
  BUILTIN_TOOL_DEFINITIONS,
  BUILTIN_TOOL_NAMES,
  changesOnDemandState,
  discoverLlamaMcpTools,
  executeServiceTool,
  extractUnwrappedTarget,
  filterDisabledTools,
  isParallelSafeToolCall,
  isHiddenInPlanMode,
  isToolAllowedInPlanMode,
  isToolDisabled,
  MEMORY_TOOL_DEFINITIONS,
  MEMORY_TOOL_NAMES,
  parseArgsObject,
  prepareFilePreState,
  recomputePartialPreState,
  selectToolsForRun,
  sha256File,
  sha256Text,
  shellInputProblem,
  StaleFileError,
  TOOL_CATALOG_DEFINITION,
  validateClarificationAnswer,
  validateClarificationQuestions,
  validatePlanUpdate,
} from './tools.ts';
import {
  buildVerifyDirective,
  createInitialVerificationState,
  DEFAULT_MAX_REPAIRS,
  isRepairBudgetExhausted,
  isVerificationToolCall,
  recordFileMutation,
  recordVerificationCheck,
} from './verify.ts';
import {
  DECISION_KIND,
  RUN_STATUS,
  TOOL_ATTEMPT_STATUS,
  type ClarificationQuestion,
  type ContextBreakdown,
  type ContextBudgetConfig,
  type ContextControls,
  type EmergencyStopState,
  type FilePreState,
  type McpDiscoveryStatus,
  type MemoryScope,
  type PendingDecisionRecord,
  type PermissionMode,
  type RevertTurnResult,
  type RunBudget,
  type RunEventRecord,
  type RunMode,
  type RunRecord,
  type ServiceConfig,
  type SteeringItemRecord,
  type ToolProfileName,
  type VerificationState,
  type VerificationSummary,
} from './types.ts';

export function extractLoopGuardChoice(resolution: Record<string, unknown>): {
  action: 'cancel' | 'continue';
  guidance: string;
} {
  if (resolution.decision === 'deny') {
    return { action: 'cancel', guidance: 'Denied by user' };
  }
  const ans = resolution.answer as
    | {
        choice?: string;
        answers?: Array<{ questionId?: string; selected?: string[]; freeText?: string }>;
      }
    | null
    | undefined;
  if (ans && typeof ans.choice === 'string' && ans.choice.trim()) {
    const raw = ans.choice.trim();
    return {
      action: /^cancel/i.test(raw) ? 'cancel' : 'continue',
      guidance: raw,
    };
  }
  const firstEntry = Array.isArray(ans?.answers) ? ans!.answers[0] : undefined;
  const selectedLabel = Array.isArray(firstEntry?.selected) ? firstEntry!.selected[0] : undefined;
  const freeText = typeof firstEntry?.freeText === 'string' ? firstEntry.freeText.trim() : '';
  if (selectedLabel && /^cancel/i.test(selectedLabel.trim())) {
    return { action: 'cancel', guidance: selectedLabel.trim() };
  }
  const combined = [selectedLabel?.trim(), freeText].filter(Boolean).join(': ');
  if (combined) {
    return { action: 'continue', guidance: combined };
  }
  const fallback = String(resolution.decision ?? 'continue');
  return {
    action: /^cancel/i.test(fallback) ? 'cancel' : 'continue',
    guidance: fallback,
  };
}

type EventListener = (event: RunEventRecord) => void;

interface DecisionWaiter {
  resolve: (resolution: Record<string, unknown>) => void;
  reject: (err: Error) => void;
}

interface ActiveRunControl {
  controller: AbortController;
  pauseRequested: boolean;
  immediateSteerPending: boolean;
  detector: StuckLoopDetector;
  failures: RepeatedFailureGuard;
  stallObserver: StallObserver;
  turnMadeProgress: boolean;
  turnRepeated: boolean;
  turnToolSigs: string[];
  matchedSkills: MatchedSkillHint[];
  workspaceSignals: WorkspaceSignals | null;
  toolIndex: IndexedToolEntry[];
  startedAtMs: number;
  toolCallsUsed: number;
  promise: Promise<void>;
}

const TOKEN_FLUSH_MS = 80;
const TOKEN_FLUSH_CHARS = 256;
const LEASE_DURATION_MS = 120_000;
const MAX_TRANSIENT_RETRIES = 2;
const MAX_SENT_TOOLS_RUNS = 20;
const ENDED_STATUSES: ReadonlySet<string> = new Set([
  RUN_STATUS.COMPLETED,
  RUN_STATUS.FAILED,
  RUN_STATUS.CANCELLED,
]);

export class RunManager {
  readonly db: AgentDatabase;
  readonly queue: InferenceQueue;
  readonly cfg: ServiceConfig;
  readonly logger: RedactedLogger;
  readonly providers: ProviderManager;

  private readonly activeRuns = new Map<string, ActiveRunControl>();
  private readonly decisionWaiters = new Map<string, DecisionWaiter>();
  private readonly listeners = new Map<string, Set<EventListener>>();
  private mcpServerByTool: Record<string, string> = {};
  private readonly permittedToolDefsByRun = new Map<string, typeof BUILTIN_TOOL_DEFINITIONS>();
  private readonly providerByToolByRun = new Map<string, Record<string, string>>();
  /** Desktop approvals the user gave for a whole run. Gone when the run ends or the service restarts. */
  private readonly desktopGrantsByRun = new Map<string, DesktopGrants>();
  /** What each recent run last sent the model, for the context breakdown. Kept after the run ends. */
  private readonly sentToolsByRun = new Map<string, Array<{ def: ToolDefinition; provider: string }>>();
  private mcpStatus: McpDiscoveryStatus = {
    status: 'uninitialized',
    toolCount: 0,
    error: null,
    attempts: 0,
    lastCheckedAt: null,
    lastLatencyMs: null,
    totalSchemaBytes: 0,
    servers: [],
  };

  constructor(
    cfg: ServiceConfig,
    db: AgentDatabase,
    logger: RedactedLogger,
    providers?: ProviderManager
  ) {
    this.cfg = cfg;
    this.db = db;
    this.queue = new InferenceQueue(1);
    this.logger = logger;
    this.providers = providers ?? new ProviderManager(cfg.dataDir, new SecretStore(cfg.dataDir));
  }

  getMcpStatus(): McpDiscoveryStatus {
    return {
      ...this.mcpStatus,
      servers: this.mcpStatus.servers.map((s) => ({ ...s, tools: [...s.tools] })),
    };
  }

  async refreshMcpDiscovery(opts?: { retries?: number; backoffMs?: number; timeoutMs?: number }) {
    const res = await discoverLlamaMcpTools(this.cfg.llamaUrl, opts);
    if (res.ok) {
      this.mcpServerByTool = { ...res.serverByTool };
    }
    this.mcpStatus = {
      status: res.ok ? 'ready' : 'unavailable',
      toolCount: res.count,
      error: res.error,
      attempts: res.attempts,
      lastCheckedAt: res.checkedAt,
      lastLatencyMs: res.latencyMs,
      totalSchemaBytes: res.totalSchemaBytes,
      servers: res.servers,
    };
    if (!res.ok) {
      this.logger.warn('MCP tool discovery failed', {
        attempts: res.attempts,
        error: res.error,
      });
    }
    if (res.withoutSchema.length > 0) {
      this.logger.warn('MCP tools without a parameter schema: the model can only call them empty', {
        tools: res.withoutSchema,
      });
    }
    return res;
  }

  async getRunContextBreakdown(runId: string): Promise<ContextBreakdown | null> {
    const run = this.db.getRun(runId);
    if (!run) return null;
    const pinnedArtifactIds = this.db
      .listArtifacts(runId)
      .filter((a) => a.pinned)
      .map((a) => a.id);
    return await buildContextBreakdown({
      run,
      llamaUrl: this.cfg.llamaUrl,
      pinnedArtifactIds,
      tools: this.sentToolsByRun.get(runId) ?? null,
    });
  }

  async updateRunContextControl(
    runId: string,
    body: {
      action: 'pin' | 'unpin' | 'exclude' | 'restore';
      messageIndex?: number;
      artifactId?: string;
    }
  ): Promise<ContextBreakdown | null> {
    const run = this.db.getRun(runId);
    if (!run) return null;
    const controls: ContextControls = {
      pinnedMessageIndices: [...(run.contextControls?.pinnedMessageIndices ?? [])],
      excludedMessageIndices: [...(run.contextControls?.excludedMessageIndices ?? [])],
      pinnedArtifactIds: [...(run.contextControls?.pinnedArtifactIds ?? [])],
    };

    if (typeof body.artifactId === 'string' && body.artifactId.trim()) {
      const artId = body.artifactId.trim();
      const pinnedSet = new Set(controls.pinnedArtifactIds);
      if (body.action === 'pin') {
        pinnedSet.add(artId);
        this.db.setArtifactPinned(runId, artId, true);
      } else if (body.action === 'unpin') {
        pinnedSet.delete(artId);
        this.db.setArtifactPinned(runId, artId, false);
      }
      controls.pinnedArtifactIds = [...pinnedSet];
    }

    if (typeof body.messageIndex === 'number' && Number.isInteger(body.messageIndex) && body.messageIndex >= 0) {
      const idx = body.messageIndex;
      const pinnedSet = new Set(controls.pinnedMessageIndices);
      const excludedSet = new Set(controls.excludedMessageIndices);
      if (body.action === 'pin') {
        pinnedSet.add(idx);
      } else if (body.action === 'unpin') {
        pinnedSet.delete(idx);
      } else if (body.action === 'exclude') {
        if (idx === 0) {
          throw new Error('System prompt (index 0) cannot be excluded.');
        }
        excludedSet.add(idx);
      } else if (body.action === 'restore') {
        excludedSet.delete(idx);
      }
      controls.pinnedMessageIndices = [...pinnedSet].sort((a, b) => a - b);
      controls.excludedMessageIndices = [...excludedSet].sort((a, b) => a - b);
    }

    this.db.updateRunContextControls(runId, controls);
    return await this.getRunContextBreakdown(runId);
  }

  async cancelAndDeleteConversationRuns(conversationId: string): Promise<number> {
    const runs = this.db.listRunsByConversation(conversationId);
    for (const run of runs) {
      if (
        run.status === RUN_STATUS.QUEUED ||
        run.status === RUN_STATUS.RUNNING ||
        run.status === RUN_STATUS.WAITING_INPUT ||
        run.status === RUN_STATUS.WAITING_APPROVAL ||
        run.status === RUN_STATUS.PAUSED
      ) {
        await this.controlRun(run.id, { action: 'cancel' }).catch(() => {});
      }
    }
    return this.db.deleteRunsByConversation(conversationId);
  }

  subscribe(runId: string, listener: EventListener): () => void {
    let set = this.listeners.get(runId);
    if (!set) {
      set = new Set();
      this.listeners.set(runId, set);
    }
    set.add(listener);
    return () => {
      set?.delete(listener);
      if (set && set.size === 0) this.listeners.delete(runId);
    };
  }

  private hasSubscribers(runId: string): boolean {
    const set = this.listeners.get(runId);
    return Boolean(set && set.size > 0);
  }

  private maybeNotifyNative(run: RunRecord, title: string, body: string): void {
    const optedIn = run.notifyOnWait || process.env.AGENT_NATIVE_NOTIFY === '1';
    if (!optedIn || this.hasSubscribers(run.id)) return;
    sendNativeNotification({ title, body, enabled: true });
  }

  private broadcast(event: RunEventRecord): void {
    const set = this.listeners.get(event.runId);
    if (!set) return;
    for (const listener of set) {
      try {
        listener(event);
      } catch {
        // ignore subscriber errors
      }
    }
  }

  private emitTransition(
    runId: string,
    patch: Parameters<AgentDatabase['transitionRun']>[1],
    eventType: string,
    payload: Record<string, unknown>
  ): { run: RunRecord; event: RunEventRecord } {
    const safePatch = {
      ...patch,
      ...(typeof patch.errorText === 'string'
        ? { errorText: redactSensitiveText(patch.errorText).text }
        : {}),
      ...(typeof patch.currentAction === 'string'
        ? { currentAction: redactSensitiveText(patch.currentAction).text }
        : {}),
    };
    const safePayload = redactUnknownPayload(payload);
    const res = this.db.transitionRun(runId, safePatch, eventType, safePayload);
    if (ENDED_STATUSES.has(res.run.status)) this.desktopGrantsByRun.delete(runId);
    this.broadcast(res.event);
    return res;
  }

  private emitEvent(runId: string, eventType: string, payload: Record<string, unknown>): RunEventRecord {
    const event = this.db.appendEvent(runId, eventType, redactUnknownPayload(payload));
    this.broadcast(event);
    return event;
  }

  activeRunCount(): number {
    return this.activeRuns.size;
  }

  getEmergencyStop(): EmergencyStopState {
    return getEmergencyStopState(this.cfg);
  }

  async triggerEmergencyStop(reason?: string): Promise<{
    emergencyStop: EmergencyStopState;
    cancelledRuns: string[];
  }> {
    const emergencyStop = triggerEmergencyStopLatch(this.cfg, reason);
    const activeIds = [...this.activeRuns.keys()];
    const waiting = this.db.listRunsByStatuses([
      RUN_STATUS.QUEUED,
      RUN_STATUS.RUNNING,
      RUN_STATUS.WAITING_INPUT,
      RUN_STATUS.WAITING_APPROVAL,
      RUN_STATUS.PAUSED,
      RUN_STATUS.RECOVERING,
    ]);
    const targetIds = new Set([...activeIds, ...waiting.map((r) => r.id)]);
    const cancelledRuns: string[] = [];
    for (const id of targetIds) {
      try {
        await this.controlRun(id, { action: 'cancel' });
        cancelledRuns.push(id);
      } catch {
        // ignore terminal race
      }
    }
    this.logger.warn('Emergency stop triggered', { reason: emergencyStop.reason, cancelledRuns });
    return { emergencyStop, cancelledRuns };
  }

  clearEmergencyStop(): EmergencyStopState {
    const state = clearEmergencyStopLatch(this.cfg);
    this.logger.info('Emergency stop cleared');
    return state;
  }

  revertTurn(
    runId: string,
    opts: { turnIndex?: number; snapshotId?: string; mode: 'check' | 'apply' | 'force' }
  ): RevertTurnResult {
    const run = this.db.getRun(runId);
    if (!run) throw new Error(`Run not found: ${runId}`);
    const result = revertTurnSnapshots(this.db, runId, run.workspacePath, opts);
    if (result.applied) {
      this.emitEvent(runId, 'turn.reverted', {
        turnIndex: result.turnIndex,
        mode: result.mode,
        files: result.files.map((f) => ({ relPath: f.relPath, status: f.status })),
      });
    }
    return result;
  }

  recoverOnStartup(): void {
    const reaped = this.db.cleanupUnreferencedAttachments(undefined, 3600_000);
    if (reaped > 0) {
      this.logger.info('Reaped unreferenced stale attachments', { count: reaped });
    }
    const recoveredReverts = recoverIncompleteRevertJournals(this.db);
    for (const rv of recoveredReverts) {
      this.logger.warn('Recovered interrupted multi-file revert journal', rv);
      try {
        this.emitEvent(rv.runId, 'turn.revert_recovered', rv);
      } catch {
        // run may have been deleted
      }
    }

    const candidates = this.db.listRunsByStatuses([
      RUN_STATUS.RUNNING,
      RUN_STATUS.RECOVERING,
      RUN_STATUS.WAITING_APPROVAL,
      RUN_STATUS.WAITING_INPUT,
      RUN_STATUS.QUEUED,
    ]);

    for (const run of candidates) {
      if (run.status === RUN_STATUS.WAITING_APPROVAL || run.status === RUN_STATUS.WAITING_INPUT) {
        const pending = this.db.getDecisions(run.id, true);
        for (const dec of pending) {
          this.revalidatePendingDecision(dec);
        }
        this.logger.info('Restored waiting run after startup', {
          runId: run.id,
          status: run.status,
          pendingDecisions: pending.length,
        });
        continue;
      }

      if (run.status === RUN_STATUS.QUEUED) {
        this.scheduleRun(run.id);
        continue;
      }

      const attempts = this.db.getToolAttempts(run.id);
      const dispatched = attempts.filter((a) => a.status === TOOL_ATTEMPT_STATUS.DISPATCHED);

      if (dispatched.length === 0) {
        this.emitTransition(
          run.id,
          { status: RUN_STATUS.QUEUED, currentAction: 'Recovering run after service restart' },
          'run.recovered',
          { mode: 'resume_from_messages' }
        );
        this.scheduleRun(run.id);
        continue;
      }

      let needsHumanReview = false;
      const messages = [...run.messages];

      for (const att of dispatched) {
        if (BUILTIN_FILE_WRITE_TOOLS.has(att.toolName) && att.preState) {
          const pre = att.preState as unknown as FilePreState;
          const actualSha = sha256File(pre.path);
          if (actualSha && actualSha === pre.expectedPostSha256) {
            const toolContent = `Reconciled after service restart: ${att.toolName} on ${pre.relPath} was already applied cleanly on disk (sha256 ${actualSha.slice(0, 12)}). Do not repeat this edit.`;
            this.db.updateToolAttempt(att.id, {
              status: TOOL_ATTEMPT_STATUS.COMPLETED,
              leaseOwner: null,
              leaseExpiresAt: null,
              resultSummary: `Reconciled ${pre.relPath} on restart`,
              isError: false,
              finishedAt: new Date().toISOString(),
            });
            messages.push({
              role: 'tool',
              tool_call_id: att.toolCallId,
              content: toolContent,
            });
            this.emitEvent(run.id, 'tool.reconciled', {
              attemptId: att.id,
              toolCallId: att.toolCallId,
              toolName: att.toolName,
              path: pre.relPath,
              sha256: actualSha,
              replayed: false,
            });
            continue;
          }

          needsHumanReview = true;
          this.db.updateToolAttempt(att.id, {
            status: TOOL_ATTEMPT_STATUS.UNCERTAIN,
            leaseOwner: null,
            leaseExpiresAt: null,
            resultSummary: 'Outcome uncertain after service crash; review required',
          });
          const dec = this.db.createPendingDecision({
            runId: run.id,
            attemptId: att.id,
            kind: DECISION_KIND.RECOVERY_REVIEW,
            actionRevision: att.actionRevision,
            title: `Review interrupted ${att.toolName} on ${pre.relPath}`,
            detail: pre.diffPreview,
            flaggedReason:
              actualSha === pre.sha256Before
                ? 'Service restarted before the approved file write landed on disk. Approve to apply once, or deny to skip.'
                : 'Target file hash matches neither before nor expected after state. Inspect before proceeding.',
            payload: {
              toolName: att.toolName,
              toolCallId: att.toolCallId,
              relPath: pre.relPath,
              stale: actualSha !== pre.sha256Before,
              recovery: true,
            },
          });
          this.emitEvent(run.id, 'decision.created', { decision: dec });
          continue;
        }

        if (BUILTIN_SAFE_READ_TOOLS.has(att.toolName)) {
          this.db.updateToolAttempt(att.id, {
            status: TOOL_ATTEMPT_STATUS.CANCELLED,
            leaseOwner: null,
            leaseExpiresAt: null,
            resultSummary: 'Interrupted read; safe to retry',
            finishedAt: new Date().toISOString(),
          });
          messages.push({
            role: 'tool',
            tool_call_id: att.toolCallId,
            content: 'Read tool was interrupted by a service restart; you may retry it.',
          });
          continue;
        }

        needsHumanReview = true;
        this.db.updateToolAttempt(att.id, {
          status: TOOL_ATTEMPT_STATUS.UNCERTAIN,
          leaseOwner: null,
          leaseExpiresAt: null,
          resultSummary: 'Outcome uncertain after service crash',
        });
        const dec = this.db.createPendingDecision({
          runId: run.id,
          attemptId: att.id,
          kind: DECISION_KIND.RECOVERY_REVIEW,
          actionRevision: att.actionRevision,
          title: `Review interrupted ${att.toolName}`,
          detail: att.argsJson,
          flaggedReason:
            'Service restarted while this action was in flight. Approve to run again, or deny to skip.',
          payload: {
            toolName: att.toolName,
            toolCallId: att.toolCallId,
            recovery: true,
          },
        });
        this.emitEvent(run.id, 'decision.created', { decision: dec });
      }

      if (needsHumanReview) {
        this.emitTransition(
          run.id,
          {
            status: RUN_STATUS.WAITING_APPROVAL,
            messages,
            currentAction: 'Waiting for recovery review after restart',
          },
          'run.status',
          { reason: 'recovery_review_required' }
        );
      } else {
        this.emitTransition(
          run.id,
          {
            status: RUN_STATUS.QUEUED,
            messages,
            currentAction: 'Resuming after crash reconciliation',
          },
          'run.recovered',
          { mode: 'reconciled_and_resumed' }
        );
        this.scheduleRun(run.id);
      }
    }
  }

  private revalidatePendingDecision(dec: PendingDecisionRecord): void {
    if (!dec.attemptId) return;
    const att = this.db.getToolAttempt(dec.attemptId);
    if (!att || !att.preState || !BUILTIN_FILE_WRITE_TOOLS.has(att.toolName)) return;
    const pre = att.preState as unknown as FilePreState;
    const currentSha = sha256File(pre.path);
    if (currentSha !== pre.sha256Before) {
      this.db.updateDecisionPayload(
        dec.id,
        { stale: true, currentSha256: currentSha },
        `Target file ${pre.relPath} changed on disk since approval was requested.`
      );
    }
  }

  createAndStartRun(input: {
    goal: string;
    workspacePath: string;
    clientRequestId?: string | null;
    parentRunId?: string | null;
    conversationId?: string | null;
    branchMessageId?: string | null;
    historyMessages?: unknown[];
    mode?: RunMode;
    notifyOnWait?: boolean;
    model?: string | null;
    profile?: string;
    toolProfile?: ToolProfileName;
    pinnedTools?: string[];
    verifyEnabled?: boolean;
    verifyMaxRepairs?: number;
    enableMcpTools?: boolean;
    enableMemory?: boolean;
    inferenceParams?: Record<string, unknown> | null;
    contextBudget?: ContextBudgetConfig | null;
    disabledTools?: string[];
    disabledToolCategories?: string[];
    permissionMode?: PermissionMode;
    alwaysAllowedTools?: string[];
    priority?: number;
    budget?: RunBudget | null;
    policyOverride?: Record<string, unknown> | null;
  }): { run: RunRecord; created: boolean } {
    const estop = this.getEmergencyStop();
    if (estop.active) {
      throw new Error(
        `Emergency stop is active (${estop.reason ?? 'latched'}). Clear emergency stop before starting runs.`
      );
    }

    const mode: RunMode = input.mode === 'plan' ? 'plan' : 'execute';
    // Plan Mode stays strictly read-only; Verify only applies in execute mode.
    const verifyEnabled = mode === 'execute' && Boolean(input.verifyEnabled);
    const verifyMaxRepairs = Math.max(
      0,
      Math.min(2, Math.floor(input.verifyMaxRepairs ?? DEFAULT_MAX_REPAIRS))
    );
    const initialVerificationState: VerificationState | null = verifyEnabled
      ? createInitialVerificationState(true, verifyMaxRepairs)
      : null;
    const enableMemory = Boolean(input.enableMemory);
    const resolvedRoot = fs.realpathSync(path.resolve(input.workspacePath.trim()));
    const instructions = discoverProjectInstructions(resolvedRoot);

    const agentDirectives = [
      'You are a careful local coding and research agent running inside a durable background service.',
      `Workspace root: ${resolvedRoot}`,
      'Stay strictly inside the workspace. Inspect files before editing. Use update_plan for multi-step tasks and ask_user_question when requirements are ambiguous. When editing code, verify fixes by running relevant tests.',
    ];
    if (mode === 'plan') {
      agentDirectives.push(
        'PLAN MODE ACTIVE: You are currently restricted to read-only inspection, update_plan, and ask_user_question. Mutating tools will be rejected until the user approves the plan.'
      );
    }
    if (verifyEnabled) {
      agentDirectives.push('', buildVerifyDirective(resolvedRoot, verifyMaxRepairs));
    }
    if (enableMemory) {
      agentDirectives.push(
        'OPT-IN MEMORY ENABLED: You may use memory_recall to check saved facts, memory_remember to propose saving concise non-secret facts (always requires explicit user approval), and memory_forget to request deletion.'
      );
    }
    if (instructions.promptBlock) {
      agentDirectives.push('', instructions.promptBlock);
    }
    const workspaceSignals = scanWorkspaceSignals(resolvedRoot);
    const matchedSkills = matchLocalSkills(input.goal, 2);
    const adapterBundle = this.providers.getEnabledAdapterToolDefs();
    const candidateDefs = filterDisabledTools(
      [
        ...BUILTIN_TOOL_DEFINITIONS,
        ...(enableMemory ? MEMORY_TOOL_DEFINITIONS : []),
        ...adapterBundle.defs,
      ],
      input.disabledTools ?? [],
      input.disabledToolCategories ?? [],
      { ...this.mcpServerByTool, ...adapterBundle.providerByTool }
    );
    const candidateNames = candidateDefs.map((d) => d.function.name);
    if (input.enableMcpTools) {
      candidateNames.push('skills_read', 'skills_search', 'brave_search');
      // The desktop hint depends on these. They were missing here, so it never appeared.
      for (const [name, mcpServer] of Object.entries(this.mcpServerByTool)) {
        const off = isToolDisabled({
          toolName: name,
          source: 'mcp',
          mcpServer,
          disabledTools: input.disabledTools ?? [],
          disabledToolCategories: input.disabledToolCategories ?? [],
        });
        if (mcpServer === 'computer' && !off) candidateNames.push(name);
      }
    }
    const earlyGuidance = buildEarlyTaskGuidance({
      goal: input.goal,
      mode,
      verifyEnabled,
      activeTools: candidateNames,
      matchedSkills,
      workspaceSignals,
    });
    if (earlyGuidance) {
      agentDirectives.push('', earlyGuidance);
    }

    let initialMessages: Message[];
    if (Array.isArray(input.historyMessages) && input.historyMessages.length > 0) {
      const cloned = input.historyMessages.map((m) => m as Message);
      const firstSysIdx = cloned.findIndex((m) => m.role === 'system');
      if (firstSysIdx >= 0 && typeof cloned[firstSysIdx].content === 'string') {
        const existingSys = String(cloned[firstSysIdx].content);
        cloned[firstSysIdx] = {
          role: 'system',
          content: `${existingSys}\n\n${agentDirectives.join('\n')}`,
        };
      } else {
        cloned.unshift({ role: 'system', content: agentDirectives.join('\n') });
      }
      const lastMsg = cloned[cloned.length - 1];
      const goalTrimmed = input.goal.trim();
      const lastMatchesGoal =
        lastMsg?.role === 'user' &&
        (typeof lastMsg.content === 'string'
          ? lastMsg.content.trim() === goalTrimmed
          : Array.isArray(lastMsg.content) &&
            lastMsg.content.some(
              (p) => (p as { type?: string; text?: string }).type === 'text' && (p as { text?: string }).text?.trim() === goalTrimmed
            ));
      if (!lastMatchesGoal && goalTrimmed) {
        cloned.push({ role: 'user', content: goalTrimmed });
      }
      initialMessages = cloned;
    } else {
      initialMessages = [
        { role: 'system', content: agentDirectives.join('\n') },
        { role: 'user', content: input.goal.trim() },
      ];
    }

    const res = this.db.createRun({
      ...input,
      workspacePath: resolvedRoot,
      mode,
      verifyEnabled,
      verificationState: initialVerificationState,
      enableMemory,
      instructionsInfo: instructions.summary,
      initialMessages,
    });
    if (res.event) this.broadcast(res.event);
    if (res.created) {
      this.scheduleRun(res.run.id);
    }
    return { run: res.run, created: res.created };
  }

  scheduleRun(runId: string): void {
    if (this.activeRuns.has(runId)) return;
    const run = this.db.getRun(runId);
    const budget = run?.budget ?? null;
    const controller = new AbortController();
    const control: ActiveRunControl = {
      controller,
      pauseRequested: false,
      immediateSteerPending: false,
      failures: new RepeatedFailureGuard(),
      detector: new StuckLoopDetector({
        warnAt: budget?.loopWarnAt,
        strategyAt: budget?.loopStrategyAt,
        pauseAt: budget?.loopPauseAt,
      }),
      stallObserver: new StallObserver(Date.now(), run?.stallMetrics ?? null),
      turnMadeProgress: false,
      turnRepeated: false,
      turnToolSigs: [],
      matchedSkills: run ? matchLocalSkills(run.goal, 2) : [],
      workspaceSignals: run ? scanWorkspaceSignals(run.workspacePath) : null,
      toolIndex: [],
      startedAtMs: Date.now(),
      toolCallsUsed: 0,
      promise: Promise.resolve(),
    };
    control.promise = this.runLoop(runId, control).finally(() => {
      if (this.activeRuns.get(runId) === control) {
        this.activeRuns.delete(runId);
      }
      this.permittedToolDefsByRun.delete(runId);
      this.providerByToolByRun.delete(runId);
    });
    this.activeRuns.set(runId, control);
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
      kind?: SteeringItemRecord['kind'];
      parts?: unknown[];
      steeringId?: string;
      orderedIds?: string[];
      priority?: number;
      expectedRevision?: number;
      expectedPlanRevision?: number;
    }
  ): Promise<RunRecord> {
    const run = this.db.getRun(runId);
    if (!run) throw new Error(`Run not found: ${runId}`);
    if (body.expectedRevision !== undefined && run.revision !== body.expectedRevision) {
      throw new StaleRevisionError(
        `Stale revision: expected ${body.expectedRevision}, actual ${run.revision}`
      );
    }

    if (body.action === 'keep_going') {
      const active = this.activeRuns.get(runId);
      active?.stallObserver.resetAfterUserGuidance();
      this.emitEvent(runId, 'run.stall_advisory_dismissed', { action: 'keep_going' });
      if (run.status === RUN_STATUS.PAUSED || run.status === RUN_STATUS.INTERRUPTED) {
        const { run: updated } = this.emitTransition(
          runId,
          { status: RUN_STATUS.QUEUED, currentAction: 'Continuing after advisory', errorText: null },
          'run.resumed',
          { reason: 'keep_going' }
        );
        this.scheduleRun(runId);
        return updated;
      }
      return this.db.getRun(runId)!;
    }

    if (body.action === 'retry_with_evidence') {
      const active = this.activeRuns.get(runId);
      if (active) {
        active.pauseRequested = true;
        active.stallObserver.resetAfterUserGuidance();
        active.controller.abort();
      }
      const ver = this.computeVerificationSummary(runId);
      const evidenceLines = [
        ver.filesModified.length ? `Files modified: ${ver.filesModified.join(', ')}` : '',
        ver.verifiedChecks.length ? `Verified checks: ${ver.verifiedChecks.slice(-3).join(' | ')}` : '',
        ver.failedChecks.length ? `Failed checks: ${ver.failedChecks.slice(-3).join(' | ')}` : '',
        ver.blockedReason ? `Blocked: ${ver.blockedReason}` : '',
        body.message?.trim() ? `User guidance: ${body.message.trim()}` : '',
      ].filter(Boolean);
      const retryPrompt = [
        '[Retry with evidence] Previous attempt stopped at user request to change strategy using recorded evidence.',
        ...evidenceLines,
        'Choose a smaller decisive check or alternative approach; do not repeat the same failing command unchanged.',
      ].join('\n');
      const latest = this.db.getRun(runId) ?? run;
      const nextMsgs = [...latest.messages, { role: 'user', content: retryPrompt }];
      const { run: updated } = this.emitTransition(
        runId,
        {
          status: RUN_STATUS.QUEUED,
          messages: nextMsgs,
          currentAction: 'Retrying with recorded evidence',
          errorText: null,
        },
        'run.resumed',
        { reason: 'retry_with_evidence', verificationStatus: ver.status ?? 'unverified' }
      );
      this.scheduleRun(runId);
      return updated;
    }

    if (body.action === 'reprioritize') {
      const priority = Number(body.priority ?? 0);
      const { run: updated } = this.emitTransition(
        runId,
        { priority },
        'run.reprioritized',
        { priority }
      );
      return updated;
    }

    if (body.action === 'approve_plan') {
      if (run.mode !== 'plan') {
        throw new StaleRevisionError(`Run ${runId} is not in plan mode.`);
      }
      if (
        body.expectedPlanRevision !== undefined &&
        run.planRevision !== body.expectedPlanRevision
      ) {
        throw new StaleRevisionError(
          `Stale plan revision: expected ${body.expectedPlanRevision}, actual ${run.planRevision}`
        );
      }
      const messages = [
        ...run.messages,
        {
          role: 'user',
          content: `Plan revision ${run.planRevision} approved. You may now execute the plan (individual write/shell approval rules still apply).`,
        },
      ];
      const { run: updated } = this.emitTransition(
        runId,
        {
          mode: 'execute',
          status: RUN_STATUS.QUEUED,
          messages,
          currentAction: `Executing approved plan rev ${run.planRevision}`,
        },
        'plan.approved',
        { planRevision: run.planRevision }
      );
      this.scheduleRun(runId);
      return updated;
    }

    if (body.action === 'steer') {
      const text = (body.message ?? '').trim();
      if (!text) throw new Error('Steer message cannot be empty.');
      const kind = body.kind ?? 'next_turn';
      const item = this.db.enqueueSteering(runId, text, kind, body.parts);
      this.emitEvent(runId, 'steering.queued', { item });
      const active = this.activeRuns.get(runId);
      if (kind === 'immediate' && active) {
        active.immediateSteerPending = true;
      }
      return this.db.getRun(runId)!;
    }

    if (body.action === 'steer_update') {
      if (!body.steeringId) throw new Error('steeringId is required.');
      const updated = this.db.updateSteering(runId, body.steeringId, {
        content: body.message,
        kind: body.kind,
      });
      if (!updated) throw new StaleRevisionError('Steering item not found or already consumed.');
      this.emitEvent(runId, 'steering.updated', { item: updated });
      return this.db.getRun(runId)!;
    }

    if (body.action === 'steer_delete') {
      if (!body.steeringId) throw new Error('steeringId is required.');
      const ok = this.db.deleteSteering(runId, body.steeringId);
      if (!ok) throw new StaleRevisionError('Steering item not found or already consumed.');
      this.emitEvent(runId, 'steering.deleted', { steeringId: body.steeringId });
      return this.db.getRun(runId)!;
    }

    if (body.action === 'steer_reorder') {
      const ids = Array.isArray(body.orderedIds) ? body.orderedIds : [];
      const items = this.db.reorderSteering(runId, ids);
      this.emitEvent(runId, 'steering.reordered', { orderedIds: ids, count: items.length });
      return this.db.getRun(runId)!;
    }

    if (body.action === 'pause') {
      if (
        run.status === RUN_STATUS.COMPLETED ||
        run.status === RUN_STATUS.FAILED ||
        run.status === RUN_STATUS.CANCELLED
      ) {
        throw new StaleRevisionError(`Cannot pause run in terminal state "${run.status}".`);
      }
      // SEC-010: reject decision waiters on pause so a stale approval cannot resurrect a paused run
      for (const [decId, waiter] of [...this.decisionWaiters.entries()]) {
        const dec = this.db.getDecision(decId);
        if (dec?.runId === runId) {
          this.decisionWaiters.delete(decId);
          waiter.reject(createAbortError('Run paused'));
        }
      }
      const active = this.activeRuns.get(runId);
      if (active) {
        active.pauseRequested = true;
        active.controller.abort();
      }
      const { run: updated } = this.emitTransition(
        runId,
        { status: RUN_STATUS.PAUSED, currentAction: 'Paused by user' },
        'run.paused',
        {}
      );
      return updated;
    }

    if (body.action === 'resume') {
      if (
        run.status !== RUN_STATUS.PAUSED &&
        run.status !== RUN_STATUS.INTERRUPTED &&
        run.status !== RUN_STATUS.QUEUED
      ) {
        throw new StaleRevisionError(`Cannot resume run in state "${run.status}".`);
      }
      const { run: updated } = this.emitTransition(
        runId,
        { status: RUN_STATUS.QUEUED, currentAction: 'Resumed by user', errorText: null },
        'run.resumed',
        {}
      );
      this.scheduleRun(runId);
      return updated;
    }

    if (body.action === 'cancel') {
      if (run.status === RUN_STATUS.COMPLETED || run.status === RUN_STATUS.CANCELLED) {
        throw new StaleRevisionError(`Cannot cancel run in state "${run.status}".`);
      }
      this.db.cancelPendingDecisionsForRun(runId);
      for (const [decId, waiter] of [...this.decisionWaiters.entries()]) {
        const dec = this.db.getDecision(decId);
        if (dec?.runId === runId) {
          this.decisionWaiters.delete(decId);
          waiter.reject(createAbortError('Run cancelled'));
        }
      }
      const active = this.activeRuns.get(runId);
      if (active) {
        active.controller.abort();
      }
      const { run: updated } = this.emitTransition(
        runId,
        {
          status: RUN_STATUS.CANCELLED,
          currentAction: null,
          completedAt: new Date().toISOString(),
        },
        'run.cancelled',
        {}
      );
      return updated;
    }

    throw new Error(`Unsupported control action: ${String(body.action)}`);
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
      editedMemory?: Record<string, unknown>;
      grant?: DesktopGrantOffer['scope'];
    }
  ): Promise<{ accepted: boolean; decision: PendingDecisionRecord | null; reason?: string; run?: RunRecord }> {
    const existingDec = this.db.getDecision(decisionId);
    if (!existingDec || existingDec.runId !== runId) {
      return { accepted: false, decision: null, reason: 'Decision not found' };
    }

    const offers = Array.isArray(existingDec.payload.grants) ? (existingDec.payload.grants as DesktopGrantOffer[]) : [];
    const grant = body.grant && body.decision === 'approve' ? offers.find((o) => o.scope === body.grant) : undefined;
    if (body.grant && !grant) {
      return { accepted: false, decision: existingDec, reason: 'This approval was not offered for the run' };
    }

    let normalizedAnswer: unknown = body.answer ?? null;
    if (existingDec.kind === DECISION_KIND.CLARIFICATION && body.decision === 'answer') {
      const questions = Array.isArray(existingDec.payload.questions)
        ? (existingDec.payload.questions as ClarificationQuestion[])
        : [];
      if (questions.length > 0 && !existingDec.payload.loopPause) {
        normalizedAnswer = { answers: validateClarificationAnswer(questions, body.answer) };
      }
    }

    const resolution: Record<string, unknown> = {
      decision: body.decision,
      reason: body.reason ?? null,
      answer: normalizedAnswer,
      ...(Array.isArray(body.acceptedHunks)
        ? { acceptedHunks: body.acceptedHunks.filter((n) => Number.isInteger(n) && n >= 0) }
        : {}),
      ...(body.editedMemory && typeof body.editedMemory === 'object'
        ? { editedMemory: body.editedMemory }
        : {}),
      ...(grant ? { grant } : {}),
      resolvedAt: new Date().toISOString(),
    };

    const res = this.db.resolveDecisionOnce(runId, decisionId, body.actionRevision, resolution);
    if (!res.accepted || !res.decision) {
      return res;
    }

    if (grant) {
      const grants = this.desktopGrantsByRun.get(runId) ?? { desktop: false, apps: new Map<string, string>() };
      if (grant.scope === 'desktop') grants.desktop = true;
      else grants.apps.set(grant.key, grant.name);
      this.desktopGrantsByRun.set(runId, grants);
    }

    this.emitEvent(runId, 'decision.resolved', {
      decisionId: res.decision.id,
      attemptId: res.decision.attemptId,
      actionRevision: res.decision.actionRevision,
      resolution,
    });

    const waiter = this.decisionWaiters.get(decisionId);
    if (waiter) {
      this.decisionWaiters.delete(decisionId);
      waiter.resolve(resolution);
      return { accepted: true, decision: res.decision, run: this.db.getRun(runId) ?? undefined };
    }

    if (res.decision.attemptId) {
      await this.finishRestoredAttempt(runId, res.decision, resolution);
    } else if (res.decision.payload.loopPause) {
      const parsed = extractLoopGuardChoice(resolution);
      if (parsed.action === 'cancel') {
        await this.controlRun(runId, { action: 'cancel' });
      } else {
        const curRun = this.db.getRun(runId);
        if (curRun) {
          const nextMsgs = [
            ...curRun.messages,
            { role: 'user', content: `[Loop Guard resolved] ${parsed.guidance}` },
          ];
          this.emitTransition(
            runId,
            { status: RUN_STATUS.QUEUED, messages: nextMsgs, currentAction: 'Resuming after loop guard' },
            'run.resumed',
            { loopGuardResolution: parsed.guidance }
          );
          this.scheduleRun(runId);
        }
      }
    }

    return { accepted: true, decision: res.decision, run: this.db.getRun(runId) ?? undefined };
  }

  private async finishRestoredAttempt(
    runId: string,
    decision: PendingDecisionRecord,
    resolution: Record<string, unknown>
  ): Promise<void> {
    const run = this.db.getRun(runId);
    const attempt = decision.attemptId ? this.db.getToolAttempt(decision.attemptId) : null;
    if (!run || !attempt) return;

    const messages = [...run.messages];

    if (decision.kind === DECISION_KIND.CLARIFICATION) {
      const payloadText = JSON.stringify(resolution.answer ?? { skipped: true });
      this.db.updateToolAttempt(attempt.id, {
        status: TOOL_ATTEMPT_STATUS.COMPLETED,
        resultSummary: 'User answered clarification question',
        isError: false,
        finishedAt: new Date().toISOString(),
      });
      messages.push({
        role: 'tool',
        tool_call_id: attempt.toolCallId,
        content: payloadText,
      });
      this.emitTransition(
        runId,
        { status: RUN_STATUS.QUEUED, messages, currentAction: 'Clarification received; continuing run' },
        'tool.result',
        {
          attemptId: attempt.id,
          toolCallId: attempt.toolCallId,
          toolName: attempt.toolName,
          isError: false,
          summary: 'User answered clarification question',
        }
      );
      this.scheduleRun(runId);
      return;
    }

    if (decision.kind === DECISION_KIND.MEMORY_PROPOSAL) {
      if (resolution.decision !== 'approve') {
        const denialMsg = `Memory proposal rejected by user${resolution.reason ? `: ${resolution.reason}` : '.'}`;
        this.db.updateToolAttempt(attempt.id, {
          status: TOOL_ATTEMPT_STATUS.DENIED,
          resultSummary: denialMsg,
          isError: false,
          finishedAt: new Date().toISOString(),
        });
        messages.push({
          role: 'tool',
          tool_call_id: attempt.toolCallId,
          content: denialMsg,
        });
        this.emitTransition(
          runId,
          { status: RUN_STATUS.QUEUED, messages, currentAction: 'Memory proposal rejected; continuing' },
          'tool.result',
          {
            attemptId: attempt.id,
            toolCallId: attempt.toolCallId,
            toolName: attempt.toolName,
            isError: false,
            summary: denialMsg,
          }
        );
        this.scheduleRun(runId);
        return;
      }

      const savedMsg = this.saveApprovedMemoryProposal(run, decision, resolution);
      this.db.updateToolAttempt(attempt.id, {
        status: savedMsg.isError ? TOOL_ATTEMPT_STATUS.FAILED : TOOL_ATTEMPT_STATUS.COMPLETED,
        resultSummary: savedMsg.summary,
        isError: savedMsg.isError,
        finishedAt: new Date().toISOString(),
      });
      messages.push({
        role: 'tool',
        tool_call_id: attempt.toolCallId,
        content: savedMsg.content,
      });
      this.emitTransition(
        runId,
        { status: RUN_STATUS.QUEUED, messages, currentAction: savedMsg.summary },
        'tool.result',
        {
          attemptId: attempt.id,
          toolCallId: attempt.toolCallId,
          toolName: attempt.toolName,
          isError: savedMsg.isError,
          summary: savedMsg.summary,
        }
      );
      this.scheduleRun(runId);
      return;
    }

    if (resolution.decision !== 'approve') {
      const denialMsg = `Tool "${attempt.toolName}" denied by user${resolution.reason ? `: ${resolution.reason}` : '.'}`;
      this.recordVerificationIfEnabled(run, {
        kind: 'check',
        toolName: attempt.toolName,
        rawArgs: attempt.argsJson,
        content: denialMsg,
        isError: true,
        denied: true,
        artifactId: null,
        summary: denialMsg,
      });
      this.db.updateToolAttempt(attempt.id, {
        status: TOOL_ATTEMPT_STATUS.DENIED,
        resultSummary: denialMsg,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      messages.push({
        role: 'tool',
        tool_call_id: attempt.toolCallId,
        content: denialMsg,
      });
      this.emitTransition(
        runId,
        { status: RUN_STATUS.QUEUED, messages, currentAction: 'Tool denied; continuing run' },
        'tool.result',
        {
          attemptId: attempt.id,
          toolCallId: attempt.toolCallId,
          toolName: attempt.toolName,
          isError: true,
          summary: denialMsg,
        }
      );
      this.scheduleRun(runId);
      return;
    }

    // SEC-010: guard restored approval execution against emergency stop, pause/cancel, Plan Mode, disabled tools, and repair budget
    if (this.getEmergencyStop().active) {
      const stopMsg = 'Blocked: Emergency Stop is active.';
      this.db.updateToolAttempt(attempt.id, {
        status: TOOL_ATTEMPT_STATUS.CANCELLED,
        resultSummary: stopMsg,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      return;
    }
    if (run.status === RUN_STATUS.PAUSED || run.status === RUN_STATUS.CANCELLED) {
      const stopMsg = `Blocked: run is ${run.status}.`;
      this.db.updateToolAttempt(attempt.id, {
        status: TOOL_ATTEMPT_STATUS.CANCELLED,
        resultSummary: stopMsg,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      return;
    }
    if (
      isToolDisabled({
        toolName: attempt.toolName,
        disabledTools: run.disabledTools,
        disabledToolCategories: run.disabledToolCategories,
      })
    ) {
      const stopMsg = `Blocked: tool "${attempt.toolName}" is disabled.`;
      this.db.updateToolAttempt(attempt.id, {
        status: TOOL_ATTEMPT_STATUS.DENIED,
        resultSummary: stopMsg,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      return;
    }
    if (run.mode === 'plan') {
      const planCheck = isToolAllowedInPlanMode(
        attempt.toolName,
        attempt.argsJson,
        run.workspacePath,
        buildEffectivePolicy(run.policyOverride)
      );
      if (!planCheck.allowed) {
        const stopMsg = `Blocked by Plan Mode: ${planCheck.reason ?? `"${attempt.toolName}" is not permitted.`}`;
        this.db.updateToolAttempt(attempt.id, {
          status: TOOL_ATTEMPT_STATUS.DENIED,
          resultSummary: stopMsg,
          isError: true,
          finishedAt: new Date().toISOString(),
        });
        return;
      }
    }
    if (run.verifyEnabled && BUILTIN_FILE_WRITE_TOOLS.has(attempt.toolName) && isRepairBudgetExhausted(run.verificationState)) {
      const stopMsg = 'Blocked: verification repair budget exhausted.';
      this.db.updateToolAttempt(attempt.id, {
        status: TOOL_ATTEMPT_STATUS.DENIED,
        resultSummary: stopMsg,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      return;
    }

    let preState = (attempt.preState as unknown as FilePreState | null) ?? null;
    const acceptedHunks = Array.isArray(resolution.acceptedHunks)
      ? (resolution.acceptedHunks as number[])
      : undefined;
    if (preState && acceptedHunks && BUILTIN_FILE_WRITE_TOOLS.has(attempt.toolName)) {
      preState = recomputePartialPreState(preState, attempt.argsJson, attempt.toolName, acceptedHunks);
      this.db.updateToolAttempt(attempt.id, {
        preState: preState as unknown as Record<string, unknown>,
      });
    }
    this.db.updateToolAttempt(attempt.id, {
      status: TOOL_ATTEMPT_STATUS.DISPATCHED,
      leaseOwner: this.cfg.instanceId,
      leaseExpiresAt: new Date(Date.now() + LEASE_DURATION_MS).toISOString(),
    });
    this.emitEvent(runId, 'tool.dispatched', {
      attemptId: attempt.id,
      toolCallId: attempt.toolCallId,
      toolName: attempt.toolName,
    });

    try {
      const outcome = await executeServiceTool(attempt.toolName, attempt.argsJson, {
        runId,
        workspaceId: run.workspaceId,
        workspaceRoot: run.workspacePath,
        conversationId: run.conversationId,
        proxyArtifactsDir: this.cfg.proxyArtifactsDir,
        db: this.db,
        llamaUrl: this.cfg.llamaUrl,
        enableMcpTools: run.enableMcpTools,
        providers: this.providers,
        preState,
        turnIndex: attempt.stepSeq,
        attemptId: attempt.id,
        acceptedHunks,
        desktopScope: decision.payload.desktopScope as string[] | undefined,
      });

      if (outcome.snapshotId) {
        this.emitEvent(runId, 'file.snapshotted', {
          attemptId: attempt.id,
          snapshotId: outcome.snapshotId,
          turnIndex: attempt.stepSeq,
        });
      }
      this.recordOutcomeVerification(run, attempt.toolName, attempt.argsJson, preState, outcome);

      this.db.updateToolAttempt(attempt.id, {
        status: outcome.isError ? TOOL_ATTEMPT_STATUS.FAILED : TOOL_ATTEMPT_STATUS.COMPLETED,
        leaseOwner: null,
        leaseExpiresAt: null,
        resultSummary: outcome.summary,
        artifactId: outcome.artifactId,
        isError: outcome.isError,
        finishedAt: new Date().toISOString(),
      });
      const safeOutcomeText = redactSensitiveText(outcome.content).text;
      messages.push({
        role: 'tool',
        tool_call_id: attempt.toolCallId,
        content:
          outcome.parts && outcome.parts.length > 0
            ? [{ type: 'text', text: safeOutcomeText }, ...outcome.parts]
            : safeOutcomeText,
      });
      this.emitTransition(
        runId,
        { status: RUN_STATUS.QUEUED, messages, currentAction: outcome.summary },
        'tool.result',
        {
          attemptId: attempt.id,
          toolCallId: attempt.toolCallId,
          toolName: attempt.toolName,
          isError: outcome.isError,
          summary: outcome.summary,
          artifactId: outcome.artifactId,
        }
      );
      this.scheduleRun(runId);
    } catch (err) {
      const isStale = err instanceof StaleFileError;
      const isQuota = err instanceof StorageQuotaExceededError;
      const msg = redactSensitiveText(err instanceof Error ? err.message : String(err)).text;
      this.db.updateToolAttempt(attempt.id, {
        status: TOOL_ATTEMPT_STATUS.FAILED,
        leaseOwner: null,
        leaseExpiresAt: null,
        resultSummary: msg,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      messages.push({
        role: 'tool',
        tool_call_id: attempt.toolCallId,
        content: `Error: ${msg}`,
      });
      this.emitTransition(
        runId,
        {
          status: isStale || isQuota ? RUN_STATUS.FAILED : RUN_STATUS.QUEUED,
          messages,
          errorText: isStale || isQuota ? msg : null,
          currentAction: isStale || isQuota ? null : `Tool error: ${attempt.toolName}`,
        },
        'tool.result',
        {
          attemptId: attempt.id,
          toolCallId: attempt.toolCallId,
          toolName: attempt.toolName,
          isError: true,
          errorCode: isStale ? 'stale_file' : isQuota ? 'storage_quota_exceeded' : 'tool_error',
          summary: msg,
        }
      );
      if (!isStale && !isQuota) {
        this.scheduleRun(runId);
      }
    }
  }

  private snapshotTrackedFileHashes(run: RunRecord, extraFiles: string[] = []): Record<string, string> {
    const hashes: Record<string, string> = {};
    const names = new Set([...(run.verificationState?.filesModified ?? []), ...extraFiles]);
    for (const rel of names) {
      try {
        const abs = path.resolve(run.workspacePath, rel);
        const h = sha256File(abs);
        if (h) hashes[rel] = h;
      } catch {
        // ignore missing or unreadable file
      }
    }
    return hashes;
  }

  private recordVerificationIfEnabled(
    run: RunRecord,
    params:
      | { kind: 'mutation'; relPath: string; sha256After?: string | null }
      | {
          kind: 'check';
          toolName: string;
          rawArgs: string;
          content: string;
          isError: boolean;
          denied?: boolean;
          artifactId: string | null;
          summary: string;
        }
  ): { guidanceMessage: string | null } {
    if (!run.verifyEnabled) return { guidanceMessage: null };
    const latest = this.db.getRun(run.id) ?? run;
    const baseState =
      latest.verificationState ?? createInitialVerificationState(true, DEFAULT_MAX_REPAIRS);

    if (params.kind === 'mutation') {
      const nextState = recordFileMutation(baseState, params.relPath, params.sha256After);
      this.db.updateRunVerification(run.id, nextState);
      this.emitEvent(run.id, 'verification.updated', {
        status: nextState.status,
        candidateRevision: nextState.candidateRevision,
        repairsUsed: nextState.repairsUsed,
        remainingRepairs: nextState.remainingRepairs,
        filesModified: nextState.filesModified,
        unverifiedChanges: nextState.unverifiedChanges,
      });
      return { guidanceMessage: null };
    }

    let commandOrInput = params.toolName;
    try {
      const parsed = parseArgsObject(params.rawArgs);
      if (typeof parsed.command === 'string' && parsed.command.trim()) {
        commandOrInput = parsed.command.trim();
      } else if (typeof parsed.expression === 'string' && parsed.expression.trim()) {
        commandOrInput = parsed.expression.trim();
      } else if (typeof parsed.path === 'string' && parsed.path.trim()) {
        commandOrInput = `${params.toolName}:${parsed.path.trim()}`;
      }
    } catch {
      commandOrInput = params.rawArgs.slice(0, 200) || params.toolName;
    }

    // Ensure durable evidence artifact exists for non-empty check outputs
    let evidenceArtifactId = params.artifactId;
    if (!evidenceArtifactId && params.content.trim().length > 0 && params.toolName === 'exec_shell_command') {
      try {
        const art = this.db.storeArtifact({
          runId: run.id,
          workspaceId: latest.workspaceId,
          kind: 'verification_evidence',
          name: `verify_attempt_${baseState.checks.length + 1}.txt`,
          mimeType: 'text/plain',
          content: redactSensitiveText(params.content).text,
        });
        evidenceArtifactId = art.id;
      } catch {
        // quota errors must not crash verification recording
      }
    }

    const recorded = recordVerificationCheck(baseState, {
      toolName: params.toolName,
      commandOrInput,
      rawArgs: params.rawArgs,
      content: params.content,
      isError: params.isError,
      denied: params.denied,
      cwd: latest.workspacePath,
      fileHashes: this.snapshotTrackedFileHashes(latest),
      evidenceArtifactId,
      summary: params.summary,
    });
    this.db.updateRunVerification(run.id, recorded.state);
    this.emitEvent(run.id, 'verification.updated', {
      status: recorded.state.status,
      candidateRevision: recorded.state.candidateRevision,
      repairsUsed: recorded.state.repairsUsed,
      maxRepairs: recorded.state.maxRepairs,
      remainingRepairs: recorded.state.remainingRepairs,
      latestCheck: recorded.record,
      blockedReason: recorded.state.blockedReason,
      uncertaintyNote: recorded.state.uncertaintyNote,
      duplicate: recorded.duplicate,
      noProgress: recorded.noProgress,
      repairExhausted: recorded.repairExhausted,
    });
    return { guidanceMessage: recorded.guidanceMessage };
  }

  private recordOutcomeVerification(
    run: RunRecord,
    toolName: string,
    rawArgs: string,
    preState: FilePreState | null,
    outcome: { content: string; isError: boolean; artifactId: string | null; summary: string }
  ): string | null {
    if (!run.verifyEnabled) return null;
    if (BUILTIN_FILE_WRITE_TOOLS.has(toolName) && !outcome.isError && preState?.relPath) {
      this.recordVerificationIfEnabled(run, {
        kind: 'mutation',
        relPath: preState.relPath,
        sha256After: sha256File(preState.path),
      });
      return null;
    }
    if (isVerificationToolCall(toolName, rawArgs)) {
      return this.recordVerificationIfEnabled(run, {
        kind: 'check',
        toolName,
        rawArgs,
        content: outcome.content,
        isError: outcome.isError,
        artifactId: outcome.artifactId,
        summary: outcome.summary,
      }).guidanceMessage;
    }
    return null;
  }

  private computeVerificationSummary(runId: string): VerificationSummary {
    const run = this.db.getRun(runId);
    const vState = run?.verificationState ?? null;
    const attempts = this.db.getToolAttempts(runId);
    const filesModified = new Set<string>(vState?.filesModified ?? []);
    const verifiedChecks: string[] = [];
    const failedChecks: string[] = [];
    let lastWriteIdx = -1;
    let lastPassIdx = -1;

    attempts.forEach((att, idx) => {
      if (BUILTIN_FILE_WRITE_TOOLS.has(att.toolName) && att.status === TOOL_ATTEMPT_STATUS.COMPLETED) {
        const pre = att.preState as unknown as FilePreState | null;
        if (pre?.relPath) filesModified.add(pre.relPath);
        lastWriteIdx = idx;
      }
      if (att.toolName === 'exec_shell_command') {
        if (!att.isError && att.status === TOOL_ATTEMPT_STATUS.COMPLETED) {
          verifiedChecks.push(att.resultSummary ?? 'shell check passed');
          lastPassIdx = idx;
        } else if (att.status === TOOL_ATTEMPT_STATUS.FAILED) {
          failedChecks.push(att.resultSummary ?? 'shell check failed');
        }
      }
    });

    const pendingDeliverables: string[] = [];
    if (run?.plan) {
      for (const s of run.plan.steps) {
        if (s.status !== 'verified' && s.status !== 'skipped') {
          pendingDeliverables.push(s.title);
        }
      }
    }

    if (vState) {
      return {
        filesModified: [...filesModified],
        verifiedChecks: vState.verifiedChecks,
        failedChecks: vState.failedChecks,
        unverifiedChanges: vState.unverifiedChanges,
        status: vState.status,
        candidateRevision: vState.candidateRevision,
        repairsUsed: vState.repairsUsed,
        maxRepairs: vState.maxRepairs,
        remainingRepairs: vState.remainingRepairs,
        checks: vState.checks,
        blockedReason: vState.blockedReason,
        uncertaintyNote: vState.uncertaintyNote,
        pendingDeliverables,
      };
    }

    const unverifiedChanges = filesModified.size > 0 && lastPassIdx < lastWriteIdx;
    return {
      filesModified: [...filesModified],
      verifiedChecks,
      failedChecks,
      unverifiedChanges,
      status:
        failedChecks.length > 0
          ? 'failed'
          : unverifiedChanges
            ? 'unverified'
            : verifiedChecks.length > 0
              ? 'passed'
              : 'unverified',
      pendingDeliverables,
    };
  }

  private budgetRemainingNotice(run: RunRecord, control: ActiveRunControl): string | null {
    const max = run.budget?.maxToolCalls;
    if (max === undefined || max < 4) return null;
    const rem = max - control.toolCallsUsed;
    if (rem === 0) {
      return `[Budget notice: 0 tool calls remaining (${control.toolCallsUsed}/${max}). Do NOT call another tool; write your final answer now summarizing verified results and anything still pending.]`;
    }
    if (rem === 1 || rem === 2) {
      return `[Budget notice: ${rem} tool call(s) remaining (${control.toolCallsUsed}/${max}). Reserve room to finish verification and write your final answer.]`;
    }
    return null;
  }

  private checkBudgetExceeded(run: RunRecord, control: ActiveRunControl): string | null {
    const b = run.budget;
    if (!b) return null;
    if (b.maxToolCalls !== undefined && control.toolCallsUsed >= b.maxToolCalls) {
      return `Tool call budget reached (${control.toolCallsUsed}/${b.maxToolCalls}).`;
    }
    if (b.maxWallMs !== undefined && Date.now() - control.startedAtMs >= b.maxWallMs) {
      return `Wall-time budget reached (${b.maxWallMs}ms).`;
    }
    if (
      b.maxFailedStrategies !== undefined &&
      control.detector.failedStrategies() >= b.maxFailedStrategies
    ) {
      return `Failed-strategy budget reached (${control.detector.failedStrategies()}/${b.maxFailedStrategies}).`;
    }
    return null;
  }

  private async runLoop(runId: string, control: ActiveRunControl): Promise<void> {
    const initialRun = this.db.getRun(runId);
    if (!initialRun) return;
    if (
      initialRun.status === RUN_STATUS.COMPLETED ||
      initialRun.status === RUN_STATUS.CANCELLED ||
      initialRun.status === RUN_STATUS.PAUSED
    ) {
      return;
    }

    this.emitTransition(
      runId,
      { status: RUN_STATUS.RUNNING, currentAction: 'Starting turn', errorText: null },
      'run.status',
      { reason: 'started' }
    );

    const policy = buildEffectivePolicy(initialRun.policyOverride);
    let mcpDefs: typeof BUILTIN_TOOL_DEFINITIONS = [];
    if (initialRun.enableMcpTools) {
      const discovery = await this.refreshMcpDiscovery();
      if (discovery.ok) {
        mcpDefs = discovery.tools;
      } else {
        this.emitEvent(runId, 'mcp.discovery_warning', {
          status: 'unavailable',
          error: discovery.error,
          attempts: discovery.attempts,
          message: `MCP tool discovery failed after ${discovery.attempts} attempt(s): ${discovery.error}. Continuing with built-in tools only.`,
        });
      }
    }
    const adapterBundle = this.providers.getEnabledAdapterToolDefs();
    const providerByTool: Record<string, string> = {
      ...this.mcpServerByTool,
      ...adapterBundle.providerByTool,
    };
    const allToolDefs = filterDisabledTools(
      [
        ...BUILTIN_TOOL_DEFINITIONS,
        ...(initialRun.enableMemory ? MEMORY_TOOL_DEFINITIONS : []),
        ...adapterBundle.defs,
        ...mcpDefs,
      ],
      initialRun.disabledTools,
      initialRun.disabledToolCategories,
      providerByTool
    );
    this.permittedToolDefsByRun.set(runId, allToolDefs);
    this.providerByToolByRun.set(runId, providerByTool);
    control.toolIndex = buildToolIndex(
      [...allToolDefs, TOOL_CATALOG_DEFINITION],
      providerByTool
    );

    const baseClient = createOpenAIClient({
      baseUrl: this.cfg.llamaUrl,
      model: initialRun.model ?? undefined,
      params: initialRun.inferenceParams ?? undefined,
    });
    const compactionBaseClient = createOpenAIClient({
      baseUrl: this.cfg.llamaUrl,
      model: initialRun.model ?? undefined,
      params: {
        temperature: 0.2,
        top_p: 0.9,
        max_tokens: 1024,
        reasoning_format: 'auto',
        reasoning_effort: 'none',
        chat_template_kwargs: { enable_thinking: false },
      },
    });

    const self = this;
    const hydrateMessages = (msgs: Message[]): Message[] =>
      msgs.map((msg) => {
        if (!Array.isArray(msg.content)) return msg;
        const nextParts = msg.content.map((part) => {
          const rec = part as unknown as { type?: string; attachmentId?: string };
          if (rec.type !== 'agent_attachment' || !rec.attachmentId) return part;
          const loaded = self.db.readAttachmentBuffer(rec.attachmentId);
          // SEC-030: enforce same-workspace attachment isolation
          if (!loaded || (initialRun.workspaceId && loaded.attachment.workspaceId !== initialRun.workspaceId)) {
            return { type: 'text' as const, text: `[Missing attachment ${rec.attachmentId}]` };
          }
          return {
            type: 'image_url' as const,
            image_url: {
              url: `data:${loaded.attachment.mimeType};base64,${loaded.buffer.toString('base64')}`,
            },
          };
        });
        return { ...msg, content: nextParts } as Message;
      });

    let currentTurnIndex = 0;
    const queuedClient: InferenceClient = {
      stream: async function* (req): AsyncGenerator<InferenceEvent> {
        const latest = self.db.getRun(runId);
        const priority = latest?.priority ?? 0;
        const release = await self.queue.acquire(runId, priority, req.signal);
        try {
          const controlled = applyContextControlsForInference(
            req.messages,
            latest?.contextControls
          );
          for await (const ev of baseClient.stream({
            ...req,
            messages: hydrateMessages(controlled),
          })) {
            yield ev;
          }
        } finally {
          release();
        }
      },
    };
    const queuedCompactionClient: InferenceClient = {
      stream: async function* (req): AsyncGenerator<InferenceEvent> {
        const latest = self.db.getRun(runId);
        const priority = latest?.priority ?? 0;
        const release = await self.queue.acquire(runId, priority, req.signal);
        try {
          for await (const ev of compactionBaseClient.stream({
            ...req,
            messages: hydrateMessages(req.messages),
          })) {
            yield ev;
          }
        } finally {
          release();
        }
      },
    };

    const toHarnessTool = (definition: typeof BUILTIN_TOOL_DEFINITIONS[number]): Tool => ({
      definition,
      execute: async (call: ToolCall, context): Promise<ToolResult> => {
        return await this.executeManagedToolCall(
          runId,
          call,
          policy,
          control,
          currentTurnIndex,
          context.signal
        );
      },
    });
    const toolsByDefName = new Map<string, Tool>();
    for (const def of allToolDefs) {
      toolsByDefName.set(def.function.name, toHarnessTool(def));
    }
    toolsByDefName.set(TOOL_CATALOG_DEFINITION.function.name, toHarnessTool(TOOL_CATALOG_DEFINITION));

    const resolveRunTools = (): Tool[] => {
      const latestRun = self.db.getRun(runId);
      const liveAdapters = self.providers.getEnabledAdapterToolDefs();
      const liveEnabledAdapterNames = new Set(liveAdapters.defs.map((d) => d.function.name));
      // Point 2 permission enforcement: re-filter against currently permitted & enabled providers every turn
      const livePermitted = filterDisabledTools(
        allToolDefs.filter((d) => {
          const name = d.function.name;
          if (Object.prototype.hasOwnProperty.call(ADAPTER_TOOL_DEFINITIONS, name)) {
            return liveEnabledAdapterNames.has(name);
          }
          return true;
        }),
        latestRun?.disabledTools ?? initialRun.disabledTools,
        latestRun?.disabledToolCategories ?? initialRun.disabledToolCategories,
        providerByTool
      );
      self.permittedToolDefsByRun.set(runId, livePermitted);
      const selected = selectToolsForRun({
        permittedDefs: livePermitted,
        toolProfile: latestRun?.toolProfile ?? initialRun.toolProfile ?? 'full',
        goal: latestRun?.goal ?? initialRun.goal,
        pinnedTools: latestRun?.pinnedTools ?? [],
        activeTools: latestRun?.activeTools ?? [],
        mcpServerByTool: providerByTool,
        toolIndex: control.toolIndex,
        matchedSkills: control.matchedSkills,
        workspaceSignals: control.workspaceSignals,
        mode: latestRun?.mode ?? initialRun.mode,
      });
      self.sentToolsByRun.delete(runId);
      self.sentToolsByRun.set(
        runId,
        selected.activeDefs.map((def) => ({ def, provider: providerByTool[def.function.name] ?? 'built-in' }))
      );
      if (self.sentToolsByRun.size > MAX_SENT_TOOLS_RUNS) {
        self.sentToolsByRun.delete(self.sentToolsByRun.keys().next().value!);
      }
      return selected.activeDefs
        .map((d) => toolsByDefName.get(d.function.name) ?? toHarnessTool(d));
    };

    const tools: Tool[] = resolveRunTools();
    const rawParallelEnv = Number.parseInt(process.env.AGENT_MAX_PARALLEL_READS ?? '2', 10);
    const maxParallelTools = Number.isFinite(rawParallelEnv)
      ? Math.max(1, Math.min(4, rawParallelEnv))
      : 2;

    const harness = createHarness(queuedClient);
    let workingMessages = [...(this.db.getRun(runId)?.messages ?? [])] as Message[];

    let currentMessageId = `msg_${crypto.randomUUID().slice(0, 12)}`;
    let textBuf = '';
    let reasoningBuf = '';
    let lastFlush = Date.now();

    const flushBuffers = (force = false) => {
      const now = Date.now();
      if (
        !force &&
        textBuf.length < TOKEN_FLUSH_CHARS &&
        reasoningBuf.length < TOKEN_FLUSH_CHARS &&
        now - lastFlush < TOKEN_FLUSH_MS
      ) {
        return;
      }
      if (reasoningBuf) {
        this.emitEvent(runId, 'assistant.reasoning_delta', {
          messageId: currentMessageId,
          delta: reasoningBuf,
        });
        reasoningBuf = '';
      }
      if (textBuf) {
        this.emitEvent(runId, 'assistant.text_delta', {
          messageId: currentMessageId,
          delta: textBuf,
        });
        textBuf = '';
      }
      lastFlush = now;
    };

    // Outer loop allows immediate steering, overflow compaction recovery, or follow-up tasks
    let overflowRetried = false;
    let lastReportedTimings: { prompt_n?: number; cache_n?: number; predicted_n?: number } | null = null;
    while (true) {
      let restartForSteering = false;

      try {
        const stream = harness.run(workingMessages, tools, control.controller.signal, {
          interrupted: () => control.immediateSteerPending,
          maxParallelTools,
          resolveTools: resolveRunTools,
          isParallelSafe: (call) => {
            const latestRun = self.db.getRun(runId);
            if (!latestRun) return false;
            return isParallelSafeToolCall({
              toolName: call.function.name,
              rawArgs: call.function.arguments || '{}',
              workspaceRoot: latestRun.workspacePath,
              policy,
              permissionMode: latestRun.permissionMode,
              alwaysAllowedTools: latestRun.alwaysAllowedTools,
              mcpServer: self.mcpServerByTool[call.function.name],
            });
          },
          prepareTurn: async (history) => {
            let next = [...history];
            let changed = false;

            const steered = this.db.consumePendingSteering(runId, ['immediate', 'next_turn']);
            if (steered.length > 0) {
              control.immediateSteerPending = false;
              control.failures.reset();
              changed = true;
              for (const item of steered) {
                const steerText = `[Steering:${item.kind}] ${item.content}`;
                next.push(
                  item.parts && item.parts.length > 0
                    ? ({ role: 'user', content: [{ type: 'text', text: steerText }, ...item.parts] } as Message)
                    : { role: 'user', content: steerText }
                );
                this.emitEvent(runId, 'steering.consumed', { item });
              }
            }

            // Safe turn-boundary observation-only stall advisory (never aborts or lowers effort)
            if (currentTurnIndex > 0) {
              const advisory = control.stallObserver.evaluateTurnBoundary({
                turn: currentTurnIndex,
                madeProgressThisTurn: control.turnMadeProgress,
                repeatedThisTurn: control.turnRepeated,
                turnSignature: control.turnToolSigs.join('|'),
                hasSkills: control.matchedSkills.length > 0,
              });
              const snapMetrics = control.stallObserver.getMetrics();
              self.db.updateRunStallMetrics(runId, snapMetrics);
              control.turnMadeProgress = false;
              control.turnRepeated = false;
              control.turnToolSigs = [];
              if (advisory) {
                changed = true;
                next.push({
                  role: 'user',
                  content: `[Boundary Advisory] ${advisory.reason} ${advisory.suggestion}`,
                });
                self.emitEvent(runId, 'run.stall_advisory', { advisory, metrics: snapMetrics });
              }
            }

            // Service-side auto-compaction honoring configured context budget (default enabled=true, 80% of 131072)
            const runNow = this.db.getRun(runId);
            const autoCompactEnabled = runNow?.contextBudget?.enabled !== false;
            const maxCtx = runNow?.contextBudget?.maxContextTokens ?? 131072;
            const pct = runNow?.contextBudget?.autoCompactPercent ?? 80;
            const preserveSteps = runNow?.contextBudget?.preserveSteps ?? 2;
            const reserveOut = Math.max(0, runNow?.contextBudget?.reserveOutputTokens ?? 0);
            // Clamp reserve strictly for compaction math so huge max_tokens never triggers premature compaction
            const effectiveReserveOut = reserveOut > 0 ? Math.min(reserveOut, Math.floor(maxCtx * 0.25)) : 0;
            const rawBudget = Math.floor((maxCtx * pct) / 100);
            const thresholdTokens =
              effectiveReserveOut > 0 && effectiveReserveOut < maxCtx
                ? Math.max(120, Math.min(rawBudget, maxCtx - effectiveReserveOut))
                : Math.max(120, rawBudget);
            const reportedTokens = lastReportedTimings
              ? (lastReportedTimings.prompt_n ?? 0) +
                (lastReportedTimings.cache_n ?? 0) +
                (lastReportedTimings.predicted_n ?? 0)
              : 0;
            let estTokens = Math.max(reportedTokens, estimateMessageTokens(next));

            // Selective pruning of stale large tool outputs BEFORE expensive full summarization
            const selectiveEnabled = runNow?.contextBudget?.selectivePruning !== false;
            const pruneTrigger = Math.max(120, Math.floor(thresholdTokens * 0.75));
            if (autoCompactEnabled && selectiveEnabled && estTokens >= pruneTrigger && runNow) {
              const pinnedArtifactIds = new Set(
                self.db
                  .listArtifacts(runId)
                  .filter((a) => a.pinned)
                  .map((a) => a.id)
              );
              const pruned = pruneStaleToolOutputs({
                messages: next,
                controls: runNow.contextControls,
                preserveRecentToolCount: 2,
                preserveSteps,
                minCharsToPrune: 2400,
                storeArtifact: (name, redactedContent) =>
                  self.db.storeArtifact({
                    runId,
                    workspaceId: runNow.workspaceId,
                    kind: 'pruned_tool_output',
                    name,
                    mimeType: 'text/plain',
                    content: redactedContent,
                  }),
                isArtifactPinned: (artId) => pinnedArtifactIds.has(artId),
              });
              if (pruned.prunedCount > 0) {
                next = pruned.messages;
                changed = true;
                lastReportedTimings = null;
                estTokens = estimateMessageTokens(next);
                this.emitEvent(runId, 'run.context_pruned', {
                  prunedCount: pruned.prunedCount,
                  beforeTokens: pruned.beforeTokens,
                  afterTokens: pruned.afterTokens,
                  savedTokens: pruned.savedTokens,
                  artifactIds: pruned.artifactIds,
                });
              }
            }

            if (autoCompactEnabled && estTokens >= thresholdTokens) {
              const comp = await runServiceCompaction({
                messages: next,
                client: queuedCompactionClient,
                signal: control.controller.signal,
                preserveSteps,
                maxContextTokens: maxCtx,
                reserveOutputTokens: Math.max(1024, effectiveReserveOut),
                originalGoal: runNow?.goal,
              });
              if (comp.compacted) {
                next = comp.messages;
                changed = true;
                lastReportedTimings = null;
                this.emitEvent(runId, 'run.compacted', {
                  reason: 'budget_threshold',
                  beforeTokens: comp.beforeTokens,
                  afterTokens: comp.afterTokens,
                  thresholdTokens,
                  chunksSummarized: comp.chunksSummarized,
                  mergePasses: comp.mergePasses,
                });
              } else if (comp.reason && comp.reason !== 'nothing_to_compact') {
                this.emitEvent(runId, 'run.compaction_warning', {
                  reason: comp.reason,
                  beforeTokens: comp.beforeTokens,
                  thresholdTokens,
                });
              }
            }

            if (!changed) return undefined;
            this.db.transitionRun(
              runId,
              { messages: next },
              'run.messages_updated',
              { count: next.length }
            );
            return next;
          },
        });

        for await (const event of stream) {
          if (event.type === 'turn_start') {
            currentTurnIndex = typeof event.turn === 'number' ? event.turn : currentTurnIndex + 1;
            currentMessageId = `msg_${crypto.randomUUID().slice(0, 12)}`;
            this.emitEvent(runId, 'turn.started', { turn: event.turn, messageId: currentMessageId });
          } else if (event.type === 'text') {
            control.stallObserver.observeStreamChunk(event.delta, 'text');
            textBuf += event.delta;
            flushBuffers(false);
          } else if (event.type === 'reasoning') {
            control.stallObserver.observeStreamChunk(event.delta, 'reasoning');
            reasoningBuf += event.delta;
            flushBuffers(false);
          } else if (event.type === 'timings') {
            if (event.timings) {
              lastReportedTimings = event.timings as { prompt_n?: number; cache_n?: number; predicted_n?: number };
              control.stallObserver.recordTimings(event.timings as { prompt_n?: number; predicted_n?: number; reasoning_n?: number });
              this.db.updateRunStallMetrics(runId, control.stallObserver.getMetrics());
            }
          } else if (event.type === 'message') {
            flushBuffers(true);
            if (event.timings) {
              lastReportedTimings = event.timings as { prompt_n?: number; cache_n?: number; predicted_n?: number };
              control.stallObserver.recordTimings(event.timings as { prompt_n?: number; predicted_n?: number; reasoning_n?: number });
              this.db.updateRunStallMetrics(runId, control.stallObserver.getMetrics());
            }
            const assistantMsg: Message = {
              role: 'assistant',
              content: event.content,
              ...(event.reasoning ? { reasoning_content: event.reasoning } : {}),
              ...(event.toolCalls && event.toolCalls.length > 0
                ? { tool_calls: event.toolCalls }
                : {}),
            };
            const curRun = this.db.getRun(runId);
            const nextMsgs = [...(curRun?.messages ?? workingMessages), assistantMsg];
            this.emitTransition(
              runId,
              {
                messages: nextMsgs,
                timings: (event.timings as Record<string, unknown> | undefined) ?? curRun?.timings ?? null,
                currentAction:
                  event.toolCalls && event.toolCalls.length > 0
                    ? `Preparing ${event.toolCalls.map((c) => c.function.name).join(', ')}`
                    : null,
              },
              'assistant.message',
              {
                messageId: currentMessageId,
                content: event.content,
                reasoning: event.reasoning ?? null,
                toolCalls: event.toolCalls ?? [],
                final: event.final,
              }
            );
          } else if (event.type === 'tool_result') {
            const curRun = this.db.getRun(runId);
            const safeToolContent =
              typeof event.result.content === 'string'
                ? redactSensitiveText(event.result.content).text
                : event.result.content;
            const msgContent =
              event.result.parts && event.result.parts.length > 0
                ? [{ type: 'text', text: safeToolContent }, ...event.result.parts]
                : safeToolContent;
            const nextMsgs = [
              ...(curRun?.messages ?? []),
              {
                role: 'tool',
                tool_call_id: event.toolCall.id,
                content: msgContent,
              },
            ];
            this.db.transitionRun(
              runId,
              { messages: nextMsgs },
              'run.messages_updated',
              { count: nextMsgs.length, toolCallId: event.toolCall.id }
            );
          } else if (event.type === 'error') {
            flushBuffers(true);
            const errMsg = redactSensitiveText(event.error.message || 'Inference error').text;
            const isOverflow =
              event.error.name === 'ContextOverflowError' ||
              /exceed_context_size|exceeds the available context/i.test(errMsg);
            const curRun = this.db.getRun(runId);

            if (
              isOverflow &&
              !overflowRetried &&
              curRun &&
              curRun.contextBudget?.enabled !== false &&
              curRun.status !== RUN_STATUS.CANCELLED &&
              curRun.status !== RUN_STATUS.PAUSED
            ) {
              overflowRetried = true;
              const maxCtx = curRun.contextBudget?.maxContextTokens ?? 131072;
              const reserveOut = Math.max(1024, curRun.contextBudget?.reserveOutputTokens ?? 1024);
              const curMsgs = curRun.messages as Message[];
              let nextMsgs: Message[];
              const comp = await runServiceCompaction({
                messages: curMsgs,
                client: queuedCompactionClient,
                signal: control.controller.signal,
                preserveSteps: 1,
                maxContextTokens: maxCtx,
                reserveOutputTokens: reserveOut,
                originalGoal: curRun.goal,
              });
              nextMsgs = comp.compacted
                ? comp.messages
                : hardTrimForOverflow(
                    curMsgs,
                    Math.max(256, Math.floor((maxCtx - reserveOut) * 0.55)),
                    curRun.goal
                  );
              lastReportedTimings = null;
              this.emitTransition(
                runId,
                { messages: nextMsgs, currentAction: 'Recovered from context overflow via compaction' },
                'run.compacted',
                {
                  reason: 'context_overflow',
                  beforeTokens: estimateMessageTokens(curMsgs),
                  afterTokens: estimateMessageTokens(nextMsgs),
                  chunksSummarized: comp.chunksSummarized,
                  mergePasses: comp.mergePasses,
                  fallbackTrim: !comp.compacted,
                }
              );
              workingMessages = nextMsgs;
              restartForSteering = true;
              break;
            }

            const isModelOutage = /fetch failed|ECONNREFUSED|HTTP 50[234]|timeout|socket/i.test(errMsg);
            if (curRun && curRun.status !== RUN_STATUS.CANCELLED && curRun.status !== RUN_STATUS.PAUSED) {
              const failed = this.emitTransition(
                runId,
                {
                  status: RUN_STATUS.FAILED,
                  errorText: errMsg,
                  currentAction: null,
                  timings: (event.timings as Record<string, unknown> | undefined) ?? curRun.timings ?? null,
                  completedAt: new Date().toISOString(),
                },
                'run.failed',
                {
                  error: errMsg,
                  errorCode: isModelOutage ? 'model_unavailable' : 'inference_error',
                }
              );
              this.maybeNotifyNative(failed.run, 'Llama Agent Run Failed', 'An agent run stopped due to an error.');
            }
            return;
          } else if (event.type === 'done') {
            flushBuffers(true);
            const curRun = this.db.getRun(runId);
            if (!curRun) return;

            if (event.reason === 'interrupted' && control.immediateSteerPending) {
              control.immediateSteerPending = false;
              workingMessages = [...curRun.messages] as Message[];
              restartForSteering = true;
              break;
            }

            if (event.reason === 'aborted') {
              if (control.pauseRequested || curRun.status === RUN_STATUS.PAUSED) {
                return;
              }
              if (curRun.status !== RUN_STATUS.CANCELLED) {
                this.emitTransition(
                  runId,
                  {
                    status: RUN_STATUS.CANCELLED,
                    currentAction: null,
                    completedAt: new Date().toISOString(),
                  },
                  'run.cancelled',
                  {}
                );
              }
              return;
            }

            // Check if a follow-up steering task is queued before marking complete
            const followUps = this.db.consumePendingSteering(runId, ['follow_up'], 1);
            if (followUps.length > 0) {
              const item = followUps[0];
              const nextMsgs = [
                ...curRun.messages,
                { role: 'user', content: `[Follow-up] ${item.content}` },
              ];
              this.emitTransition(
                runId,
                { messages: nextMsgs, currentAction: 'Starting queued follow-up instruction' },
                'steering.consumed',
                { item }
              );
              workingMessages = nextMsgs as Message[];
              restartForSteering = true;
              break;
            }

            if (curRun.status !== RUN_STATUS.FAILED && curRun.status !== RUN_STATUS.CANCELLED) {
              const verification = this.computeVerificationSummary(runId);
              const stallMetrics = control.stallObserver.getMetrics();
              this.db.updateRunStallMetrics(runId, stallMetrics);
              const nextTimings = {
                ...(curRun.timings ?? {}),
                ...(event.timings ?? {}),
                verification,
                stallMetrics,
              };
              const completed = this.emitTransition(
                runId,
                {
                  status: RUN_STATUS.COMPLETED,
                  currentAction: null,
                  timings: nextTimings,
                  completedAt: new Date().toISOString(),
                },
                'run.completed',
                { reason: event.reason, verification, stallMetrics }
              );
              this.maybeNotifyNative(
                completed.run,
                'Llama Agent Run Completed',
                'A durable agent run finished.'
              );
            }
            return;
          }
        }
      } catch (err) {
        flushBuffers(true);
        const curRun = this.db.getRun(runId);
        if (
          control.pauseRequested ||
          curRun?.status === RUN_STATUS.PAUSED ||
          curRun?.status === RUN_STATUS.CANCELLED
        ) {
          return;
        }
        const msg = redactSensitiveText(err instanceof Error ? err.message : String(err)).text;
        if (msg.includes('Budget exhausted:')) {
          const verification = this.computeVerificationSummary(runId);
          const nextTimings = {
            ...(curRun?.timings ?? {}),
            verification,
          };
          this.db.saveCheckpoint(runId, curRun?.lastSeq ?? 0, 'budget_exhausted', {
            reason: msg,
            verification,
          });
          this.emitTransition(
            runId,
            {
              status: RUN_STATUS.PAUSED,
              currentAction: msg,
              errorText: null,
              timings: nextTimings,
            },
            'budget.exhausted',
            { reason: msg, verification }
          );
          if (curRun) {
            this.maybeNotifyNative(curRun, 'Llama Agent Budget Reached', 'A durable agent run paused at its budget limit.');
          }
          return;
        }
        this.logger.error('Run loop failed unexpectedly', { runId, error: msg });
        const failed = this.emitTransition(
          runId,
          {
            status: RUN_STATUS.FAILED,
            errorText: msg,
            currentAction: null,
            completedAt: new Date().toISOString(),
          },
          'run.failed',
          { error: msg }
        );
        this.maybeNotifyNative(failed.run, 'Llama Agent Run Failed', 'An agent run stopped due to an error.');
        return;
      }

      if (!restartForSteering) break;
    }
  }

  private async awaitDecision(
    runId: string,
    decisionId: string,
    signal?: AbortSignal
  ): Promise<Record<string, unknown>> {
    return await new Promise<Record<string, unknown>>((resolve, reject) => {
      if (signal?.aborted) {
        reject(createAbortError('Run aborted while waiting for decision'));
        return;
      }
      const onAbort = () => {
        this.decisionWaiters.delete(decisionId);
        reject(createAbortError('Run aborted while waiting for decision'));
      };
      signal?.addEventListener('abort', onAbort, { once: true });
      this.decisionWaiters.set(decisionId, {
        resolve: (res) => {
          signal?.removeEventListener('abort', onAbort);
          resolve(res);
        },
        reject: (err) => {
          signal?.removeEventListener('abort', onAbort);
          reject(err);
        },
      });
    });
  }

  private saveApprovedMemoryProposal(
    run: RunRecord,
    decision: PendingDecisionRecord,
    resolution: Record<string, unknown>
  ): { content: string; isError: boolean; summary: string } {
    const edited = (resolution.editedMemory as Record<string, unknown> | undefined) ?? {};
    const rawContent =
      typeof edited.content === 'string' && edited.content.trim()
        ? edited.content.trim()
        : String(decision.payload.content ?? '').trim();
    const scopeRaw = edited.scope ?? decision.payload.scope ?? 'workspace';
    const scope: MemoryScope = scopeRaw === 'personal' ? 'personal' : 'workspace';
    const category =
      typeof edited.category === 'string' && edited.category.trim()
        ? edited.category.trim()
        : String(decision.payload.category ?? 'note');
    const tags = Array.isArray(edited.tags)
      ? edited.tags.filter((t): t is string => typeof t === 'string')
      : Array.isArray(decision.payload.tags)
        ? (decision.payload.tags as unknown[]).filter((t): t is string => typeof t === 'string')
        : [];
    const expiresAt =
      typeof edited.expiresAt === 'string'
        ? edited.expiresAt
        : typeof decision.payload.expiresAt === 'string'
          ? decision.payload.expiresAt
          : null;

    if (!rawContent) {
      return { content: 'Cannot save empty memory.', isError: true, summary: 'Empty memory rejected' };
    }
    const check = redactSensitiveText(rawContent);
    if (check.redactedCount > 0) {
      return {
        content: 'Refused to save memory containing secret or credential material.',
        isError: true,
        summary: 'Memory blocked (contains secret)',
      };
    }

    const mem = this.db.insertMemory({
      workspaceId: scope === 'workspace' ? run.workspaceId : null,
      scope,
      category,
      content: rawContent,
      tags,
      source: `run:${run.id}`,
      expiresAt,
    });
    this.emitEvent(run.id, 'memory.saved', { memory: mem });
    return {
      content: `Saved memory ${mem.id} (${mem.scope}).`,
      isError: false,
      summary: `Saved memory ${mem.id}`,
    };
  }

  private async executeManagedToolCall(
    runId: string,
    call: ToolCall,
    policy: ReturnType<typeof buildEffectivePolicy>,
    control: ActiveRunControl,
    turnIndex: number,
    signal?: AbortSignal
  ): Promise<ToolResult> {
    if (signal?.aborted) {
      throw createAbortError('Run aborted before tool dispatch');
    }
    if (this.getEmergencyStop().active) {
      control.controller.abort();
      throw createAbortError('Emergency stop is active');
    }

    const run = this.db.getRun(runId);
    if (!run) throw new Error(`Run disappeared: ${runId}`);

    const toolName = call.function.name;
    const rawArgs = call.function.arguments || '{}';
    const unwrappedTarget = extractUnwrappedTarget(toolName, rawArgs);
    const actionRevision = run.revision + 1;

    if (MEMORY_TOOL_NAMES.has(toolName) && !run.enableMemory) {
      return {
        content: `Memory tool "${toolName}" is disabled for this run (enableMemory=false).`,
        isError: true,
      };
    }

    const toolSource: 'server' | 'mcp' | 'meta' | 'memory' | 'provider' = BUILTIN_META_TOOLS.has(toolName)
      ? 'meta'
      : MEMORY_TOOL_NAMES.has(toolName)
        ? 'memory'
        : BUILTIN_TOOL_NAMES.has(toolName)
          ? 'server'
          : Object.prototype.hasOwnProperty.call(ADAPTER_TOOL_DEFINITIONS, toolName)
            ? 'provider'
            : 'mcp';
    const providerId = ADAPTER_TOOL_DEFINITIONS[toolName]?.providerId;
    const providerStillDisabled =
      toolSource === 'provider' &&
      !Object.prototype.hasOwnProperty.call(
        this.providers.getEnabledAdapterToolDefs().providerByTool,
        toolName
      );
    if (
      providerStillDisabled ||
      isToolDisabled({
        toolName,
        source: toolSource,
        mcpServer: this.mcpServerByTool[toolName],
        providerId,
        disabledTools: run.disabledTools,
        disabledToolCategories: run.disabledToolCategories,
      })
    ) {
      const msg = `Tool "${toolName}" is disabled by conversation tool settings.`;
      const att = this.db.insertToolAttempt({
        runId,
        stepSeq: run.lastSeq + 1,
        toolCallId: call.id,
        toolName,
        unwrappedTarget,
        argsJson: rawArgs,
        actionRevision,
        status: TOOL_ATTEMPT_STATUS.DENIED,
      });
      this.db.updateToolAttempt(att.id, {
        resultSummary: msg,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      this.emitEvent(runId, 'tool.result', {
        attemptId: att.id,
        toolCallId: call.id,
        toolName,
        unwrappedTarget,
        isError: true,
        errorCode: 'tool_disabled',
        summary: msg,
      });
      return { content: msg, isError: true };
    }

    const isWriteOrMutating =
      BUILTIN_FILE_WRITE_TOOLS.has(toolName) ||
      (toolName === 'exec_shell_command' &&
        !isVerificationToolCall(toolName, rawArgs) &&
        !isToolAllowedInPlanMode(toolName, rawArgs, run.workspacePath, buildEffectivePolicy(run.policyOverride)).allowed);
    if (run.verifyEnabled && isWriteOrMutating) {
      const freshState = this.db.getRun(runId)?.verificationState ?? null;
      if (isRepairBudgetExhausted(freshState)) {
        const msg = `Verification repair limit reached (${freshState!.repairsUsed}/${freshState!.maxRepairs} repairs used after initial failure). Further file edits are blocked; stop editing and report the failure summary and evidence artifact.`;
        const att = this.db.insertToolAttempt({
          runId,
          stepSeq: run.lastSeq + 1,
          toolCallId: call.id,
          toolName,
          unwrappedTarget,
          argsJson: rawArgs,
          actionRevision,
          status: TOOL_ATTEMPT_STATUS.DENIED,
        });
        this.db.updateToolAttempt(att.id, {
          resultSummary: msg,
          isError: true,
          finishedAt: new Date().toISOString(),
        });
        this.emitEvent(runId, 'verification.updated', {
          status: freshState!.status,
          candidateRevision: freshState!.candidateRevision,
          repairsUsed: freshState!.repairsUsed,
          maxRepairs: freshState!.maxRepairs,
          remainingRepairs: 0,
          repairExhausted: true,
        });
        this.emitEvent(runId, 'tool.result', {
          attemptId: att.id,
          toolCallId: call.id,
          toolName,
          unwrappedTarget,
          isError: true,
          errorCode: 'repair_limit_reached',
          summary: msg,
        });
        return { content: msg, isError: true };
      }
    }

    // 1. Optional budget check before dispatching next tool
    const budgetMsg = this.checkBudgetExceeded(run, control);
    if (budgetMsg) {
      const fullReason = `Budget exhausted: ${budgetMsg}`;
      const verification = this.computeVerificationSummary(runId);
      const nextTimings = {
        ...(run.timings ?? {}),
        verification,
      };
      this.db.saveCheckpoint(runId, run.lastSeq, 'budget_exhausted', {
        reason: fullReason,
        verification,
      });
      control.pauseRequested = true;
      this.emitTransition(
        runId,
        {
          status: RUN_STATUS.PAUSED,
          currentAction: fullReason,
          errorText: null,
          timings: nextTimings,
        },
        'budget.exhausted',
        { reason: fullReason, verification }
      );
      this.maybeNotifyNative(
        run,
        'Llama Agent Budget Reached',
        'A durable agent run paused at its budget limit.'
      );
      control.controller.abort();
      throw createAbortError(fullReason);
    }
    control.toolCallsUsed++;

    // 2. Plan Mode hard enforcement at dispatch boundary (including nested proxy calls!)
    if (run.mode === 'plan') {
      const planCheck = isToolAllowedInPlanMode(toolName, rawArgs, run.workspacePath, policy);
      if (!planCheck.allowed) {
        const msg = planCheck.reason ?? `Blocked by Plan Mode: ${toolName}`;
        const att = this.db.insertToolAttempt({
          runId,
          stepSeq: run.lastSeq + 1,
          toolCallId: call.id,
          toolName,
          unwrappedTarget,
          argsJson: rawArgs,
          actionRevision,
          status: TOOL_ATTEMPT_STATUS.DENIED,
        });
        this.db.updateToolAttempt(att.id, {
          resultSummary: msg,
          isError: true,
          finishedAt: new Date().toISOString(),
        });
        this.emitEvent(runId, 'tool.result', {
          attemptId: att.id,
          toolCallId: call.id,
          toolName,
          unwrappedTarget,
          isError: true,
          errorCode: 'plan_mode_blocked',
          summary: msg,
        });
        return { content: msg, isError: true };
      }
    }

    // 3b. Built-in meta tool: tool_catalog (ranked search, inspect, enable/pin, retire)
    if (toolName === 'tool_catalog') {
      const args = parseArgsObject(rawArgs);
      const action = typeof args.action === 'string' ? args.action.trim().toLowerCase() : 'search';
      const liveAdapters = this.providers.getEnabledAdapterToolDefs();
      const liveAdapterNames = new Set(liveAdapters.defs.map((d) => d.function.name));
      const basePermitted =
        this.permittedToolDefsByRun.get(runId) ??
        filterDisabledTools(
          [
            ...BUILTIN_TOOL_DEFINITIONS,
            ...(run.enableMemory ? MEMORY_TOOL_DEFINITIONS : []),
            ...liveAdapters.defs,
          ],
          run.disabledTools,
          run.disabledToolCategories,
          { ...this.mcpServerByTool, ...liveAdapters.providerByTool }
        );
      // Point 1 permission enforcement: re-filter before listing/inspecting/enabling
      const permitted = filterDisabledTools(
        basePermitted.filter((d) => {
          const n = d.function.name;
          return !Object.prototype.hasOwnProperty.call(ADAPTER_TOOL_DEFINITIONS, n) || liveAdapterNames.has(n);
        }),
        run.disabledTools,
        run.disabledToolCategories,
        { ...this.mcpServerByTool, ...liveAdapters.providerByTool }
      );
      const providerMap = {
        ...(this.providerByToolByRun.get(runId) ?? this.mcpServerByTool),
        ...liveAdapters.providerByTool,
      };
      const permittedMap = new Map(permitted.map((d) => [d.function.name, d]));
      const entries = buildToolIndex(permitted, providerMap);
      const att = this.db.insertToolAttempt({
        runId,
        stepSeq: run.lastSeq + 1,
        toolCallId: call.id,
        toolName,
        unwrappedTarget: null,
        argsJson: rawArgs,
        actionRevision,
        status: TOOL_ATTEMPT_STATUS.DISPATCHED,
      });

      if (action === 'inspect') {
        const requested = Array.isArray(args.tools)
          ? args.tools.filter((t): t is string => typeof t === 'string' && t.trim().length > 0).map((t) => t.trim()).slice(0, 6)
          : [];
        const entryByName = new Map(entries.map((e) => [e.name, e]));
        const inspected: unknown[] = [];
        const rejected: string[] = [];
        for (const t of requested) {
          const e = entryByName.get(t);
          if (!e) rejected.push(t);
          else {
            inspected.push({
              name: e.name,
              provider: e.provider,
              category: e.category,
              permission: e.permission,
              example: e.example,
              parameters: e.def.function.parameters,
              description: e.def.function.description,
            });
          }
        }
        const msg = JSON.stringify({ inspected, rejected }, null, 2);
        const summary = `tool_catalog inspected ${inspected.length} tool(s)`;
        this.db.updateToolAttempt(att.id, {
          status: TOOL_ATTEMPT_STATUS.COMPLETED,
          resultSummary: summary,
          isError: false,
          finishedAt: new Date().toISOString(),
        });
        this.emitEvent(runId, 'tool.result', { attemptId: att.id, toolCallId: call.id, toolName, isError: false, summary });
        return { content: msg, isError: false };
      }

      if (action === 'enable') {
        const requested = Array.isArray(args.tools)
          ? args.tools.filter((t): t is string => typeof t === 'string' && t.trim().length > 0).map((t) => t.trim())
          : [];
        const enableAll = args.enable_all === true;
        if (enableAll && run.toolProfile === 'adaptive' && args.confirm_broad !== true) {
          const msg = JSON.stringify({
            error: 'Broad expansion (enable_all=true) under adaptive profile requires confirm_broad=true. Prefer enabling only specific tools.',
          });
          this.db.updateToolAttempt(att.id, {
            status: TOOL_ATTEMPT_STATUS.FAILED,
            resultSummary: 'Blocked unconfirmed enable_all under adaptive profile',
            isError: true,
            finishedAt: new Date().toISOString(),
          });
          this.emitEvent(runId, 'tool.result', { attemptId: att.id, toolCallId: call.id, toolName, isError: true, summary: 'enable_all requires confirm_broad' });
          return { content: msg, isError: true };
        }
        const targets = enableAll ? [...permittedMap.keys()] : requested;
        const enabled: string[] = [];
        const rejected: string[] = [];
        for (const t of targets) {
          if (permittedMap.has(t)) enabled.push(t);
          else rejected.push(t);
        }
        const nextActive = [...new Set([...(run.activeTools ?? []), ...enabled])];
        this.db.updateRunActiveTools(runId, nextActive);
        let nextPinned = [...(run.pinnedTools ?? [])];
        if (args.pin === true && enabled.length > 0) {
          nextPinned = [...new Set([...nextPinned, ...enabled])];
          this.db.updateRunPinnedTools(runId, nextPinned);
        }
        this.emitEvent(runId, 'tool_catalog.updated', { activeTools: nextActive, pinnedTools: nextPinned, enabled, rejected });
        const afterPlan = run.mode === 'plan' ? enabled.filter(isHiddenInPlanMode) : [];
        const msg = JSON.stringify(
          {
            enabled,
            rejected,
            activeTools: nextActive,
            pinnedTools: nextPinned,
            ...(afterPlan.length > 0 ? { note: `Callable once the plan is approved: ${afterPlan.join(', ')}` } : {}),
          },
          null,
          2
        );
        const summary = `tool_catalog enabled ${enabled.length} tool(s)${rejected.length > 0 ? `, rejected ${rejected.length}` : ''}`;
        this.db.updateToolAttempt(att.id, {
          status: TOOL_ATTEMPT_STATUS.COMPLETED,
          resultSummary: summary,
          isError: false,
          finishedAt: new Date().toISOString(),
        });
        this.emitEvent(runId, 'tool.result', {
          attemptId: att.id,
          toolCallId: call.id,
          toolName,
          isError: false,
          summary,
        });
        return { content: msg, isError: false };
      }

      if (action === 'retire') {
        const toRetire = new Set(
          Array.isArray(args.tools)
            ? args.tools.filter((t): t is string => typeof t === 'string' && t.trim().length > 0).map((t) => t.trim())
            : []
        );
        const nextActive = (run.activeTools ?? []).filter((t) => !toRetire.has(t));
        this.db.updateRunActiveTools(runId, nextActive);
        let nextPinned = [...(run.pinnedTools ?? [])];
        if (args.unpin === true) {
          nextPinned = nextPinned.filter((t) => !toRetire.has(t));
          this.db.updateRunPinnedTools(runId, nextPinned);
        }
        this.emitEvent(runId, 'tool_catalog.updated', { activeTools: nextActive, pinnedTools: nextPinned, retired: [...toRetire] });
        const msg = JSON.stringify({ retired: [...toRetire], activeTools: nextActive, pinnedTools: nextPinned }, null, 2);
        const summary = `tool_catalog retired ${toRetire.size} tool(s)`;
        this.db.updateToolAttempt(att.id, {
          status: TOOL_ATTEMPT_STATUS.COMPLETED,
          resultSummary: summary,
          isError: false,
          finishedAt: new Date().toISOString(),
        });
        this.emitEvent(runId, 'tool.result', { attemptId: att.id, toolCallId: call.id, toolName, isError: false, summary });
        return { content: msg, isError: false };
      }

      // What the model can call now, not only what it enabled itself. Tools the profile had loaded were
      // reported as inactive, which sent the model looking for a way to enable them.
      const activeSet = new Set([
        ...(run.activeTools ?? []),
        ...(this.sentToolsByRun.get(runId) ?? []).map((t) => t.def.function.name),
      ]);
      const pinnedSet = new Set(run.pinnedTools ?? []);
      const resSearch = searchToolIndex({
        entries,
        query: typeof args.query === 'string' ? args.query : undefined,
        category: typeof args.category === 'string' ? args.category : undefined,
        provider: typeof args.provider === 'string' ? args.provider : undefined,
        activeSet,
        pinnedSet,
        offset: typeof args.offset === 'number' ? args.offset : 0,
        limit: typeof args.limit === 'number' ? args.limit : 8,
      });
      const msg = JSON.stringify({ ...resSearch, tools: resSearch.items }, null, 2);
      const summary = `tool_catalog listed ${resSearch.items.length}/${resSearch.total} permitted tool(s)`;
      this.db.updateToolAttempt(att.id, {
        status: TOOL_ATTEMPT_STATUS.COMPLETED,
        resultSummary: summary,
        isError: false,
        finishedAt: new Date().toISOString(),
      });
      this.emitEvent(runId, 'tool.result', {
        attemptId: att.id,
        toolCallId: call.id,
        toolName,
        isError: false,
        summary,
      });
      return { content: msg, isError: false };
    }

    // 3. Built-in meta tool: update_plan
    if (toolName === 'update_plan') {
      const nextPlanRev = run.planRevision + 1;
      const plan = validatePlanUpdate(rawArgs, nextPlanRev);
      const att = this.db.insertToolAttempt({
        runId,
        stepSeq: run.lastSeq + 1,
        toolCallId: call.id,
        toolName,
        argsJson: rawArgs,
        actionRevision,
        status: TOOL_ATTEMPT_STATUS.COMPLETED,
      });
      const summary = `Updated plan rev ${nextPlanRev} (${plan.steps.length} steps)`;
      this.db.updateToolAttempt(att.id, {
        resultSummary: summary,
        isError: false,
        finishedAt: new Date().toISOString(),
      });
      this.emitTransition(
        runId,
        { plan, planRevision: nextPlanRev, currentAction: summary },
        'plan.updated',
        { plan, planRevision: nextPlanRev }
      );
      return { content: `${summary}.`, isError: false };
    }

    // 4. Built-in meta tool: ask_user_question (persisted clarification, never auto-submitted!)
    if (toolName === 'ask_user_question') {
      const questions = validateClarificationQuestions(rawArgs);
      const att = this.db.insertToolAttempt({
        runId,
        stepSeq: run.lastSeq + 1,
        toolCallId: call.id,
        toolName,
        argsJson: rawArgs,
        actionRevision,
        status: TOOL_ATTEMPT_STATUS.WAITING_APPROVAL,
      });
      const decision = this.db.createPendingDecision({
        runId,
        attemptId: att.id,
        kind: DECISION_KIND.CLARIFICATION,
        actionRevision,
        title:
          questions.length === 1
            ? questions[0].question
            : `Clarification needed (${questions.length} questions)`,
        detail: null,
        flaggedReason: null,
        payload: { questions, toolCallId: call.id },
      });
      const waiting = this.emitTransition(
        runId,
        {
          status: RUN_STATUS.WAITING_INPUT,
          currentAction: 'Waiting for user clarification',
        },
        'decision.created',
        { decision }
      );
      this.maybeNotifyNative(
        waiting.run,
        'Llama Agent Needs Input',
        'A durable agent run is waiting for your answer.'
      );

      const resolution = await this.awaitDecision(runId, decision.id, signal);
      const answerJson = JSON.stringify(resolution.answer ?? { skipped: true });
      this.db.updateToolAttempt(att.id, {
        status: TOOL_ATTEMPT_STATUS.COMPLETED,
        resultSummary: 'User answered clarification question',
        isError: false,
        finishedAt: new Date().toISOString(),
      });
      this.emitTransition(
        runId,
        { status: RUN_STATUS.RUNNING, currentAction: 'Clarification received; resuming' },
        'tool.result',
        {
          attemptId: att.id,
          toolCallId: call.id,
          toolName,
          isError: false,
          summary: 'User answered clarification question',
        }
      );
      return { content: answerJson, isError: false };
    }

    // 4b. Built-in opt-in memory proposal (always accept-before-save!)
    if (toolName === 'memory_remember') {
      const parsed = parseArgsObject(rawArgs);
      const rawContent = typeof parsed.content === 'string' ? parsed.content.trim() : '';
      if (!rawContent) {
        return { content: 'memory_remember requires non-empty "content".', isError: true };
      }
      const secretCheck = redactSensitiveText(rawContent);
      if (secretCheck.redactedCount > 0) {
        return {
          content: 'Refused to propose memory containing secrets or credentials.',
          isError: true,
        };
      }
      const scope: MemoryScope = parsed.scope === 'personal' ? 'personal' : 'workspace';
      const category =
        typeof parsed.category === 'string' && parsed.category.trim()
          ? parsed.category.trim()
          : 'note';
      const tags = Array.isArray(parsed.tags)
        ? parsed.tags.filter((t): t is string => typeof t === 'string' && t.trim().length > 0)
        : [];
      const expiresDays =
        typeof parsed.expires_in_days === 'number' && parsed.expires_in_days > 0
          ? Math.min(3650, Math.floor(parsed.expires_in_days))
          : null;
      const expiresAt = expiresDays
        ? new Date(Date.now() + expiresDays * 86_400_000).toISOString()
        : null;
      const contentHash = sha256Text(rawContent.toLowerCase().replace(/\s+/g, ' '));
      const dup = this.db.findDuplicateMemory(
        scope,
        scope === 'workspace' ? run.workspaceId : null,
        contentHash
      );
      if (dup) {
        return {
          content: `Memory already stored (id: ${dup.id}, scope: ${dup.scope}).`,
          isError: false,
        };
      }

      const att = this.db.insertToolAttempt({
        runId,
        stepSeq: turnIndex,
        toolCallId: call.id,
        toolName,
        argsJson: rawArgs,
        actionRevision,
        status: TOOL_ATTEMPT_STATUS.WAITING_APPROVAL,
      });
      const decision = this.db.createPendingDecision({
        runId,
        attemptId: att.id,
        kind: DECISION_KIND.MEMORY_PROPOSAL,
        actionRevision,
        title: `Save ${scope} memory?`,
        detail: rawContent,
        flaggedReason: 'Memories require explicit approval before saving.',
        payload: {
          content: rawContent,
          scope,
          category,
          tags,
          expiresAt,
          source: `run:${runId}`,
          toolCallId: call.id,
        },
      });
      const waiting = this.emitTransition(
        runId,
        { status: RUN_STATUS.WAITING_APPROVAL, currentAction: 'Waiting for memory approval' },
        'decision.created',
        { decision }
      );
      this.maybeNotifyNative(
        waiting.run,
        'Llama Agent Memory Proposal',
        'A durable agent run proposed saving a memory.'
      );

      const resolution = await this.awaitDecision(runId, decision.id, signal);
      if (resolution.decision !== 'approve') {
        const denialMsg = `Memory proposal rejected by user${resolution.reason ? `: ${resolution.reason}` : '.'}`;
        this.db.updateToolAttempt(att.id, {
          status: TOOL_ATTEMPT_STATUS.DENIED,
          resultSummary: denialMsg,
          isError: false,
          finishedAt: new Date().toISOString(),
        });
        this.emitTransition(
          runId,
          { status: RUN_STATUS.RUNNING, currentAction: 'Memory rejected; continuing' },
          'tool.result',
          { attemptId: att.id, toolCallId: call.id, toolName, isError: false, summary: denialMsg }
        );
        return { content: denialMsg, isError: false };
      }
      const saved = this.saveApprovedMemoryProposal(run, decision, resolution);
      this.db.updateToolAttempt(att.id, {
        status: saved.isError ? TOOL_ATTEMPT_STATUS.FAILED : TOOL_ATTEMPT_STATUS.COMPLETED,
        resultSummary: saved.summary,
        isError: saved.isError,
        finishedAt: new Date().toISOString(),
      });
      this.emitTransition(
        runId,
        { status: RUN_STATUS.RUNNING, currentAction: saved.summary },
        'tool.result',
        {
          attemptId: att.id,
          toolCallId: call.id,
          toolName,
          isError: saved.isError,
          summary: saved.summary,
        }
      );
      return { content: saved.content, isError: saved.isError };
    }

    // 4b. Calls that must not be sent, whatever the permission mode: desktop input through the shell, arguments
    // the tool cannot take, and calls that keep failing. Before approval, so nobody is asked about them.
    const isMcp = toolSource === 'mcp';
    const callSignature = normalizeToolSignature(toolName, unwrappedTarget, rawArgs);
    const permittedDef = isMcp
      ? this.permittedToolDefsByRun.get(runId)?.find((d) => d.function.name === toolName)
      : undefined;
    const shellInput = shellInputProblem(toolName, rawArgs, run.workspacePath);
    const badArguments = isMcp ? argumentProblem(permittedDef, rawArgs) : null;
    const unsentReason = shellInput ?? badArguments ?? (isMcp ? control.failures.refusal(toolName, callSignature) : null);
    if (unsentReason) {
      const errorCode = shellInput ? 'gui_input_blocked' : badArguments ? 'schema_error' : 'retry_limit';
      const att = this.db.insertToolAttempt({
        runId,
        stepSeq: run.lastSeq + 1,
        toolCallId: call.id,
        toolName,
        unwrappedTarget,
        argsJson: rawArgs,
        actionRevision,
        status: TOOL_ATTEMPT_STATUS.DENIED,
      });
      this.db.updateToolAttempt(att.id, {
        resultSummary: unsentReason,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      this.emitEvent(runId, 'tool.result', {
        attemptId: att.id,
        toolCallId: call.id,
        toolName,
        unwrappedTarget,
        isError: true,
        errorCode,
        summary: unsentReason,
      });
      const pause = control.failures.recordUnsent(toolName);
      return this.applyLoopGuard(runId, control, toolName, unwrappedTarget, rawArgs, unsentReason, true, signal, pause);
    }

    // 5. Regular tool pre-state & diff calculation
    let preState: FilePreState | null = null;
    try {
      preState = prepareFilePreState(toolName, rawArgs, run.workspacePath);
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const attempt = this.db.insertToolAttempt({
        runId,
        stepSeq: run.lastSeq + 1,
        toolCallId: call.id,
        toolName,
        unwrappedTarget,
        argsJson: rawArgs,
        actionRevision,
        status: TOOL_ATTEMPT_STATUS.FAILED,
      });
      this.db.updateToolAttempt(attempt.id, {
        resultSummary: msg,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      this.emitEvent(runId, 'tool.result', {
        attemptId: attempt.id,
        toolCallId: call.id,
        toolName,
        isError: true,
        errorCode: classifyToolError(msg),
        summary: msg,
      });
      return this.applyLoopGuard(runId, control, toolName, unwrappedTarget, rawArgs, msg, true, signal);
    }

    const attempt = this.db.insertToolAttempt({
      runId,
      stepSeq: run.lastSeq + 1,
      toolCallId: call.id,
      toolName,
      unwrappedTarget,
      argsJson: rawArgs,
      actionRevision,
      status: TOOL_ATTEMPT_STATUS.INTENDED,
      preState: preState as unknown as Record<string, unknown> | null,
    });

    this.emitEvent(runId, 'tool.intended', {
      attemptId: attempt.id,
      toolCallId: call.id,
      toolName,
      unwrappedTarget,
      actionRevision,
    });

    let evalResult = authorizeToolCall({
      toolName,
      rawArgs,
      workspaceRoot: run.workspacePath,
      policy,
      preState,
      permissionMode: run.permissionMode,
      alwaysAllowedTools: run.alwaysAllowedTools,
      mcpServer: this.mcpServerByTool[toolName],
    });

    // Desktop actions can be approved for the whole run, by app or for the desktop. "Always ask" means just that.
    let desktopScope: string[] | undefined;
    let desktopApps: DesktopApp[] = [];
    let grantOffersNow: DesktopGrantOffer[] = [];
    if (evalResult.action === 'ask' && isMcp && actsOnDesktop(toolName) && run.permissionMode === 'auto') {
      const target = await describeDesktopTarget(toolName, parseArgsObject(rawArgs), {
        llamaUrl: this.cfg.llamaUrl,
        workspaceRoot: run.workspacePath,
        signal,
      });
      const grants = this.desktopGrantsByRun.get(runId);
      if (target.status === 'known') {
        desktopApps = target.apps;
        grantOffersNow = grantOffers(grants, target.apps);
      }
      if (target.status === 'failed') {
        // It cannot work, so let the server say why. An empty scope makes sure it does nothing if it now could.
        desktopScope = [];
        evalResult = { action: 'allow', reason: 'Not sent for approval: the target could not be resolved' };
      } else if (grantsCover(grants, desktopApps)) {
        desktopScope = desktopApps.map((a) => a.key);
        evalResult = { action: 'allow', reason: 'Approved for this run' };
      }
    }

    let acceptedHunks: number[] | undefined;
    if (evalResult.action === 'ask') {
      this.db.updateToolAttempt(attempt.id, { status: TOOL_ATTEMPT_STATUS.WAITING_APPROVAL });
      const decision = this.db.createPendingDecision({
        runId,
        attemptId: attempt.id,
        kind: DECISION_KIND.TOOL_APPROVAL,
        actionRevision,
        title: preState
          ? `Approve ${toolName} on ${preState.relPath}`
          : `Approve ${unwrappedTarget ?? toolName}${desktopApps.length > 0 ? `: ${desktopApps.map((a) => a.name).join(' and ')}` : ''}`,
        detail: evalResult.detail ?? rawArgs,
        flaggedReason: evalResult.flaggedReason ?? null,
        payload: {
          toolName,
          unwrappedTarget,
          toolCallId: call.id,
          reason: evalResult.reason,
          ruleSuggestion: evalResult.ruleSuggestion ?? null,
          relPath: preState?.relPath ?? null,
          diffPreview: preState?.diffPreview ?? null,
          hunks: preState?.hunks ?? null,
          ...(grantOffersNow.length > 0 ? { grants: grantOffersNow } : {}),
          ...(desktopApps.length > 0 ? { desktopScope: desktopApps.map((a) => a.key) } : {}),
        },
      });

      const waiting = this.emitTransition(
        runId,
        {
          status: RUN_STATUS.WAITING_APPROVAL,
          currentAction: `Waiting for approval: ${decision.title}`,
        },
        'decision.created',
        { decision }
      );
      this.maybeNotifyNative(
        waiting.run,
        'Llama Agent Approval Needed',
        'A durable agent run is waiting for permission.'
      );

      const resolution = await this.awaitDecision(runId, decision.id, signal);
      if (Array.isArray(resolution.acceptedHunks)) {
        acceptedHunks = resolution.acceptedHunks as number[];
      }

    if (resolution.decision !== 'approve') {
        const denialMsg = `Tool "${toolName}" denied by user${resolution.reason ? `: ${resolution.reason}` : '.'}`;
        const vDenial = this.recordVerificationIfEnabled(run, {
          kind: 'check',
          toolName,
          rawArgs,
          content: denialMsg,
          isError: true,
          denied: true,
          artifactId: null,
          summary: denialMsg,
        });
        this.db.updateToolAttempt(attempt.id, {
          status: TOOL_ATTEMPT_STATUS.DENIED,
          resultSummary: denialMsg,
          isError: true,
          finishedAt: new Date().toISOString(),
        });
        this.emitTransition(
          runId,
          { status: RUN_STATUS.RUNNING, currentAction: 'Tool denied; resuming run' },
          'tool.result',
          {
            attemptId: attempt.id,
            toolCallId: call.id,
            toolName,
            isError: true,
            summary: denialMsg,
          }
        );
        return {
          content: [denialMsg, vDenial.guidanceMessage].filter(Boolean).join('\n\n'),
          isError: true,
        };
      }

      // SEC-010: re-check emergency stop and run cancellation/pause right after approval wait
      if (this.getEmergencyStop().active || signal?.aborted) {
        const stopMsg = this.getEmergencyStop().active
          ? 'Blocked: Emergency Stop activated while awaiting approval.'
          : 'Blocked: run aborted while awaiting approval.';
        this.db.updateToolAttempt(attempt.id, {
          status: TOOL_ATTEMPT_STATUS.CANCELLED,
          resultSummary: stopMsg,
          isError: true,
          finishedAt: new Date().toISOString(),
        });
        return { content: stopMsg, isError: true };
      }

      // The user saw these apps by name. If the call would reach another one by now, it is not what they approved.
      if (desktopApps.length > 0) desktopScope = desktopApps.map((a) => a.key);

      this.updateAttemptSafePreState(attempt.id, preState, rawArgs, toolName, acceptedHunks);
      this.db.updateToolAttempt(attempt.id, { status: TOOL_ATTEMPT_STATUS.APPROVED });
      this.emitTransition(
        runId,
        { status: RUN_STATUS.RUNNING, currentAction: `Executing ${toolName}` },
        'run.status',
        { reason: 'decision_approved', decisionId: decision.id }
      );
    }

    const activePreState =
      preState && acceptedHunks && BUILTIN_FILE_WRITE_TOOLS.has(toolName)
        ? recomputePartialPreState(preState, rawArgs, toolName, acceptedHunks)
        : preState;
    if (activePreState && activePreState !== preState) {
      this.db.updateToolAttempt(attempt.id, {
        preState: activePreState as unknown as Record<string, unknown>,
      });
    }

    this.db.updateToolAttempt(attempt.id, {
      status: TOOL_ATTEMPT_STATUS.DISPATCHED,
      leaseOwner: this.cfg.instanceId,
      leaseExpiresAt: new Date(Date.now() + LEASE_DURATION_MS).toISOString(),
    });
    this.emitEvent(runId, 'tool.dispatched', {
      attemptId: attempt.id,
      toolCallId: call.id,
      toolName,
      unwrappedTarget,
    });

    try {
      let outcome = await executeServiceTool(toolName, rawArgs, {
        runId,
        workspaceId: run.workspaceId,
        workspaceRoot: run.workspacePath,
        conversationId: run.conversationId,
        proxyArtifactsDir: this.cfg.proxyArtifactsDir,
        db: this.db,
        llamaUrl: this.cfg.llamaUrl,
        enableMcpTools: run.enableMcpTools,
        providers: this.providers,
        preState: activePreState,
        turnIndex,
        attemptId: attempt.id,
        acceptedHunks,
        desktopScope,
        signal,
      });

      if (outcome.snapshotId) {
        this.emitEvent(runId, 'file.snapshotted', {
          attemptId: attempt.id,
          snapshotId: outcome.snapshotId,
          turnIndex,
        });
      }

      // Bounded jittered retry for transient network errors on safe read-only calls only
      if (
        outcome.isError &&
        BUILTIN_SAFE_READ_TOOLS.has(toolName) &&
        classifyToolError(outcome.content) === 'transient_network'
      ) {
        for (let r = 1; r <= MAX_TRANSIENT_RETRIES && outcome.isError; r++) {
          const delayMs = 150 * r + Math.floor(Math.random() * 150);
          this.emitEvent(runId, 'tool.retry', {
            attemptId: attempt.id,
            toolName,
            retry: r,
            delayMs,
          });
          await new Promise((res) => setTimeout(res, delayMs));
          outcome = await executeServiceTool(toolName, rawArgs, {
            runId,
            workspaceId: run.workspaceId,
            workspaceRoot: run.workspacePath,
            conversationId: run.conversationId,
            proxyArtifactsDir: this.cfg.proxyArtifactsDir,
            db: this.db,
            llamaUrl: this.cfg.llamaUrl,
            enableMcpTools: run.enableMcpTools,
            providers: this.providers,
            preState: activePreState,
            turnIndex,
            attemptId: attempt.id,
            acceptedHunks,
            signal,
          });
        }
      }

      if (isMcp && isOnDemandTool(toolName) && classifyToolError(outcome.isError ? outcome.content : '') !== 'transient_network') {
        control.failures.record(toolName, callSignature, {
          isError: outcome.isError,
          changedState: changesOnDemandState(toolName),
        });
      }

      const safeSummary = redactSensitiveText(outcome.summary).text;
      this.db.updateToolAttempt(attempt.id, {
        status: outcome.isError ? TOOL_ATTEMPT_STATUS.FAILED : TOOL_ATTEMPT_STATUS.COMPLETED,
        leaseOwner: null,
        leaseExpiresAt: null,
        resultSummary: safeSummary,
        artifactId: outcome.artifactId,
        isError: outcome.isError,
        finishedAt: new Date().toISOString(),
      });

      this.emitEvent(runId, 'tool.result', {
        attemptId: attempt.id,
        toolCallId: call.id,
        toolName,
        isError: outcome.isError,
        errorCode: outcome.isError ? classifyToolError(outcome.content) : null,
        summary: safeSummary,
        artifactId: outcome.artifactId,
      });

      const verifyGuidance = this.recordOutcomeVerification(
        run,
        toolName,
        rawArgs,
        activePreState,
        outcome
      );
      const stallObs = control.stallObserver.recordToolOutcome({
        toolName,
        rawArgs,
        outputText: outcome.content,
        isError: outcome.isError,
        hasTestDelta: Boolean(verifyGuidance || (toolName === 'exec_shell_command' && /pass|fail/i.test(outcome.content))),
        isBlocker: outcome.isError && /denied|missing|not found|ECONNREFUSED/i.test(outcome.content),
        isUsefulTool: !BUILTIN_META_TOOLS.has(toolName),
      });
      if (stallObs.madeProgress) control.turnMadeProgress = true;
      if (stallObs.repeatedAction) control.turnRepeated = true;
      control.turnToolSigs.push(normalizeToolSignature(toolName, unwrappedTarget, rawArgs));
      this.db.updateRunStallMetrics(runId, control.stallObserver.getMetrics());

      const budgetNote = this.budgetRemainingNotice(run, control);
      const enrichedContent = [outcome.content, verifyGuidance, budgetNote]
        .filter(Boolean)
        .join('\n\n');

      const guarded = await this.applyLoopGuard(
        runId,
        control,
        toolName,
        unwrappedTarget,
        rawArgs,
        enrichedContent,
        outcome.isError,
        signal
      );
      return outcome.parts && outcome.parts.length > 0
        ? { ...guarded, parts: outcome.parts }
        : guarded;
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      const isStale = err instanceof StaleFileError;
      const isQuota = err instanceof StorageQuotaExceededError;
      this.db.updateToolAttempt(attempt.id, {
        status: TOOL_ATTEMPT_STATUS.FAILED,
        leaseOwner: null,
        leaseExpiresAt: null,
        resultSummary: msg,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      this.emitEvent(runId, 'tool.result', {
        attemptId: attempt.id,
        toolCallId: call.id,
        toolName,
        isError: true,
        errorCode: isStale ? 'stale_file' : isQuota ? 'storage_quota_exceeded' : classifyToolError(msg),
        summary: msg,
      });
      if (isStale || isQuota) {
        throw err;
      }
      return await this.applyLoopGuard(
        runId,
        control,
        toolName,
        unwrappedTarget,
        rawArgs,
        `Error: ${msg}`,
        true,
        signal
      );
    }
  }

  private updateAttemptSafePreState(
    attemptId: string,
    preState: FilePreState | null,
    rawArgs: string,
    toolName: string,
    acceptedHunks: number[] | undefined
  ): void {
    if (!preState || !acceptedHunks || !BUILTIN_FILE_WRITE_TOOLS.has(toolName)) return;
    const updated = recomputePartialPreState(preState, rawArgs, toolName, acceptedHunks);
    this.db.updateToolAttempt(attemptId, {
      preState: updated as unknown as Record<string, unknown>,
    });
  }

  private async applyLoopGuard(
    runId: string,
    control: ActiveRunControl,
    toolName: string,
    unwrappedTarget: string | null,
    rawArgs: string,
    content: string,
    isError: boolean,
    signal?: AbortSignal,
    forced?: LoopGuardResult | null
  ): Promise<ToolResult> {
    const signature = normalizeToolSignature(toolName, unwrappedTarget, rawArgs);
    const errorClass = isError ? classifyToolError(content) : 'unknown';
    const recorded = control.detector.record({
      signature,
      isError,
      errorClass,
      outputHash: hashOutput(content),
    });

    const check = forced ?? recorded;

    if (check.action === 'warn') {
      this.emitEvent(runId, 'guard.loop_warning', check);
      return { content: `${content}\n\n${check.message}`, isError };
    }
    if (check.action === 'require_strategy') {
      this.emitEvent(runId, 'guard.strategy_required', check);
      return { content: `${content}\n\n${check.message}`, isError };
    }
    if (check.action === 'pause') {
      const run = this.db.getRun(runId);
      const dec = this.db.createPendingDecision({
        runId,
        attemptId: null,
        kind: DECISION_KIND.CLARIFICATION,
        actionRevision: (run?.revision ?? 0) + 1,
        title: 'Loop guard paused repeated failures',
        detail: check.message ?? 'Repeated equivalent failure detected.',
        flaggedReason: `Detected ${check.pattern} (${check.count} attempts)`,
        payload: {
          loopPause: true,
          pattern: check.pattern,
          count: check.count,
          questions: [
            {
              id: 'loop_action',
              question: check.message ?? 'How should the agent proceed?',
              options: [
                { label: 'Try a different strategy' },
                { label: 'Continue once' },
                { label: 'Cancel run' },
              ],
              multiSelect: false,
              allowFreeText: true,
              allowSkip: false,
            },
          ],
        },
      });
      this.emitEvent(runId, 'guard.loop_paused', { ...check, decisionId: dec.id });
      const waiting = this.emitTransition(
        runId,
        { status: RUN_STATUS.WAITING_INPUT, currentAction: 'Paused by loop guard' },
        'decision.created',
        { decision: dec }
      );
      this.maybeNotifyNative(
        waiting.run,
        'Llama Agent Paused (Loop Guard)',
        'A durable agent run paused after repeated equivalent failures.'
      );
      const resolution = await this.awaitDecision(runId, dec.id, signal);
      const parsed = extractLoopGuardChoice(resolution);
      if (parsed.action === 'cancel') {
        throw createAbortError('Cancelled by user from loop guard');
      }
      control.detector.resetAfterOverride();
      control.failures.reset();
      this.emitTransition(
        runId,
        { status: RUN_STATUS.RUNNING, currentAction: 'Resuming after loop guard' },
        'run.resumed',
        { loopGuardResolution: parsed.guidance }
      );
      return { content: `${content}\n\n[User guidance after loop guard]: ${parsed.guidance}`, isError };
    }

    return { content, isError };
  }

  async shutdown(): Promise<void> {
    const controls = [...this.activeRuns.values()];
    for (const control of controls) {
      control.pauseRequested = true;
      control.controller.abort();
    }
    for (const [, waiter] of [...this.decisionWaiters.entries()]) {
      waiter.reject(createAbortError('Service shutting down'));
    }
    this.decisionWaiters.clear();
    await Promise.allSettled(controls.map((c) => c.promise));
  }
}

function createAbortError(message: string): Error {
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}
