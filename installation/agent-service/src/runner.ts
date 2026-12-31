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
  countPromptTokensWithFallback,
  estimateMessageTokens,
  measureContext,
  hardTrimForOverflow,
  imagePartCount,
  isEarlyPruneWorthwhile,
  pruneStaleToolOutputs,
  runServiceCompaction,
  stripObsoleteMedia,
} from './compaction.ts';
import { isOnDemandTool } from '../../../ui/apps/chat/src/lib/utils/on-demand-tools.ts';
import type { RedactedLogger } from './config.ts';
import { AgentDatabase, extractAttachmentIds, StaleRevisionError, StorageQuotaExceededError } from './db.ts';
import { beginThoughts, needsThoughtBegun, withoutMadeUpThought } from './begin-thought.ts';
import { FOLLOW_UPS_ASKED_BY, FOLLOW_UPS_PARAMS, FollowUps } from './follow-ups.ts';
import { canCarryOver, carryOver } from './carry-over.ts';
import { settleHistory } from './resume-history.ts';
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
import {
  PerformanceStats,
  RunActivity,
  type MetricSummary,
  type RunActivitySnapshot,
} from './run-activity.ts';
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
import { desktopHostSettings, desktopProfileOf } from './desktop-profile.ts';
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
  isDesktopRead,
  isParallelSafeToolCall,
  isHiddenInPlanMode,
  isToolAllowedInPlanMode,
  isToolDisabled,
  looksAtDesktop,
  unconfirmedDesktopAction,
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
  clarificationResult,
  validateClarificationAnswer,
  validateClarificationQuestions,
  validatePlanUpdate,
  type ServiceToolOutcome,
} from './tools.ts';
import {
  buildVerifyDirective,
  createInitialVerificationState,
  DEFAULT_MAX_REPAIRS,
  isRepairBudgetExhausted,
  isRepositoryCommand,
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

/** The last of these says whether a run was asked to pause and has not yet. */
const PAUSE_EVENTS = ['run.pause_requested', 'run.paused', 'run.resumed'];

type EventListener = (event: RunEventRecord) => void;
type ActivityListener = (activity: RunActivitySnapshot) => void;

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
  activity: RunActivity;
  /** A desktop action that got no answer: another one waits until the model has looked at the screen. */
  unconfirmedAction: string | null;
  /** When the last desktop action ended, on the monotonic clock. */
  lastDesktopActionAt: number | null;
  /** Goes up whenever earlier messages are shortened or removed. */
  historyRevision: number;
}

const TOKEN_FLUSH_MS = 80;
const TOKEN_FLUSH_CHARS = 256;
const LEASE_DURATION_MS = 120_000;
const MAX_TRANSIENT_RETRIES = 2;
/** Clients take silence for a dead connection after several of these. */
const ACTIVITY_INTERVAL_MS = 5_000;
/** Asking the model again changes nothing outside it, so a lost connection to it is retried after these waits. */
const INFERENCE_RETRY_DELAYS_MS = [2_000, 5_000];
/** Old pictures kept when the context is reduced: the current view and those to compare it with. */
const KEPT_IMAGES_AFTER_REDUCTION = 3;
/** A reduction must get below this share of the threshold, or the next turn would need another one. */
const REDUCTION_TARGET = 0.85;
/** Encoded pictures of a run kept in memory, so each request does not read and encode them all again. */
const MAX_IMAGE_CACHE_BYTES = 48 * 1024 * 1024;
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
  /** Runs asked to pause as soon as the step they are in is finished. */
  private readonly pausing = new Set<string>();
  /** Runs whose approved tool is carried out outside a run loop, as after a restart of the service. */
  private readonly finishing = new Set<string>();
  private readonly listeners = new Map<string, Set<EventListener>>();
  private readonly activityListeners = new Map<string, Set<ActivityListener>>();
  /** Timings of every run since the service started. */
  private readonly performanceStats = new PerformanceStats();
  private mcpServerByTool: Record<string, string> = {};
  /** The desktop server takes the host settings of a profile. One from before 2.1 refuses arguments it does not know. */
  private desktopTakesHostSettings = false;
  private readonly permittedToolDefsByRun = new Map<string, typeof BUILTIN_TOOL_DEFINITIONS>();
  private readonly providerByToolByRun = new Map<string, Record<string, string>>();
  /** Desktop approvals the user gave for a whole run. Gone when the run ends or the service restarts. */
  private readonly desktopGrantsByRun = new Map<string, DesktopGrants>();
  /** Beginnings of shell commands allowed until the run ends. In memory only, like the desktop approvals. */
  private readonly shellGrantsByRun = new Map<string, Set<string>>();
  /** What each recent run last sent the model, for the context breakdown. Kept after the run ends. */
  private readonly followUps = new FollowUps();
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

  private desktopExtras(run: RunRecord, toolName: string, control: { historyRevision: number } | undefined) {
    if (!this.desktopTakesHostSettings || !toolName.startsWith('computer_')) return undefined;
    return { _host: desktopHostSettings(desktopProfileOf(run.contextBudget), run.id, control?.historyRevision ?? 0) };
  }

  async refreshMcpDiscovery(opts?: { retries?: number; backoffMs?: number; timeoutMs?: number }) {
    const res = await discoverLlamaMcpTools(this.cfg.llamaUrl, opts);
    if (res.ok) {
      this.mcpServerByTool = { ...res.serverByTool };
      const click = res.tools.find((t) => t.function.name === 'computer_click');
      const properties = (click?.function.parameters as { properties?: Record<string, unknown> } | undefined)?.properties;
      this.desktopTakesHostSettings = Boolean(properties?.observe_after);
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

  /** Puts the stored pictures of a run's messages in place for a request, and keeps the last ones for the next. */
  private imageLoader(workspaceId: string | null): (msgs: Message[]) => Message[] {
    const imageUrls = new Map<string, string>();
    let imageUrlBytes = 0;
    const rememberImage = (id: string, url: string) => {
      imageUrls.set(id, url);
      imageUrlBytes += url.length;
      for (const [oldId, oldUrl] of imageUrls) {
        if (imageUrlBytes <= MAX_IMAGE_CACHE_BYTES) break;
        imageUrls.delete(oldId);
        imageUrlBytes -= oldUrl.length;
      }
    };
    return (msgs) =>
      msgs.map(withoutMadeUpThought).map((msg) => {
        if (!Array.isArray(msg.content)) return msg;
        const nextParts = msg.content.map((part) => {
          const rec = part as unknown as { type?: string; attachmentId?: string };
          if (rec.type !== 'agent_attachment' || !rec.attachmentId) return part;
          // only what passed the workspace check below for this very run gets in here
          const known = imageUrls.get(rec.attachmentId);
          if (known) return { type: 'image_url' as const, image_url: { url: known } };
          const loaded = this.db.readAttachmentBuffer(rec.attachmentId);
          // SEC-030: enforce same-workspace attachment isolation
          if (!loaded || (workspaceId && loaded.attachment.workspaceId !== workspaceId)) {
            return { type: 'text' as const, text: `[Missing attachment ${rec.attachmentId}]` };
          }
          const url = `data:${loaded.attachment.mimeType};base64,${loaded.buffer.toString('base64')}`;
          rememberImage(rec.attachmentId, url);
          return { type: 'image_url' as const, image_url: { url } };
        });
        return { ...msg, content: nextParts } as Message;
      });
  }

  /**
   * What the model thinks the user might say next to a finished run, as it wrote it. Empty while the model is needed
   * for a run, or when the tools the run was given are no longer known: the server would have to read it all again.
   */
  async getFollowUps(runId: string, signal: AbortSignal): Promise<string | null> {
    const run = this.db.getRun(runId);
    if (!run) return null;
    const sent = this.sentToolsByRun.get(runId);
    if (run.status !== RUN_STATUS.COMPLETED || !sent) return '';
    const key = `${runId}:${run.messages.length}`;
    const { activeCount, queuedCount } = this.queue.stats();
    if (activeCount + queuedCount > 0 && !this.followUps.has(key)) return '';

    return await this.followUps.get(key, signal, async (stop) => {
      const release = await this.queue.acquire(runId, run.priority ?? 0, stop);
      try {
        const client = createOpenAIClient({
          baseUrl: this.cfg.llamaUrl,
          model: run.model ?? undefined,
          params: { ...(run.inferenceParams ?? {}), ...FOLLOW_UPS_PARAMS },
        });
        const messages = this.imageLoader(run.workspaceId)(
          applyContextControlsForInference(run.messages as unknown as Message[], run.contextControls)
        );
        const ask = async (question: Message) => {
          let text = '';
          for await (const ev of client.stream({
            messages: [...messages, question],
            signal: stop,
            tools: sent.map((tool) => tool.def),
          })) {
            if (ev.type === 'text') text += ev.delta;
          }
          return text;
        };
        const [first, second] = FOLLOW_UPS_ASKED_BY;
        return await ask(first).catch((error) => {
          if (stop.aborted) throw error;
          return ask(second);
        });
      } finally {
        release();
      }
    });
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

  /** Follows what the run is doing. Apart from the events: it is neither stored nor replayed. */
  subscribeActivity(runId: string, listener: ActivityListener): () => void {
    const set = this.activityListeners.get(runId) ?? new Set();
    this.activityListeners.set(runId, set);
    set.add(listener);
    return () => {
      set.delete(listener);
      if (set.size === 0 && this.activityListeners.get(runId) === set) this.activityListeners.delete(runId);
    };
  }

  /** Null for a run that is not being worked on: ended, paused, or waiting for a restart. */
  getActivity(runId: string): RunActivitySnapshot | null {
    return this.activeRuns.get(runId)?.activity.snapshot() ?? null;
  }

  getPerformance(): Record<string, MetricSummary> {
    return this.performanceStats.summary();
  }

  private measure(control: ActiveRunControl, name: string, value: number | null | undefined): void {
    control.activity.stats.record(name, value);
    this.performanceStats.record(name, value);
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
    if (ENDED_STATUSES.has(res.run.status)) {
      this.desktopGrantsByRun.delete(runId);
      this.shellGrantsByRun.delete(runId);
    }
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
        // answered already, but its tool had not finished: that is looked at below
        if (pending.length > 0) continue;
      }

      // the service was closed before the step was finished, so the pause is due now
      if (this.db.lastEventType(run.id, PAUSE_EVENTS) === 'run.pause_requested') this.pausing.add(run.id);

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
        if (this.pausing.has(run.id)) this.pauseNow(run.id, 'recovery');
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
    /** The run before this one in the same chat, and what was said since: this run goes on from its history. */
    continueFrom?: { runId: string; messages: unknown[] } | null;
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
      'Stay strictly inside the workspace. Inspect files before editing. Use update_plan for multi-step tasks and ask_user_question, with 2 to 4 options to pick from, when requirements are ambiguous. When editing code, verify fixes by running relevant tests.',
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

    const { continueFrom, ...runInput } = input;
    const before = continueFrom ? this.db.getRun(continueFrom.runId) : null;
    const previous =
      continueFrom && canCarryOver(before, input.conversationId) && !this.activeRuns.has(before.id) && !this.finishing.has(before.id)
        ? before
        : null;
    const history =
      continueFrom && previous
        ? carryOver({
            previous,
            attempts: this.db.getToolAttempts(previous.id),
            steering: this.db.listSteering(previous.id),
            history: input.historyMessages ?? [],
            since: continueFrom.messages,
          })
        : input.historyMessages;

    let initialMessages: Message[];
    if (Array.isArray(history) && history.length > 0) {
      const cloned = history.map((m) => m as Message);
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
      ...runInput,
      parentRunId: input.parentRunId ?? previous?.id ?? null,
      // the tools it had looked up; which of them may be offered is decided for this run
      activeTools: previous?.activeTools,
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
    if (this.pausing.has(runId)) {
      this.pauseNow(runId, 'step_finished');
      return;
    }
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
      activity: new RunActivity({
        runId,
        timings: run?.timings as Record<string, unknown> | null | undefined,
        publish: (snapshot) => {
          for (const listener of this.activityListeners.get(runId) ?? []) {
            try {
              listener(snapshot);
            } catch {
              // ignore subscriber errors
            }
          }
        },
      }),
      unconfirmedAction: unconfirmedDesktopAction(this.db.getToolAttempts(runId)),
      lastDesktopActionAt: null,
      historyRevision: 0,
    };
    const ticker = setInterval(() => control.activity.tick(), ACTIVITY_INTERVAL_MS);
    ticker.unref();
    control.promise = this.runLoop(runId, control).finally(() => {
      clearInterval(ticker);
      if (this.activeRuns.get(runId) === control) {
        this.activeRuns.delete(runId);
        // it ended before the pause
        this.pausing.delete(runId);
      }
      this.permittedToolDefsByRun.delete(runId);
      this.providerByToolByRun.delete(runId);
    });
    this.activeRuns.set(runId, control);
  }

  /** True from the moment a pause is asked for until the step at work is finished. */
  isPausing(runId: string): boolean {
    return this.pausing.has(runId);
  }

  /** Whether pausing now would cut something off: a thought, an answer or a tool at work. */
  private isInStep(runId: string): boolean {
    if (this.finishing.has(runId)) return true;
    const active = this.activeRuns.get(runId);
    if (!active) return false;
    for (const decisionId of this.decisionWaiters.keys()) {
      if (this.db.getDecision(decisionId)?.runId === runId) return false;
    }
    // nothing of the next step exists while the model still reads
    const stage = active.activity.getStage();
    return stage !== 'queued' && stage !== 'processing_prompt';
  }

  /** Pauses at once. Whatever is at work is stopped. */
  private pauseNow(runId: string, reason?: string): RunRecord {
    this.pausing.delete(runId);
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
    return this.emitTransition(
      runId,
      { status: RUN_STATUS.PAUSED, currentAction: 'Paused by user' },
      'run.paused',
      reason ? { reason } : {}
    ).run;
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
      /** With `pause`: do not wait for the step to finish. */
      now?: boolean;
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
        const waiting = this.resumeOpenDecision(runId);
        if (waiting) return waiting;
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
      this.pausing.delete(runId);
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
      if (run.status === RUN_STATUS.PAUSED) return run;
      // a tool finishing outside a run loop cannot be stopped, so its result is waited for either way
      if (this.finishing.has(runId) || (!body.now && this.isInStep(runId))) {
        if (!this.pausing.has(runId)) {
          this.pausing.add(runId);
          this.emitEvent(runId, 'run.pause_requested', {});
        }
        return this.db.getRun(runId)!;
      }
      return this.pauseNow(runId);
    }

    if (body.action === 'resume') {
      if (this.pausing.delete(runId)) {
        this.emitEvent(runId, 'run.resumed', { reason: 'pause_withdrawn' });
        return this.db.getRun(runId)!;
      }
      if (
        run.status !== RUN_STATUS.PAUSED &&
        run.status !== RUN_STATUS.INTERRUPTED &&
        run.status !== RUN_STATUS.QUEUED
      ) {
        throw new StaleRevisionError(`Cannot resume run in state "${run.status}".`);
      }
      const waiting = this.resumeOpenDecision(runId);
      if (waiting) return waiting;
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
      this.pausing.delete(runId);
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
      grant?: DesktopGrantOffer['scope'] | 'shell';
    }
  ): Promise<{ accepted: boolean; decision: PendingDecisionRecord | null; reason?: string; run?: RunRecord }> {
    const existingDec = this.db.getDecision(decisionId);
    if (!existingDec || existingDec.runId !== runId) {
      return { accepted: false, decision: null, reason: 'Decision not found' };
    }

    const offers = Array.isArray(existingDec.payload.grants) ? (existingDec.payload.grants as DesktopGrantOffer[]) : [];
    const grant = body.grant && body.decision === 'approve' ? offers.find((o) => o.scope === body.grant) : undefined;
    const shellGrant =
      body.grant === 'shell' && body.decision === 'approve' && Array.isArray(existingDec.payload.shellPrefixes)
        ? (existingDec.payload.shellPrefixes as string[])
        : undefined;
    if (body.grant && !grant && !shellGrant) {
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
      ...(shellGrant ? { shellGrant } : {}),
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
    if (shellGrant) {
      this.shellGrantsByRun.set(runId, new Set([...(this.shellGrantsByRun.get(runId) ?? []), ...shellGrant]));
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
      this.finishing.add(runId);
      try {
        await this.finishRestoredAttempt(runId, res.decision, resolution);
      } finally {
        this.finishing.delete(runId);
        // it stopped without a next step to pause before
        if (this.pausing.has(runId) && !this.activeRuns.has(runId)) {
          if (this.db.getRun(runId)?.status === RUN_STATUS.FAILED) this.pausing.delete(runId);
          else this.pauseNow(runId);
        }
      }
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

  /** A run paused while it asked something goes back to asking: its answer continues the run. */
  private resumeOpenDecision(runId: string): RunRecord | null {
    const open = this.db.getDecisions(runId, true).find((d) => {
      const attempt = d.attemptId ? this.db.getToolAttempt(d.attemptId) : null;
      return attempt?.status === TOOL_ATTEMPT_STATUS.WAITING_APPROVAL || attempt?.status === TOOL_ATTEMPT_STATUS.UNCERTAIN;
    });
    if (!open) return null;
    this.revalidatePendingDecision(open);
    const isApproval = open.kind === DECISION_KIND.TOOL_APPROVAL || open.kind === DECISION_KIND.RECOVERY_REVIEW;
    return this.emitTransition(
      runId,
      {
        status: isApproval ? RUN_STATUS.WAITING_APPROVAL : RUN_STATUS.WAITING_INPUT,
        currentAction: `Waiting for approval: ${open.title}`,
        errorText: null,
      },
      'run.resumed',
      { reason: 'waiting_for_decision', decisionId: open.id }
    ).run;
  }

  /** A run stopped while its tool was at work keeps the result, and stays stopped. */
  private isCancelled(runId: string): boolean {
    return this.db.getRun(runId)?.status === RUN_STATUS.CANCELLED;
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
      const payloadText = clarificationResult(
        (decision.payload as { questions?: ClarificationQuestion[] }).questions ?? [],
        resolution.answer
      );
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
        desktopExtras: this.desktopExtras(run, attempt.toolName, this.activeRuns.get(runId)),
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
        this.isCancelled(runId) ? { messages } : { status: RUN_STATUS.QUEUED, messages, currentAction: outcome.summary },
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
        this.isCancelled(runId)
          ? { messages }
          : {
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

    const attempts = this.db.getToolAttempts(runId);
    const settled = settleHistory(initialRun.messages, (id) => attempts.findLast((a) => a.toolCallId === id));
    if (settled.closed.length > 0) {
      // the calls have their answer now, so nothing may run or ask about them later
      this.db.cancelPendingDecisionsForRun(runId);
      for (const a of attempts) {
        const isOpen = a.status === TOOL_ATTEMPT_STATUS.DISPATCHED || a.status === TOOL_ATTEMPT_STATUS.APPROVED || a.status === TOOL_ATTEMPT_STATUS.WAITING_APPROVAL || a.status === TOOL_ATTEMPT_STATUS.INTENDED;
        if (isOpen && settled.closed.includes(a.toolCallId)) {
          this.db.updateToolAttempt(a.id, {
            status: TOOL_ATTEMPT_STATUS.CANCELLED,
            leaseOwner: null,
            leaseExpiresAt: null,
            resultSummary: 'Stopped when the job was paused',
            finishedAt: new Date().toISOString(),
          });
        }
      }
    }

    this.emitTransition(
      runId,
      {
        status: RUN_STATUS.RUNNING,
        currentAction: 'Starting turn',
        errorText: null,
        ...(settled.changed ? { messages: settled.messages as RunRecord['messages'] } : {}),
      },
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
      // the server then says how far it is with a long prompt, so a slow one is not taken for a dead one
      params: { ...(initialRun.inferenceParams ?? {}), return_progress: true },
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
    const hydrateMessages = this.imageLoader(initialRun.workspaceId);

    /** The server's count of the request that `messages` would make; null when it cannot be had. */
    const countNext = async (messages: Message[]): Promise<number | null> => {
      const latest = self.db.getRun(runId);
      control.activity.enter('queued');
      self.followUps.stopAll();
      try {
        // in its turn like a request: it may load the model, which must not push out one at work
        const release = await self.queue.acquire(runId, latest?.priority ?? 0, control.controller.signal);
        try {
          control.activity.enter('processing_prompt');
          const { source, tokens } = await countPromptTokensWithFallback({
            llamaUrl: self.cfg.llamaUrl,
            load: true,
            messages: applyContextControlsForInference(messages, latest?.contextControls),
            model: latest?.model ?? initialRun.model,
            signal: control.controller.signal,
            tools: self.sentToolsByRun.get(runId)?.map((tool) => tool.def),
          });
          return source === 'tokenizer' ? tokens : null;
        } finally {
          release();
        }
      } catch {
        return null;
      }
    };

    let currentTurnIndex = 0;
    // from the events, as compaction may have left no step with reasoning in the history
    let hasReasoned = this.db.hasEvent(runId, 'assistant.reasoning_delta');
    const thinkingClient = beginThoughts(baseClient, (msgs) => needsThoughtBegun(msgs, hasReasoned));
    const queuedClient: InferenceClient = {
      stream: async function* (req): AsyncGenerator<InferenceEvent> {
        const latest = self.db.getRun(runId);
        const priority = latest?.priority ?? 0;
        const { activity } = control;
        const queuedAt = performance.now();
        activity.enter('queued');
        self.followUps.stopAll();
        const release = await self.queue.acquire(runId, priority, req.signal);
        try {
          const startedAt = performance.now();
          self.measure(control, 'queue_wait_ms', startedAt - queuedAt);
          const controlled = applyContextControlsForInference(
            req.messages,
            latest?.contextControls
          );
          const messages = hydrateMessages(controlled);
          self.measure(
            control,
            'images_in_request',
            messages.reduce((sum, msg) => sum + imagePartCount(msg), 0)
          );
          const sentAt = performance.now();
          self.measure(control, 'request_prepare_ms', sentAt - startedAt);
          activity.enter('processing_prompt');
          let sawToken = false;
          let reasoningAt: number | null = null;
          const endReasoning = () => {
            if (reasoningAt !== null) self.measure(control, 'reasoning_ms', performance.now() - reasoningAt);
            reasoningAt = null;
          };
          for await (const ev of thinkingClient.stream({ ...req, messages })) {
            if (ev.type === 'reasoning' || ev.type === 'text' || ev.type === 'tool_calls') {
              if (!sawToken) self.measure(control, 'first_token_ms', performance.now() - sentAt);
              sawToken = true;
              if (ev.type === 'reasoning') {
                reasoningAt ??= performance.now();
                activity.enter('reasoning');
              } else {
                endReasoning();
                if (ev.type === 'text') activity.enter('responding');
                else activity.enter('preparing_tool', ev.toolCalls.at(-1)?.function?.name || null);
              }
            } else if (ev.type === 'timings' && ev.progress && !sawToken) {
              activity.promptProgress(ev.progress);
            } else {
              activity.progress();
            }
            yield ev;
          }
          endReasoning();
        } finally {
          release();
        }
      },
    };
    const queuedCompactionClient: InferenceClient = {
      stream: async function* (req): AsyncGenerator<InferenceEvent> {
        const latest = self.db.getRun(runId);
        const priority = latest?.priority ?? 0;
        self.followUps.stopAll();
        const release = await self.queue.acquire(runId, priority, req.signal);
        try {
          for await (const ev of compactionBaseClient.stream({
            ...req,
            messages: hydrateMessages(req.messages),
          })) {
            control.activity.progress();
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
    let inferenceRetries = 0;
    let lastReportedTimings: { prompt_n?: number; cache_n?: number; predicted_n?: number } | null = null;
    while (true) {
      let restartForSteering = false;
      let turnsStarted = 0;
      /** Where the unfinished answer of a lost connection was stored. Everything else in the history is kept. */
      let partialAt: number | null = null;
      let turnTimings = false;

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

            // everything of the step before is stored, and nothing of the next one has begun
            if (this.pausing.has(runId)) {
              this.pauseNow(runId, 'step_finished');
              return undefined;
            }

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
            let autoCompactEnabled = runNow?.contextBudget?.enabled !== false;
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
            const pruneTrigger = Math.max(120, Math.floor(thresholdTokens * 0.75));
            const measured = measureContext(next, lastReportedTimings);
            // an estimate is good enough to say that there is room, not to throw history away
            if (autoCompactEnabled && !measured.isCounted && measured.tokens >= pruneTrigger) {
              const counted = await countNext(next);
              // stopped meanwhile: what was said is still stored below
              if (control.controller.signal.aborted) autoCompactEnabled = false;
              if (counted !== null) {
                measured.scale = Math.min(1, counted / Math.max(1, estimateMessageTokens(next)));
                measured.tokens = counted;
              }
            }
            let estTokens = measured.tokens;
            const unreduced = next;

            // Selective pruning of stale large tool outputs BEFORE expensive full summarization.
            // Before the context is full it is done only where it costs less to read again than it saves.
            const isFull = estTokens >= thresholdTokens;
            const selectiveEnabled = runNow?.contextBudget?.selectivePruning !== false;
            if (autoCompactEnabled && selectiveEnabled && estTokens >= pruneTrigger && runNow) {
              const pinnedArtifactIds = new Set(
                self.db
                  .listArtifacts(runId)
                  .filter((a) => a.pinned)
                  .map((a) => a.id)
              );
              const pruneOptions = {
                messages: next,
                controls: runNow.contextControls,
                preserveRecentToolCount: 2,
                preserveSteps,
                minCharsToPrune: 2400,
                isArtifactPinned: (artId: string) => pinnedArtifactIds.has(artId),
              };
              const planned = pruneStaleToolOutputs({
                ...pruneOptions,
                storeArtifact: (_name, content) => ({ id: 'art_planned0000', byteSize: content.length }),
              });
              const pruned =
                planned.prunedCount > 0 && (isFull || isEarlyPruneWorthwhile(next, planned))
                  ? pruneStaleToolOutputs({
                      ...pruneOptions,
                      storeArtifact: (name, redactedContent) =>
                        self.db.storeArtifact({
                          runId,
                          workspaceId: runNow.workspaceId,
                          kind: 'pruned_tool_output',
                          name,
                          mimeType: 'text/plain',
                          content: redactedContent,
                        }),
                    })
                  : null;
              if (pruned) {
                next = pruned.messages;
                changed = true;
                lastReportedTimings = null;
                estTokens -= Math.floor(pruned.savedTokens * measured.scale);
                this.emitEvent(runId, 'run.context_pruned', {
                  prunedCount: pruned.prunedCount,
                  beforeTokens: pruned.beforeTokens,
                  afterTokens: pruned.afterTokens,
                  savedTokens: pruned.savedTokens,
                  artifactIds: pruned.artifactIds,
                });
              }
            }

            // The prompt is read again from its first change anyway, so old screenshots go in the same step.
            let removedImages = 0;
            if (autoCompactEnabled && isFull) {
              const before = estimateMessageTokens(next);
              const lighter = stripObsoleteMedia(next, KEPT_IMAGES_AFTER_REDUCTION);
              const saved = before - estimateMessageTokens(lighter);
              if (saved > 0) {
                removedImages =
                  next.reduce((sum, msg) => sum + imagePartCount(msg), 0) -
                  lighter.reduce((sum, msg) => sum + imagePartCount(msg), 0);
                next = lighter;
                changed = true;
                lastReportedTimings = null;
                estTokens -= Math.floor(saved * measured.scale);
                this.emitEvent(runId, 'run.context_pruned', {
                  prunedCount: 0,
                  removedImages,
                  beforeTokens: before,
                  afterTokens: before - saved,
                  savedTokens: saved,
                  artifactIds: [],
                });
              }
            }

            const hasReduced = unreduced !== next;
            const compactAt = removedImages > 0 ? thresholdTokens * REDUCTION_TARGET : thresholdTokens;
            if (autoCompactEnabled && hasReduced && estTokens >= compactAt) {
              estTokens = (await countNext(next)) ?? estTokens;
              if (control.controller.signal.aborted) autoCompactEnabled = false;
            }
            if (autoCompactEnabled && estTokens >= compactAt) {
              control.activity.enter('compacting');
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
                  contextTokens: estTokens,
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
            control.historyRevision++;
            this.db.transitionRun(
              runId,
              { messages: next },
              'run.messages_updated',
              { count: next.length }
            );
            // asked for during a compaction
            if (this.pausing.has(runId)) this.pauseNow(runId, 'step_finished');
            return next;
          },
        });

        for await (const event of stream) {
          if (event.type === 'turn_start') {
            // the turn before this one was answered, so the connection is fine again
            if (turnsStarted++ > 0) inferenceRetries = 0;
            partialAt = null;
            turnTimings = false;
            currentTurnIndex = typeof event.turn === 'number' ? event.turn : currentTurnIndex + 1;
            currentMessageId = `msg_${crypto.randomUUID().slice(0, 12)}`;
            const started = this.emitTransition(
              runId,
              { currentAction: 'Waiting for the model' },
              'turn.started',
              { turn: event.turn, messageId: currentMessageId }
            );
            control.activity.startTurn(currentTurnIndex, started.event.seq);
          } else if (event.type === 'text') {
            control.stallObserver.observeStreamChunk(event.delta, 'text');
            textBuf += event.delta;
            flushBuffers(false);
          } else if (event.type === 'reasoning') {
            control.stallObserver.observeStreamChunk(event.delta, 'reasoning');
            hasReasoned = true;
            reasoningBuf += event.delta;
            flushBuffers(false);
          } else if (event.type === 'timings') {
            // with progress, the counts are of a prompt still being read
            if (event.timings && !event.progress) {
              turnTimings = true;
              lastReportedTimings = event.timings as { prompt_n?: number; cache_n?: number; predicted_n?: number };
              control.stallObserver.recordTimings(event.timings as { prompt_n?: number; predicted_n?: number; reasoning_n?: number });
              this.db.updateRunStallMetrics(runId, control.stallObserver.getMetrics());
            }
          } else if (event.type === 'message') {
            flushBuffers(true);
            // paused before the model wrote anything: an empty answer would be gone on with later
            if (control.pauseRequested && !event.content && !event.reasoning && !event.toolCalls?.length) continue;
            // a cut-off answer comes with the numbers of the request before it
            const timings = turnTimings ? event.timings : undefined;
            if (timings) {
              const { activity } = control;
              activity.requestDone(timings as Record<string, unknown>);
              for (const [name, key] of [
                ['prompt_ms', 'prompt_ms'],
                ['generation_ms', 'predicted_ms'],
                ['prompt_fresh_tokens', 'prompt_n'],
                ['prompt_cached_tokens', 'cache_n'],
                ['generated_tokens', 'predicted_n'],
              ] as const) {
                this.performanceStats.record(name, (timings as Record<string, number>)[key]);
              }
              lastReportedTimings = timings as { prompt_n?: number; cache_n?: number; predicted_n?: number };
              control.stallObserver.recordTimings(timings as { prompt_n?: number; predicted_n?: number; reasoning_n?: number });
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
            partialAt = event.final ? nextMsgs.length - 1 : null;
            this.emitTransition(
              runId,
              {
                messages: nextMsgs,
                timings: timings
                  ? {
                      ...(timings as Record<string, unknown>),
                      totals: control.activity.getTotals(),
                      performance: control.activity.stats.summary(),
                    }
                  : (curRun?.timings ?? null),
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
                usage: timings ?? null,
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
              {
                messages: nextMsgs,
                currentAction: `Finished ${event.toolCall.function.name}; continuing`,
              },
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
              control.activity.enter('compacting');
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
              control.historyRevision++;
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

            // The lost answer led to no action, so it is dropped and the same request made again.
            if (
              !isOverflow &&
              inferenceRetries < INFERENCE_RETRY_DELAYS_MS.length &&
              /fetch failed|terminated|ECONNRE(?:FUSED|SET)|socket|other side closed|HTTP 50[234]/i.test(errMsg) &&
              curRun?.status === RUN_STATUS.RUNNING &&
              !control.controller.signal.aborted
            ) {
              const configured = Number(process.env.AGENT_INFERENCE_RETRY_DELAY_MS ?? NaN);
              const delayMs = Number.isFinite(configured)
                ? configured
                : INFERENCE_RETRY_DELAYS_MS[inferenceRetries];
              inferenceRetries++;
              workingMessages = curRun.messages.filter((_, i) => i !== partialAt) as Message[];
              this.emitTransition(
                runId,
                { messages: workingMessages, currentAction: 'Lost the connection to the model; trying again' },
                'inference.retry',
                { retry: inferenceRetries, delayMs, error: errMsg }
              );
              control.activity.enter('queued');
              await waitOrAbort(delayMs, control.controller.signal);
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
                  timings: { ...(curRun.timings ?? {}), ...((event.timings as Record<string, unknown> | undefined) ?? {}) },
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
    const control = this.activeRuns.get(runId);
    const decision = this.db.getDecisions(runId).find((d) => d.id === decisionId);
    const askedAt = performance.now();
    const toolName = decision?.payload?.toolName;
    control?.activity.enter(
      decision?.kind === DECISION_KIND.TOOL_APPROVAL ? 'waiting_approval' : 'waiting_input',
      typeof toolName === 'string' ? toolName : null
    );
    // nothing is at work any more, and resuming asks the same again
    if (this.pausing.has(runId)) this.pauseNow(runId, 'waiting_for_decision');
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
          if (control) {
            this.measure(control, 'approval_wait_ms', performance.now() - askedAt);
            control.activity.enter('processing_result', typeof toolName === 'string' ? toolName : null);
          }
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
        !isRepositoryCommand(rawArgs) &&
        !isToolAllowedInPlanMode(toolName, rawArgs, run.workspacePath, buildEffectivePolicy(run.policyOverride)).allowed);
    if (run.verifyEnabled && isWriteOrMutating) {
      const freshState = this.db.getRun(runId)?.verificationState ?? null;
      if (isRepairBudgetExhausted(freshState)) {
        const msg = `Verification repair limit reached (${freshState!.repairsUsed}/${freshState!.maxRepairs} repairs used, and the last check failed). Further file edits are blocked, and so are commands that may change files. This is a fixed rule, not a passing fault: do not repeat the call or look for another way to the same result. It ends when a check passes. If none can, stop editing and report the failure summary and evidence artifact.`;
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
      const answerJson = clarificationResult(questions, resolution.answer);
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

    // The last action got no answer, so nobody knows whether it happened. Acting on top of that is a guess.
    if (isMcp && actsOnDesktop(toolName) && control.unconfirmedAction) {
      const msg = JSON.stringify({
        error: 'look_first',
        message: `Nothing was done: the last ${control.unconfirmedAction} got no answer and may have happened.`,
        next: 'Look at the window with computer_find_elements or computer_screenshot, then decide.',
      });
      this.db.updateToolAttempt(attempt.id, {
        status: TOOL_ATTEMPT_STATUS.FAILED,
        resultSummary: msg,
        isError: true,
        finishedAt: new Date().toISOString(),
      });
      this.emitEvent(runId, 'tool.result', {
        attemptId: attempt.id,
        toolCallId: call.id,
        toolName,
        isError: true,
        errorCode: 'outcome_unknown',
        summary: msg,
      });
      return this.applyLoopGuard(runId, control, toolName, unwrappedTarget, rawArgs, msg, true, signal);
    }

    let evalResult = authorizeToolCall({
      toolName,
      rawArgs,
      workspaceRoot: run.workspacePath,
      policy,
      preState,
      permissionMode: run.permissionMode,
      alwaysAllowedTools: run.alwaysAllowedTools,
      mcpServer: this.mcpServerByTool[toolName],
      runShellPrefixes: [...(this.shellGrantsByRun.get(runId) ?? [])],
    });

    // Desktop actions can be approved for the whole run, by app or for the desktop. "Always ask" means just that.
    let desktopScope: string[] | undefined;
    let desktopApps: DesktopApp[] = [];
    let grantOffersNow: DesktopGrantOffer[] = [];
    if (evalResult.action === 'ask' && isMcp && actsOnDesktop(toolName) && run.permissionMode === 'auto') {
      const checkedAt = performance.now();
      control.activity.enter('checking_permission', toolName);
      const target = await describeDesktopTarget(toolName, parseArgsObject(rawArgs), {
        llamaUrl: this.cfg.llamaUrl,
        workspaceRoot: run.workspacePath,
        signal,
      });
      this.measure(control, 'permission_check_ms', performance.now() - checkedAt);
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
          ...(evalResult.runPrefixes?.length ? { shellPrefixes: evalResult.runPrefixes } : {}),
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
    this.emitTransition(runId, { currentAction: `Running ${unwrappedTarget ?? toolName}` }, 'tool.dispatched', {
      attemptId: attempt.id,
      toolCallId: call.id,
      toolName,
      unwrappedTarget,
    });
    control.activity.enter('executing_tool', toolName);
    const dispatchedAt = performance.now();

    try {
      const execute = (): Promise<ServiceToolOutcome> => executeServiceTool(toolName, rawArgs, {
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
        desktopExtras: this.desktopExtras(run, toolName, control),
        signal,
      });
      let outcome = await execute();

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
          await waitOrAbort(delayMs, signal);
          outcome = await execute();
        }
      }
      // A look at the desktop that got no answer is asked for once more. An action never is.
      if (outcome.safeToRetry && isDesktopRead(toolName) && !signal?.aborted && !this.getEmergencyStop().active) {
        this.emitEvent(runId, 'tool.retry', { attemptId: attempt.id, toolName, retry: 1, delayMs: 250 });
        await waitOrAbort(250, signal);
        outcome = await execute();
      }

      control.activity.enter('processing_result', toolName);
      this.recordToolTiming(control, toolName, outcome, performance.now() - dispatchedAt);
      if (outcome.outcomeUnknown && actsOnDesktop(toolName)) control.unconfirmedAction = toolName;
      else if (!outcome.isError && looksAtDesktop(toolName)) control.unconfirmedAction = null;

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
        // a shortened context no longer names them, an export still can
        ...(outcome.parts?.length ? { images: extractAttachmentIds([{ content: outcome.parts }]) } : {}),
        ...(outcome.timing ? { timing: outcome.timing } : {}),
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

  /** Milliseconds only. Each stage has its own name, so the total is never added to its parts. */
  private recordToolTiming(
    control: ActiveRunControl,
    toolName: string,
    outcome: ServiceToolOutcome,
    totalMs: number
  ): void {
    if (!toolName.startsWith('computer_')) {
      this.measure(control, 'other_tool_ms', totalMs);
      return;
    }
    this.measure(control, actsOnDesktop(toolName) ? 'desktop_action_ms' : 'desktop_look_ms', totalMs);
    for (const [stage, ms] of Object.entries(outcome.timing ?? {})) {
      if (stage !== 'total') this.measure(control, `desktop_${stage}_ms`, ms);
    }
    if (!actsOnDesktop(toolName)) return;
    const now = performance.now();
    if (control.lastDesktopActionAt !== null) {
      this.measure(control, 'between_actions_ms', now - control.lastDesktopActionAt);
    }
    control.lastDesktopActionAt = now;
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
    // a run about to pause stops anyway, with the result of this tool kept
    if (check.action === 'pause' && this.pausing.has(runId)) {
      return { content: `${content}\n\n${check.message ?? 'Repeated equivalent failure detected.'}`, isError };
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
    this.followUps.stopAll();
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

function waitOrAbort(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(timer);
      reject(createAbortError('Run aborted while waiting'));
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener('abort', abort);
      resolve();
    }, ms);
    if (signal?.aborted) abort();
    else signal?.addEventListener('abort', abort, { once: true });
  });
}

function createAbortError(message: string): Error {
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}
