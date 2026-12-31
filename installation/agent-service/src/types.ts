export const SCHEMA_VERSION = 7;
export const SERVICE_VERSION = '0.9.0-agent9.8.10';

export type PermissionMode = 'ask' | 'auto' | 'bypass';

export const RUN_STATUS = {
  QUEUED: 'queued',
  RUNNING: 'running',
  WAITING_INPUT: 'waiting_input',
  WAITING_APPROVAL: 'waiting_approval',
  PAUSED: 'paused',
  RECOVERING: 'recovering',
  INTERRUPTED: 'interrupted',
  COMPLETED: 'completed',
  FAILED: 'failed',
  CANCELLED: 'cancelled',
} as const;

export type RunStatus = (typeof RUN_STATUS)[keyof typeof RUN_STATUS];

export type RunMode = 'plan' | 'execute';

export const TOOL_ATTEMPT_STATUS = {
  INTENDED: 'intended',
  WAITING_APPROVAL: 'waiting_approval',
  APPROVED: 'approved',
  DENIED: 'denied',
  DISPATCHED: 'dispatched',
  UNCERTAIN: 'uncertain',
  COMPLETED: 'completed',
  FAILED: 'failed',
  CANCELLED: 'cancelled',
} as const;

export type ToolAttemptStatus = (typeof TOOL_ATTEMPT_STATUS)[keyof typeof TOOL_ATTEMPT_STATUS];

export const DECISION_KIND = {
  TOOL_APPROVAL: 'tool_approval',
  RECOVERY_REVIEW: 'recovery_review',
  CLARIFICATION: 'clarification',
  MEMORY_PROPOSAL: 'memory_proposal',
} as const;

export type DecisionKind = (typeof DECISION_KIND)[keyof typeof DECISION_KIND];

export type PlanStepStatus = 'pending' | 'active' | 'blocked' | 'verified' | 'skipped';

export interface PlanStep {
  id: string;
  title: string;
  status: PlanStepStatus;
  note?: string;
}

export interface RunPlan {
  revision: number;
  summary: string | null;
  steps: PlanStep[];
  updatedAt: string;
}

export interface ClarificationOption {
  label: string;
  description?: string;
  recommended?: boolean;
}

export interface ClarificationQuestion {
  id: string;
  question: string;
  options: ClarificationOption[];
  multiSelect: boolean;
  allowFreeText: boolean;
  allowSkip: boolean;
  dependsOnNote?: string;
}

export interface ClarificationAnswerEntry {
  questionId: string;
  selected?: string[];
  freeText?: string;
  skipped?: boolean;
}

export interface WorkspaceRecord {
  id: string;
  name: string;
  rootPath: string;
  createdAt: string;
  updatedAt: string;
}

export interface RunBudget {
  maxWallMs?: number;
  maxToolCalls?: number;
  maxTurns?: number;
  maxFailedStrategies?: number;
  loopWarnAt?: number;
  loopStrategyAt?: number;
  loopPauseAt?: number;
}

export type VerificationStatus =
  | 'passed'
  | 'partially_checked'
  | 'failed'
  | 'blocked'
  | 'unverified';

export type VerificationOutcomeKind =
  | 'passed'
  | 'exit_zero_unverified'
  | 'assertion_failed'
  | 'timeout'
  | 'missing_dependency'
  | 'denied'
  | 'tool_unavailable'
  | 'error'
  | 'uncertain';

export interface VerificationCheckRecord {
  attempt: number;
  checkId: string;
  toolName: string;
  commandOrInput: string;
  inputHash: string;
  candidateRevision: number;
  fileHashes: Record<string, string>;
  environment: { cwd: string; runtime?: string };
  outcome: VerificationOutcomeKind;
  exitCode: number | null;
  passed: boolean;
  summary: string;
  failureSummary: string | null;
  evidenceArtifactId: string | null;
  stale: boolean;
  createdAt: string;
}

export interface VerificationState {
  enabled: boolean;
  status: VerificationStatus;
  candidateRevision: number;
  repairsUsed: number;
  maxRepairs: number;
  remainingRepairs: number;
  checks: VerificationCheckRecord[];
  filesModified: string[];
  verifiedChecks: string[];
  failedChecks: string[];
  unverifiedChanges: boolean;
  blockedReason: string | null;
  uncertaintyNote: string | null;
  pendingDeliverables: string[];
  lastCheckedAt: string | null;
}

export interface VerificationSummary {
  filesModified: string[];
  verifiedChecks: string[];
  failedChecks: string[];
  unverifiedChanges: boolean;
  status?: VerificationStatus;
  candidateRevision?: number;
  repairsUsed?: number;
  maxRepairs?: number;
  remainingRepairs?: number;
  checks?: VerificationCheckRecord[];
  blockedReason?: string | null;
  uncertaintyNote?: string | null;
  pendingDeliverables?: string[];
}

export interface StallMetrics {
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

export interface StallAdvisory {
  id: string;
  turn: number;
  reason: string;
  suggestion: string;
  streamNote: string;
  createdAt: string;
}

export interface ProjectInstructionFile {
  relPath: string;
  byteSize: number;
  sha256: string;
  truncated: boolean;
}

export interface ProjectInstructionsSummary {
  files: ProjectInstructionFile[];
  warnings: string[];
}

export interface DiffHunk {
  index: number;
  oldStart: number;
  oldLines: number;
  newStart: number;
  newLines: number;
  header: string;
  lines: string[];
}

export interface FileSnapshotRecord {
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

export type MemoryScope = 'workspace' | 'personal';

export interface MemoryRecord {
  id: string;
  workspaceId: string | null;
  scope: MemoryScope;
  category: string;
  content: string;
  contentHash: string;
  tags: string[];
  source: string;
  expiresAt: string | null;
  createdAt: string;
  updatedAt: string;
}

export interface RevertFileResult {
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

export interface RevertTurnResult {
  runId: string;
  turnIndex: number;
  mode: 'check' | 'apply' | 'force';
  applied: boolean;
  hasConflicts: boolean;
  files: RevertFileResult[];
}

export interface EmergencyStopState {
  active: boolean;
  reason: string | null;
  triggeredAt: string | null;
  latchPath: string;
}

export interface ContextBudgetConfig {
  enabled?: boolean;
  maxContextTokens?: number;
  autoCompactPercent?: number;
  preserveSteps?: number;
  reserveOutputTokens?: number;
  selectivePruning?: boolean;
  /** One of DESKTOP_PROFILES. Kept here so a run needs no new column. */
  desktopProfile?: string;
}

export type ToolProfileName =
  | 'full'
  | 'adaptive'
  | 'coding'
  | 'research'
  | 'writing'
  | 'desktop'
  | 'rea'
  | 'auto';

export interface ContextControls {
  pinnedMessageIndices: number[];
  excludedMessageIndices: number[];
  pinnedArtifactIds: string[];
}

export interface ContextBreakdownItem {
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

export interface ToolSchemaUsage {
  toolCount: number;
  tokens: number;
  providers: Array<{ provider: string; toolCount: number; tokens: number }>;
}

export interface ContextBreakdown {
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
  /** Tool definitions sent with the run's last step, included in totalTokens. Null until a step ran. */
  toolSchemas: ToolSchemaUsage | null;
  controls: ContextControls;
  items: ContextBreakdownItem[];
}

export interface AttachmentRecord {
  id: string;
  workspaceId: string;
  name: string;
  mimeType: string;
  relPath: string;
  byteSize: number;
  sha256: string;
  createdAt: string;
}

export interface RevertJournalEntry {
  relPath: string;
  absPath: string;
  existedBefore: boolean;
  beforeArtifactId: string | null;
  expectedTargetSha256: string | null;
  snapshotIds: string[];
}

export interface RevertJournalRecord {
  id: string;
  runId: string;
  turnIndex: number;
  mode: 'apply' | 'force';
  status: 'prepared' | 'applying' | 'completed' | 'failed';
  plan: RevertJournalEntry[];
  completedPaths: string[];
  errorText: string | null;
  createdAt: string;
  updatedAt: string;
}

export interface McpServerStatus {
  name: string;
  toolCount: number;
  schemaBytes: number;
  tools: string[];
  status: 'ready' | 'error';
}

export interface McpDiscoveryStatus {
  status: 'uninitialized' | 'ready' | 'degraded' | 'unavailable';
  toolCount: number;
  error: string | null;
  attempts: number;
  lastCheckedAt: string | null;
  lastLatencyMs: number | null;
  totalSchemaBytes: number;
  servers: McpServerStatus[];
}

export interface RunRecord {
  id: string;
  parentRunId: string | null;
  clientRequestId: string | null;
  conversationId: string | null;
  branchMessageId: string | null;
  workspaceId: string;
  workspacePath: string;
  goal: string;
  status: RunStatus;
  mode: RunMode;
  planRevision: number;
  notifyOnWait: boolean;
  model: string | null;
  profile: string;
  toolProfile: ToolProfileName;
  pinnedTools: string[];
  activeTools: string[];
  verifyEnabled: boolean;
  verificationState: VerificationState | null;
  stallMetrics: StallMetrics | null;
  enableMcpTools: boolean;
  enableMemory: boolean;
  instructionsInfo: ProjectInstructionsSummary | null;
  inferenceParams: Record<string, unknown> | null;
  contextBudget: ContextBudgetConfig | null;
  contextControls: ContextControls;
  disabledTools: string[];
  disabledToolCategories: string[];
  permissionMode: PermissionMode;
  alwaysAllowedTools: string[];
  revision: number;
  lastSeq: number;
  priority: number;
  budget: RunBudget | null;
  plan: RunPlan | null;
  currentAction: string | null;
  errorText: string | null;
  messages: unknown[];
  timings: Record<string, unknown> | null;
  policyOverride: Record<string, unknown> | null;
  createdAt: string;
  updatedAt: string;
  completedAt: string | null;
}

export interface RunEventRecord {
  id: number;
  runId: string;
  seq: number;
  type: string;
  payload: Record<string, unknown>;
  createdAt: string;
}

export interface FilePreState {
  kind: 'file_edit' | 'file_write';
  path: string;
  relPath: string;
  existed: boolean;
  encoding?: 'utf8' | 'utf8-bom';
  sha256Before: string | null;
  expectedPostSha256: string;
  diffPreview: string;
  hunks?: DiffHunk[];
  acceptedHunks?: number[];
}

export interface ToolAttemptRecord {
  id: string;
  runId: string;
  stepSeq: number;
  toolCallId: string;
  toolName: string;
  unwrappedTarget: string | null;
  argsJson: string;
  actionRevision: number;
  status: ToolAttemptStatus;
  leaseOwner: string | null;
  leaseExpiresAt: string | null;
  preState: FilePreState | Record<string, unknown> | null;
  resultSummary: string | null;
  artifactId: string | null;
  isError: boolean;
  startedAt: string;
  finishedAt: string | null;
}

export interface PendingDecisionRecord {
  id: string;
  runId: string;
  attemptId: string | null;
  kind: DecisionKind;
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

export interface ArtifactRecord {
  id: string;
  runId: string;
  workspaceId: string;
  kind: string;
  name: string;
  mimeType: string;
  relPath: string;
  byteSize: number;
  sha256: string;
  preview: string;
  pinned: boolean;
  createdAt: string;
}

export interface SteeringItemRecord {
  id: string;
  runId: string;
  kind: 'immediate' | 'next_turn' | 'follow_up';
  content: string;
  parts?: unknown[] | null;
  position: number;
  consumed: boolean;
  createdAt: string;
  consumedAt: string | null;
}

export interface CheckpointRecord {
  id: string;
  runId: string;
  stepSeq: number;
  label: string;
  snapshot: Record<string, unknown>;
  createdAt: string;
}

export interface ServiceConfig {
  host: '127.0.0.1';
  port: number;
  llamaUrl: string;
  dataDir: string;
  artifactsDir: string;
  proxyArtifactsDir: string;
  attachmentsDir: string;
  logsDir: string;
  dbPath: string;
  tokenPath: string;
  lockPath: string;
  storageQuotaBytes: number;
  allowedOrigins: string[];
  instanceId: string;
}
