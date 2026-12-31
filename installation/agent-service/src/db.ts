import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { DatabaseSync } from 'node:sqlite';
import {
  SCHEMA_VERSION,
  type ArtifactRecord,
  type AttachmentRecord,
  type CheckpointRecord,
  type ContextBudgetConfig,
  type ContextControls,
  type DecisionKind,
  type FileSnapshotRecord,
  type MemoryRecord,
  type MemoryScope,
  type PendingDecisionRecord,
  type PermissionMode,
  type ProjectInstructionsSummary,
  type RevertJournalEntry,
  type RevertJournalRecord,
  type RunBudget,
  type RunEventRecord,
  type RunMode,
  type RunPlan,
  type RunRecord,
  type RunStatus,
  type StallMetrics,
  type SteeringItemRecord,
  type ToolAttemptRecord,
  type ToolAttemptStatus,
  type ToolProfileName,
  type VerificationState,
  type WorkspaceRecord,
} from './types.ts';

export class StorageQuotaExceededError extends Error {
  readonly currentBytes: number;
  readonly quotaBytes: number;

  constructor(currentBytes: number, quotaBytes: number, incomingBytes: number) {
    super(
      `Artifact storage quota exceeded (${currentBytes + incomingBytes} > ${quotaBytes} bytes). Delete old runs or raise AGENT_STORAGE_QUOTA_BYTES.`
    );
    this.name = 'StorageQuotaExceededError';
    this.currentBytes = currentBytes;
    this.quotaBytes = quotaBytes;
  }
}

export class StaleRevisionError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StaleRevisionError';
  }
}

function nowIso(): string {
  return new Date().toISOString();
}

function parseJsonSafe<T>(raw: unknown, fallback: T): T {
  if (typeof raw !== 'string' || !raw) return fallback;
  try {
    return JSON.parse(raw) as T;
  } catch {
    return fallback;
  }
}

function mapWorkspace(row: Record<string, unknown>): WorkspaceRecord {
  return {
    id: String(row.id),
    name: String(row.name),
    rootPath: String(row.root_path),
    createdAt: String(row.created_at),
    updatedAt: String(row.updated_at),
  };
}

const EMPTY_CONTEXT_CONTROLS: ContextControls = {
  pinnedMessageIndices: [],
  excludedMessageIndices: [],
  pinnedArtifactIds: [],
};

const VALID_TOOL_PROFILES = new Set<ToolProfileName>([
  'full',
  'adaptive',
  'coding',
  'research',
  'writing',
  'desktop',
  'rea',
  'auto',
]);

function normalizeContextControls(raw: unknown): ContextControls {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { pinnedMessageIndices: [], excludedMessageIndices: [], pinnedArtifactIds: [] };
  }
  const obj = raw as Record<string, unknown>;
  const uniqInts = (v: unknown) =>
    Array.isArray(v)
      ? [...new Set(v.filter((n): n is number => typeof n === 'number' && Number.isInteger(n) && n >= 0))].sort((a, b) => a - b)
      : [];
  const uniqStrs = (v: unknown) =>
    Array.isArray(v)
      ? [...new Set(v.filter((s): s is string => typeof s === 'string' && s.trim().length > 0).map((s) => s.trim()))]
      : [];
  return {
    pinnedMessageIndices: uniqInts(obj.pinnedMessageIndices),
    excludedMessageIndices: uniqInts(obj.excludedMessageIndices),
    pinnedArtifactIds: uniqStrs(obj.pinnedArtifactIds),
  };
}

function mapRun(row: Record<string, unknown>): RunRecord {
  const rawProfile = typeof row.tool_profile === 'string' ? row.tool_profile.trim() : 'full';
  const toolProfile: ToolProfileName = VALID_TOOL_PROFILES.has(rawProfile as ToolProfileName)
    ? (rawProfile as ToolProfileName)
    : 'full';
  return {
    id: String(row.id),
    parentRunId: row.parent_run_id ? String(row.parent_run_id) : null,
    clientRequestId: row.client_request_id ? String(row.client_request_id) : null,
    conversationId: row.conversation_id ? String(row.conversation_id) : null,
    branchMessageId: row.branch_message_id ? String(row.branch_message_id) : null,
    workspaceId: String(row.workspace_id),
    workspacePath: String(row.workspace_path),
    goal: String(row.goal),
    status: String(row.status) as RunStatus,
    mode: row.mode === 'plan' ? 'plan' : 'execute',
    planRevision: Number(row.plan_revision ?? 0),
    notifyOnWait: Boolean(row.notify_on_wait),
    model: row.model ? String(row.model) : null,
    profile: String(row.profile),
    toolProfile,
    pinnedTools: parseJsonSafe<string[]>(row.pinned_tools_json, []),
    activeTools: parseJsonSafe<string[]>(row.active_tools_json, []),
    verifyEnabled: Boolean(row.verify_enabled),
    verificationState: parseJsonSafe<VerificationState | null>(row.verification_json, null),
    stallMetrics: parseJsonSafe<StallMetrics | null>(row.stall_metrics_json, null),
    enableMcpTools: Boolean(row.enable_mcp_tools),
    enableMemory: Boolean(row.enable_memory),
    instructionsInfo: parseJsonSafe<ProjectInstructionsSummary | null>(row.instructions_json, null),
    inferenceParams: parseJsonSafe<Record<string, unknown> | null>(row.inference_params_json, null),
    contextBudget: parseJsonSafe<ContextBudgetConfig | null>(row.context_budget_json, null),
    contextControls: normalizeContextControls(parseJsonSafe<unknown>(row.context_controls_json, EMPTY_CONTEXT_CONTROLS)),
    disabledTools: parseJsonSafe<string[]>(row.disabled_tools_json, []),
    disabledToolCategories: parseJsonSafe<string[]>(row.disabled_tool_categories_json, []),
    permissionMode:
      row.permission_mode === 'ask' || row.permission_mode === 'bypass'
        ? (row.permission_mode as PermissionMode)
        : 'auto',
    alwaysAllowedTools: parseJsonSafe<string[]>(row.always_allowed_tools_json, []),
    revision: Number(row.revision),
    lastSeq: Number(row.last_seq),
    priority: Number(row.priority),
    budget: parseJsonSafe<RunBudget | null>(row.budget_json, null),
    plan: parseJsonSafe<RunPlan | null>(row.plan_json, null),
    currentAction: row.current_action ? String(row.current_action) : null,
    errorText: row.error_text ? String(row.error_text) : null,
    messages: parseJsonSafe<unknown[]>(row.messages_json, []),
    timings: parseJsonSafe<Record<string, unknown> | null>(row.timings_json, null),
    policyOverride: parseJsonSafe<Record<string, unknown> | null>(row.policy_override_json, null),
    createdAt: String(row.created_at),
    updatedAt: String(row.updated_at),
    completedAt: row.completed_at ? String(row.completed_at) : null,
  };
}

function mapEvent(row: Record<string, unknown>): RunEventRecord {
  return {
    id: Number(row.id),
    runId: String(row.run_id),
    seq: Number(row.seq),
    type: String(row.type),
    payload: parseJsonSafe<Record<string, unknown>>(row.payload_json, {}),
    createdAt: String(row.created_at),
  };
}

function mapAttempt(row: Record<string, unknown>): ToolAttemptRecord {
  return {
    id: String(row.id),
    runId: String(row.run_id),
    stepSeq: Number(row.step_seq),
    toolCallId: String(row.tool_call_id),
    toolName: String(row.tool_name),
    unwrappedTarget: row.unwrapped_target ? String(row.unwrapped_target) : null,
    argsJson: String(row.args_json),
    actionRevision: Number(row.action_revision),
    status: String(row.status) as ToolAttemptStatus,
    leaseOwner: row.lease_owner ? String(row.lease_owner) : null,
    leaseExpiresAt: row.lease_expires_at ? String(row.lease_expires_at) : null,
    preState: parseJsonSafe<Record<string, unknown> | null>(row.pre_state_json, null),
    resultSummary: row.result_summary ? String(row.result_summary) : null,
    artifactId: row.artifact_id ? String(row.artifact_id) : null,
    isError: Boolean(row.is_error),
    startedAt: String(row.started_at),
    finishedAt: row.finished_at ? String(row.finished_at) : null,
  };
}

function mapDecision(row: Record<string, unknown>): PendingDecisionRecord {
  return {
    id: String(row.id),
    runId: String(row.run_id),
    attemptId: row.attempt_id ? String(row.attempt_id) : null,
    kind: String(row.kind) as DecisionKind,
    actionRevision: Number(row.action_revision),
    title: String(row.title),
    detail: row.detail ? String(row.detail) : null,
    flaggedReason: row.flagged_reason ? String(row.flagged_reason) : null,
    payload: parseJsonSafe<Record<string, unknown>>(row.payload_json, {}),
    status: String(row.status) as PendingDecisionRecord['status'],
    resolution: parseJsonSafe<Record<string, unknown> | null>(row.resolution_json, null),
    createdAt: String(row.created_at),
    resolvedAt: row.resolved_at ? String(row.resolved_at) : null,
  };
}

function mapArtifact(row: Record<string, unknown>): ArtifactRecord {
  return {
    id: String(row.id),
    runId: String(row.run_id),
    workspaceId: String(row.workspace_id),
    kind: String(row.kind),
    name: String(row.name),
    mimeType: String(row.mime_type),
    relPath: String(row.rel_path),
    byteSize: Number(row.byte_size),
    sha256: String(row.sha256),
    preview: String(row.preview),
    pinned: Boolean(row.pinned),
    createdAt: String(row.created_at),
  };
}

function mapSteering(row: Record<string, unknown>): SteeringItemRecord {
  return {
    id: String(row.id),
    runId: String(row.run_id),
    kind: String(row.kind) as SteeringItemRecord['kind'],
    content: String(row.content),
    parts: parseJsonSafe<unknown[] | null>(row.parts_json, null),
    position: Number(row.position ?? 0),
    consumed: Boolean(row.consumed),
    createdAt: String(row.created_at),
    consumedAt: row.consumed_at ? String(row.consumed_at) : null,
  };
}

function mapSnapshot(row: Record<string, unknown>): FileSnapshotRecord {
  return {
    id: String(row.id),
    runId: String(row.run_id),
    attemptId: row.attempt_id ? String(row.attempt_id) : null,
    turnIndex: Number(row.turn_index ?? 0),
    relPath: String(row.rel_path),
    absPath: String(row.abs_path),
    action: String(row.action) as FileSnapshotRecord['action'],
    existedBefore: Boolean(row.existed_before),
    encoding: row.encoding === 'utf8-bom' ? 'utf8-bom' : 'utf8',
    sha256Before: row.sha256_before ? String(row.sha256_before) : null,
    sha256After: row.sha256_after ? String(row.sha256_after) : null,
    beforeArtifactId: row.before_artifact_id ? String(row.before_artifact_id) : null,
    afterArtifactId: row.after_artifact_id ? String(row.after_artifact_id) : null,
    revertedAt: row.reverted_at ? String(row.reverted_at) : null,
    createdAt: String(row.created_at),
  };
}

function mapMemory(row: Record<string, unknown>): MemoryRecord {
  return {
    id: String(row.id),
    workspaceId: row.workspace_id ? String(row.workspace_id) : null,
    scope: row.scope === 'personal' ? 'personal' : 'workspace',
    category: String(row.category ?? 'note'),
    content: String(row.content),
    contentHash: String(row.content_hash),
    tags: parseJsonSafe<string[]>(row.tags_json, []),
    source: String(row.source ?? 'user'),
    expiresAt: row.expires_at ? String(row.expires_at) : null,
    createdAt: String(row.created_at),
    updatedAt: String(row.updated_at),
  };
}

function mapAttachment(row: Record<string, unknown>): AttachmentRecord {
  return {
    id: String(row.id),
    workspaceId: String(row.workspace_id),
    name: String(row.name),
    mimeType: String(row.mime_type),
    relPath: String(row.rel_path),
    byteSize: Number(row.byte_size),
    sha256: String(row.sha256),
    createdAt: String(row.created_at),
  };
}

function mapRevertJournal(row: Record<string, unknown>): RevertJournalRecord {
  return {
    id: String(row.id),
    runId: String(row.run_id),
    turnIndex: Number(row.turn_index ?? 0),
    mode: row.mode === 'force' ? 'force' : 'apply',
    status: String(row.status) as RevertJournalRecord['status'],
    plan: parseJsonSafe<RevertJournalEntry[]>(row.plan_json, []),
    completedPaths: parseJsonSafe<string[]>(row.completed_paths_json, []),
    errorText: row.error_text ? String(row.error_text) : null,
    createdAt: String(row.created_at),
    updatedAt: String(row.updated_at),
  };
}

export class AgentDatabase {
  readonly db: DatabaseSync;
  readonly dbPath: string;
  readonly artifactsDir: string;
  readonly attachmentsDir: string;
  readonly storageQuotaBytes: number;

  constructor(
    dbPath: string,
    artifactsDir: string,
    storageQuotaBytes: number,
    attachmentsDir?: string
  ) {
    this.dbPath = dbPath;
    this.artifactsDir = artifactsDir;
    this.attachmentsDir = attachmentsDir ?? path.join(path.dirname(artifactsDir), 'attachments');
    this.storageQuotaBytes = storageQuotaBytes;
    fs.mkdirSync(path.dirname(dbPath), { recursive: true });
    fs.mkdirSync(artifactsDir, { recursive: true });
    fs.mkdirSync(this.attachmentsDir, { recursive: true });
    this.db = new DatabaseSync(dbPath);
    this.db.exec('PRAGMA journal_mode = WAL;');
    this.db.exec('PRAGMA foreign_keys = ON;');
    this.db.exec('PRAGMA busy_timeout = 5000;');
    this.migrate();
  }

  close(): void {
    this.db.close();
  }

  inTransaction<T>(fn: () => T): T {
    this.db.exec('BEGIN IMMEDIATE');
    try {
      const res = fn();
      this.db.exec('COMMIT');
      return res;
    } catch (err) {
      try {
        this.db.exec('ROLLBACK');
      } catch {
        // ignore rollback error
      }
      throw err;
    }
  }

  private hasColumn(table: string, column: string): boolean {
    const cols = this.db.prepare(`PRAGMA table_info(${table})`).all() as Array<{ name: string }>;
    return cols.some((c) => c.name === column);
  }

  private migrate(): void {
    this.db.exec(`
      CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        applied_at TEXT NOT NULL
      );
    `);

    const row = this.db
      .prepare('SELECT MAX(version) AS v FROM schema_migrations')
      .get() as { v?: number | null } | undefined;
    const current = row?.v ?? 0;

    if (current < 1) {
      this.inTransaction(() => {
        this.db.exec(`
          CREATE TABLE IF NOT EXISTS workspaces (
            id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            root_path TEXT NOT NULL UNIQUE,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
          );

          CREATE TABLE IF NOT EXISTS runs (
            id TEXT PRIMARY KEY,
            parent_run_id TEXT,
            client_request_id TEXT UNIQUE,
            workspace_id TEXT NOT NULL REFERENCES workspaces(id),
            workspace_path TEXT NOT NULL,
            goal TEXT NOT NULL,
            status TEXT NOT NULL,
            model TEXT,
            profile TEXT NOT NULL DEFAULT 'default',
            enable_mcp_tools INTEGER NOT NULL DEFAULT 0,
            revision INTEGER NOT NULL DEFAULT 1,
            last_seq INTEGER NOT NULL DEFAULT 0,
            priority INTEGER NOT NULL DEFAULT 0,
            budget_json TEXT,
            plan_json TEXT,
            current_action TEXT,
            error_text TEXT,
            messages_json TEXT NOT NULL,
            timings_json TEXT,
            policy_override_json TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            completed_at TEXT
          );

          CREATE TABLE IF NOT EXISTS run_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            seq INTEGER NOT NULL,
            type TEXT NOT NULL,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(run_id, seq)
          );

          CREATE TABLE IF NOT EXISTS tool_attempts (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            step_seq INTEGER NOT NULL,
            tool_call_id TEXT NOT NULL,
            tool_name TEXT NOT NULL,
            unwrapped_target TEXT,
            args_json TEXT NOT NULL,
            action_revision INTEGER NOT NULL,
            status TEXT NOT NULL,
            lease_owner TEXT,
            lease_expires_at TEXT,
            pre_state_json TEXT,
            result_summary TEXT,
            artifact_id TEXT,
            is_error INTEGER NOT NULL DEFAULT 0,
            started_at TEXT NOT NULL,
            finished_at TEXT
          );

          CREATE TABLE IF NOT EXISTS pending_decisions (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            attempt_id TEXT REFERENCES tool_attempts(id) ON DELETE SET NULL,
            kind TEXT NOT NULL,
            action_revision INTEGER NOT NULL,
            title TEXT NOT NULL,
            detail TEXT,
            flagged_reason TEXT,
            payload_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'pending',
            resolution_json TEXT,
            created_at TEXT NOT NULL,
            resolved_at TEXT
          );

          CREATE TABLE IF NOT EXISTS artifacts (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            workspace_id TEXT NOT NULL REFERENCES workspaces(id),
            kind TEXT NOT NULL,
            name TEXT NOT NULL,
            mime_type TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            byte_size INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            preview TEXT NOT NULL,
            pinned INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL
          );

          CREATE TABLE IF NOT EXISTS steering_queue (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            kind TEXT NOT NULL DEFAULT 'next_turn',
            content TEXT NOT NULL,
            consumed INTEGER NOT NULL DEFAULT 0,
            created_at TEXT NOT NULL,
            consumed_at TEXT
          );

          CREATE TABLE IF NOT EXISTS checkpoints (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            step_seq INTEGER NOT NULL,
            label TEXT NOT NULL,
            snapshot_json TEXT NOT NULL,
            created_at TEXT NOT NULL
          );

          CREATE INDEX IF NOT EXISTS idx_runs_status ON runs(status, priority DESC, created_at ASC);
          CREATE INDEX IF NOT EXISTS idx_events_run_seq ON run_events(run_id, seq);
          CREATE INDEX IF NOT EXISTS idx_attempts_run_status ON tool_attempts(run_id, status);
          CREATE INDEX IF NOT EXISTS idx_decisions_run_status ON pending_decisions(run_id, status);
          CREATE INDEX IF NOT EXISTS idx_artifacts_run ON artifacts(run_id);
        `);

        this.db
          .prepare('INSERT INTO schema_migrations (version, applied_at) VALUES (?, ?)')
          .run(1, nowIso());
      });
    }

    if (current < 2) {
      this.inTransaction(() => {
        if (!this.hasColumn('runs', 'mode')) {
          this.db.exec("ALTER TABLE runs ADD COLUMN mode TEXT NOT NULL DEFAULT 'execute';");
        }
        if (!this.hasColumn('runs', 'plan_revision')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN plan_revision INTEGER NOT NULL DEFAULT 0;');
        }
        if (!this.hasColumn('runs', 'notify_on_wait')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN notify_on_wait INTEGER NOT NULL DEFAULT 0;');
        }
        if (!this.hasColumn('steering_queue', 'position')) {
          this.db.exec('ALTER TABLE steering_queue ADD COLUMN position INTEGER NOT NULL DEFAULT 0;');
        }
        this.db
          .prepare('INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)')
          .run(2, nowIso());
      });
    }

    if (current < 3) {
      this.inTransaction(() => {
        if (!this.hasColumn('runs', 'enable_memory')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN enable_memory INTEGER NOT NULL DEFAULT 0;');
        }
        if (!this.hasColumn('runs', 'instructions_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN instructions_json TEXT;');
        }
        this.db.exec(`
          CREATE TABLE IF NOT EXISTS file_snapshots (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            attempt_id TEXT REFERENCES tool_attempts(id) ON DELETE SET NULL,
            turn_index INTEGER NOT NULL DEFAULT 0,
            rel_path TEXT NOT NULL,
            abs_path TEXT NOT NULL,
            action TEXT NOT NULL,
            existed_before INTEGER NOT NULL,
            encoding TEXT NOT NULL DEFAULT 'utf8',
            sha256_before TEXT,
            sha256_after TEXT,
            before_artifact_id TEXT,
            after_artifact_id TEXT,
            reverted_at TEXT,
            created_at TEXT NOT NULL
          );

          CREATE TABLE IF NOT EXISTS memories (
            id TEXT PRIMARY KEY,
            workspace_id TEXT REFERENCES workspaces(id) ON DELETE CASCADE,
            scope TEXT NOT NULL,
            category TEXT NOT NULL DEFAULT 'note',
            content TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            tags_json TEXT NOT NULL DEFAULT '[]',
            source TEXT NOT NULL DEFAULT 'user',
            expires_at TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
          );

          CREATE INDEX IF NOT EXISTS idx_snapshots_run_turn ON file_snapshots(run_id, turn_index);
          CREATE INDEX IF NOT EXISTS idx_memories_scope ON memories(scope, workspace_id);
        `);
        this.db
          .prepare('INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)')
          .run(3, nowIso());
      });
    }

    if (current < 4) {
      this.inTransaction(() => {
        if (!this.hasColumn('runs', 'conversation_id')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN conversation_id TEXT;');
        }
        if (!this.hasColumn('runs', 'branch_message_id')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN branch_message_id TEXT;');
        }
        if (!this.hasColumn('runs', 'inference_params_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN inference_params_json TEXT;');
        }
        if (!this.hasColumn('runs', 'context_budget_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN context_budget_json TEXT;');
        }
        if (!this.hasColumn('runs', 'disabled_tools_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN disabled_tools_json TEXT;');
        }
        this.db.exec(`
          CREATE INDEX IF NOT EXISTS idx_runs_conversation ON runs(conversation_id, created_at DESC);

          CREATE TABLE IF NOT EXISTS attachments (
            id TEXT PRIMARY KEY,
            workspace_id TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
            name TEXT NOT NULL,
            mime_type TEXT NOT NULL,
            rel_path TEXT NOT NULL,
            byte_size INTEGER NOT NULL,
            sha256 TEXT NOT NULL,
            created_at TEXT NOT NULL
          );
          CREATE INDEX IF NOT EXISTS idx_attachments_ws_sha ON attachments(workspace_id, sha256);

          CREATE TABLE IF NOT EXISTS revert_journals (
            id TEXT PRIMARY KEY,
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            turn_index INTEGER NOT NULL,
            mode TEXT NOT NULL,
            status TEXT NOT NULL,
            plan_json TEXT NOT NULL,
            completed_paths_json TEXT NOT NULL DEFAULT '[]',
            error_text TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
          );
          CREATE INDEX IF NOT EXISTS idx_revert_journals_status ON revert_journals(status, created_at ASC);
        `);
        this.db
          .prepare('INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)')
          .run(4, nowIso());
      });
    }

    if (current < 5) {
      this.inTransaction(() => {
        if (!this.hasColumn('runs', 'disabled_tool_categories_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN disabled_tool_categories_json TEXT;');
        }
        if (!this.hasColumn('runs', 'permission_mode')) {
          this.db.exec("ALTER TABLE runs ADD COLUMN permission_mode TEXT NOT NULL DEFAULT 'auto';");
        }
        if (!this.hasColumn('runs', 'always_allowed_tools_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN always_allowed_tools_json TEXT;');
        }
        if (!this.hasColumn('steering_queue', 'parts_json')) {
          this.db.exec('ALTER TABLE steering_queue ADD COLUMN parts_json TEXT;');
        }
        this.db.exec(`
          CREATE TABLE IF NOT EXISTS run_attachments (
            run_id TEXT NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
            attachment_id TEXT NOT NULL REFERENCES attachments(id) ON DELETE CASCADE,
            PRIMARY KEY (run_id, attachment_id)
          );
          CREATE INDEX IF NOT EXISTS idx_run_attachments_att ON run_attachments(attachment_id);
        `);
        this.db
          .prepare('INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)')
          .run(5, nowIso());
      });
    }

    if (current < 6) {
      this.inTransaction(() => {
        if (!this.hasColumn('runs', 'context_controls_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN context_controls_json TEXT;');
        }
        if (!this.hasColumn('runs', 'tool_profile')) {
          this.db.exec("ALTER TABLE runs ADD COLUMN tool_profile TEXT NOT NULL DEFAULT 'full';");
        }
        if (!this.hasColumn('runs', 'pinned_tools_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN pinned_tools_json TEXT;');
        }
        this.db
          .prepare('INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)')
          .run(6, nowIso());
      });
    }

    if (current < 7) {
      this.inTransaction(() => {
        if (!this.hasColumn('runs', 'verify_enabled')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN verify_enabled INTEGER NOT NULL DEFAULT 0;');
        }
        if (!this.hasColumn('runs', 'verification_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN verification_json TEXT;');
        }
        if (!this.hasColumn('runs', 'stall_metrics_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN stall_metrics_json TEXT;');
        }
        if (!this.hasColumn('runs', 'active_tools_json')) {
          this.db.exec('ALTER TABLE runs ADD COLUMN active_tools_json TEXT;');
        }
        this.db
          .prepare('INSERT OR REPLACE INTO schema_migrations (version, applied_at) VALUES (?, ?)')
          .run(SCHEMA_VERSION, nowIso());
      });
    }
  }

  ensureWorkspace(rawRootPath: string, name?: string): WorkspaceRecord {
    const trimmed = rawRootPath.trim();
    if (!trimmed) throw new Error('Workspace path is required.');
    const resolved = fs.realpathSync(path.resolve(trimmed));
    const stat = fs.statSync(resolved);
    if (!stat.isDirectory()) {
      throw new Error(`Workspace path is not a directory: ${resolved}`);
    }

    // SEC-012: refuse drive roots, OS Windows directory, and paths equal to/inside/containing Agent Service dataDir
    const cmpResolved = process.platform === 'win32' ? resolved.toLowerCase() : resolved;
    const parsedRoot = path.parse(resolved).root;
    const cmpParsedRoot = process.platform === 'win32' ? parsedRoot.toLowerCase() : parsedRoot;
    if (cmpResolved === cmpParsedRoot) {
      throw new Error(`Refusing drive root as workspace: ${resolved}`);
    }
    const winDir = process.env.WINDIR ? path.resolve(process.env.WINDIR) : 'C:\\Windows';
    if (process.platform === 'win32') {
      const cmpWin = winDir.toLowerCase();
      if (cmpResolved === cmpWin || cmpResolved.startsWith(`${cmpWin}\\`)) {
        throw new Error(`Refusing Windows system directory as workspace: ${resolved}`);
      }
    }
    if (this.dbPath !== ':memory:') {
      try {
        const dataDir = fs.realpathSync(path.dirname(path.resolve(this.dbPath)));
        const cmpData = process.platform === 'win32' ? dataDir.toLowerCase() : dataDir;
        const sep = path.sep;
        if (
          cmpResolved === cmpData ||
          cmpResolved.startsWith(cmpData.endsWith(sep) ? cmpData : cmpData + sep) ||
          cmpData.startsWith(cmpResolved.endsWith(sep) ? cmpResolved : cmpResolved + sep)
        ) {
          throw new Error(
            `Refusing Agent Service data directory boundary as workspace: ${resolved} holds the agent's own data. ` +
              'Pick another folder with "Set working directory" under the message box.'
          );
        }
      } catch (err) {
        if (err instanceof Error && err.message.startsWith('Refusing Agent Service')) {
          throw err;
        }
      }
    }

    const existing = this.db
      .prepare('SELECT * FROM workspaces WHERE root_path = ?')
      .get(resolved) as Record<string, unknown> | undefined;
    if (existing) return mapWorkspace(existing);

    const id = `ws_${crypto.randomUUID().slice(0, 12)}`;
    const ts = nowIso();
    const label = (name?.trim() || path.basename(resolved) || resolved).slice(0, 120);
    this.db
      .prepare(
        'INSERT INTO workspaces (id, name, root_path, created_at, updated_at) VALUES (?, ?, ?, ?, ?)'
      )
      .run(id, label, resolved, ts, ts);
    return { id, name: label, rootPath: resolved, createdAt: ts, updatedAt: ts };
  }

  listWorkspaces(): WorkspaceRecord[] {
    const rows = this.db
      .prepare('SELECT * FROM workspaces ORDER BY updated_at DESC')
      .all() as Record<string, unknown>[];
    return rows.map(mapWorkspace);
  }

  createRun(input: {
    goal: string;
    workspacePath: string;
    clientRequestId?: string | null;
    parentRunId?: string | null;
    conversationId?: string | null;
    branchMessageId?: string | null;
    mode?: RunMode;
    notifyOnWait?: boolean;
    model?: string | null;
    profile?: string;
    toolProfile?: ToolProfileName;
    pinnedTools?: string[];
    activeTools?: string[];
    verifyEnabled?: boolean;
    verificationState?: VerificationState | null;
    stallMetrics?: StallMetrics | null;
    enableMcpTools?: boolean;
    enableMemory?: boolean;
    instructionsInfo?: ProjectInstructionsSummary | null;
    inferenceParams?: Record<string, unknown> | null;
    contextBudget?: ContextBudgetConfig | null;
    contextControls?: ContextControls | null;
    disabledTools?: string[];
    disabledToolCategories?: string[];
    permissionMode?: PermissionMode;
    alwaysAllowedTools?: string[];
    priority?: number;
    budget?: RunBudget | null;
    policyOverride?: Record<string, unknown> | null;
    initialMessages: unknown[];
  }): { run: RunRecord; created: boolean; event?: RunEventRecord } {
    const goal = input.goal.trim();
    if (!goal) throw new Error('Run goal is required.');

    const clientRequestId = input.clientRequestId?.trim() || null;
    if (clientRequestId) {
      const dup = this.db
        .prepare('SELECT * FROM runs WHERE client_request_id = ?')
        .get(clientRequestId) as Record<string, unknown> | undefined;
      if (dup) {
        return { run: mapRun(dup), created: false };
      }
    }

    const ws = this.ensureWorkspace(input.workspacePath);
    const runId = `run_${crypto.randomUUID().replace(/-/g, '').slice(0, 16)}`;
    const ts = nowIso();
    const mode: RunMode = input.mode === 'plan' ? 'plan' : 'execute';

    return this.inTransaction(() => {
      if (clientRequestId) {
        const dup = this.db
          .prepare('SELECT * FROM runs WHERE client_request_id = ?')
          .get(clientRequestId) as Record<string, unknown> | undefined;
        if (dup) {
          return { run: mapRun(dup), created: false };
        }
      }

      const permMode: PermissionMode =
        input.permissionMode === 'ask' || input.permissionMode === 'bypass'
          ? input.permissionMode
          : 'auto';

      const safeToolProfile: ToolProfileName =
        input.toolProfile && VALID_TOOL_PROFILES.has(input.toolProfile)
          ? input.toolProfile
          : 'full';
      const safePinnedTools = Array.isArray(input.pinnedTools)
        ? [...new Set(input.pinnedTools.filter((t) => typeof t === 'string' && t.trim()).map((t) => t.trim()))]
        : [];
      const safeActiveTools = Array.isArray(input.activeTools)
        ? [...new Set(input.activeTools.filter((t) => typeof t === 'string' && t.trim()).map((t) => t.trim()))]
        : [];
      const safeControls = normalizeContextControls(input.contextControls);

      this.db
        .prepare(
          `INSERT INTO runs (
            id, parent_run_id, client_request_id, conversation_id, branch_message_id, workspace_id, workspace_path,
            goal, status, mode, plan_revision, notify_on_wait, model, profile,
            tool_profile, pinned_tools_json, active_tools_json, verify_enabled, verification_json, stall_metrics_json,
            enable_mcp_tools, enable_memory, instructions_json, inference_params_json, context_budget_json, context_controls_json,
            disabled_tools_json, disabled_tool_categories_json, permission_mode, always_allowed_tools_json,
            revision, last_seq, priority, budget_json, plan_json,
            current_action, error_text, messages_json, timings_json, policy_override_json,
            created_at, updated_at, completed_at
          ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, ?, ?, NULL, NULL, NULL, ?, NULL, ?, ?, ?, NULL)`
        )
        .run(
          runId,
          input.parentRunId ?? null,
          clientRequestId,
          input.conversationId ?? null,
          input.branchMessageId ?? null,
          ws.id,
          ws.rootPath,
          goal,
          'queued',
          mode,
          input.notifyOnWait ? 1 : 0,
          input.model ?? null,
          input.profile ?? 'default',
          safeToolProfile,
          safePinnedTools.length > 0 ? JSON.stringify(safePinnedTools) : null,
          safeActiveTools.length > 0 ? JSON.stringify(safeActiveTools) : null,
          input.verifyEnabled ? 1 : 0,
          input.verificationState ? JSON.stringify(input.verificationState) : null,
          input.stallMetrics ? JSON.stringify(input.stallMetrics) : null,
          input.enableMcpTools ? 1 : 0,
          input.enableMemory ? 1 : 0,
          input.instructionsInfo ? JSON.stringify(input.instructionsInfo) : null,
          input.inferenceParams ? JSON.stringify(input.inferenceParams) : null,
          input.contextBudget ? JSON.stringify(input.contextBudget) : null,
          JSON.stringify(safeControls),
          input.disabledTools && input.disabledTools.length > 0 ? JSON.stringify(input.disabledTools) : null,
          input.disabledToolCategories && input.disabledToolCategories.length > 0
            ? JSON.stringify(input.disabledToolCategories)
            : null,
          permMode,
          input.alwaysAllowedTools && input.alwaysAllowedTools.length > 0
            ? JSON.stringify(input.alwaysAllowedTools)
            : null,
          input.priority ?? 0,
          input.budget ? JSON.stringify(input.budget) : null,
          JSON.stringify(input.initialMessages),
          input.policyOverride ? JSON.stringify(input.policyOverride) : null,
          ts,
          ts
        );

      this.linkRunAttachments(runId, extractAttachmentIds(input.initialMessages));

      const eventPayload = {
        status: 'queued',
        mode,
        goal,
        workspacePath: ws.rootPath,
        model: input.model ?? null,
        profile: input.profile ?? 'default',
      };
      const info = this.db
        .prepare(
          'INSERT INTO run_events (run_id, seq, type, payload_json, created_at) VALUES (?, 1, ?, ?, ?)'
        )
        .run(runId, 'run.created', JSON.stringify(eventPayload), ts);

      const createdRun = mapRun(
        this.db.prepare('SELECT * FROM runs WHERE id = ?').get(runId) as Record<string, unknown>
      );
      const event: RunEventRecord = {
        id: Number(info.lastInsertRowid),
        runId,
        seq: 1,
        type: 'run.created',
        payload: eventPayload,
        createdAt: ts,
      };
      return { run: createdRun, created: true, event };
    });
  }

  getRun(runId: string): RunRecord | null {
    const row = this.db.prepare('SELECT * FROM runs WHERE id = ?').get(runId) as
      | Record<string, unknown>
      | undefined;
    return row ? mapRun(row) : null;
  }

  listRuns(limit = 50, conversationId?: string | null): Array<RunRecord & { pendingDecisionCount: number }> {
    const safeLimit = Math.max(1, Math.min(200, Math.floor(limit)));
    const rows = conversationId
      ? (this.db
          .prepare(
            `SELECT r.*, (
               SELECT COUNT(*) FROM pending_decisions d
               WHERE d.run_id = r.id AND d.status = 'pending'
             ) AS pending_decision_count
             FROM runs r
             WHERE r.conversation_id = ?
             ORDER BY r.created_at DESC
             LIMIT ?`
          )
          .all(conversationId, safeLimit) as Record<string, unknown>[])
      : (this.db
          .prepare(
            `SELECT r.*, (
               SELECT COUNT(*) FROM pending_decisions d
               WHERE d.run_id = r.id AND d.status = 'pending'
             ) AS pending_decision_count
             FROM runs r
             ORDER BY r.created_at DESC
             LIMIT ?`
          )
          .all(safeLimit) as Record<string, unknown>[]);
    return rows.map((row) => ({
      ...mapRun(row),
      pendingDecisionCount: Number(row.pending_decision_count ?? 0),
    }));
  }

  listRunsByConversation(conversationId: string): RunRecord[] {
    const rows = this.db
      .prepare('SELECT * FROM runs WHERE conversation_id = ? ORDER BY created_at DESC')
      .all(conversationId) as Record<string, unknown>[];
    return rows.map(mapRun);
  }

  updateRunContextControls(runId: string, controls: ContextControls): RunRecord | null {
    const norm = normalizeContextControls(controls);
    const res = this.db
      .prepare('UPDATE runs SET context_controls_json = ?, updated_at = ? WHERE id = ?')
      .run(JSON.stringify(norm), nowIso(), runId);
    if (Number(res.changes) === 0) return null;
    return this.getRun(runId);
  }

  updateRunPinnedTools(runId: string, pinnedTools: string[]): RunRecord | null {
    const norm = [...new Set(pinnedTools.filter((t) => typeof t === 'string' && t.trim()).map((t) => t.trim()))];
    const res = this.db
      .prepare('UPDATE runs SET pinned_tools_json = ?, updated_at = ? WHERE id = ?')
      .run(norm.length > 0 ? JSON.stringify(norm) : null, nowIso(), runId);
    if (Number(res.changes) === 0) return null;
    return this.getRun(runId);
  }

  updateRunActiveTools(runId: string, activeTools: string[]): RunRecord | null {
    const norm = [...new Set(activeTools.filter((t) => typeof t === 'string' && t.trim()).map((t) => t.trim()))];
    const res = this.db
      .prepare('UPDATE runs SET active_tools_json = ?, updated_at = ? WHERE id = ?')
      .run(norm.length > 0 ? JSON.stringify(norm) : null, nowIso(), runId);
    if (Number(res.changes) === 0) return null;
    return this.getRun(runId);
  }

  updateRunVerification(runId: string, state: VerificationState): RunRecord | null {
    const res = this.db
      .prepare('UPDATE runs SET verification_json = ?, updated_at = ? WHERE id = ?')
      .run(JSON.stringify(state), nowIso(), runId);
    if (Number(res.changes) === 0) return null;
    return this.getRun(runId);
  }

  updateRunStallMetrics(runId: string, metrics: StallMetrics): RunRecord | null {
    const res = this.db
      .prepare('UPDATE runs SET stall_metrics_json = ?, updated_at = ? WHERE id = ?')
      .run(JSON.stringify(metrics), nowIso(), runId);
    if (Number(res.changes) === 0) return null;
    return this.getRun(runId);
  }

  deleteRunsByConversation(conversationId: string): number {
    const runs = this.listRunsByConversation(conversationId);
    let count = 0;
    for (const run of runs) {
      if (this.deleteRun(run.id)) count++;
    }
    return count;
  }

  listRunsByStatuses(statuses: RunStatus[]): RunRecord[] {
    if (statuses.length === 0) return [];
    const placeholders = statuses.map(() => '?').join(',');
    const rows = this.db
      .prepare(`SELECT * FROM runs WHERE status IN (${placeholders}) ORDER BY priority DESC, created_at ASC`)
      .all(...statuses) as Record<string, unknown>[];
    return rows.map(mapRun);
  }

  transitionRun(
    runId: string,
    patch: {
      status?: RunStatus;
      mode?: RunMode;
      planRevision?: number;
      currentAction?: string | null;
      errorText?: string | null;
      messages?: unknown[];
      timings?: Record<string, unknown> | null;
      plan?: RunPlan | null;
      priority?: number;
      completedAt?: string | null;
      expectedRevision?: number;
    },
    eventType: string,
    eventPayload: Record<string, unknown>
  ): { run: RunRecord; event: RunEventRecord } {
    return this.inTransaction(() => {
      const row = this.db.prepare('SELECT * FROM runs WHERE id = ?').get(runId) as
        | Record<string, unknown>
        | undefined;
      if (!row) throw new Error(`Run not found: ${runId}`);
      const current = mapRun(row);
      if (patch.expectedRevision !== undefined && current.revision !== patch.expectedRevision) {
        throw new StaleRevisionError(
          `Stale revision for run ${runId}: expected ${patch.expectedRevision}, actual ${current.revision}`
        );
      }

      const nextRev = current.revision + 1;
      const nextSeq = current.lastSeq + 1;
      const ts = nowIso();
      const nextStatus = patch.status ?? current.status;
      const nextMode = patch.mode ?? current.mode;
      const nextPlanRev = patch.planRevision !== undefined ? patch.planRevision : current.planRevision;
      const nextAction =
        patch.currentAction !== undefined ? patch.currentAction : current.currentAction;
      const nextError = patch.errorText !== undefined ? patch.errorText : current.errorText;
      const nextMessages = patch.messages !== undefined ? patch.messages : current.messages;
      const nextTimings = patch.timings !== undefined ? patch.timings : current.timings;
      const nextPlan = patch.plan !== undefined ? patch.plan : current.plan;
      const nextPriority = patch.priority !== undefined ? patch.priority : current.priority;
      const nextCompleted =
        patch.completedAt !== undefined ? patch.completedAt : current.completedAt;

      this.db
        .prepare(
          `UPDATE runs
           SET status = ?, mode = ?, plan_revision = ?, current_action = ?, error_text = ?,
               messages_json = ?, timings_json = ?, plan_json = ?, priority = ?, completed_at = ?,
               revision = ?, last_seq = ?, updated_at = ?
           WHERE id = ?`
        )
        .run(
          nextStatus,
          nextMode,
          nextPlanRev,
          nextAction,
          nextError,
          JSON.stringify(nextMessages),
          nextTimings !== null ? JSON.stringify(nextTimings) : null,
          nextPlan !== null ? JSON.stringify(nextPlan) : null,
          nextPriority,
          nextCompleted,
          nextRev,
          nextSeq,
          ts,
          runId
        );

      if (patch.messages !== undefined) {
        this.linkRunAttachments(runId, extractAttachmentIds(patch.messages));
      }

      const fullPayload = { ...eventPayload, revision: nextRev, status: nextStatus, mode: nextMode };
      const info = this.db
        .prepare(
          'INSERT INTO run_events (run_id, seq, type, payload_json, created_at) VALUES (?, ?, ?, ?, ?)'
        )
        .run(runId, nextSeq, eventType, JSON.stringify(fullPayload), ts);

      const updated = mapRun(
        this.db.prepare('SELECT * FROM runs WHERE id = ?').get(runId) as Record<string, unknown>
      );
      const event: RunEventRecord = {
        id: Number(info.lastInsertRowid),
        runId,
        seq: nextSeq,
        type: eventType,
        payload: fullPayload,
        createdAt: ts,
      };
      return { run: updated, event };
    });
  }

  appendEvent(
    runId: string,
    eventType: string,
    eventPayload: Record<string, unknown>
  ): RunEventRecord {
    return this.inTransaction(() => {
      const row = this.db.prepare('SELECT last_seq FROM runs WHERE id = ?').get(runId) as
        | { last_seq: number }
        | undefined;
      if (!row) throw new Error(`Run not found: ${runId}`);
      const nextSeq = Number(row.last_seq) + 1;
      const ts = nowIso();
      this.db
        .prepare('UPDATE runs SET last_seq = ?, updated_at = ? WHERE id = ?')
        .run(nextSeq, ts, runId);
      const info = this.db
        .prepare(
          'INSERT INTO run_events (run_id, seq, type, payload_json, created_at) VALUES (?, ?, ?, ?, ?)'
        )
        .run(runId, nextSeq, eventType, JSON.stringify(eventPayload), ts);
      return {
        id: Number(info.lastInsertRowid),
        runId,
        seq: nextSeq,
        type: eventType,
        payload: eventPayload,
        createdAt: ts,
      };
    });
  }

  getEventsAfter(runId: string, afterSeq = 0, limit = 1000): RunEventRecord[] {
    const rows = this.db
      .prepare('SELECT * FROM run_events WHERE run_id = ? AND seq > ? ORDER BY seq ASC LIMIT ?')
      .all(runId, Math.max(0, Math.floor(afterSeq)), Math.max(1, Math.min(5000, limit))) as Record<
      string,
      unknown
    >[];
    return rows.map(mapEvent);
  }

  hasEvent(runId: string, type: string): boolean {
    return this.db.prepare('SELECT 1 FROM run_events WHERE run_id = ? AND type = ? LIMIT 1').get(runId, type) !== undefined;
  }

  /** The latest of the given events in the run's history. */
  lastEventType(runId: string, types: string[]): string | null {
    const row = this.db
      .prepare(`SELECT type FROM run_events WHERE run_id = ? AND type IN (${types.map(() => '?').join(', ')}) ORDER BY seq DESC LIMIT 1`)
      .get(runId, ...types) as { type: string } | undefined;
    return row?.type ?? null;
  }

  insertToolAttempt(input: {
    runId: string;
    stepSeq: number;
    toolCallId: string;
    toolName: string;
    unwrappedTarget?: string | null;
    argsJson: string;
    actionRevision: number;
    status: ToolAttemptStatus;
    preState?: Record<string, unknown> | null;
  }): ToolAttemptRecord {
    const id = `att_${crypto.randomUUID().replace(/-/g, '').slice(0, 14)}`;
    const ts = nowIso();
    this.db
      .prepare(
        `INSERT INTO tool_attempts (
          id, run_id, step_seq, tool_call_id, tool_name, unwrapped_target,
          args_json, action_revision, status, lease_owner, lease_expires_at,
          pre_state_json, result_summary, artifact_id, is_error, started_at, finished_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, NULL, NULL, 0, ?, NULL)`
      )
      .run(
        id,
        input.runId,
        input.stepSeq,
        input.toolCallId,
        input.toolName,
        input.unwrappedTarget ?? null,
        input.argsJson,
        input.actionRevision,
        input.status,
        input.preState ? JSON.stringify(input.preState) : null,
        ts
      );
    return mapAttempt(
      this.db.prepare('SELECT * FROM tool_attempts WHERE id = ?').get(id) as Record<string, unknown>
    );
  }

  updateToolAttempt(
    attemptId: string,
    patch: {
      status?: ToolAttemptStatus;
      leaseOwner?: string | null;
      leaseExpiresAt?: string | null;
      preState?: Record<string, unknown> | null;
      resultSummary?: string | null;
      artifactId?: string | null;
      isError?: boolean;
      finishedAt?: string | null;
    }
  ): ToolAttemptRecord {
    const row = this.db.prepare('SELECT * FROM tool_attempts WHERE id = ?').get(attemptId) as
      | Record<string, unknown>
      | undefined;
    if (!row) throw new Error(`Tool attempt not found: ${attemptId}`);
    const cur = mapAttempt(row);

    this.db
      .prepare(
        `UPDATE tool_attempts
         SET status = ?, lease_owner = ?, lease_expires_at = ?, pre_state_json = ?,
             result_summary = ?, artifact_id = ?, is_error = ?, finished_at = ?
         WHERE id = ?`
      )
      .run(
        patch.status ?? cur.status,
        patch.leaseOwner !== undefined ? patch.leaseOwner : cur.leaseOwner,
        patch.leaseExpiresAt !== undefined ? patch.leaseExpiresAt : cur.leaseExpiresAt,
        patch.preState !== undefined
          ? patch.preState
            ? JSON.stringify(patch.preState)
            : null
          : cur.preState
            ? JSON.stringify(cur.preState)
            : null,
        patch.resultSummary !== undefined ? patch.resultSummary : cur.resultSummary,
        patch.artifactId !== undefined ? patch.artifactId : cur.artifactId,
        patch.isError !== undefined ? (patch.isError ? 1 : 0) : cur.isError ? 1 : 0,
        patch.finishedAt !== undefined ? patch.finishedAt : cur.finishedAt,
        attemptId
      );

    return mapAttempt(
      this.db.prepare('SELECT * FROM tool_attempts WHERE id = ?').get(attemptId) as Record<
        string,
        unknown
      >
    );
  }

  getToolAttempts(runId: string): ToolAttemptRecord[] {
    const rows = this.db
      .prepare('SELECT * FROM tool_attempts WHERE run_id = ? ORDER BY step_seq ASC, started_at ASC')
      .all(runId) as Record<string, unknown>[];
    return rows.map(mapAttempt);
  }

  getToolAttempt(attemptId: string): ToolAttemptRecord | null {
    const row = this.db.prepare('SELECT * FROM tool_attempts WHERE id = ?').get(attemptId) as
      | Record<string, unknown>
      | undefined;
    return row ? mapAttempt(row) : null;
  }

  createPendingDecision(input: {
    runId: string;
    attemptId?: string | null;
    kind: DecisionKind;
    actionRevision: number;
    title: string;
    detail?: string | null;
    flaggedReason?: string | null;
    payload: Record<string, unknown>;
  }): PendingDecisionRecord {
    const id = `dec_${crypto.randomUUID().replace(/-/g, '').slice(0, 14)}`;
    const ts = nowIso();
    this.db
      .prepare(
        `INSERT INTO pending_decisions (
          id, run_id, attempt_id, kind, action_revision, title, detail,
          flagged_reason, payload_json, status, resolution_json, created_at, resolved_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'pending', NULL, ?, NULL)`
      )
      .run(
        id,
        input.runId,
        input.attemptId ?? null,
        input.kind,
        input.actionRevision,
        input.title,
        input.detail ?? null,
        input.flaggedReason ?? null,
        JSON.stringify(input.payload),
        ts
      );
    return mapDecision(
      this.db.prepare('SELECT * FROM pending_decisions WHERE id = ?').get(id) as Record<
        string,
        unknown
      >
    );
  }

  updateDecisionPayload(
    decisionId: string,
    payloadPatch: Record<string, unknown>,
    flaggedReason?: string | null
  ): PendingDecisionRecord | null {
    const row = this.db
      .prepare('SELECT * FROM pending_decisions WHERE id = ?')
      .get(decisionId) as Record<string, unknown> | undefined;
    if (!row) return null;
    const cur = mapDecision(row);
    const merged = { ...cur.payload, ...payloadPatch };
    this.db
      .prepare('UPDATE pending_decisions SET payload_json = ?, flagged_reason = ? WHERE id = ?')
      .run(
        JSON.stringify(merged),
        flaggedReason !== undefined ? flaggedReason : cur.flaggedReason,
        decisionId
      );
    return mapDecision(
      this.db.prepare('SELECT * FROM pending_decisions WHERE id = ?').get(decisionId) as Record<
        string,
        unknown
      >
    );
  }

  getDecisions(runId: string, onlyPending = false): PendingDecisionRecord[] {
    const sql = onlyPending
      ? "SELECT * FROM pending_decisions WHERE run_id = ? AND status = 'pending' ORDER BY created_at ASC"
      : 'SELECT * FROM pending_decisions WHERE run_id = ? ORDER BY created_at ASC';
    const rows = this.db.prepare(sql).all(runId) as Record<string, unknown>[];
    return rows.map(mapDecision);
  }

  getDecision(decisionId: string): PendingDecisionRecord | null {
    const row = this.db
      .prepare('SELECT * FROM pending_decisions WHERE id = ?')
      .get(decisionId) as Record<string, unknown> | undefined;
    return row ? mapDecision(row) : null;
  }

  resolveDecisionOnce(
    runId: string,
    decisionId: string,
    actionRevision: number,
    resolution: Record<string, unknown>
  ): { accepted: boolean; decision: PendingDecisionRecord | null; reason?: string } {
    return this.inTransaction(() => {
      const existingRow = this.db
        .prepare('SELECT * FROM pending_decisions WHERE id = ? AND run_id = ?')
        .get(decisionId, runId) as Record<string, unknown> | undefined;
      if (!existingRow) {
        return { accepted: false, decision: null, reason: 'Decision not found' };
      }
      const existing = mapDecision(existingRow);
      if (existing.status !== 'pending') {
        return {
          accepted: false,
          decision: existing,
          reason: `Decision already ${existing.status}`,
        };
      }
      if (existing.actionRevision !== actionRevision) {
        return {
          accepted: false,
          decision: existing,
          reason: `Action revision mismatch (expected ${existing.actionRevision}, got ${actionRevision})`,
        };
      }

      const ts = nowIso();
      const res = this.db
        .prepare(
          `UPDATE pending_decisions
           SET status = 'resolved', resolution_json = ?, resolved_at = ?
           WHERE id = ? AND run_id = ? AND action_revision = ? AND status = 'pending'`
        )
        .run(JSON.stringify(resolution), ts, decisionId, runId, actionRevision);

      if (Number(res.changes) !== 1) {
        const latest = this.getDecision(decisionId);
        return { accepted: false, decision: latest, reason: 'Decision already resolved' };
      }

      const updated = mapDecision(
        this.db.prepare('SELECT * FROM pending_decisions WHERE id = ?').get(decisionId) as Record<
          string,
          unknown
        >
      );
      return { accepted: true, decision: updated };
    });
  }

  cancelPendingDecisionsForRun(runId: string): void {
    this.db
      .prepare(
        "UPDATE pending_decisions SET status = 'cancelled', resolved_at = ? WHERE run_id = ? AND status = 'pending'"
      )
      .run(nowIso(), runId);
  }

  countPendingDecisions(): number {
    const row = this.db
      .prepare("SELECT COUNT(*) AS c FROM pending_decisions WHERE status = 'pending'")
      .get() as { c?: number } | undefined;
    return Number(row?.c ?? 0);
  }

  totalArtifactBytes(): number {
    const artRow = this.db
      .prepare('SELECT COALESCE(SUM(byte_size), 0) AS total FROM artifacts')
      .get() as { total?: number } | undefined;
    const attRow = this.db
      .prepare('SELECT COALESCE(SUM(byte_size), 0) AS total FROM attachments')
      .get() as { total?: number } | undefined;
    return Number(artRow?.total ?? 0) + Number(attRow?.total ?? 0);
  }

  storeAttachment(input: {
    workspaceId: string;
    name: string;
    mimeType: string;
    buffer: Buffer;
  }): AttachmentRecord {
    const sha256 = crypto.createHash('sha256').update(input.buffer).digest('hex');
    const existing = this.db
      .prepare('SELECT * FROM attachments WHERE workspace_id = ? AND sha256 = ? LIMIT 1')
      .get(input.workspaceId, sha256) as Record<string, unknown> | undefined;
    if (existing) return mapAttachment(existing);

    const currentTotal = this.totalArtifactBytes();
    if (currentTotal + input.buffer.byteLength > this.storageQuotaBytes) {
      throw new StorageQuotaExceededError(currentTotal, this.storageQuotaBytes, input.buffer.byteLength);
    }

    const id = `attm_${crypto.randomUUID().replace(/-/g, '').slice(0, 14)}`;
    const relPath = `${id}.bin`;
    const fullPath = path.join(this.attachmentsDir, relPath);
    fs.mkdirSync(this.attachmentsDir, { recursive: true });
    const tmpPath = `${fullPath}.${process.pid}.tmp`;
    fs.writeFileSync(tmpPath, input.buffer);
    fs.renameSync(tmpPath, fullPath);

    const ts = nowIso();
    this.db
      .prepare(
        `INSERT INTO attachments (id, workspace_id, name, mime_type, rel_path, byte_size, sha256, created_at)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(id, input.workspaceId, input.name.slice(0, 180), input.mimeType, relPath, input.buffer.byteLength, sha256, ts);
    return mapAttachment(
      this.db.prepare('SELECT * FROM attachments WHERE id = ?').get(id) as Record<string, unknown>
    );
  }

  getAttachment(id: string): AttachmentRecord | null {
    const row = this.db.prepare('SELECT * FROM attachments WHERE id = ?').get(id) as
      | Record<string, unknown>
      | undefined;
    return row ? mapAttachment(row) : null;
  }

  readAttachmentBuffer(id: string): { attachment: AttachmentRecord; buffer: Buffer } | null {
    const att = this.getAttachment(id);
    if (!att) return null;
    const fullPath = path.join(this.attachmentsDir, att.relPath);
    if (!fs.existsSync(fullPath)) return null;
    return { attachment: att, buffer: fs.readFileSync(fullPath) };
  }

  linkRunAttachments(runId: string, attachmentIds: string[]): void {
    if (attachmentIds.length === 0) return;
    const stmt = this.db.prepare(
      'INSERT OR IGNORE INTO run_attachments (run_id, attachment_id) SELECT ?, id FROM attachments WHERE id = ?'
    );
    for (const attId of attachmentIds) {
      stmt.run(runId, attId);
    }
  }

  /** Every attachment the run ever used, also those its shortened context no longer names. */
  listRunAttachmentIds(runId: string): string[] {
    const rows = this.db
      .prepare('SELECT ra.attachment_id AS id FROM run_attachments ra JOIN attachments a ON a.id = ra.attachment_id WHERE ra.run_id = ? ORDER BY a.created_at, a.id')
      .all(runId) as Array<{ id: string }>;
    return rows.map((r) => r.id);
  }

  cleanupUnreferencedAttachments(candidateIds?: string[], minOrphanAgeMs = 0): number {
    const cutoff = new Date(Date.now() - Math.max(0, minOrphanAgeMs)).toISOString();
    let rows: Array<{ id: string; rel_path: string }> = [];
    if (candidateIds && candidateIds.length > 0) {
      const unique = [...new Set(candidateIds)];
      const placeholders = unique.map(() => '?').join(',');
      rows = this.db
        .prepare(
          `SELECT a.id, a.rel_path FROM attachments a
           WHERE a.id IN (${placeholders})
             AND NOT EXISTS (SELECT 1 FROM run_attachments ra WHERE ra.attachment_id = a.id)`
        )
        .all(...unique) as Array<{ id: string; rel_path: string }>;
    } else if (!candidateIds) {
      rows = this.db
        .prepare(
          `SELECT a.id, a.rel_path FROM attachments a
           WHERE a.created_at < ?
             AND NOT EXISTS (SELECT 1 FROM run_attachments ra WHERE ra.attachment_id = a.id)`
        )
        .all(cutoff) as Array<{ id: string; rel_path: string }>;
    }
    if (rows.length === 0) return 0;
    this.inTransaction(() => {
      const del = this.db.prepare('DELETE FROM attachments WHERE id = ?');
      for (const r of rows) del.run(r.id);
    });
    for (const r of rows) {
      const fullPath = path.join(this.attachmentsDir, r.rel_path);
      try {
        if (fs.existsSync(fullPath)) fs.unlinkSync(fullPath);
      } catch {
        // ignore unlink errors
      }
    }
    return rows.length;
  }

  createRevertJournal(input: {
    runId: string;
    turnIndex: number;
    mode: 'apply' | 'force';
    plan: RevertJournalEntry[];
  }): RevertJournalRecord {
    const id = `rvj_${crypto.randomUUID().replace(/-/g, '').slice(0, 14)}`;
    const ts = nowIso();
    this.db
      .prepare(
        `INSERT INTO revert_journals (
          id, run_id, turn_index, mode, status, plan_json, completed_paths_json, error_text, created_at, updated_at
        ) VALUES (?, ?, ?, ?, 'prepared', ?, '[]', NULL, ?, ?)`
      )
      .run(id, input.runId, input.turnIndex, input.mode, JSON.stringify(input.plan), ts, ts);
    return this.getRevertJournal(id)!;
  }

  getRevertJournal(id: string): RevertJournalRecord | null {
    const row = this.db.prepare('SELECT * FROM revert_journals WHERE id = ?').get(id) as
      | Record<string, unknown>
      | undefined;
    return row ? mapRevertJournal(row) : null;
  }

  updateRevertJournal(
    id: string,
    patch: {
      status?: RevertJournalRecord['status'];
      completedPaths?: string[];
      errorText?: string | null;
    }
  ): RevertJournalRecord | null {
    const existing = this.getRevertJournal(id);
    if (!existing) return null;
    const ts = nowIso();
    this.db
      .prepare(
        `UPDATE revert_journals
         SET status = ?, completed_paths_json = ?, error_text = ?, updated_at = ?
         WHERE id = ?`
      )
      .run(
        patch.status ?? existing.status,
        JSON.stringify(patch.completedPaths ?? existing.completedPaths),
        patch.errorText !== undefined ? patch.errorText : existing.errorText,
        ts,
        id
      );
    return this.getRevertJournal(id);
  }

  listIncompleteRevertJournals(): RevertJournalRecord[] {
    const rows = this.db
      .prepare(
        "SELECT * FROM revert_journals WHERE status IN ('prepared', 'applying') ORDER BY created_at ASC"
      )
      .all() as Record<string, unknown>[];
    return rows.map(mapRevertJournal);
  }

  storeArtifact(input: {
    runId: string;
    workspaceId: string;
    kind: string;
    name: string;
    mimeType: string;
    content: string | Buffer;
    pinned?: boolean;
  }): ArtifactRecord {
    const buf = typeof input.content === 'string' ? Buffer.from(input.content, 'utf8') : input.content;
    const currentTotal = this.totalArtifactBytes();
    if (currentTotal + buf.byteLength > this.storageQuotaBytes) {
      throw new StorageQuotaExceededError(currentTotal, this.storageQuotaBytes, buf.byteLength);
    }

    const id = `art_${crypto.randomUUID().replace(/-/g, '').slice(0, 14)}`;
    const sha256 = crypto.createHash('sha256').update(buf).digest('hex');
    const relPath = `${id}.bin`;
    const fullPath = path.join(this.artifactsDir, relPath);
    fs.writeFileSync(fullPath, buf);

    const preview =
      typeof input.content === 'string'
        ? input.content.slice(0, 400)
        : `[binary ${buf.byteLength} bytes]`;
    const ts = nowIso();

    this.db
      .prepare(
        `INSERT INTO artifacts (
          id, run_id, workspace_id, kind, name, mime_type, rel_path,
          byte_size, sha256, preview, pinned, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        id,
        input.runId,
        input.workspaceId,
        input.kind,
        input.name,
        input.mimeType,
        relPath,
        buf.byteLength,
        sha256,
        preview,
        input.pinned ? 1 : 0,
        ts
      );

    return mapArtifact(
      this.db.prepare('SELECT * FROM artifacts WHERE id = ?').get(id) as Record<string, unknown>
    );
  }

  listArtifacts(runId: string): ArtifactRecord[] {
    const rows = this.db
      .prepare('SELECT * FROM artifacts WHERE run_id = ? ORDER BY created_at ASC')
      .all(runId) as Record<string, unknown>[];
    return rows.map(mapArtifact);
  }

  readArtifactRange(
    runId: string,
    artifactId: string,
    offset = 0,
    limit = 32768
  ): { artifact: ArtifactRecord; content: string; offset: number; nextOffset: number | null } | null {
    const row = this.db
      .prepare('SELECT * FROM artifacts WHERE id = ? AND run_id = ?')
      .get(artifactId, runId) as Record<string, unknown> | undefined;
    if (!row) return null;
    const artifact = mapArtifact(row);
    const fullPath = path.join(this.artifactsDir, artifact.relPath);
    if (!fs.existsSync(fullPath)) return null;
    const text = fs.readFileSync(fullPath, 'utf8');
    const safeOffset = Math.max(0, Math.floor(offset));
    const safeLimit = Math.max(1, Math.min(200_000, Math.floor(limit)));
    const slice = text.slice(safeOffset, safeOffset + safeLimit);
    const nextOffset = safeOffset + slice.length < text.length ? safeOffset + slice.length : null;
    return { artifact, content: slice, offset: safeOffset, nextOffset };
  }

  getArtifactForWorkspace(workspaceId: string, artifactId: string): ArtifactRecord | null {
    const row = this.db
      .prepare('SELECT * FROM artifacts WHERE id = ? AND workspace_id = ?')
      .get(artifactId, workspaceId) as Record<string, unknown> | undefined;
    return row ? mapArtifact(row) : null;
  }

  readArtifactFullText(
    workspaceId: string,
    artifactId: string
  ): { artifact: ArtifactRecord; content: string } | null {
    const artifact = this.getArtifactForWorkspace(workspaceId, artifactId);
    if (!artifact) return null;
    const fullPath = path.join(this.artifactsDir, artifact.relPath);
    if (!fs.existsSync(fullPath)) return null;
    return { artifact, content: fs.readFileSync(fullPath, 'utf8') };
  }

  readArtifactRawBuffer(artifactId: string): Buffer | null {
    const row = this.db
      .prepare('SELECT rel_path FROM artifacts WHERE id = ?')
      .get(artifactId) as { rel_path?: string } | undefined;
    if (!row?.rel_path) return null;
    const fullPath = path.join(this.artifactsDir, row.rel_path);
    if (!fs.existsSync(fullPath)) return null;
    return fs.readFileSync(fullPath);
  }

  listWorkspaceArtifacts(workspaceId: string, limit = 100): ArtifactRecord[] {
    const safeLimit = Math.max(1, Math.min(500, Math.floor(limit)));
    const rows = this.db
      .prepare('SELECT * FROM artifacts WHERE workspace_id = ? ORDER BY created_at DESC LIMIT ?')
      .all(workspaceId, safeLimit) as Record<string, unknown>[];
    return rows.map(mapArtifact);
  }

  setArtifactPinned(runId: string, artifactId: string, pinned: boolean): ArtifactRecord | null {
    const res = this.db
      .prepare('UPDATE artifacts SET pinned = ? WHERE id = ? AND run_id = ?')
      .run(pinned ? 1 : 0, artifactId, runId);
    if (Number(res.changes) === 0) return null;
    const row = this.db.prepare('SELECT * FROM artifacts WHERE id = ?').get(artifactId) as
      | Record<string, unknown>
      | undefined;
    return row ? mapArtifact(row) : null;
  }

  deleteArtifact(runId: string, artifactId: string, force = false): { deleted: boolean; reason?: string } {
    const row = this.db
      .prepare('SELECT * FROM artifacts WHERE id = ? AND run_id = ?')
      .get(artifactId, runId) as Record<string, unknown> | undefined;
    if (!row) return { deleted: false, reason: 'Artifact not found' };
    const art = mapArtifact(row);
    if (art.pinned && !force) {
      return { deleted: false, reason: 'Artifact is pinned; unpin it or pass force=1 to delete.' };
    }
    this.db.prepare('DELETE FROM artifacts WHERE id = ? AND run_id = ?').run(artifactId, runId);
    const fullPath = path.join(this.artifactsDir, art.relPath);
    try {
      if (fs.existsSync(fullPath)) fs.unlinkSync(fullPath);
    } catch {
      // ignore unlink error
    }
    return { deleted: true };
  }

  pruneUnpinnedArtifacts(maxAgeMs: number): number {
    const cutoff = new Date(Date.now() - Math.max(0, maxAgeMs)).toISOString();
    const rows = this.db
      .prepare(
        `SELECT a.* FROM artifacts a
         JOIN runs r ON r.id = a.run_id
         WHERE a.pinned = 0
           AND a.created_at < ?
           AND r.status IN ('completed', 'failed', 'cancelled')`
      )
      .all(cutoff) as Record<string, unknown>[];
    let removed = 0;
    for (const row of rows) {
      const art = mapArtifact(row);
      const res = this.deleteArtifact(art.runId, art.id, false);
      if (res.deleted) removed++;
    }
    return removed;
  }

  insertFileSnapshot(input: {
    runId: string;
    attemptId?: string | null;
    turnIndex: number;
    relPath: string;
    absPath: string;
    action: FileSnapshotRecord['action'];
    existedBefore: boolean;
    encoding: 'utf8' | 'utf8-bom';
    sha256Before: string | null;
    sha256After: string | null;
    beforeArtifactId: string | null;
    afterArtifactId: string | null;
  }): FileSnapshotRecord {
    const id = `snap_${crypto.randomUUID().replace(/-/g, '').slice(0, 14)}`;
    const ts = nowIso();
    this.db
      .prepare(
        `INSERT INTO file_snapshots (
          id, run_id, attempt_id, turn_index, rel_path, abs_path, action,
          existed_before, encoding, sha256_before, sha256_after,
          before_artifact_id, after_artifact_id, reverted_at, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)`
      )
      .run(
        id,
        input.runId,
        input.attemptId ?? null,
        input.turnIndex,
        input.relPath,
        input.absPath,
        input.action,
        input.existedBefore ? 1 : 0,
        input.encoding,
        input.sha256Before,
        input.sha256After,
        input.beforeArtifactId,
        input.afterArtifactId,
        ts
      );
    return mapSnapshot(
      this.db.prepare('SELECT * FROM file_snapshots WHERE id = ?').get(id) as Record<string, unknown>
    );
  }

  listFileSnapshots(runId: string): FileSnapshotRecord[] {
    const rows = this.db
      .prepare('SELECT * FROM file_snapshots WHERE run_id = ? ORDER BY turn_index ASC, created_at ASC')
      .all(runId) as Record<string, unknown>[];
    return rows.map(mapSnapshot);
  }

  getFileSnapshot(runId: string, snapshotId: string): FileSnapshotRecord | null {
    const row = this.db
      .prepare('SELECT * FROM file_snapshots WHERE run_id = ? AND id = ?')
      .get(runId, snapshotId) as Record<string, unknown> | undefined;
    return row ? mapSnapshot(row) : null;
  }

  markSnapshotsReverted(snapshotIds: string[]): void {
    if (snapshotIds.length === 0) return;
    const ts = nowIso();
    const stmt = this.db.prepare('UPDATE file_snapshots SET reverted_at = ? WHERE id = ?');
    this.inTransaction(() => {
      for (const id of snapshotIds) stmt.run(ts, id);
    });
  }

  findDuplicateMemory(
    scope: MemoryScope,
    workspaceId: string | null,
    contentHash: string
  ): MemoryRecord | null {
    const row =
      scope === 'personal'
        ? (this.db
            .prepare("SELECT * FROM memories WHERE scope = 'personal' AND content_hash = ? LIMIT 1")
            .get(contentHash) as Record<string, unknown> | undefined)
        : (this.db
            .prepare(
              "SELECT * FROM memories WHERE scope = 'workspace' AND workspace_id = ? AND content_hash = ? LIMIT 1"
            )
            .get(workspaceId, contentHash) as Record<string, unknown> | undefined);
    return row ? mapMemory(row) : null;
  }

  insertMemory(input: {
    workspaceId?: string | null;
    scope: MemoryScope;
    category?: string;
    content: string;
    tags?: string[];
    source?: string;
    expiresAt?: string | null;
  }): MemoryRecord {
    const normContent = input.content.trim();
    if (!normContent) throw new Error('Memory content cannot be empty.');
    const contentHash = crypto
      .createHash('sha256')
      .update(normContent.toLowerCase().replace(/\s+/g, ' '), 'utf8')
      .digest('hex');
    const wsId = input.scope === 'workspace' ? (input.workspaceId ?? null) : null;
    if (input.scope === 'workspace' && !wsId) {
      throw new Error('workspaceId is required for workspace-scoped memory.');
    }
    const dup = this.findDuplicateMemory(input.scope, wsId, contentHash);
    if (dup) return dup;

    const id = `mem_${crypto.randomUUID().replace(/-/g, '').slice(0, 14)}`;
    const ts = nowIso();
    const tags = Array.isArray(input.tags)
      ? [...new Set(input.tags.map((t) => t.trim()).filter(Boolean))].slice(0, 20)
      : [];
    this.db
      .prepare(
        `INSERT INTO memories (
          id, workspace_id, scope, category, content, content_hash,
          tags_json, source, expires_at, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)`
      )
      .run(
        id,
        wsId,
        input.scope,
        (input.category?.trim() || 'note').slice(0, 60),
        normContent.slice(0, 4000),
        contentHash,
        JSON.stringify(tags),
        (input.source?.trim() || 'user').slice(0, 120),
        input.expiresAt ?? null,
        ts,
        ts
      );
    return mapMemory(
      this.db.prepare('SELECT * FROM memories WHERE id = ?').get(id) as Record<string, unknown>
    );
  }

  getMemory(id: string): MemoryRecord | null {
    const row = this.db.prepare('SELECT * FROM memories WHERE id = ?').get(id) as
      | Record<string, unknown>
      | undefined;
    return row ? mapMemory(row) : null;
  }

  listMemories(opts: {
    workspaceId?: string | null;
    scope?: 'all' | MemoryScope;
    query?: string;
    includeExpired?: boolean;
  } = {}): MemoryRecord[] {
    const where: string[] = [];
    const params: Array<string> = [];

    if (opts.scope === 'personal') {
      where.push("scope = 'personal'");
    } else if (opts.scope === 'workspace') {
      where.push("scope = 'workspace'");
      if (opts.workspaceId) {
        where.push('workspace_id = ?');
        params.push(opts.workspaceId);
      }
    } else if (opts.workspaceId) {
      where.push("(scope = 'personal' OR workspace_id = ?)");
      params.push(opts.workspaceId);
    }

    if (!opts.includeExpired) {
      where.push('(expires_at IS NULL OR expires_at > ?)');
      params.push(nowIso());
    }

    const sql = `SELECT * FROM memories${where.length ? ' WHERE ' + where.join(' AND ') : ''} ORDER BY updated_at DESC LIMIT 200`;
    let items = (this.db.prepare(sql).all(...params) as Record<string, unknown>[]).map(mapMemory);
    const q = opts.query?.trim().toLowerCase();
    if (q) {
      items = items.filter(
        (m) =>
          m.content.toLowerCase().includes(q) ||
          m.category.toLowerCase().includes(q) ||
          m.tags.some((t) => t.toLowerCase().includes(q))
      );
    }
    return items;
  }

  recallMemories(opts: {
    workspaceId: string;
    scope?: 'all' | MemoryScope;
    query?: string;
    tags?: string[];
    limit?: number;
  }): MemoryRecord[] {
    const candidates = this.listMemories({
      workspaceId: opts.workspaceId,
      scope: opts.scope ?? 'all',
      includeExpired: false,
    });
    const qTerms = (opts.query ?? '')
      .toLowerCase()
      .split(/\s+/)
      .filter((t) => t.length >= 2);
    const tagSet = new Set((opts.tags ?? []).map((t) => t.toLowerCase().trim()).filter(Boolean));
    const scored = candidates.map((m) => {
      const hay = `${m.content} ${m.category} ${m.tags.join(' ')}`.toLowerCase();
      let score = 0;
      for (const term of qTerms) {
        if (hay.includes(term)) score += 3;
      }
      for (const t of m.tags) {
        if (tagSet.has(t.toLowerCase())) score += 5;
      }
      return { m, score };
    });

    const filtered =
      qTerms.length > 0 || tagSet.size > 0 ? scored.filter((s) => s.score > 0) : scored;
    filtered.sort((a, b) => b.score - a.score || b.m.updatedAt.localeCompare(a.m.updatedAt));
    const limit = Math.max(1, Math.min(50, Math.floor(opts.limit ?? 10)));
    return filtered.slice(0, limit).map((s) => s.m);
  }

  updateMemory(
    id: string,
    patch: {
      content?: string;
      category?: string;
      tags?: string[];
      scope?: MemoryScope;
      workspaceId?: string | null;
      expiresAt?: string | null;
    }
  ): MemoryRecord | null {
    const existing = this.getMemory(id);
    if (!existing) return null;
    const nextContent = patch.content !== undefined ? patch.content.trim() : existing.content;
    if (!nextContent) throw new Error('Memory content cannot be empty.');
    const nextScope = patch.scope ?? existing.scope;
    const nextWsId =
      nextScope === 'personal'
        ? null
        : patch.workspaceId !== undefined
          ? patch.workspaceId
          : existing.workspaceId;
    if (nextScope === 'workspace' && !nextWsId) {
      throw new Error('workspaceId is required for workspace-scoped memory.');
    }
    const nextTags =
      patch.tags !== undefined
        ? [...new Set(patch.tags.map((t) => t.trim()).filter(Boolean))].slice(0, 20)
        : existing.tags;
    const nextHash = crypto
      .createHash('sha256')
      .update(nextContent.toLowerCase().replace(/\s+/g, ' '), 'utf8')
      .digest('hex');
    const ts = nowIso();
    this.db
      .prepare(
        `UPDATE memories
         SET workspace_id = ?, scope = ?, category = ?, content = ?, content_hash = ?,
             tags_json = ?, expires_at = ?, updated_at = ?
         WHERE id = ?`
      )
      .run(
        nextWsId,
        nextScope,
        (patch.category?.trim() || existing.category).slice(0, 60),
        nextContent.slice(0, 4000),
        nextHash,
        JSON.stringify(nextTags),
        patch.expiresAt !== undefined ? patch.expiresAt : existing.expiresAt,
        ts,
        id
      );
    return this.getMemory(id);
  }

  deleteMemory(id: string): boolean {
    const res = this.db.prepare('DELETE FROM memories WHERE id = ?').run(id);
    return Number(res.changes) > 0;
  }

  enqueueSteering(
    runId: string,
    content: string,
    kind: SteeringItemRecord['kind'] = 'next_turn',
    parts?: unknown[] | null
  ): SteeringItemRecord {
    const id = `str_${crypto.randomUUID().replace(/-/g, '').slice(0, 12)}`;
    const ts = nowIso();
    const maxRow = this.db
      .prepare('SELECT COALESCE(MAX(position), 0) AS mp FROM steering_queue WHERE run_id = ? AND consumed = 0')
      .get(runId) as { mp?: number } | undefined;
    const nextPos = Number(maxRow?.mp ?? 0) + 1;
    const safeParts = Array.isArray(parts) && parts.length > 0 ? parts : null;
    this.db
      .prepare(
        'INSERT INTO steering_queue (id, run_id, kind, content, parts_json, position, consumed, created_at, consumed_at) VALUES (?, ?, ?, ?, ?, ?, 0, ?, NULL)'
      )
      .run(id, runId, kind, content.trim(), safeParts ? JSON.stringify(safeParts) : null, nextPos, ts);
    if (safeParts) {
      this.linkRunAttachments(runId, extractAttachmentIds(safeParts));
    }
    return mapSteering(
      this.db.prepare('SELECT * FROM steering_queue WHERE id = ?').get(id) as Record<string, unknown>
    );
  }

  listSteering(runId: string): SteeringItemRecord[] {
    const rows = this.db
      .prepare(
        'SELECT * FROM steering_queue WHERE run_id = ? ORDER BY consumed ASC, position ASC, created_at ASC'
      )
      .all(runId) as Record<string, unknown>[];
    return rows.map(mapSteering);
  }

  updateSteering(
    runId: string,
    steeringId: string,
    patch: { content?: string; kind?: SteeringItemRecord['kind'] }
  ): SteeringItemRecord | null {
    const row = this.db
      .prepare('SELECT * FROM steering_queue WHERE id = ? AND run_id = ? AND consumed = 0')
      .get(steeringId, runId) as Record<string, unknown> | undefined;
    if (!row) return null;
    const cur = mapSteering(row);
    const nextContent = patch.content !== undefined ? patch.content.trim() : cur.content;
    if (!nextContent) throw new Error('Steering content cannot be empty.');
    const nextKind = patch.kind ?? cur.kind;
    this.db
      .prepare('UPDATE steering_queue SET content = ?, kind = ? WHERE id = ? AND run_id = ?')
      .run(nextContent, nextKind, steeringId, runId);
    return mapSteering(
      this.db.prepare('SELECT * FROM steering_queue WHERE id = ?').get(steeringId) as Record<
        string,
        unknown
      >
    );
  }

  deleteSteering(runId: string, steeringId: string): boolean {
    const res = this.db
      .prepare('DELETE FROM steering_queue WHERE id = ? AND run_id = ? AND consumed = 0')
      .run(steeringId, runId);
    return Number(res.changes) > 0;
  }

  reorderSteering(runId: string, orderedIds: string[]): SteeringItemRecord[] {
    this.inTransaction(() => {
      let pos = 1;
      const stmt = this.db.prepare(
        'UPDATE steering_queue SET position = ? WHERE id = ? AND run_id = ? AND consumed = 0'
      );
      for (const id of orderedIds) {
        stmt.run(pos++, id, runId);
      }
    });
    return this.listSteering(runId);
  }

  consumePendingSteering(
    runId: string,
    kinds?: SteeringItemRecord['kind'][],
    limit?: number
  ): SteeringItemRecord[] {
    return this.inTransaction(() => {
      let sql = 'SELECT * FROM steering_queue WHERE run_id = ? AND consumed = 0';
      const params: Array<string | number> = [runId];
      if (kinds && kinds.length > 0) {
        sql += ` AND kind IN (${kinds.map(() => '?').join(',')})`;
        params.push(...kinds);
      }
      sql += ' ORDER BY position ASC, created_at ASC';
      if (limit !== undefined && limit > 0) {
        sql += ' LIMIT ?';
        params.push(Math.floor(limit));
      }

      const rows = this.db.prepare(sql).all(...params) as Record<string, unknown>[];
      if (rows.length === 0) return [];
      const ts = nowIso();
      const upd = this.db.prepare('UPDATE steering_queue SET consumed = 1, consumed_at = ? WHERE id = ?');
      for (const r of rows) upd.run(ts, String(r.id));
      return rows.map((r) => ({ ...mapSteering(r), consumed: true, consumedAt: ts }));
    });
  }

  saveCheckpoint(
    runId: string,
    stepSeq: number,
    label: string,
    snapshot: Record<string, unknown>
  ): CheckpointRecord {
    const id = `chk_${crypto.randomUUID().replace(/-/g, '').slice(0, 12)}`;
    const ts = nowIso();
    this.db
      .prepare(
        'INSERT INTO checkpoints (id, run_id, step_seq, label, snapshot_json, created_at) VALUES (?, ?, ?, ?, ?, ?)'
      )
      .run(id, runId, stepSeq, label, JSON.stringify(snapshot), ts);
    return { id, runId, stepSeq, label, snapshot, createdAt: ts };
  }

  deleteRun(runId: string): boolean {
    const artifacts = this.listArtifacts(runId);
    const linkedAttRows = this.db
      .prepare('SELECT attachment_id FROM run_attachments WHERE run_id = ?')
      .all(runId) as Array<{ attachment_id: string }>;
    const candidateAttIds = linkedAttRows.map((r) => r.attachment_id);
    const changes = this.inTransaction(() => {
      const res = this.db.prepare('DELETE FROM runs WHERE id = ?').run(runId);
      return Number(res.changes);
    });
    if (changes > 0) {
      for (const art of artifacts) {
        const full = path.join(this.artifactsDir, art.relPath);
        try {
          if (fs.existsSync(full)) fs.unlinkSync(full);
        } catch {
          // ignore
        }
      }
      if (candidateAttIds.length > 0) {
        this.cleanupUnreferencedAttachments(candidateAttIds, 0);
      }
      return true;
    }
    return false;
  }
}

export function extractAttachmentIds(value: unknown): string[] {
  const ids = new Set<string>();
  const walk = (node: unknown): void => {
    if (!node || typeof node !== 'object') return;
    if (Array.isArray(node)) {
      for (const item of node) walk(item);
      return;
    }
    const rec = node as Record<string, unknown>;
    if (rec.type === 'agent_attachment' && typeof rec.attachmentId === 'string' && rec.attachmentId) {
      ids.add(rec.attachmentId);
    }
    if (rec.content !== undefined) walk(rec.content);
  };
  walk(value);
  return [...ids];
}
