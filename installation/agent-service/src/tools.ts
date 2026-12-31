import { spawn, execFileSync } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import type { ContentPart, ToolDefinition } from '../../../ui/lib/harness/dist/index.js';
import {
  COMPUTER_INPUT_TOOLS,
  COMPUTER_LAUNCH_TOOLS,
  COMPUTER_READ_ONLY_TOOLS,
  createDefaultToolAutoApprovalPolicy,
  DEFAULT_SENSITIVE_PATH_PATTERNS,
  evaluateToolAutoApproval,
  needsNoLocalProgram,
  LOCAL_ADAPTER_READ_TOOLS,
  matchesSensitivePath,
  normalizeToolAutoApprovalPolicy,
  REMOTE_ADAPTER_READ_TOOLS,
  SKILLS_READ_ONLY_TOOLS,
  STATIC_SAFE_REA_SUBTOOLS,
  TOR_BROWSER_INTERACTIVE_TOOLS,
  type ToolAutoApprovalPolicy,
  type ToolPolicyEvaluation,
} from '../../../ui/apps/chat/src/lib/utils/tool-permission-policy.ts';
import type { AgentDatabase } from './db.ts';
import { buildMinimalSubprocessEnv } from './config.ts';
import { queryArtifactContent, redactSensitiveText, type ArtifactQueryMode } from './artifacts.ts';
import {
  applySelectedHunks,
  computeDiffHunks,
  detectTextEncoding,
  encodeText,
  formatUnifiedDiff,
} from './diff-snapshots.ts';
import type { MatchedSkillHint, WorkspaceSignals } from './guidance.ts';
import { ADAPTER_TOOL_DEFINITIONS, type ProviderManager } from './providers.ts';
import { desktopIntent, desktopToolPicks } from './desktop-intent.ts';
import { shellGuiInputMessage, shellGuiInputReason } from '../../../ui/apps/chat/src/lib/utils/gui-input-guard.ts';
import { isOnDemandTool, onDemandPicks } from '../../../ui/apps/chat/src/lib/utils/on-demand-tools.ts';
import { buildToolIndex, selectAdaptiveTools, type IndexedToolEntry } from './tool-index.ts';
import type {
  ClarificationAnswerEntry,
  ClarificationOption,
  ClarificationQuestion,
  FilePreState,
  McpServerStatus,
  PermissionMode,
  PlanStep,
  PlanStepStatus,
  RunPlan,
  ToolProfileName,
} from './types.ts';

export const BUILTIN_SAFE_READ_TOOLS = new Set([
  'read_file',
  'file_glob_search',
  'grep_search',
  'artifact_list',
  'artifact_inspect',
  'tool_catalog',
  'memory_recall',
]);
export const BUILTIN_FILE_WRITE_TOOLS = new Set(['edit_file', 'write_file']);
export const BUILTIN_META_TOOLS = new Set(['update_plan', 'ask_user_question', 'tool_catalog']);
export const BUILTIN_TOOL_NAMES = new Set([
  'read_file',
  'file_glob_search',
  'grep_search',
  'edit_file',
  'write_file',
  'exec_shell_command',
  'update_plan',
  'ask_user_question',
  'artifact_list',
  'artifact_inspect',
]);
export const MEMORY_TOOL_NAMES = new Set(['memory_recall', 'memory_remember', 'memory_forget']);

const PLAN_MODE_ALWAYS_ALLOWED = new Set([
  'read_file',
  'file_glob_search',
  'grep_search',
  'artifact_list',
  'artifact_inspect',
  'tool_catalog',
  'memory_recall',
  'update_plan',
  'ask_user_question',
  'rea_search',
  'rea_describe',
  'rea_page',
  'brave_search',
  'brave_describe',
  'brave_page',
  'tor_search',
  'tor_describe',
  'tor_page',
  ...SKILLS_READ_ONLY_TOOLS,
  ...COMPUTER_READ_ONLY_TOOLS,
  ...LOCAL_ADAPTER_READ_TOOLS,
  ...REMOTE_ADAPTER_READ_TOOLS,
]);

const VALID_PLAN_STATUSES = new Set<PlanStepStatus>([
  'pending',
  'active',
  'blocked',
  'verified',
  'skipped',
]);

const ARTIFACT_INLINE_THRESHOLD = 16_384;
const SKIP_WALK_DIRS = new Set(['.git', 'node_modules', '.venv', '__pycache__', 'dist', '.svelte-kit']);

export class WorkspaceBoundaryError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'WorkspaceBoundaryError';
  }
}

export class StaleFileError extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'StaleFileError';
  }
}

export function sha256Text(text: string): string {
  return crypto.createHash('sha256').update(text, 'utf8').digest('hex');
}

export function sha256File(absPath: string): string | null {
  if (!fs.existsSync(absPath)) return null;
  const buf = fs.readFileSync(absPath);
  return crypto.createHash('sha256').update(buf).digest('hex');
}

function isInsideRoot(realRoot: string, realCandidate: string): boolean {
  const rootCmp = process.platform === 'win32' ? realRoot.toLowerCase() : realRoot;
  const candCmp = process.platform === 'win32' ? realCandidate.toLowerCase() : realCandidate;
  if (candCmp === rootCmp) return true;
  const prefix = rootCmp.endsWith(path.sep) ? rootCmp : rootCmp + path.sep;
  return candCmp.startsWith(prefix);
}

const WINDOWS_RESERVED_NAME_RX = /^(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?$/i;
const MAX_SHELL_OUTPUT_BYTES = 4 * 1024 * 1024;
const MAX_GREP_FILE_BYTES = 5 * 1024 * 1024;

function lstatOrNull(p: string): fs.Stats | null {
  try {
    return fs.lstatSync(p);
  } catch (err) {
    if ((err as NodeJS.ErrnoException)?.code === 'ENOENT') return null;
    throw err;
  }
}

/**
 * Resolve a tool path strictly inside workspaceRoot, blocking `..`, absolute
 * escapes, junctions, dangling symlinks, ADS, drive-relative paths, and reserved Windows device names.
 */
export function resolveWorkspacePath(
  workspaceRoot: string,
  rawPath: string,
  options: { allowMissingLeaf?: boolean } = {}
): { absPath: string; relPath: string } {
  const trimmed = (rawPath ?? '').trim();
  if (!trimmed) {
    throw new WorkspaceBoundaryError('Path is required.');
  }
  if (trimmed.includes('\0')) {
    throw new WorkspaceBoundaryError('Invalid NUL byte in path.');
  }
  // SEC-017: reject Windows extended device prefixes, drive-relative paths, ADS colons, trailing dots/spaces, reserved device names
  if (process.platform === 'win32') {
    if (/^\\\\[?.]\\/.test(trimmed)) {
      throw new WorkspaceBoundaryError(`Extended device path prefix rejected: ${rawPath}`);
    }
    if (/^[a-zA-Z]:(?![\\/])/.test(trimmed)) {
      throw new WorkspaceBoundaryError(`Drive-relative path rejected: ${rawPath}`);
    }
    const afterDrive = /^[a-zA-Z]:[\\/]/.test(trimmed) ? trimmed.slice(3) : trimmed;
    if (afterDrive.includes(':')) {
      throw new WorkspaceBoundaryError(`NTFS alternate data stream / colon rejected: ${rawPath}`);
    }
    for (const seg of afterDrive.split(/[\\/]+/)) {
      if (!seg || seg === '.' || seg === '..') continue;
      if (/[. ]$/.test(seg)) {
        throw new WorkspaceBoundaryError(`Trailing dot or space in path segment rejected: ${rawPath}`);
      }
      if (WINDOWS_RESERVED_NAME_RX.test(seg)) {
        throw new WorkspaceBoundaryError(`Reserved Windows device name rejected: ${rawPath}`);
      }
    }
  }

  const realRoot = fs.realpathSync(workspaceRoot);
  const candidate = path.isAbsolute(trimmed)
    ? path.resolve(trimmed)
    : path.resolve(realRoot, trimmed);

  if (!isInsideRoot(realRoot, candidate)) {
    throw new WorkspaceBoundaryError(`Path escapes workspace boundary: ${rawPath}`);
  }

  // SEC-005: use lstatSync so dangling symlinks/junctions are caught instead of returning false via existsSync
  const candStat = lstatOrNull(candidate);
  if (candStat) {
    if (candStat.isSymbolicLink()) {
      let realTarget: string;
      try {
        realTarget = fs.realpathSync(candidate);
      } catch {
        throw new WorkspaceBoundaryError(`Dangling symlink/junction rejected: ${rawPath}`);
      }
      if (!isInsideRoot(realRoot, realTarget)) {
        throw new WorkspaceBoundaryError(`Symlink/junction escapes workspace boundary: ${rawPath}`);
      }
      return {
        absPath: realTarget,
        relPath: path.relative(realRoot, realTarget).replace(/\\/g, '/') || '.',
      };
    }
    const realTarget = fs.realpathSync(candidate);
    if (!isInsideRoot(realRoot, realTarget)) {
      throw new WorkspaceBoundaryError(`Resolved path escapes workspace boundary: ${rawPath}`);
    }
    return {
      absPath: realTarget,
      relPath: path.relative(realRoot, realTarget).replace(/\\/g, '/') || '.',
    };
  }

  if (!options.allowMissingLeaf) {
    throw new Error(`File or directory not found: ${rawPath}`);
  }

  let ancestor = path.dirname(candidate);
  while (ancestor && !lstatOrNull(ancestor)) {
    const parent = path.dirname(ancestor);
    if (parent === ancestor) break;
    ancestor = parent;
  }
  const ancStat = ancestor ? lstatOrNull(ancestor) : null;
  if (!ancestor || !ancStat) {
    throw new WorkspaceBoundaryError(`Parent directory does not exist inside workspace: ${rawPath}`);
  }
  if (ancStat.isSymbolicLink()) {
    let realAnc: string;
    try {
      realAnc = fs.realpathSync(ancestor);
    } catch {
      throw new WorkspaceBoundaryError(`Dangling parent symlink/junction rejected: ${rawPath}`);
    }
    if (!isInsideRoot(realRoot, realAnc)) {
      throw new WorkspaceBoundaryError(`Parent symlink escapes workspace boundary: ${rawPath}`);
    }
  }
  const realAncestor = fs.realpathSync(ancestor);
  if (!isInsideRoot(realRoot, realAncestor)) {
    throw new WorkspaceBoundaryError(`Parent directory escapes workspace boundary: ${rawPath}`);
  }

  return {
    absPath: candidate,
    relPath: path.relative(realRoot, candidate).replace(/\\/g, '/'),
  };
}

export function buildUnifiedDiff(relPath: string, beforeText: string, afterText: string): string {
  const hunks = computeDiffHunks(beforeText, afterText, 3);
  return formatUnifiedDiff(relPath, hunks, 8000);
}

export function parseArgsObject(rawArgs: string): Record<string, unknown> {
  if (!rawArgs?.trim()) return {};
  const parsed: unknown = JSON.parse(rawArgs);
  if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
    throw new Error('Tool arguments must be a JSON object.');
  }
  return parsed as Record<string, unknown>;
}

/**
 * What is wrong with a call's arguments, by the tool's own schema, or null. Checked before approval and
 * dispatch, so nobody is asked to approve an empty call and the model learns what to send.
 */
export function argumentProblem(def: ToolDefinition | undefined, rawArgs: string): string | null {
  if (!def) return null;
  const { name, parameters } = def.function;
  const schema = (parameters ?? {}) as {
    properties?: Record<string, { type?: string; description?: string }>;
    required?: string[];
    additionalProperties?: unknown;
  };
  const props = schema.properties ?? {};
  let args: Record<string, unknown>;
  try {
    args = parseArgsObject(rawArgs);
  } catch {
    return `Invalid arguments for ${name}: not a JSON object. Nothing was sent.`;
  }
  const given = Object.keys(args).filter((k) => args[k] !== null && args[k] !== undefined);
  const missing = (schema.required ?? []).filter((k) => !given.includes(k));
  const unknown = schema.additionalProperties === false ? given.filter((k) => !Object.hasOwn(props, k)) : [];
  if (missing.length === 0 && unknown.length === 0) return null;
  const accepts = Object.entries(props).map(
    ([k, p]) =>
      `${k} (${p.type ?? 'any'}${schema.required?.includes(k) ? ', required' : ''})${p.description ? `: ${p.description}` : ''}`
  );
  return [
    `Invalid arguments for ${name}:`,
    missing.length > 0 ? `missing ${missing.join(', ')}.` : '',
    unknown.length > 0 ? `unknown ${unknown.join(', ')}.` : '',
    `The call had ${given.length > 0 ? given.join(', ') : 'no arguments'}. Nothing was sent, and the same call will fail again.`,
    `It takes: ${accepts.join('; ')}`,
  ]
    .filter(Boolean)
    .join(' ');
}

/** Why a shell command is refused whatever the permission mode, or null. Also reads the scripts it names. */
export function shellInputProblem(toolName: string, rawArgs: string, workspaceRoot: string): string | null {
  if (toolName !== 'exec_shell_command') return null;
  let command = '';
  try {
    const args = parseArgsObject(rawArgs);
    command = typeof args.command === 'string' ? args.command : '';
  } catch {
    return null;
  }
  const reason = shellGuiInputReason(command, (file) => {
    try {
      const full = path.resolve(workspaceRoot, file);
      return fs.statSync(full).size <= 512 * 1024 ? fs.readFileSync(full, 'utf8') : null;
    } catch {
      return null;
    }
  });
  return reason && shellGuiInputMessage(reason);
}

/** Desktop tools that act: the ones a run-wide approval for an app or the desktop can cover. */
export function actsOnDesktop(toolName: string): boolean {
  return COMPUTER_INPUT_TOOLS.has(toolName) || COMPUTER_LAUNCH_TOOLS.has(toolName);
}

/** A desktop or Tor Browser tool that changes something, so its success is a reason to try a failed call again. */
export function changesOnDemandState(toolName: string): boolean {
  return actsOnDesktop(toolName) || TOR_BROWSER_INTERACTIVE_TOOLS.has(toolName);
}

export function extractUnwrappedTarget(toolName: string, rawArgs: string): string | null {
  if (!toolName.endsWith('_execute') || toolName.length <= '_execute'.length) {
    return null;
  }
  try {
    const obj = parseArgsObject(rawArgs);
    const sub = typeof obj.name === 'string' ? obj.name.trim() : '';
    if (!sub) return null;
    const prefix = toolName.slice(0, -'_execute'.length);
    return `${prefix}:${sub}`;
  } catch {
    return null;
  }
}

export function buildEffectivePolicy(override: Record<string, unknown> | null): ToolAutoApprovalPolicy {
  if (!override) return createDefaultToolAutoApprovalPolicy();
  return normalizeToolAutoApprovalPolicy({
    ...createDefaultToolAutoApprovalPolicy(),
    ...override,
  });
}

/**
 * Strictly enforce read-only Plan Mode at the service dispatch boundary,
 * including unwrapping nested proxy `*_execute` calls.
 */
export function isToolAllowedInPlanMode(
  toolName: string,
  rawArgs: string,
  workspaceRoot: string,
  policy: ToolAutoApprovalPolicy
): { allowed: boolean; reason?: string } {
  if (PLAN_MODE_ALWAYS_ALLOWED.has(toolName)) {
    return { allowed: true };
  }

  if (toolName === 'exec_shell_command') {
    const readOnlyCheck = evaluateToolAutoApproval({
      toolName,
      rawArgs,
      cwd: workspaceRoot,
      policy: {
        ...policy,
        enabled: true,
        autoAllowReadOnlyShell: true,
        autoAllowWritesInCwd: false,
        allowedShellPrefixes: [],
      },
      shell: { chains: true },
    });
    if (readOnlyCheck.action === 'allow') {
      return { allowed: true };
    }
    return {
      allowed: false,
      reason:
        'Blocked by Plan Mode: only strictly read-only shell commands are allowed until the plan is approved.',
    };
  }

  if (toolName === 'rea_execute') {
    let subTool = '';
    try {
      const parsed = parseArgsObject(rawArgs);
      subTool = typeof parsed.name === 'string' ? parsed.name.trim() : '';
    } catch {
      return {
        allowed: false,
        reason: 'Blocked by Plan Mode: unparseable rea_execute arguments.',
      };
    }
    if (subTool && STATIC_SAFE_REA_SUBTOOLS.has(subTool)) {
      return { allowed: true };
    }
    return {
      allowed: false,
      reason: `Blocked by Plan Mode: REA sub-tool "${subTool || 'unknown'}" may mutate state or execute live targets. Approve the plan first.`,
    };
  }

  if (BUILTIN_FILE_WRITE_TOOLS.has(toolName)) {
    return {
      allowed: false,
      reason: `Blocked by Plan Mode: "${toolName}" cannot modify files before the plan is approved.`,
    };
  }

  return {
    allowed: false,
    reason: `Blocked by Plan Mode: "${toolName}" is not permitted in read-only planning mode.`,
  };
}

export function validatePlanUpdate(rawArgs: string, nextRevision: number): RunPlan {
  const args = parseArgsObject(rawArgs);
  const rawSteps = Array.isArray(args.steps) ? args.steps : [];
  if (rawSteps.length === 0) {
    throw new Error('update_plan requires a non-empty "steps" array.');
  }
  if (rawSteps.length > 30) {
    throw new Error('update_plan supports at most 30 steps.');
  }
  const steps: PlanStep[] = rawSteps.map((item, idx) => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      throw new Error(`Invalid plan step at index ${idx}.`);
    }
    const rec = item as Record<string, unknown>;
    const title = typeof rec.title === 'string' ? rec.title.trim() : '';
    if (!title) {
      throw new Error(`Plan step ${idx + 1} requires a non-empty title.`);
    }
    const rawStatus = typeof rec.status === 'string' ? rec.status.trim().toLowerCase() : 'pending';
    const status: PlanStepStatus = VALID_PLAN_STATUSES.has(rawStatus as PlanStepStatus)
      ? (rawStatus as PlanStepStatus)
      : 'pending';
    const id =
      typeof rec.id === 'string' && rec.id.trim() ? rec.id.trim() : `step_${idx + 1}`;
    const note = typeof rec.note === 'string' && rec.note.trim() ? rec.note.trim() : undefined;
    return { id, title: title.slice(0, 200), status, ...(note ? { note: note.slice(0, 400) } : {}) };
  });

  const summary =
    typeof args.summary === 'string' && args.summary.trim()
      ? args.summary.trim().slice(0, 600)
      : null;

  return {
    revision: nextRevision,
    summary,
    steps,
    updatedAt: new Date().toISOString(),
  };
}

export function validateClarificationQuestions(rawArgs: string): ClarificationQuestion[] {
  const args = parseArgsObject(rawArgs);
  const rawQuestions = Array.isArray(args.questions) ? args.questions : [];
  if (rawQuestions.length === 0) {
    throw new Error('ask_user_question requires a non-empty "questions" array.');
  }
  if (rawQuestions.length > 6) {
    throw new Error('ask_user_question supports at most 6 questions at once.');
  }

  const usedIds = new Set<string>();

  return rawQuestions.map((item, idx) => {
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      throw new Error(`Invalid question at index ${idx}.`);
    }
    const rec = item as Record<string, unknown>;
    const question = typeof rec.question === 'string' ? rec.question.trim() : '';
    if (!question) {
      throw new Error(`Question ${idx + 1} requires non-empty text.`);
    }
    const rawOpts = Array.isArray(rec.options) ? rec.options : [];
    const options: ClarificationOption[] = [];
    // the label is the answer: two alike could not be told apart
    const isNew = (label: string) => !options.some((o) => o.label === label.slice(0, 200));
    for (const opt of rawOpts) {
      if (typeof opt === 'string' && opt.trim()) {
        if (isNew(opt.trim())) options.push({ label: opt.trim().slice(0, 200) });
      } else if (opt && typeof opt === 'object' && !Array.isArray(opt)) {
        const oRec = opt as Record<string, unknown>;
        const label = typeof oRec.label === 'string' ? oRec.label.trim() : '';
        if (!label || !isNew(label)) continue;
        options.push({
          label: label.slice(0, 200),
          ...(typeof oRec.description === 'string' && oRec.description.trim()
            ? { description: oRec.description.trim().slice(0, 300) }
            : {}),
          ...(oRec.recommended === true ? { recommended: true } : {}),
        });
      }
    }
    const givenId = typeof rec.id === 'string' ? rec.id.trim() : '';
    const id = givenId && !usedIds.has(givenId) ? givenId : `q_${idx + 1}`;
    usedIds.add(id);
    const dependsOnNote =
      typeof rec.depends_on_note === 'string' && rec.depends_on_note.trim()
        ? rec.depends_on_note.trim().slice(0, 300)
        : undefined;

    return {
      id,
      question: question.slice(0, 600),
      options,
      multiSelect: Boolean(rec.multi_select),
      allowFreeText: rec.allow_free_text !== false,
      allowSkip: rec.allow_skip !== false,
      ...(dependsOnNote ? { dependsOnNote } : {}),
    };
  });
}

/** The answer as the model reads it: each question's own text beside it, as the model need not have given ids. */
export function clarificationResult(questions: ClarificationQuestion[], answer: unknown): string {
  const given = (answer as { answers?: unknown } | null | undefined)?.answers;
  if (!Array.isArray(given) || questions.length === 0) return JSON.stringify(answer ?? { skipped: true });
  return JSON.stringify({
    answers: questions.map((q) => {
      const { questionId: _id, ...rest } = given.find((a) => a?.questionId === q.id) ?? { skipped: true };
      return { question: q.question, ...rest };
    }),
  });
}

export function validateClarificationAnswer(
  questions: ClarificationQuestion[],
  answerPayload: unknown
): ClarificationAnswerEntry[] {
  if (!answerPayload || typeof answerPayload !== 'object' || Array.isArray(answerPayload)) {
    throw new Error('Clarification answer must be an object with an "answers" array.');
  }
  const obj = answerPayload as Record<string, unknown>;
  const rawAnswers = Array.isArray(obj.answers) ? obj.answers : [];
  const byId = new Map<string, Record<string, unknown>>();
  for (const item of rawAnswers) {
    if (item && typeof item === 'object' && !Array.isArray(item)) {
      const rec = item as Record<string, unknown>;
      if (typeof rec.questionId === 'string') byId.set(rec.questionId, rec);
    }
  }

  const normalized: ClarificationAnswerEntry[] = [];
  for (const q of questions) {
    const rec = byId.get(q.id);
    if (!rec) {
      if (q.allowSkip) {
        normalized.push({ questionId: q.id, skipped: true });
        continue;
      }
      throw new Error(`Missing answer for required question "${q.id}".`);
    }
    if (rec.skipped === true) {
      if (!q.allowSkip) {
        throw new Error(`Question "${q.id}" cannot be skipped.`);
      }
      normalized.push({ questionId: q.id, skipped: true });
      continue;
    }

    const selected = Array.isArray(rec.selected)
      ? rec.selected.filter((s): s is string => typeof s === 'string' && s.trim().length > 0)
      : [];
    const freeText = typeof rec.freeText === 'string' ? rec.freeText.trim() : '';

    if (selected.length === 0 && !freeText) {
      if (q.allowSkip) {
        normalized.push({ questionId: q.id, skipped: true });
        continue;
      }
      throw new Error(`Question "${q.id}" requires a selection or text answer.`);
    }
    if (!q.multiSelect && selected.length > 1) {
      throw new Error(`Question "${q.id}" allows only a single selected option.`);
    }
    if (freeText && !q.allowFreeText) {
      throw new Error(`Question "${q.id}" does not allow free-text input.`);
    }

    normalized.push({
      questionId: q.id,
      ...(selected.length > 0 ? { selected } : {}),
      ...(freeText ? { freeText } : {}),
    });
  }
  return normalized;
}

function staysInWorkspace(workspaceRoot: string, file: string): boolean {
  try {
    const { absPath } = resolveWorkspacePath(workspaceRoot, file, { allowMissingLeaf: true });
    // what is copied into a folder goes through a link of the same name there
    if (fs.statSync(absPath, { throwIfNoEntry: false })?.isDirectory()) {
      for (const entry of fs.readdirSync(absPath, { withFileTypes: true })) {
        if (entry.isSymbolicLink()) resolveWorkspacePath(workspaceRoot, path.join(absPath, entry.name), { allowMissingLeaf: true });
      }
    }
    return true;
  } catch {
    return false;
  }
}

export function authorizeToolCall(params: {
  toolName: string;
  rawArgs: string;
  workspaceRoot: string;
  policy: ToolAutoApprovalPolicy;
  preState: FilePreState | null;
  permissionMode?: PermissionMode;
  alwaysAllowedTools?: string[];
  mcpServer?: string;
  /** Beginnings of shell commands the user allowed for this run. */
  runShellPrefixes?: readonly string[];
}): ToolPolicyEvaluation {
  const {
    toolName,
    rawArgs,
    workspaceRoot,
    policy,
    preState,
    permissionMode = 'auto',
    alwaysAllowedTools = [],
    mcpServer,
    runShellPrefixes = [],
  } = params;

  if (permissionMode === 'bypass') {
    return { action: 'allow', reason: 'Bypass mode' };
  }

  const evaluation = evaluateToolAutoApproval({
    toolName,
    rawArgs,
    cwd: workspaceRoot,
    policy,
    shell: { chains: true, runPrefixes: runShellPrefixes },
  });

  // a link in the folder can lead a file that seems to be in it somewhere else
  if (evaluation.writes?.some((file) => !staysInWorkspace(workspaceRoot, file))) {
    return { action: 'ask', detail: evaluation.detail, reason: 'Writes through a link out of the working directory' };
  }

  if (permissionMode === 'ask') {
    return {
      action: 'ask',
      detail: preState ? preState.diffPreview : evaluation.detail,
      ...(evaluation.flaggedReason ? { flaggedReason: evaluation.flaggedReason } : {}),
      reason: 'Always ask mode',
    };
  }

  if (alwaysAllowedTools.length > 0 && evaluation.action === 'ask' && !evaluation.flaggedReason) {
    const allowedSet = new Set(alwaysAllowedTools);
    const serverCandidates = [
      mcpServer,
      toolName.includes('_') ? toolName.slice(0, toolName.indexOf('_')) : '',
    ].filter(Boolean) as string[];
    const matchesAllowed =
      allowedSet.has(toolName) ||
      allowedSet.has(`server:${toolName}`) ||
      allowedSet.has(`mcp:${toolName}`) ||
      serverCandidates.some(
        (s) =>
          allowedSet.has(`mcp-${s}:${toolName}`) ||
          allowedSet.has(`mcp-llama-server:${s}:${toolName}`)
      );
    if (matchesAllowed) {
      return { action: 'allow', reason: 'Tool always allowed' };
    }
  }

  if (preState && evaluation.action === 'ask') {
    return {
      ...evaluation,
      detail: preState.diffPreview,
    };
  }
  return evaluation;
}

export function prepareFilePreState(
  toolName: string,
  rawArgs: string,
  workspaceRoot: string
): FilePreState | null {
  if (!BUILTIN_FILE_WRITE_TOOLS.has(toolName)) return null;

  const args = parseArgsObject(rawArgs);
  const rawPath = typeof args.path === 'string' ? args.path : '';

  if (toolName === 'edit_file') {
    const target = typeof args.target === 'string' ? args.target : '';
    const replacement = typeof args.replacement === 'string' ? args.replacement : '';
    if (!target) throw new Error('edit_file requires non-empty "target" string.');

    const { absPath, relPath } = resolveWorkspacePath(workspaceRoot, rawPath, {
      allowMissingLeaf: false,
    });
    const rawBuf = fs.readFileSync(absPath);
    const { encoding, text: beforeText } = detectTextEncoding(rawBuf);
    if (!beforeText.includes(target)) {
      throw new Error(`edit_file target not found in ${relPath}.`);
    }
    const afterText = beforeText.split(target).join(replacement);
    const hunks = computeDiffHunks(beforeText, afterText, 3);
    return {
      kind: 'file_edit',
      path: absPath,
      relPath,
      existed: true,
      encoding,
      sha256Before: crypto.createHash('sha256').update(rawBuf).digest('hex'),
      expectedPostSha256: crypto.createHash('sha256').update(encodeText(afterText, encoding)).digest('hex'),
      diffPreview: formatUnifiedDiff(relPath, hunks, 8000),
      hunks,
    };
  }

  const content = typeof args.content === 'string' ? args.content : '';
  const overwrite = args.overwrite !== false;
  const { absPath, relPath } = resolveWorkspacePath(workspaceRoot, rawPath, {
    allowMissingLeaf: true,
  });
  const existed = fs.existsSync(absPath);
  if (existed && !overwrite) {
    throw new Error(`File already exists and overwrite is false: ${relPath}`);
  }
  const rawBuf = existed ? fs.readFileSync(absPath) : null;
  const detected = rawBuf ? detectTextEncoding(rawBuf) : { encoding: 'utf8' as const, text: '' };
  const hunks = computeDiffHunks(detected.text, content, 3);
  return {
    kind: 'file_write',
    path: absPath,
    relPath,
    existed,
    encoding: detected.encoding,
    sha256Before: rawBuf ? crypto.createHash('sha256').update(rawBuf).digest('hex') : null,
    expectedPostSha256: crypto.createHash('sha256').update(encodeText(content, detected.encoding)).digest('hex'),
    diffPreview: formatUnifiedDiff(relPath, hunks, 8000),
    hunks,
  };
}

function globToRegex(pattern: string): RegExp {
  const norm = pattern.replace(/\\/g, '/').trim() || '**/*';
  let regexStr = '^';
  for (let i = 0; i < norm.length; i++) {
    const ch = norm[i];
    if (ch === '*' && norm[i + 1] === '*') {
      regexStr += '.*';
      i++;
      if (norm[i + 1] === '/') i++;
    } else if (ch === '*') {
      regexStr += '[^/]*';
    } else if (ch === '?') {
      regexStr += '[^/]';
    } else if (/[.+^${}()|[\]\\]/.test(ch)) {
      regexStr += '\\' + ch;
    } else {
      regexStr += ch;
    }
  }
  regexStr += '$';
  return new RegExp(regexStr, 'i');
}

const MAX_GLOB_FILES = 2000;
const MAX_GREP_FILES = 1000;

/** The files below a folder up to a limit, and what to tell the model when there are more. */
function listWorkspaceFiles(dir: string, root: string, limit: number): { files: string[]; note: string | null } {
  const files: string[] = [];
  walkWorkspaceFiles(dir, root, files, limit + 1);
  if (files.length <= limit) return { files, note: null };
  return {
    files: files.slice(0, limit),
    note: `Incomplete: only the first ${limit} files were looked at, up to ${files[limit - 1]}. Give "path" a subfolder to search the rest.`,
  };
}

function walkWorkspaceFiles(dir: string, root: string, out: string[], limit: number): void {
  if (out.length >= limit) return;
  let entries: fs.Dirent[];
  try {
    entries = fs.readdirSync(dir, { withFileTypes: true });
  } catch {
    return;
  }
  entries.sort((a, b) => a.name.localeCompare(b.name));
  for (const entry of entries) {
    if (out.length >= limit) break;
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      if (SKIP_WALK_DIRS.has(entry.name)) continue;
      walkWorkspaceFiles(full, root, out, limit);
    } else if (entry.isFile()) {
      out.push(path.relative(root, full).replace(/\\/g, '/'));
    }
  }
}

export interface ToolExecContext {
  runId: string;
  workspaceId: string;
  workspaceRoot: string;
  conversationId?: string | null;
  proxyArtifactsDir?: string;
  db: AgentDatabase;
  llamaUrl: string;
  enableMcpTools: boolean;
  providers?: ProviderManager;
  preState: FilePreState | null;
  turnIndex?: number;
  attemptId?: string;
  /** App keys a desktop call is limited to when a run-wide approval lets it through. The server enforces them. */
  desktopScope?: string[];
  acceptedHunks?: number[];
  /** Arguments the service adds to a desktop call. The model neither sees nor sets them. */
  desktopExtras?: Record<string, unknown>;
  signal?: AbortSignal;
}

export interface ServiceToolOutcome {
  content: string;
  parts?: ContentPart[];
  isError: boolean;
  artifactId: string | null;
  summary: string;
  snapshotId?: string | null;
  /** The call was sent and no answer came back: what it was to do may have happened, or not. */
  outcomeUnknown?: boolean;
  /** No answer came back, and asking again can do no harm. */
  safeToRetry?: boolean;
  /** Milliseconds by stage, as measured here and by the tool's own server. Numbers only. */
  timing?: Record<string, number>;
}

const DESKTOP_TOOL_TIMEOUT_MS = 75_000;

/**
 * How long a desktop call may take before the service stops waiting. Every such call is bounded on its
 * own side too, at 45 seconds for the longest, slow typing included. Other tools have no limit: an analysis may run for hours.
 */
export function toolTimeoutMs(toolName: string): number | null {
  if (!toolName.startsWith('computer_')) return null;
  const configured = Number(process.env.AGENT_DESKTOP_TOOL_TIMEOUT_MS);
  return Number.isFinite(configured) && configured >= 1_000 ? configured : DESKTOP_TOOL_TIMEOUT_MS;
}

/** Desktop calls that change nothing, so asking again can do no harm. */
export function isDesktopRead(toolName: string): boolean {
  return toolName.startsWith('computer_') && COMPUTER_READ_ONLY_TOOLS.has(toolName);
}

/** Desktop reads that show what is on the screen now. */
const DESKTOP_LOOKS: ReadonlySet<string> = new Set([
  'computer_screenshot',
  'computer_find_elements',
  'computer_inspect_element',
  'computer_ui_tree',
  'computer_list_windows',
]);

export function looksAtDesktop(toolName: string): boolean {
  return DESKTOP_LOOKS.has(toolName);
}

/** The connection to the tool's server failed, as opposed to the tool answering with an error. */
const MCP_NO_ANSWER_RX = /^(?:MCP error[^:]*:\s*)?(?:request timed out|transport closed|cancelled)\.?$/i;

function mcpErrorText(error: unknown): string | null {
  if (typeof error === 'string') return error;
  if (error && typeof error === 'object') {
    const { message } = error as { message?: unknown };
    return typeof message === 'string' ? message : JSON.stringify(error);
  }
  return null;
}

const OUTCOME_UNKNOWN = 'Outcome unknown (';

/** The desktop action that got no answer and was not followed by a look, also after a pause or a restart. */
export function unconfirmedDesktopAction(
  attempts: ReadonlyArray<{ toolName: string; isError: boolean; finishedAt: string | null; resultSummary: string | null }>
): string | null {
  let action: string | null = null;
  for (const a of attempts) {
    if (actsOnDesktop(a.toolName) && a.resultSummary?.startsWith(OUTCOME_UNKNOWN)) action = a.toolName;
    else if (a.finishedAt && !a.isError && looksAtDesktop(a.toolName)) action = null;
  }
  return action;
}

/** A call that got no answer. Whether it acted is unknown unless it cannot act or was never sent. */
function mcpNoAnswer(
  toolName: string,
  reason: string,
  opts: { neverSent?: boolean; timing?: Record<string, number> } = {}
): ServiceToolOutcome {
  const safeReason = redactSensitiveText(reason).text;
  if (opts.neverSent || isDesktopRead(toolName)) {
    return {
      content: `MCP tool "${toolName}" unavailable: ${safeReason}`,
      isError: true,
      artifactId: null,
      summary: `MCP unavailable (${toolName})`,
      safeToRetry: isDesktopRead(toolName),
      timing: opts.timing,
    };
  }
  return {
    content: JSON.stringify({
      error: 'outcome_unknown',
      message: `No answer came back from "${toolName}" (${safeReason}). It may have done its work, or part of it.`,
      next: toolName.startsWith('computer_')
        ? 'Do not send it again yet. Look at the window first (computer_find_elements or computer_screenshot) and continue from what you see.'
        : 'Do not send it again yet. Read the current state first and continue from what you find.',
    }),
    isError: true,
    artifactId: null,
    summary: `${OUTCOME_UNKNOWN}${toolName}): no answer`,
    outcomeUnknown: true,
    timing: opts.timing,
  };
}

/** Takes the server's own stage timings out of a desktop result, so the model does not read them. */
function takeServerTiming(text: string): { text: string; timing: Record<string, number> } {
  const end = text.indexOf('\n');
  const head = end < 0 ? text : text.slice(0, end);
  if (!head.startsWith('{') || !head.includes('"_timing"')) return { text, timing: {} };
  try {
    const { _timing, ...rest } = JSON.parse(head) as Record<string, unknown>;
    const timing: Record<string, number> = {};
    for (const [key, value] of Object.entries((_timing ?? {}) as Record<string, unknown>)) {
      if (/^[a-z_]{1,40}$/.test(key) && typeof value === 'number' && Number.isFinite(value)) timing[key] = value;
    }
    return { text: JSON.stringify(rest) + (end < 0 ? '' : text.slice(end)), timing };
  } catch {
    return { text, timing: {} };
  }
}

function finalizeToolOutput(
  ctx: ToolExecContext,
  name: string,
  text: string
): { content: string; artifactId: string | null; redactedCount: number } {
  const { text: redactedText, redactedCount } = redactSensitiveText(text);
  if (Buffer.byteLength(redactedText, 'utf8') <= ARTIFACT_INLINE_THRESHOLD) {
    return { content: redactedText, artifactId: null, redactedCount };
  }
  const artifact = ctx.db.storeArtifact({
    runId: ctx.runId,
    workspaceId: ctx.workspaceId,
    kind: 'tool_output',
    name,
    mimeType: 'text/plain',
    content: redactedText,
  });
  const lineCount = redactedText.replace(/\r\n/g, '\n').split('\n').length;
  const preview = redactedText.slice(0, 4000);
  const redactionNote = redactedCount > 0 ? ` (${redactedCount} secret pattern(s) redacted)` : '';
  return {
    content: `${preview}\n\n[Output truncated: ${artifact.byteSize} bytes / ${lineCount} lines stored in artifact ${artifact.id}${redactionNote}. Use artifact_inspect(artifact_id="${artifact.id}", mode="range"|"search"|"regex"|"json_path"|"symbol", ...) to inspect without re-running tools.]`,
    artifactId: artifact.id,
    redactedCount,
  };
}

function ingestProxyArtifactIfPresent(
  ctx: ToolExecContext,
  toolName: string,
  rawText: string
): { content: string; artifactId: string } | null {
  const match = /proxy_artifact_id=(pxart_[a-zA-Z0-9_-]+)/.exec(rawText);
  if (!match || !ctx.proxyArtifactsDir) return null;
  const proxyId = match[1];
  if (!/^pxart_[a-zA-Z0-9_-]+$/.test(proxyId)) return null;
  const candidate = path.join(ctx.proxyArtifactsDir, `${proxyId}.txt`);
  if (!fs.existsSync(candidate)) return null;
  const fullRaw = fs.readFileSync(candidate, 'utf8');
  const { text: redactedFull, redactedCount } = redactSensitiveText(fullRaw);
  const artifact = ctx.db.storeArtifact({
    runId: ctx.runId,
    workspaceId: ctx.workspaceId,
    kind: 'mcp_output',
    name: `mcp_${toolName}_${proxyId}.txt`,
    mimeType: 'text/plain',
    content: redactedFull,
  });
  const lineCount = redactedFull.replace(/\r\n/g, '\n').split('\n').length;
  const preview = redactedFull.slice(0, 4000);
  const redactionNote = redactedCount > 0 ? ` (${redactedCount} secret pattern(s) redacted)` : '';
  return {
    content: `${preview}\n\n[Complete upstream MCP output (${artifact.byteSize} bytes, ${lineCount} lines) durably stored in artifact ${artifact.id}${redactionNote}. Use artifact_inspect(artifact_id="${artifact.id}", mode="range"|"search"|"regex"|"json_path"|"symbol", ...) — survives restart and proxy cursor expiration.]`,
    artifactId: artifact.id,
  };
}

function extractMcpImageParts(
  ctx: ToolExecContext,
  toolName: string,
  rawText: string
): { text: string; parts: ContentPart[] } {
  const lines = rawText.replace(/\r\n/g, '\n').split('\n');
  const keptLines: string[] = [];
  const parts: ContentPart[] = [];
  let imgIdx = 0;

  for (const line of lines) {
    const trimmed = line.trim();
    const m = /^data:(image\/(?:png|jpeg|jpg|webp|gif));base64,([A-Za-z0-9+/=]+)$/i.exec(trimmed);
    if (!m) {
      keptLines.push(line);
      continue;
    }
    imgIdx++;
    const mime = m[1].toLowerCase() === 'image/jpg' ? 'image/jpeg' : m[1].toLowerCase();
    try {
      const buf = Buffer.from(m[2], 'base64');
      const att = ctx.db.storeAttachment({
        workspaceId: ctx.workspaceId,
        name: `${toolName}_${imgIdx}.${mime.split('/')[1] || 'png'}`,
        mimeType: mime,
        buffer: buf,
      });
      keptLines.push(`[Image attachment stored: ${att.id} (${att.byteSize} bytes, ${mime})]`);
      // Store compact durable reference (survives restart & ref-counted via run_attachments);
      // runner.hydrateMessages converts it back to base64 image_url right before LLM calls.
      parts.push({ type: 'agent_attachment', attachmentId: att.id } as unknown as ContentPart);
    } catch {
      keptLines.push('[Image attachment omitted: failed to persist]');
    }
  }

  return { text: keptLines.join('\n'), parts };
}

export function recomputePartialPreState(
  preState: FilePreState,
  rawArgs: string,
  toolName: string,
  acceptedHunks: number[]
): FilePreState {
  if (!BUILTIN_FILE_WRITE_TOOLS.has(toolName)) return preState;
  const args = parseArgsObject(rawArgs);
  const exists = fs.existsSync(preState.path);
  const rawBuf = exists ? fs.readFileSync(preState.path) : null;
  const detected = rawBuf
    ? detectTextEncoding(rawBuf)
    : { encoding: preState.encoding ?? ('utf8' as const), text: '' };

  let fullAfterText: string;
  if (toolName === 'edit_file') {
    const target = typeof args.target === 'string' ? args.target : '';
    const replacement = typeof args.replacement === 'string' ? args.replacement : '';
    fullAfterText = detected.text.split(target).join(replacement);
  } else {
    fullAfterText = typeof args.content === 'string' ? args.content : '';
  }

  const hunks = computeDiffHunks(detected.text, fullAfterText, 3);
  if (acceptedHunks.length === 0) {
    return {
      ...preState,
      encoding: detected.encoding,
      expectedPostSha256: rawBuf
        ? crypto.createHash('sha256').update(rawBuf).digest('hex')
        : preState.expectedPostSha256,
      acceptedHunks: [],
    };
  }
  const applied =
    acceptedHunks.length < hunks.length
      ? applySelectedHunks(detected.text, fullAfterText, acceptedHunks)
      : { text: fullAfterText, appliedHunks: hunks.map((h) => h.index), rejectedHunks: [] };
  const expectedBuf = encodeText(applied.text, detected.encoding);
  const expectedPostSha256 = crypto.createHash('sha256').update(expectedBuf).digest('hex');
  return {
    ...preState,
    encoding: detected.encoding,
    expectedPostSha256,
    acceptedHunks: applied.appliedHunks,
  };
}

function recordFileSnapshot(
  ctx: ToolExecContext,
  params: {
    relPath: string;
    absPath: string;
    action: 'create' | 'modify' | 'delete';
    existedBefore: boolean;
    encoding: 'utf8' | 'utf8-bom';
    beforeBuf: Buffer | null;
    afterBuf: Buffer;
  }
): string | null {
  try {
    const beforeArt =
      params.existedBefore && params.beforeBuf
        ? ctx.db.storeArtifact({
            runId: ctx.runId,
            workspaceId: ctx.workspaceId,
            kind: 'file_snapshot_before',
            name: `${path.basename(params.relPath)}.before`,
            mimeType: 'application/octet-stream',
            content: params.beforeBuf,
            pinned: true,
          })
        : null;
    const afterArt = ctx.db.storeArtifact({
      runId: ctx.runId,
      workspaceId: ctx.workspaceId,
      kind: 'file_snapshot_after',
      name: `${path.basename(params.relPath)}.after`,
      mimeType: 'application/octet-stream',
      content: params.afterBuf,
      pinned: true,
    });
    const shaBefore = params.beforeBuf
      ? crypto.createHash('sha256').update(params.beforeBuf).digest('hex')
      : null;
    const shaAfter = crypto.createHash('sha256').update(params.afterBuf).digest('hex');
    const snap = ctx.db.insertFileSnapshot({
      runId: ctx.runId,
      attemptId: ctx.attemptId ?? null,
      turnIndex: ctx.turnIndex ?? 0,
      relPath: params.relPath,
      absPath: params.absPath,
      action: params.action,
      existedBefore: params.existedBefore,
      encoding: params.encoding,
      sha256Before: shaBefore,
      sha256After: shaAfter,
      beforeArtifactId: beforeArt?.id ?? null,
      afterArtifactId: afterArt.id,
    });
    return snap.id;
  } catch {
    return null;
  }
}

function killProcessTree(pid: number): void {
  if (!pid || pid <= 0) return;
  if (process.platform === 'win32') {
    try {
      execFileSync('taskkill.exe', ['/PID', String(pid), '/T', '/F'], {
        stdio: 'ignore',
        timeout: 3000,
      });
    } catch {
      // ignore if already exited
    }
  } else {
    try {
      process.kill(-pid, 'SIGTERM');
    } catch {
      // ignore
    }
  }
}

export async function executeServiceTool(
  toolName: string,
  rawArgs: string,
  ctx: ToolExecContext
): Promise<ServiceToolOutcome> {
  const args = parseArgsObject(rawArgs);

  if (toolName === 'read_file') {
    const rawPath = typeof args.path === 'string' ? args.path : '';
    const { absPath, relPath } = resolveWorkspacePath(ctx.workspaceRoot, rawPath);
    const fullText = fs.readFileSync(absPath, 'utf8');
    const lines = fullText.replace(/\r\n/g, '\n').split('\n');
    const startLine = Math.max(1, Number(args.start_line ?? 1));
    const endLine = Math.min(lines.length, Number(args.end_line ?? lines.length));
    const numbered = lines
      .slice(startLine - 1, endLine)
      .map((line, idx) => `${startLine + idx}: ${line}`)
      .join('\n');
    const header = `File: ${relPath} (lines ${startLine}-${endLine} of ${lines.length})\n`;
    const stored = finalizeToolOutput(ctx, `read_${path.basename(relPath)}.txt`, header + numbered);
    return {
      content: stored.content,
      isError: false,
      artifactId: stored.artifactId,
      summary: `Read ${relPath} (${endLine - startLine + 1} lines)`,
    };
  }

  if (toolName === 'file_glob_search') {
    const pattern = typeof args.pattern === 'string' ? args.pattern : '**/*';
    const baseSub = typeof args.path === 'string' && args.path.trim() ? args.path : '.';
    const limit = Math.max(1, Math.min(500, Number(args.limit ?? 100)));
    const { absPath } = resolveWorkspacePath(ctx.workspaceRoot, baseSub);
    const { files, note } = listWorkspaceFiles(absPath, ctx.workspaceRoot, MAX_GLOB_FILES);
    const rx = globToRegex(pattern);
    const matches = files.filter((f) => rx.test(f)).slice(0, limit);
    return {
      content: JSON.stringify({ total: matches.length, files: matches, ...(note ? { note } : {}) }, null, 2),
      isError: false,
      artifactId: null,
      summary: `Glob ${pattern}: ${matches.length} files`,
    };
  }

  if (toolName === 'grep_search') {
    const query =
      typeof args.pattern === 'string'
        ? args.pattern
        : typeof args.query === 'string'
          ? args.query
          : '';
    if (!query) throw new Error('grep_search requires "pattern" or "query".');
    const baseSub = typeof args.path === 'string' && args.path.trim() ? args.path : '.';
    const limit = Math.max(1, Math.min(200, Number(args.limit ?? 50)));
    const { absPath } = resolveWorkspacePath(ctx.workspaceRoot, baseSub);
    const { files, note } = fs.statSync(absPath).isFile()
      ? { files: [path.relative(ctx.workspaceRoot, absPath).replace(/\\/g, '/')], note: null }
      : listWorkspaceFiles(absPath, ctx.workspaceRoot, MAX_GREP_FILES);
    const lowerQuery = query.toLowerCase();
    const hits: string[] = [];
    for (const rel of files) {
      if (hits.length >= limit) break;
      // SEC-021: skip sensitive paths inside grep_search and enforce regular file + size cap
      if (matchesSensitivePath(rel, ctx.workspaceRoot, DEFAULT_SENSITIVE_PATH_PATTERNS)) continue;
      const full = path.join(ctx.workspaceRoot, rel);
      let buf: Buffer;
      try {
        const st = fs.statSync(full);
        if (!st.isFile() || st.size > MAX_GREP_FILE_BYTES) continue;
        buf = fs.readFileSync(full);
      } catch {
        continue;
      }
      if (buf.subarray(0, 1024).includes(0)) continue;
      const lines = buf.toString('utf8').replace(/\r\n/g, '\n').split('\n');
      for (let i = 0; i < lines.length && hits.length < limit; i++) {
        if (lines[i].toLowerCase().includes(lowerQuery)) {
          hits.push(`${rel}:${i + 1}: ${lines[i].slice(0, 200)}`);
        }
      }
    }
    const found = hits.length > 0 ? hits.join('\n') : 'No matches found.';
    // with the limit of matches reached there is more to find anyway
    const text = note && hits.length < limit ? `${note}\n${found}` : found;
    const stored = finalizeToolOutput(ctx, 'grep_search.txt', text);
    return {
      content: stored.content,
      isError: false,
      artifactId: stored.artifactId,
      summary: `Grep "${query}": ${hits.length} matches`,
    };
  }

  if (toolName === 'artifact_list') {
    const scope = args.scope === 'workspace' ? 'workspace' : 'run';
    const limit = Math.max(1, Math.min(200, Number(args.limit ?? 50)));
    const items =
      scope === 'workspace'
        ? ctx.db.listWorkspaceArtifacts(ctx.workspaceId, limit)
        : ctx.db.listArtifacts(ctx.runId).slice(0, limit);
    return {
      content: JSON.stringify(
        items.map((a) => ({
          id: a.id,
          runId: a.runId,
          kind: a.kind,
          name: a.name,
          byteSize: a.byteSize,
          pinned: a.pinned,
          createdAt: a.createdAt,
        })),
        null,
        2
      ),
      isError: false,
      artifactId: null,
      summary: `Listed ${items.length} artifacts (${scope})`,
    };
  }

  if (toolName === 'artifact_inspect') {
    const artifactId = typeof args.artifact_id === 'string' ? args.artifact_id.trim() : '';
    if (!artifactId) {
      throw new Error('artifact_inspect requires "artifact_id".');
    }
    const modeRaw = typeof args.mode === 'string' ? args.mode.trim() : 'range';
    const validModes = new Set<ArtifactQueryMode>(['range', 'search', 'regex', 'json_path', 'symbol']);
    if (!validModes.has(modeRaw as ArtifactQueryMode)) {
      throw new Error(`Invalid artifact_inspect mode: "${modeRaw}".`);
    }
    const loaded = ctx.db.readArtifactFullText(ctx.workspaceId, artifactId);
    if (!loaded) {
      return {
        content: `Artifact "${artifactId}" not found in current workspace.`,
        isError: true,
        artifactId: null,
        summary: `Artifact missing (${artifactId})`,
      };
    }
    const result = await queryArtifactContent(loaded.content, {
      mode: modeRaw as ArtifactQueryMode,
      startLine: typeof args.start_line === 'number' ? args.start_line : undefined,
      endLine: typeof args.end_line === 'number' ? args.end_line : undefined,
      offset: typeof args.offset === 'number' ? args.offset : undefined,
      limit: typeof args.limit === 'number' ? args.limit : undefined,
      query: typeof args.query === 'string' ? args.query : undefined,
      pattern: typeof args.pattern === 'string' ? args.pattern : undefined,
      jsonPath: typeof args.json_path === 'string' ? args.json_path : undefined,
      symbol: typeof args.symbol === 'string' ? args.symbol : undefined,
      caseSensitive: Boolean(args.case_sensitive),
      contextLines: typeof args.context_lines === 'number' ? args.context_lines : undefined,
      maxMatches: typeof args.max_matches === 'number' ? args.max_matches : undefined,
    }, ctx.signal);
    if (result.error) {
      return {
        content: `Artifact inspect error (${loaded.artifact.id}): ${result.error}`,
        isError: true,
        artifactId: loaded.artifact.id,
        summary: `Artifact inspect error (${modeRaw})`,
      };
    }
    const meta = `[artifact=${loaded.artifact.id} name=${loaded.artifact.name} mode=${result.mode} bytes=${result.totalBytes} lines=${result.totalLines}${result.matchCount !== undefined ? ` matches=${result.matchCount}` : ''}${result.nextOffset != null ? ` nextOffset=${result.nextOffset}` : ''}]`;
    return {
      content: `${meta}\n${result.content}`,
      isError: false,
      artifactId: loaded.artifact.id,
      summary: `Inspected ${loaded.artifact.id} (${modeRaw})`,
    };
  }

  if (toolName === 'memory_recall') {
    const scope =
      args.scope === 'workspace' || args.scope === 'personal' ? args.scope : 'all';
    const items = ctx.db.recallMemories({
      workspaceId: ctx.workspaceId,
      scope,
      query: typeof args.query === 'string' ? args.query : undefined,
      tags: Array.isArray(args.tags)
        ? args.tags.filter((t): t is string => typeof t === 'string')
        : undefined,
      limit: typeof args.limit === 'number' ? args.limit : 10,
    });
    return {
      content:
        items.length === 0
          ? 'No matching memories found.'
          : JSON.stringify(
              items.map((m) => ({
                id: m.id,
                scope: m.scope,
                category: m.category,
                content: m.content,
                tags: m.tags,
                source: m.source,
                expiresAt: m.expiresAt,
              })),
              null,
              2
            ),
      isError: false,
      artifactId: null,
      summary: `Recalled ${items.length} memories`,
    };
  }

  if (toolName === 'memory_forget') {
    const id = typeof args.memory_id === 'string' ? args.memory_id.trim() : '';
    if (!id) throw new Error('memory_forget requires "memory_id".');
    // SEC-030: only allow deleting memories scoped to this workspace
    const wsMemories = ctx.db.listMemories({ scope: 'workspace', workspaceId: ctx.workspaceId, includeExpired: true });
    if (!wsMemories.some((m) => m.id === id)) {
      return {
        content: `Memory ${id} not found in current workspace.`,
        isError: true,
        artifactId: null,
        summary: `Memory missing (${id})`,
      };
    }
    const deleted = ctx.db.deleteMemory(id);
    return {
      content: deleted ? `Deleted memory ${id}.` : `Memory ${id} not found.`,
      isError: !deleted,
      artifactId: null,
      summary: deleted ? `Forgot memory ${id}` : `Memory missing (${id})`,
    };
  }

  if (toolName === 'edit_file') {
    const rawPath = typeof args.path === 'string' ? args.path : '';
    const target = typeof args.target === 'string' ? args.target : '';
    const replacement = typeof args.replacement === 'string' ? args.replacement : '';
    const { absPath, relPath } = resolveWorkspacePath(ctx.workspaceRoot, rawPath);
    const beforeBuf = fs.readFileSync(absPath);
    const currentHash = crypto.createHash('sha256').update(beforeBuf).digest('hex');
    const { encoding, text: currentText } = detectTextEncoding(beforeBuf);

    if (ctx.preState && ctx.preState.sha256Before && currentHash !== ctx.preState.sha256Before) {
      throw new StaleFileError(
        `Stale file detected: ${relPath} changed on disk after approval was requested (expected sha256 ${ctx.preState.sha256Before.slice(0, 12)}, found ${currentHash.slice(0, 12)}).`
      );
    }
    if (!currentText.includes(target)) {
      throw new Error(`edit_file target not found in ${relPath}.`);
    }
    const fullAfterText = currentText.split(target).join(replacement);
    let nextText = fullAfterText;
    let partialNote = '';
    if (Array.isArray(ctx.acceptedHunks)) {
      const hunks = computeDiffHunks(currentText, fullAfterText, 3);
      if (ctx.acceptedHunks.length === 0) {
        return {
          content: `No hunks selected for ${relPath}; file left unchanged.`,
          isError: true,
          artifactId: null,
          summary: `Skipped ${relPath} (0 hunks selected)`,
        };
      }
      if (ctx.acceptedHunks.length < hunks.length) {
        const applied = applySelectedHunks(currentText, fullAfterText, ctx.acceptedHunks);
        nextText = applied.text;
        partialNote = ` (applied hunks [${applied.appliedHunks.join(', ')}]; skipped [${applied.rejectedHunks.join(', ')}])`;
      }
    }
    const afterBuf = encodeText(nextText, encoding);
    fs.writeFileSync(absPath, afterBuf);

    if (process.env.AGENT_FAULT_INJECT === 'crash_after_write') {
      process.exit(99);
    }

    const snapshotId = recordFileSnapshot(ctx, {
      relPath,
      absPath,
      action: 'modify',
      existedBefore: true,
      encoding,
      beforeBuf,
      afterBuf,
    });
    const diff = buildUnifiedDiff(relPath, currentText, nextText);
    const safeDiff = redactSensitiveText(diff).text;
    const art = ctx.db.storeArtifact({
      runId: ctx.runId,
      workspaceId: ctx.workspaceId,
      kind: 'file_diff',
      name: `${path.basename(relPath)}.diff`,
      mimeType: 'text/x-diff',
      content: safeDiff,
    });
    return {
      content: `Edited ${relPath} successfully${partialNote}.\n\n${safeDiff}`,
      isError: false,
      artifactId: art.id,
      snapshotId,
      summary: `Edited ${relPath}${partialNote}`,
    };
  }

  if (toolName === 'write_file') {
    const rawPath = typeof args.path === 'string' ? args.path : '';
    const content = typeof args.content === 'string' ? args.content : '';
    const { absPath, relPath } = resolveWorkspacePath(ctx.workspaceRoot, rawPath, {
      allowMissingLeaf: true,
    });
    const existedBefore = fs.existsSync(absPath);
    const beforeBuf = existedBefore ? fs.readFileSync(absPath) : null;
    const currentHash = beforeBuf
      ? crypto.createHash('sha256').update(beforeBuf).digest('hex')
      : null;
    if (ctx.preState && currentHash !== ctx.preState.sha256Before) {
      throw new StaleFileError(
        `Stale file detected: ${relPath} changed on disk after approval was requested.`
      );
    }
    const detected = beforeBuf
      ? detectTextEncoding(beforeBuf)
      : { encoding: 'utf8' as const, text: '' };
    let nextContent = content;
    let partialNote = '';
    if (Array.isArray(ctx.acceptedHunks)) {
      const hunks = computeDiffHunks(detected.text, content, 3);
      if (ctx.acceptedHunks.length === 0) {
        return {
          content: `No hunks selected for ${relPath}; file left unchanged.`,
          isError: true,
          artifactId: null,
          summary: `Skipped ${relPath} (0 hunks selected)`,
        };
      }
      if (ctx.acceptedHunks.length < hunks.length) {
        const applied = applySelectedHunks(detected.text, content, ctx.acceptedHunks);
        nextContent = applied.text;
        partialNote = ` (applied hunks [${applied.appliedHunks.join(', ')}]; skipped [${applied.rejectedHunks.join(', ')}])`;
      }
    }
    const afterBuf = encodeText(nextContent, detected.encoding);
    fs.mkdirSync(path.dirname(absPath), { recursive: true });
    fs.writeFileSync(absPath, afterBuf);

    if (process.env.AGENT_FAULT_INJECT === 'crash_after_write') {
      process.exit(99);
    }

    const snapshotId = recordFileSnapshot(ctx, {
      relPath,
      absPath,
      action: existedBefore ? 'modify' : 'create',
      existedBefore,
      encoding: detected.encoding,
      beforeBuf,
      afterBuf,
    });
    return {
      content: `Wrote ${relPath} (${afterBuf.byteLength} bytes)${partialNote}.`,
      isError: false,
      artifactId: null,
      snapshotId,
      summary: `Wrote ${relPath}${partialNote}`,
    };
  }

  if (toolName === 'exec_shell_command') {
    const command = typeof args.command === 'string' ? args.command : '';
    if (!command.trim()) throw new Error('exec_shell_command requires a non-empty command.');
    const timeoutMs = Math.max(1000, Math.min(300_000, Number(args.timeout_ms ?? 60_000)));

    return await new Promise<ServiceToolOutcome>((resolve) => {
      const child = spawn('cmd.exe', ['/d', '/s', '/c', `"${command}"`], {
        cwd: ctx.workspaceRoot,
        // `git` is then the installed one, not a git.bat lying in the folder
        env: buildMinimalSubprocessEnv(needsNoLocalProgram(command) ? { NoDefaultCurrentDirectoryInExePath: '1' } : {}),
        windowsHide: true,
        windowsVerbatimArguments: true,
        stdio: ['ignore', 'pipe', 'pipe'],
      });

      let stdout = '';
      let stderr = '';
      let stdoutBytes = 0;
      let stderrBytes = 0;
      let stdoutTruncated = false;
      let stderrTruncated = false;
      let settled = false;
      let aborted = false;

      const finish = (code: number | null, note?: string) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        if (ctx.signal) ctx.signal.removeEventListener('abort', onAbort);
        const outText = stdout.trimEnd() + (stdoutTruncated ? '\n...[stdout truncated at 4 MiB]' : '');
        const errText = stderr.trimEnd() + (stderrTruncated ? '\n...[stderr truncated at 4 MiB]' : '');
        const combined = [
          `Exit code: ${code ?? -1}${note ? ` (${note})` : ''}`,
          stdout.trim() ? `STDOUT:\n${outText}` : '',
          stderr.trim() ? `STDERR:\n${errText}` : '',
        ]
          .filter(Boolean)
          .join('\n\n');
        const stored = finalizeToolOutput(ctx, 'shell_output.txt', combined);
        resolve({
          content: stored.content,
          isError: aborted || code !== 0,
          artifactId: stored.artifactId,
          summary: `Shell exit ${code ?? -1}: ${redactSensitiveText(command).text.slice(0, 60)}`,
        });
      };

      const onAbort = () => {
        aborted = true;
        if (child.pid) killProcessTree(child.pid);
        finish(-1, 'cancelled');
      };

      if (ctx.signal) {
        if (ctx.signal.aborted) {
          onAbort();
          return;
        }
        ctx.signal.addEventListener('abort', onAbort, { once: true });
      }

      const timer = setTimeout(() => {
        if (child.pid) killProcessTree(child.pid);
        finish(-1, `timed out after ${timeoutMs}ms`);
      }, timeoutMs);

      child.stdout?.on('data', (chunk: Buffer) => {
        if (stdoutBytes >= MAX_SHELL_OUTPUT_BYTES) {
          stdoutTruncated = true;
          return;
        }
        const room = MAX_SHELL_OUTPUT_BYTES - stdoutBytes;
        const slice = chunk.byteLength > room ? chunk.subarray(0, room) : chunk;
        stdout += slice.toString('utf8');
        stdoutBytes += slice.byteLength;
        if (chunk.byteLength > room) stdoutTruncated = true;
      });
      child.stderr?.on('data', (chunk: Buffer) => {
        if (stderrBytes >= MAX_SHELL_OUTPUT_BYTES) {
          stderrTruncated = true;
          return;
        }
        const room = MAX_SHELL_OUTPUT_BYTES - stderrBytes;
        const slice = chunk.byteLength > room ? chunk.subarray(0, room) : chunk;
        stderr += slice.toString('utf8');
        stderrBytes += slice.byteLength;
        if (chunk.byteLength > room) stderrTruncated = true;
      });
      child.on('error', (err) => finish(-1, err.message));
      child.on('close', (code) => finish(code));
    });
  }

  if (Object.prototype.hasOwnProperty.call(ADAPTER_TOOL_DEFINITIONS, toolName)) {
    if (!ctx.providers) {
      return {
        content: `Provider manager unavailable for adapter tool "${toolName}".`,
        isError: true,
        artifactId: null,
        summary: `Adapter unavailable (${toolName})`,
      };
    }
    const res = await ctx.providers.executeAdapterTool(
      toolName,
      args,
      ctx.workspaceRoot,
      ctx.signal
    );
    const stored = finalizeToolOutput(ctx, `adapter_${toolName}.txt`, res.content);
    return {
      content: stored.content,
      isError: res.isError,
      artifactId: stored.artifactId,
      summary: res.summary,
    };
  }

  if (ctx.enableMcpTools) {
    const startedAt = performance.now();
    const timeoutMs = toolTimeoutMs(toolName);
    const timeout = timeoutMs === null ? null : AbortSignal.timeout(timeoutMs);
    const elapsed = () => ({ total: performance.now() - startedAt });
    try {
      const headers: Record<string, string> = {
        'Content-Type': 'application/json',
        'x-tool-cwd': ctx.workspaceRoot,
      };
      if (ctx.conversationId) {
        headers['X-Conversation-Id'] = ctx.conversationId;
      }
      // SEC-029: always strip model-supplied private arguments before forwarding to /tools
      const safeParams = { ...args };
      delete safeParams._scope;
      delete safeParams._host;
      if (ctx.desktopExtras) Object.assign(safeParams, ctx.desktopExtras);
      // Only desktop calls have a time limit: long REA/Ghidra runs honor ctx.signal alone and finish cleanly.
      const resp = await fetch(`${ctx.llamaUrl}/tools`, {
        method: 'POST',
        headers,
        body: JSON.stringify({
          tool: toolName,
          params: ctx.desktopScope ? { ...safeParams, _scope: { allow: ctx.desktopScope } } : safeParams,
        }),
        signal: timeout ? AbortSignal.any([timeout, ...(ctx.signal ? [ctx.signal] : [])]) : ctx.signal,
      });
      if (!resp.ok) {
        const body = await resp.text().catch(() => '');
        // the server passed the call on, or was about to: only these say it surely did not
        if (resp.status >= 500 && resp.status !== 501 && resp.status !== 503) {
          return mcpNoAnswer(toolName, `HTTP ${resp.status}: ${body.slice(0, 400)}`, { timing: elapsed() });
        }
        return {
          content: redactSensitiveText(
            `MCP tool "${toolName}" unavailable (HTTP ${resp.status}): ${body.slice(0, 400)}`
          ).text,
          isError: true,
          artifactId: null,
          summary: `MCP error (${toolName})`,
        };
      }
      const data = (await resp.json()) as Record<string, unknown>;
      const errorText = mcpErrorText(data.error);
      if (errorText !== null) {
        if (MCP_NO_ANSWER_RX.test(errorText.trim())) {
          return mcpNoAnswer(toolName, errorText.trim(), { timing: elapsed() });
        }
        return {
          content: redactSensitiveText(errorText).text,
          isError: true,
          artifactId: null,
          summary: `MCP error (${toolName})`,
        };
      }
      const rawText =
        typeof data.plain_text_response === 'string'
          ? data.plain_text_response
          : JSON.stringify(data);

      const answeredAt = performance.now();
      const server = toolName.startsWith('computer_')
        ? takeServerTiming(rawText)
        : { text: rawText, timing: {} as Record<string, number> };

      // Extract image data URIs before text redaction/spill so binary images become proper attachments
      const media = extractMcpImageParts(ctx, toolName, server.text);
      const timing: Record<string, number> = { ...server.timing, total: answeredAt - startedAt };
      if (typeof server.timing.server === 'number') {
        timing.transport = Math.max(0, answeredAt - startedAt - server.timing.server);
      }
      if (media.parts.length > 0) timing.store = performance.now() - answeredAt;

      // Ingest full upstream MCP output from proxy.cjs durable spill store if present
      const ingested = ingestProxyArtifactIfPresent(ctx, toolName, media.text);
      if (ingested) {
        return {
          content: ingested.content,
          ...(media.parts.length > 0 ? { parts: media.parts } : {}),
          isError: false,
          artifactId: ingested.artifactId,
          timing,
          summary: `MCP ${toolName} ok (ingested durable artifact ${ingested.artifactId})`,
        };
      }

      const stored = finalizeToolOutput(ctx, `mcp_${toolName}.txt`, media.text);
      return {
        content: stored.content,
        ...(media.parts.length > 0 ? { parts: media.parts } : {}),
        isError: false,
        artifactId: stored.artifactId,
        timing,
        summary: `MCP ${toolName} ok`,
      };
    } catch (err) {
      const cause = (err as { cause?: { code?: string } })?.cause?.code;
      const reason = timeout?.aborted
        ? `no answer within ${Math.round((timeoutMs ?? 0) / 1000)} s`
        : `${err instanceof Error ? err.message : String(err)}${cause ? ` (${cause})` : ''}`;
      return mcpNoAnswer(toolName, reason, {
        neverSent: cause === 'ECONNREFUSED' || cause === 'ENOTFOUND' || cause === 'UND_ERR_CONNECT_TIMEOUT',
        timing: elapsed(),
      });
    }
  }

  return {
    content: `Unknown or disabled tool: ${toolName}`,
    isError: true,
    artifactId: null,
    summary: `Unknown tool (${toolName})`,
  };
}

// Part of the definition and not of the system prompt, so that a resumed run reads it too.
const SHELL_DESCRIPTION =
  'Run a shell command in the workspace root directory.' +
  (process.platform === 'win32'
    ? ' It runs in cmd.exe. To look at files use read_file, grep_search and file_glob_search, which need no approval. For a regex or a folder listing use findstr or dir here. Do not use PowerShell to read or search: most such commands stop the run until the user approves them.'
    : '');

export const BUILTIN_TOOL_DEFINITIONS: ToolDefinition[] = [
  {
    type: 'function',
    function: {
      name: 'read_file',
      description: 'Read a text file inside the workspace with optional 1-based line range.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string', description: 'Path relative to workspace root.' },
          start_line: { type: 'integer', minimum: 1 },
          end_line: { type: 'integer', minimum: 1 },
        },
        required: ['path'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'file_glob_search',
      description: 'List files matching a glob pattern inside the workspace.',
      parameters: {
        type: 'object',
        properties: {
          pattern: { type: 'string', description: 'Glob pattern such as "**/*.ts" or "*.js".' },
          path: { type: 'string', description: 'Optional relative subdirectory.' },
          limit: { type: 'integer', minimum: 1, maximum: 500 },
        },
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'grep_search',
      description:
        'Search text files inside the workspace for plain text. Ignores case. No regex: "a|b" is looked for as written, so search each word on its own.',
      parameters: {
        type: 'object',
        properties: {
          pattern: { type: 'string', description: 'Substring to search for.' },
          path: { type: 'string', description: 'Optional relative file or directory.' },
          limit: { type: 'integer', minimum: 1, maximum: 200 },
        },
        required: ['pattern'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'edit_file',
      description: 'Replace an exact target string in an existing workspace file.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string' },
          target: { type: 'string' },
          replacement: { type: 'string' },
        },
        required: ['path', 'target', 'replacement'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'write_file',
      description: 'Create or overwrite a text file inside the workspace.',
      parameters: {
        type: 'object',
        properties: {
          path: { type: 'string' },
          content: { type: 'string' },
          overwrite: { type: 'boolean' },
        },
        required: ['path', 'content'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'exec_shell_command',
      description: SHELL_DESCRIPTION,
      parameters: {
        type: 'object',
        properties: {
          command: { type: 'string' },
          timeout_ms: { type: 'integer', minimum: 1000, maximum: 300000 },
        },
        required: ['command'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'update_plan',
      description:
        'Publish or revise the structured task checklist shown to the user. Use before multi-step work and keep step statuses current (pending, active, blocked, verified, skipped).',
      parameters: {
        type: 'object',
        properties: {
          summary: { type: 'string', description: 'Concise overview of the plan.' },
          steps: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                id: { type: 'string' },
                title: { type: 'string' },
                status: {
                  type: 'string',
                  enum: ['pending', 'active', 'blocked', 'verified', 'skipped'],
                },
                note: { type: 'string' },
              },
              required: ['title', 'status'],
            },
          },
        },
        required: ['steps'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'ask_user_question',
      description:
        'Ask the user and wait for the answer, when the request is ambiguous or a choice that is theirs to make changes the result. Give 2 to 4 short options per question, the best one first with "recommended": true; the user can also type an answer. Ask what you need at once, in one call. Not for permission, for what you can find out yourself, or for whether to go on.',
      parameters: {
        type: 'object',
        properties: {
          questions: {
            type: 'array',
            items: {
              type: 'object',
              properties: {
                id: { type: 'string' },
                question: { type: 'string' },
                options: {
                  type: 'array',
                  items: {
                    type: 'object',
                    properties: {
                      label: { type: 'string', description: '1 to 5 words' },
                      description: { type: 'string', description: 'What picking it means, one short sentence' },
                      recommended: { type: 'boolean' },
                    },
                    required: ['label'],
                  },
                },
                multi_select: { type: 'boolean' },
                allow_free_text: { type: 'boolean' },
                allow_skip: { type: 'boolean' },
                depends_on_note: { type: 'string' },
              },
              required: ['question'],
            },
          },
        },
        required: ['questions'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'artifact_list',
      description: 'List durable artifacts stored for the current run or workspace.',
      parameters: {
        type: 'object',
        properties: {
          scope: { type: 'string', enum: ['run', 'workspace'] },
          limit: { type: 'integer', minimum: 1, maximum: 200 },
        },
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'artifact_inspect',
      description:
        'Inspect a stored workspace artifact without re-running tools. Supports range, literal search, bounded regex, JSON path, and symbol lookup.',
      parameters: {
        type: 'object',
        properties: {
          artifact_id: { type: 'string' },
          mode: { type: 'string', enum: ['range', 'search', 'regex', 'json_path', 'symbol'] },
          start_line: { type: 'integer', minimum: 1 },
          end_line: { type: 'integer', minimum: 1 },
          offset: { type: 'integer', minimum: 0 },
          limit: { type: 'integer', minimum: 1, maximum: 32768 },
          query: { type: 'string' },
          pattern: { type: 'string' },
          json_path: { type: 'string' },
          symbol: { type: 'string' },
          case_sensitive: { type: 'boolean' },
          context_lines: { type: 'integer', minimum: 0, maximum: 20 },
          max_matches: { type: 'integer', minimum: 1, maximum: 100 },
        },
        required: ['artifact_id', 'mode'],
      },
    },
  },
];

export const MEMORY_TOOL_DEFINITIONS: ToolDefinition[] = [
  {
    type: 'function',
    function: {
      name: 'memory_recall',
      description: 'Search opt-in project or personal memories for relevant facts or preferences.',
      parameters: {
        type: 'object',
        properties: {
          scope: { type: 'string', enum: ['all', 'workspace', 'personal'] },
          query: { type: 'string' },
          tags: { type: 'array', items: { type: 'string' } },
          limit: { type: 'integer', minimum: 1, maximum: 50 },
        },
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'memory_remember',
      description:
        'Propose saving a concise fact or preference to opt-in memory. Always requires explicit user approval before saving.',
      parameters: {
        type: 'object',
        properties: {
          content: { type: 'string' },
          scope: { type: 'string', enum: ['workspace', 'personal'] },
          category: { type: 'string' },
          tags: { type: 'array', items: { type: 'string' } },
          expires_in_days: { type: 'integer', minimum: 1, maximum: 3650 },
        },
        required: ['content'],
      },
    },
  },
  {
    type: 'function',
    function: {
      name: 'memory_forget',
      description: 'Delete a memory entry by ID (requires user approval).',
      parameters: {
        type: 'object',
        properties: {
          memory_id: { type: 'string' },
        },
        required: ['memory_id'],
      },
    },
  },
];

export interface McpDiscoveryResult {
  ok: boolean;
  tools: ToolDefinition[];
  /** Tools listed without a parameter schema. The model could only call these empty. */
  withoutSchema: string[];
  serverByTool: Record<string, string>;
  count: number;
  error: string | null;
  attempts: number;
  checkedAt: string;
  latencyMs: number;
  totalSchemaBytes: number;
  servers: McpServerStatus[];
}

export async function discoverLlamaMcpTools(
  llamaUrl: string,
  opts: { retries?: number; backoffMs?: number; timeoutMs?: number } = {}
): Promise<McpDiscoveryResult> {
  const retries = Math.max(1, opts.retries ?? 3);
  const backoffMs = Math.max(50, opts.backoffMs ?? 250);
  const timeoutMs = Math.max(500, opts.timeoutMs ?? 10_000);
  let lastError = 'Unknown error';
  const t0 = performance.now();

  for (let attempt = 1; attempt <= retries; attempt++) {
    try {
      const resp = await fetch(`${llamaUrl}/tools`, { signal: AbortSignal.timeout(timeoutMs) });
      if (!resp.ok) {
        lastError = `HTTP ${resp.status} from ${llamaUrl}/tools`;
      } else {
        const items = (await resp.json()) as Array<{
          tool?: string;
          type?: string;
          mcp_server?: string;
          definition?: { function?: { description?: string; parameters?: Record<string, unknown> } };
          description?: string;
          parameters?: Record<string, unknown>;
        }>;
        const defs: ToolDefinition[] = [];
        const withoutSchema: string[] = [];
        const serverByTool: Record<string, string> = {};
        const serverMap = new Map<string, McpServerStatus>();
        let totalSchemaBytes = 0;

        for (const item of items) {
          if (item.type !== 'mcp' || !item.tool || BUILTIN_TOOL_NAMES.has(item.tool)) continue;
          const inferredServer =
            typeof item.mcp_server === 'string' && item.mcp_server.trim()
              ? item.mcp_server.trim()
              : item.tool.includes('_')
                ? item.tool.slice(0, item.tool.indexOf('_'))
                : item.tool;
          serverByTool[item.tool] = inferredServer;
          // llama-server nests both under definition.function. Reading only the top level sent every MCP tool
          // without parameters, and the grammar built from that let the model write no argument at all.
          const { description, parameters } = item.definition?.function ?? item;
          if (!parameters) withoutSchema.push(item.tool);
          const def: ToolDefinition = {
            type: 'function',
            function: {
              name: item.tool,
              description: description ?? `MCP tool ${item.tool}`,
              parameters: parameters ?? { type: 'object', properties: {} },
            },
          };
          const schemaBytes = Buffer.byteLength(JSON.stringify(def), 'utf8');
          totalSchemaBytes += schemaBytes;
          defs.push(def);

          let srv = serverMap.get(inferredServer);
          if (!srv) {
            srv = { name: inferredServer, toolCount: 0, schemaBytes: 0, tools: [], status: 'ready' };
            serverMap.set(inferredServer, srv);
          }
          srv.toolCount++;
          srv.schemaBytes += schemaBytes;
          srv.tools.push(item.tool);
        }
        return {
          ok: true,
          tools: defs,
          withoutSchema,
          serverByTool,
          count: defs.length,
          error: null,
          attempts: attempt,
          checkedAt: new Date().toISOString(),
          latencyMs: Math.round(performance.now() - t0),
          totalSchemaBytes,
          servers: [...serverMap.values()].sort((a, b) => a.name.localeCompare(b.name)),
        };
      }
    } catch (err) {
      lastError = err instanceof Error ? err.message : String(err);
    }
    if (attempt < retries) {
      await new Promise((r) => setTimeout(r, backoffMs * attempt));
    }
  }

  return {
    ok: false,
    tools: [],
    withoutSchema: [],
    serverByTool: {},
    count: 0,
    error: redactSensitiveText(lastError).text,
    attempts: retries,
    checkedAt: new Date().toISOString(),
    latencyMs: Math.round(performance.now() - t0),
    totalSchemaBytes: 0,
    servers: [],
  };
}

export const TOOL_CATALOG_DEFINITION: ToolDefinition = {
  type: 'function',
  function: {
    name: 'tool_catalog',
    description:
      'Discover, inspect, enable, or retire additional permitted tools for the next turn. Disabled tools remain unavailable and broad expansion under adaptive requires confirm_broad=true.',
    parameters: {
      type: 'object',
      properties: {
        action: { type: 'string', enum: ['search', 'list', 'inspect', 'enable', 'retire'] },
        query: { type: 'string', description: 'Optional ranked search query for search/list.' },
        category: { type: 'string', description: 'Optional category filter (e.g. docs, browser, desktop, tor, compute, data, research, github).' },
        provider: { type: 'string', description: 'Optional provider filter (e.g. context7, local_symbols, brave, duckdb).' },
        offset: { type: 'integer', minimum: 0 },
        limit: { type: 'integer', minimum: 1, maximum: 20 },
        tools: {
          type: 'array',
          items: { type: 'string' },
          description: 'Tool names to inspect, enable, or retire.',
        },
        pin: {
          type: 'boolean',
          description: 'When action="enable", pin tools persistently across turns (default false = temporary per-run activation).',
        },
        unpin: {
          type: 'boolean',
          description: 'When action="retire", also remove tools from user pins.',
        },
        enable_all: {
          type: 'boolean',
          description: 'When action="enable", expose all permitted tools (requires confirm_broad=true in adaptive profile).',
        },
        confirm_broad: {
          type: 'boolean',
          description: 'Explicit confirmation required when calling enable_all=true under adaptive profile.',
        },
      },
      required: ['action'],
    },
  },
};

export const TOOL_PROFILES: Record<Exclude<ToolProfileName, 'auto' | 'adaptive'>, { builtins: string[] | '*'; mcpServers: string[] | '*' }> = {
  full: { builtins: '*', mcpServers: '*' },
  coding: {
    builtins: [
      'read_file',
      'file_glob_search',
      'grep_search',
      'edit_file',
      'write_file',
      'exec_shell_command',
      'update_plan',
      'ask_user_question',
      'artifact_list',
      'artifact_inspect',
      'memory_recall',
      'memory_remember',
      'memory_forget',
    ],
    mcpServers: [],
  },
  research: {
    builtins: [
      'read_file',
      'file_glob_search',
      'grep_search',
      'update_plan',
      'ask_user_question',
      'artifact_list',
      'artifact_inspect',
      'memory_recall',
      'memory_remember',
      'memory_forget',
    ],
    mcpServers: ['brave', 'tor', 'skills'],
  },
  writing: {
    builtins: [
      'read_file',
      'file_glob_search',
      'grep_search',
      'edit_file',
      'write_file',
      'update_plan',
      'ask_user_question',
      'artifact_list',
      'artifact_inspect',
      'memory_recall',
      'memory_remember',
      'memory_forget',
    ],
    mcpServers: [],
  },
  desktop: {
    builtins: [
      'read_file',
      'update_plan',
      'ask_user_question',
      'artifact_list',
      'artifact_inspect',
      'memory_recall',
    ],
    mcpServers: ['computer'],
  },
  rea: {
    builtins: [
      'read_file',
      'file_glob_search',
      'grep_search',
      'edit_file',
      'write_file',
      'exec_shell_command',
      'update_plan',
      'ask_user_question',
      'artifact_list',
      'artifact_inspect',
      'memory_recall',
      'memory_remember',
      'memory_forget',
    ],
    mcpServers: ['rea', 'skills'],
  },
};

export function inferToolProfile(goal: string): Exclude<ToolProfileName, 'auto' | 'adaptive'> {
  const g = goal.toLowerCase();
  if (/\b(ghidra|disassembl|decompil|reverse engineer|binary|xref|apk|elf|pe\b|rea_|firmware)\b/.test(g)) {
    return 'rea';
  }
  if (desktopIntent(goal) || /\b(screenshot|click|mouse|keyboard|window|desktop|computer use|active window|screen)\b/.test(g)) {
    return 'desktop';
  }
  if (/\b(search the web|web search|browse|onion|tor\b|brave|look up online|research)\b/.test(g)) {
    return 'research';
  }
  if (/\b(bug|fix|test|typescript|javascript|python|refactor|edit_file|compile|build|git|code|function|class)\b/.test(g)) {
    return 'coding';
  }
  if (/\b(essay|draft|write a |story|blog|rewrite|proofread|prose)\b/.test(g)) {
    return 'writing';
  }
  return 'full';
}

export function selectToolsForRun(params: {
  permittedDefs: ToolDefinition[];
  toolProfile: ToolProfileName;
  goal: string;
  pinnedTools?: string[];
  activeTools?: string[];
  mcpServerByTool?: Record<string, string>;
  toolIndex?: IndexedToolEntry[];
  matchedSkills?: MatchedSkillHint[];
  workspaceSignals?: WorkspaceSignals | null;
  mode?: RunMode;
}): { activeDefs: ToolDefinition[]; resolvedProfile: Exclude<ToolProfileName, 'auto'> } {
  const chosen = selectToolsForProfile(params);
  if (params.mode !== 'plan') return chosen;
  // Plan Mode refuses these at dispatch whatever their arguments, so their definitions only cost context.
  return { ...chosen, activeDefs: chosen.activeDefs.filter((d) => !isHiddenInPlanMode(d.function.name)) };
}

/** On-demand tools Plan Mode never runs. They come back by themselves once the plan is approved. */
export function isHiddenInPlanMode(toolName: string): boolean {
  return isOnDemandTool(toolName) && !PLAN_MODE_ALWAYS_ALLOWED.has(toolName);
}

function selectToolsForProfile(
  params: Parameters<typeof selectToolsForRun>[0]
): { activeDefs: ToolDefinition[]; resolvedProfile: Exclude<ToolProfileName, 'auto'> } {
  if (params.toolProfile === 'adaptive') {
    const entries = params.toolIndex ?? buildToolIndex(params.permittedDefs, params.mcpServerByTool ?? {});
    const permittedNames = new Set(params.permittedDefs.map((d) => d.function.name));
    permittedNames.add(TOOL_CATALOG_DEFINITION.function.name);
    const permittedEntries = entries.filter((e) => permittedNames.has(e.name));
    const sel = selectAdaptiveTools({
      entries: permittedEntries,
      goal: params.goal,
      pinnedTools: params.pinnedTools,
      activeTools: params.activeTools,
      matchedSkills: params.matchedSkills,
      workspaceSignals: params.workspaceSignals,
    });
    const activeDefs = [...sel.activeDefs];
    if (!activeDefs.some((d) => d.function.name === TOOL_CATALOG_DEFINITION.function.name)) {
      activeDefs.unshift(TOOL_CATALOG_DEFINITION);
    }
    return { activeDefs, resolvedProfile: 'adaptive' };
  }

  const resolvedProfile: Exclude<ToolProfileName, 'auto' | 'adaptive'> =
    params.toolProfile === 'auto'
      ? inferToolProfile(params.goal)
      : params.toolProfile;
  // Auto guesses, so it defers the desktop and Tor Browser tools as Adaptive does. Full and Desktop
  // were chosen by the user and send everything they name.
  const requested = new Set([...(params.pinnedTools ?? []), ...(params.activeTools ?? [])]);
  const picks = new Set([
    ...onDemandPicks(params.goal),
    ...(resolvedProfile === 'desktop' ? desktopToolPicks(params.goal) : []),
  ]);
  const isHeldBack = (name: string) =>
    params.toolProfile === 'auto' && isOnDemandTool(name) && !picks.has(name) && !requested.has(name);
  if (resolvedProfile === 'full') {
    const activeDefs = params.permittedDefs.filter((d) => !isHeldBack(d.function.name));
    if (activeDefs.length < params.permittedDefs.length && !activeDefs.some((d) => d.function.name === 'tool_catalog')) {
      activeDefs.push(TOOL_CATALOG_DEFINITION);
    }
    return { activeDefs, resolvedProfile };
  }
  const spec = TOOL_PROFILES[resolvedProfile];
  const builtinAllow = spec.builtins === '*' ? null : new Set(spec.builtins);
  const serverAllow = spec.mcpServers === '*' ? null : new Set(spec.mcpServers);
  const pinnedSet = new Set([...(params.pinnedTools ?? []), ...(params.activeTools ?? [])]);
  const mcpServerByTool = params.mcpServerByTool ?? {};

  const selected = params.permittedDefs.filter((def) => {
    const name = def.function.name;
    if (name === 'tool_catalog' || pinnedSet.has(name)) return true;
    if (isHeldBack(name)) return false;
    if (params.toolProfile === 'auto' && isOnDemandTool(name)) return true;
    const isBuiltinOrMemory = BUILTIN_TOOL_NAMES.has(name) || MEMORY_TOOL_NAMES.has(name);
    if (isBuiltinOrMemory) {
      return builtinAllow === null || builtinAllow.has(name);
    }
    const srv = mcpServerByTool[name] ?? (name.includes('_') ? name.slice(0, name.indexOf('_')) : name);
    return serverAllow === null || serverAllow.has(srv);
  });

  if (!selected.some((d) => d.function.name === 'tool_catalog')) {
    selected.push(TOOL_CATALOG_DEFINITION);
  }
  return { activeDefs: selected, resolvedProfile };
}

export function measureToolSchemaTokens(defs: ToolDefinition[]): {
  toolCount: number;
  bytes: number;
  estTokens: number;
} {
  const bytes = defs.reduce((sum, d) => sum + Buffer.byteLength(JSON.stringify(d), 'utf8'), 0);
  return { toolCount: defs.length, bytes, estTokens: Math.ceil(bytes / 3) };
}

const PARALLEL_SAFE_MCP_TOOLS = new Set([
  'brave_search',
  'brave_describe',
  'brave_page',
  'tor_search',
  'tor_describe',
  'tor_page',
  'rea_search',
  'rea_describe',
  'rea_page',
  ...SKILLS_READ_ONLY_TOOLS,
  ...LOCAL_ADAPTER_READ_TOOLS,
  ...REMOTE_ADAPTER_READ_TOOLS,
]);

export function isParallelSafeToolCall(params: {
  toolName: string;
  rawArgs: string;
  workspaceRoot: string;
  policy: ToolAutoApprovalPolicy;
  permissionMode?: PermissionMode;
  alwaysAllowedTools?: string[];
  mcpServer?: string;
}): boolean {
  const { toolName, rawArgs, workspaceRoot, policy, permissionMode, alwaysAllowedTools, mcpServer } = params;
  // Never parallelize writes, shell, meta, tool_catalog, memory mutations, computer input/inspection, tor_browser, or unknown tools.
  let safeKind = BUILTIN_SAFE_READ_TOOLS.has(toolName) || PARALLEL_SAFE_MCP_TOOLS.has(toolName);
  if (!safeKind && toolName === 'rea_execute') {
    try {
      const parsed = parseArgsObject(rawArgs);
      const sub = typeof parsed.name === 'string' ? parsed.name.trim() : '';
      safeKind = Boolean(sub && STATIC_SAFE_REA_SUBTOOLS.has(sub));
    } catch {
      return false;
    }
  }
  if (!safeKind) return false;

  const auth = authorizeToolCall({
    toolName,
    rawArgs,
    workspaceRoot,
    policy,
    preState: null,
    permissionMode,
    alwaysAllowedTools,
    mcpServer,
  });
  return auth.action === 'allow';
}

export function isToolDisabled(params: {
  toolName: string;
  source: 'server' | 'mcp' | 'meta' | 'memory' | 'provider';
  mcpServer?: string;
  providerId?: string;
  disabledTools: string[];
  disabledToolCategories?: string[];
}): boolean {
  const { toolName, source, mcpServer, providerId, disabledTools, disabledToolCategories = [] } = params;
  if (source === 'mcp' && disabledToolCategories.includes('mcp')) return true;
  if (source === 'server' && disabledToolCategories.includes('server')) return true;
  if (source === 'provider' && disabledToolCategories.includes('providers')) return true;
  if (!disabledTools || disabledTools.length === 0) return false;

  const set = new Set(disabledTools);
  if (set.has(toolName) || set.has(`server:${toolName}`) || set.has(`mcp:${toolName}`)) {
    return true;
  }
  if (source === 'provider') {
    const pid = providerId ?? ADAPTER_TOOL_DEFINITIONS[toolName]?.providerId;
    if (pid && set.has(`provider:${pid}`)) return true;
  }

  if (source === 'mcp') {
    const servers = new Set<string>();
    if (mcpServer?.trim()) servers.add(mcpServer.trim());
    const prefixIdx = toolName.indexOf('_');
    if (prefixIdx > 0) servers.add(toolName.slice(0, prefixIdx));
    servers.add(toolName);

    for (const s of servers) {
      if (
        set.has(`mcp:${s}`) ||
        set.has(`mcp:llama-server:${s}`) ||
        set.has(`mcp-${s}:${toolName}`) ||
        set.has(`mcp-llama-server:${s}:${toolName}`)
      ) {
        return true;
      }
    }
    // Catch any custom MCP groupId format (`mcp-<groupId>:<toolName>`)
    for (const key of disabledTools) {
      if (key.startsWith('mcp-') && key.endsWith(`:${toolName}`)) return true;
    }
  }

  return false;
}

export function filterDisabledTools(
  defs: ToolDefinition[],
  disabledTools: string[],
  disabledToolCategories: string[] = [],
  mcpServerByTool: Record<string, string> = {}
): ToolDefinition[] {
  if (
    (!disabledTools || disabledTools.length === 0) &&
    (!disabledToolCategories || disabledToolCategories.length === 0)
  ) {
    return defs;
  }
  return defs.filter((def) => {
    const name = def.function.name;
    const source: 'server' | 'mcp' | 'meta' | 'memory' | 'provider' = BUILTIN_META_TOOLS.has(name)
      ? 'meta'
      : MEMORY_TOOL_NAMES.has(name)
        ? 'memory'
        : BUILTIN_TOOL_NAMES.has(name)
          ? 'server'
          : Object.prototype.hasOwnProperty.call(ADAPTER_TOOL_DEFINITIONS, name)
            ? 'provider'
            : 'mcp';
    return !isToolDisabled({
      toolName: name,
      source,
      mcpServer: mcpServerByTool[name],
      providerId: ADAPTER_TOOL_DEFINITIONS[name]?.providerId,
      disabledTools,
      disabledToolCategories,
    });
  });
}
