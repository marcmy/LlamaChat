import crypto from 'node:crypto';
import type {
  VerificationCheckRecord,
  VerificationOutcomeKind,
  VerificationState,
  VerificationStatus,
} from './types.ts';

export const DEFAULT_MAX_REPAIRS = 2;

/**
 * True when an initial failed check has occurred and all allowed post-failure repairs
 * (`maxRepairs`) have already been spent without a non-stale passing check.
 * Initial implementation edits made before any failed check (`repairsUsed = 0`) are allowed.
 */
export function isRepairBudgetExhausted(state: VerificationState | null | undefined): boolean {
  if (!state || !state.enabled) return false;
  const hasPriorFailure = state.checks.some(
    (c) => c.outcome === 'assertion_failed' || c.outcome === 'error'
  );
  if (!hasPriorFailure) return false;
  if (state.repairsUsed < state.maxRepairs) return false;
  return !state.checks.some((c) => !c.stale && c.passed);
}

export function createInitialVerificationState(
  enabled: boolean,
  maxRepairs = DEFAULT_MAX_REPAIRS
): VerificationState {
  const safeMax = Math.max(0, Math.min(2, Math.floor(maxRepairs)));
  return {
    enabled,
    status: 'unverified',
    candidateRevision: 0,
    repairsUsed: 0,
    maxRepairs: safeMax,
    remainingRepairs: safeMax,
    checks: [],
    filesModified: [],
    verifiedChecks: [],
    failedChecks: [],
    unverifiedChanges: false,
    blockedReason: null,
    uncertaintyNote: null,
    pendingDeliverables: [],
    lastCheckedAt: null,
  };
}

export function buildVerifyDirective(workspaceRoot: string, maxRepairs = DEFAULT_MAX_REPAIRS): string {
  return [
    'VERIFY WORKFLOW ACTIVE (opt-in):',
    `- Workspace: ${workspaceRoot}. Use existing approvals and workspace boundaries for every command or edit.`,
    '- Identify the requested outcome and the smallest decisive visible check early.',
    '- For code: reproduce or run a focused visible test first, apply a minimal targeted fix, rerun the check, then run relevant regression checks.',
    '- For exact math or counting: run a short reproducible Python/SymPy calculation (use a scratch file when possible) AND include an independent check (small enumerated case or algebraic invariant). A script exiting 0 alone does not prove correctness.',
    '- Never weaken tests, change expected answers, fabricate results, or request broader permissions to obtain a pass.',
    '- If a permission is denied, do NOT try an alternate path around the denial; stop that action and report what is blocked.',
    `- Allow an initial check plus up to ${maxRepairs} evidence-driven repairs. Avoid repeating identical checks against unchanged inputs. Stop once relevant checks pass and all requested deliverables are complete.`,
  ].join('\n');
}

export function hashVerificationInput(commandOrInput: string, toolName: string): string {
  return crypto
    .createHash('sha256')
    .update(`${toolName}::${commandOrInput.trim()}`, 'utf8')
    .digest('hex')
    .slice(0, 16);
}

const PASS_EVIDENCE_RX =
  /\b(?:pass(?:ed|es)?|ok\b|0\s+fail(?:ed|ures?)?|fail\s+0\b|tests?\s+\d+\s+pass|ran\s+\d+\s+tests?[\s\S]{0,40}\bok\b|all\s+(?:tests|checks)\s+pass|verified|assert|expected\b|got=|cross[- ]?check|independent[- ]?check|invariant|brute[- ]?force|\b\d+\/\d+\s+passed)\b/i;

const ASSERTION_FAIL_RX =
  /\b(?:AssertionError|IndexError|TypeError|ValueError|SyntaxError|ReferenceError|KeyError|AttributeError|ZeroDivisionError|NameError|Traceback\s+\(most recent call last\)|not ok\b|mismatch|error:\s+test)\b|\bfail(?:ed|ure)?\b(?!\s*[:=]?\s*0\b)/i;

const MISSING_DEP_RX =
  /\b(?:No module named|ModuleNotFoundError|Cannot find module|MODULE_NOT_FOUND|is not recognized as an internal or external command|command not found|ENOENT|not installed)\b/i;

const TIMEOUT_RX = /\b(?:timed out after|timeout expired|ETIMEDOUT)\b/i;

const DENIED_RX = /\b(?:denied by user|permission_denied|blocked by plan mode|escapes workspace boundary)\b/i;

const UNAVAILABLE_RX = /\b(?:tool_unavailable|unknown or disabled tool|unavailable|not loaded)\b/i;

export function parseExitCode(content: string): number | null {
  const m = /^Exit code:\s*(-?\d+)/im.exec(content || '');
  if (!m) return null;
  const n = Number.parseInt(m[1], 10);
  return Number.isFinite(n) ? n : null;
}

export function extractFailureSummary(content: string, maxChars = 280): string {
  const lines = (content || '')
    .replace(/\r\n/g, '\n')
    .split('\n')
    .map((l) => l.trim())
    .filter(Boolean);
  // Prefer specific exception / assertion / failure lines
  const specific = lines.find((l) =>
    /(?:AssertionError|IndexError|TypeError|ValueError|SyntaxError|KeyError|ModuleNotFoundError|Cannot find module|is not recognized|FAIL|not ok|timed out|denied by user|MISMATCH)/i.test(
      l
    )
  );
  if (specific) return specific.slice(0, maxChars);
  const stderrIdx = lines.findIndex((l) => l === 'STDERR:');
  if (stderrIdx >= 0 && lines[stderrIdx + 1]) {
    return lines.slice(stderrIdx + 1, stderrIdx + 3).join(' | ').slice(0, maxChars);
  }
  const nonHeader = lines.filter((l) => !/^Exit code:/i.test(l) && l !== 'STDOUT:');
  return (nonHeader.slice(0, 3).join(' | ') || lines[0] || 'Check failed').slice(0, maxChars);
}

function extractStdoutBody(content: string): string {
  const m = /STDOUT:\n([\s\S]*?)(?:\n\nSTDERR:|$)/i.exec(content || '');
  if (m) return m[1].trim();
  return (content || '')
    .replace(/^Exit code:\s*-?\d+.*$/im, '')
    .trim();
}

export function classifyVerificationOutcome(params: {
  toolName: string;
  rawArgs: string;
  content: string;
  isError: boolean;
  denied?: boolean;
}): {
  outcome: VerificationOutcomeKind;
  exitCode: number | null;
  passed: boolean;
  failureSummary: string | null;
  uncertaintyNote: string | null;
} {
  const { content, isError, denied } = params;
  const exitCode = parseExitCode(content);

  if (denied || DENIED_RX.test(content)) {
    return {
      outcome: 'denied',
      exitCode,
      passed: false,
      failureSummary: extractFailureSummary(content),
      uncertaintyNote: null,
    };
  }
  if (TIMEOUT_RX.test(content)) {
    return {
      outcome: 'timeout',
      exitCode,
      passed: false,
      failureSummary: extractFailureSummary(content),
      uncertaintyNote: 'Check timed out before finishing; outcome is incomplete.',
    };
  }
  if (MISSING_DEP_RX.test(content)) {
    return {
      outcome: 'missing_dependency',
      exitCode,
      passed: false,
      failureSummary: extractFailureSummary(content),
      uncertaintyNote: 'Missing runtime or dependency prevented the check from executing.',
    };
  }
  if (UNAVAILABLE_RX.test(content) && isError) {
    return {
      outcome: 'tool_unavailable',
      exitCode,
      passed: false,
      failureSummary: extractFailureSummary(content),
      uncertaintyNote: null,
    };
  }
  if (isError || (exitCode !== null && exitCode !== 0)) {
    return {
      outcome: 'assertion_failed',
      exitCode,
      passed: false,
      failureSummary: extractFailureSummary(content),
      uncertaintyNote: null,
    };
  }
  if (ASSERTION_FAIL_RX.test(content)) {
    return {
      outcome: 'assertion_failed',
      exitCode,
      passed: false,
      failureSummary: extractFailureSummary(content),
      uncertaintyNote: null,
    };
  }

  // Exit 0 (or non-error verification tool output): require objective check evidence in stdout (never rawArgs — SEC-011)
  const stdoutBody = extractStdoutBody(content);
  const hasPassEvidence =
    params.toolName === 'sympy_compute' ||
    params.toolName === 'run_workspace_tests' ||
    PASS_EVIDENCE_RX.test(stdoutBody);

  // Guard against scripts that merely print "hello" or exit 0 with empty stdout
  if (!stdoutBody && exitCode === 0) {
    return {
      outcome: 'exit_zero_unverified',
      exitCode: 0,
      passed: false,
      failureSummary: null,
      uncertaintyNote: 'Command exited 0 with empty output and no explicit assertion/check evidence.',
    };
  }
  if (!hasPassEvidence && exitCode === 0) {
    return {
      outcome: 'exit_zero_unverified',
      exitCode: 0,
      passed: false,
      failureSummary: null,
      uncertaintyNote:
        'Command exited 0 without explicit pass/assertion or independent cross-check output.',
    };
  }

  return {
    outcome: 'passed',
    exitCode: exitCode ?? 0,
    passed: true,
    failureSummary: null,
    uncertaintyNote: null,
  };
}

const VERIFICATION_SHELL_RX =
  /\b(?:test|pytest|vitest|unittest|check|verify|assert|python|node|npm\s+test|pnpm\s+test|cargo\s+test|go\s+test|dotnet\s+test|tsc|svelte-check|sympy|grade)\b/i;

export function isVerificationToolCall(toolName: string, rawArgs: string): boolean {
  if (toolName === 'run_workspace_tests' || toolName === 'sympy_compute') return true;
  if (toolName !== 'exec_shell_command') return false;
  try {
    const parsed = JSON.parse(rawArgs || '{}') as { command?: string };
    return typeof parsed.command === 'string' && VERIFICATION_SHELL_RX.test(parsed.command);
  } catch {
    return VERIFICATION_SHELL_RX.test(rawArgs || '');
  }
}

export function deriveVerificationStatus(state: VerificationState): VerificationStatus {
  const nonStale = state.checks.filter((c) => !c.stale);
  const latest = state.checks.at(-1) ?? null;

  if (
    latest &&
    !latest.stale &&
    (latest.outcome === 'denied' ||
      latest.outcome === 'timeout' ||
      latest.outcome === 'missing_dependency' ||
      latest.outcome === 'tool_unavailable')
  ) {
    return 'blocked';
  }
  if (state.blockedReason && nonStale.length === 0) {
    return 'blocked';
  }
  if (nonStale.some((c) => c.outcome === 'assertion_failed' || c.outcome === 'error')) {
    return 'failed';
  }
  if (nonStale.some((c) => c.outcome === 'uncertain')) {
    return 'unverified';
  }
  if (state.filesModified.length > 0 && nonStale.length === 0) {
    return 'unverified';
  }
  if (nonStale.length === 0) {
    return 'unverified';
  }
  if (
    nonStale.some((c) => c.outcome === 'exit_zero_unverified') ||
    Boolean(state.uncertaintyNote && !nonStale.some((c) => c.outcome === 'passed'))
  ) {
    return 'partially_checked';
  }
  if (nonStale.every((c) => c.outcome === 'passed')) {
    return 'passed';
  }
  return 'partially_checked';
}

export function recordFileMutation(
  state: VerificationState,
  relPath: string,
  sha256After?: string | null
): VerificationState {
  const nextRev = state.candidateRevision + 1;
  const filesModified = state.filesModified.includes(relPath)
    ? [...state.filesModified]
    : [...state.filesModified, relPath];
  const nextChecks = state.checks.map((c) =>
    c.candidateRevision < nextRev ? { ...c, stale: true } : c
  );
  const next: VerificationState = {
    ...state,
    candidateRevision: nextRev,
    filesModified,
    checks: nextChecks,
    blockedReason: null,
    unverifiedChanges: true,
    pendingDeliverables: state.pendingDeliverables,
  };
  void sha256After;
  next.status = deriveVerificationStatus(next);
  return next;
}

export interface RecordCheckResult {
  state: VerificationState;
  record: VerificationCheckRecord;
  duplicate: boolean;
  noProgress: boolean;
  repairExhausted: boolean;
  guidanceMessage: string | null;
}

export function recordVerificationCheck(
  state: VerificationState,
  input: {
    toolName: string;
    commandOrInput: string;
    rawArgs: string;
    content: string;
    isError: boolean;
    denied?: boolean;
    cwd: string;
    runtime?: string;
    fileHashes: Record<string, string>;
    evidenceArtifactId: string | null;
    summary: string;
    scopeNote?: string | null;
  }
): RecordCheckResult {
  const inputHash = hashVerificationInput(input.commandOrInput, input.toolName);
  const duplicate = state.checks.some(
    (c) => c.inputHash === inputHash && c.candidateRevision === state.candidateRevision
  );

  const classified = classifyVerificationOutcome({
    toolName: input.toolName,
    rawArgs: input.rawArgs,
    content: input.content,
    isError: input.isError,
    denied: input.denied,
  });

  const prevNonBlockedFail = [...state.checks]
    .reverse()
    .find((c) => c.outcome === 'assertion_failed' || c.outcome === 'error');

  // Repair accounting:
  // - Initial implementation edits made before any failed check leave repairsUsed = 0.
  // - The first failing check inside the managed run is the baseline failure (still 0 repairs used).
  // - Each distinct post-failure candidateRevision checked consumes 1 repair (1..maxRepairs).
  const hasPriorFailure = state.checks.some(
    (c) => c.outcome === 'assertion_failed' || c.outcome === 'error'
  );
  const editedSinceLastCheck = state.checks.some(
    (c) => c.candidateRevision < state.candidateRevision
  );
  let repairsUsed = state.repairsUsed;
  if (
    hasPriorFailure &&
    editedSinceLastCheck &&
    !duplicate &&
    classified.outcome !== 'denied' &&
    classified.outcome !== 'missing_dependency' &&
    classified.outcome !== 'timeout' &&
    classified.outcome !== 'tool_unavailable'
  ) {
    // Only increment once per distinct post-failure revision checked
    const revAlreadyCounted = state.checks.some(
      (c) => c.candidateRevision === state.candidateRevision
    );
    if (!revAlreadyCounted) {
      repairsUsed = Math.min(state.maxRepairs, repairsUsed + 1);
    }
  }

  const noProgress =
    !classified.passed &&
    Boolean(prevNonBlockedFail) &&
    prevNonBlockedFail!.candidateRevision < state.candidateRevision &&
    Boolean(classified.failureSummary) &&
    prevNonBlockedFail!.failureSummary === classified.failureSummary;

  const record: VerificationCheckRecord = {
    attempt: state.checks.length + 1,
    checkId: `chk_${crypto.randomUUID().replace(/-/g, '').slice(0, 10)}`,
    toolName: input.toolName,
    commandOrInput: input.commandOrInput.slice(0, 300),
    inputHash,
    candidateRevision: state.candidateRevision,
    fileHashes: { ...input.fileHashes },
    environment: { cwd: input.cwd, ...(input.runtime ? { runtime: input.runtime } : {}) },
    outcome: classified.outcome,
    exitCode: classified.exitCode,
    passed: classified.passed,
    summary: input.summary.slice(0, 240),
    failureSummary: classified.failureSummary,
    evidenceArtifactId: input.evidenceArtifactId,
    stale: false,
    createdAt: new Date().toISOString(),
  };

  const nextChecks = [...state.checks, record];
  const verifiedChecks = nextChecks
    .filter((c) => c.passed && !c.stale)
    .map((c) => c.summary);
  const failedChecks = nextChecks
    .filter((c) => !c.passed && !c.stale && c.outcome !== 'exit_zero_unverified')
    .map((c) => c.failureSummary ?? c.summary);
  const remainingRepairs = Math.max(0, state.maxRepairs - repairsUsed);
  const repairExhausted =
    !classified.passed &&
    (classified.outcome === 'assertion_failed' || classified.outcome === 'error') &&
    repairsUsed >= state.maxRepairs &&
    hasPriorFailure;

  const next: VerificationState = {
    ...state,
    repairsUsed,
    remainingRepairs,
    checks: nextChecks,
    verifiedChecks,
    failedChecks,
    unverifiedChanges: state.filesModified.length > 0 && !classified.passed,
    blockedReason:
      classified.outcome === 'denied' ||
      classified.outcome === 'timeout' ||
      classified.outcome === 'missing_dependency' ||
      classified.outcome === 'tool_unavailable'
        ? classified.failureSummary ?? classified.outcome
        : null,
    uncertaintyNote: input.scopeNote ?? classified.uncertaintyNote ?? null,
    lastCheckedAt: record.createdAt,
  };
  next.status = deriveVerificationStatus(next);

  let guidanceMessage: string | null = null;
  if (classified.outcome === 'denied') {
    guidanceMessage =
      '[Verification blocked: action was denied by user. Do NOT try a workaround or alternate path around this permission denial; report clearly what is blocked.]';
  } else if (classified.outcome === 'missing_dependency') {
    guidanceMessage =
      '[Verification blocked: missing dependency/runtime detected. Do NOT fabricate a pass; report the missing requirement.]';
  } else if (classified.outcome === 'timeout') {
    guidanceMessage =
      '[Verification blocked: check timed out (distinct from failed assertion). Report the timeout and evidence artifact.]';
  } else if (duplicate) {
    guidanceMessage =
      '[Verification notice: identical check already ran against unchanged files (revision ' +
      state.candidateRevision +
      '). Make a targeted change or conclude instead of repeating it.]';
  } else if (repairExhausted) {
    guidanceMessage = `[Verification repair limit reached (${repairsUsed}/${state.maxRepairs} repairs used). Stop making further edits and report the exact failure summary and evidence artifact.]`;
  } else if (noProgress) {
    guidanceMessage = `[Verification no-progress warning: failure summary repeated after edit ("${classified.failureSummary}"). Re-examine root cause or stop and report remaining uncertainty (${remainingRepairs} repair(s) left).]`;
  } else if (classified.outcome === 'exit_zero_unverified') {
    guidanceMessage =
      '[Verification caution: command exited 0 without explicit assertion or cross-check evidence. Status is "partially_checked" — add a concrete check/assertion if exactness matters.]';
  } else if (classified.passed && next.status === 'passed') {
    guidanceMessage = `[Verification check passed on revision ${state.candidateRevision}. If all requested deliverables are complete, stop calling tools and write your final answer.]`;
  }

  return { state: next, record, duplicate, noProgress, repairExhausted, guidanceMessage };
}
