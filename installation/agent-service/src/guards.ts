import crypto from 'node:crypto';

export type ErrorClass =
  | 'transient_network'
  | 'schema_error'
  | 'missing_dependency'
  | 'stale_file'
  | 'permission_denied'
  | 'tool_unavailable'
  | 'quota_exceeded'
  | 'plan_mode_blocked'
  | 'outcome_unknown'
  | 'unknown';

export function classifyToolError(message: string): ErrorClass {
  const lower = (message || '').toLowerCase();
  if (lower.includes('outcome_unknown')) return 'outcome_unknown';
  if (lower.includes('blocked by plan mode')) return 'plan_mode_blocked';
  if (lower.includes('stale file detected')) return 'stale_file';
  if (lower.includes('quota exceeded') || lower.includes('storage quota')) return 'quota_exceeded';
  if (lower.includes('denied by user') || lower.includes('escapes workspace boundary')) {
    return 'permission_denied';
  }
  if (
    lower.includes('econnreset') ||
    lower.includes('etimedout') ||
    lower.includes('econnrefused') ||
    lower.includes('socket hang up') ||
    lower.includes('http 429') ||
    lower.includes('http 502') ||
    lower.includes('http 503') ||
    lower.includes('http 504') ||
    lower.includes('fetch failed')
  ) {
    return 'transient_network';
  }
  if (
    lower.includes('unavailable') ||
    lower.includes('unknown tool') ||
    lower.includes('not loaded') ||
    lower.includes('disabled tool')
  ) {
    return 'tool_unavailable';
  }
  if (
    lower.includes('module not found') ||
    lower.includes('cannot find module') ||
    lower.includes('is not recognized as an internal or external command') ||
    lower.includes('enoent') ||
    lower.includes('no module named')
  ) {
    return 'missing_dependency';
  }
  if (
    lower.includes('invalid') ||
    lower.includes('required') ||
    lower.includes('must be') ||
    lower.includes('json') ||
    lower.includes('schema')
  ) {
    return 'schema_error';
  }
  return 'unknown';
}

function stableSortValue(val: unknown): unknown {
  if (Array.isArray(val)) return val.map(stableSortValue);
  if (val && typeof val === 'object') {
    const sorted: Record<string, unknown> = {};
    for (const k of Object.keys(val as Record<string, unknown>).sort()) {
      sorted[k] = stableSortValue((val as Record<string, unknown>)[k]);
    }
    return sorted;
  }
  return val;
}

export function normalizeToolSignature(
  toolName: string,
  unwrappedTarget: string | null,
  rawArgs: string
): string {
  const key = unwrappedTarget ?? toolName;
  let canonicalArgs = (rawArgs || '{}').trim();
  try {
    const parsed: unknown = JSON.parse(canonicalArgs);
    canonicalArgs = JSON.stringify(stableSortValue(parsed));
  } catch {
    canonicalArgs = canonicalArgs.replace(/\s+/g, ' ');
  }
  return `${key}::${canonicalArgs}`;
}

export function hashOutput(text: string): string {
  return crypto.createHash('sha256').update(text || '', 'utf8').digest('hex').slice(0, 16);
}

/**
 * Bounds failing desktop and Tor Browser calls. The loop detector only counts calls in a row, so a model that
 * looks around between attempts could repeat the same failing launch for as long as it liked.
 *
 * A call is refused, not sent, once it failed twice unchanged, or once its tool failed five times running.
 * Only evidence lifts that: an action that succeeded, or an answer from the user. Reading the screen again
 * does not. Five unsent calls of one tool pause the run and ask the user.
 */
export class RepeatedFailureGuard {
  static readonly SAME_CALL = 2;
  static readonly SAME_TOOL = 5;
  static readonly UNSENT = 5;
  private readonly calls = new Map<string, number>();
  private readonly tools = new Map<string, number>();
  private readonly unsent = new Map<string, number>();

  refusal(toolName: string, signature: string): string | null {
    const same = this.calls.get(signature) ?? 0;
    if (same >= RepeatedFailureGuard.SAME_CALL) {
      return `Not sent: this exact ${toolName} call already failed ${same} times. Read its last error and change the arguments, or use a different tool. If nothing fits, stop and tell the user what failed.`;
    }
    const failed = this.tools.get(toolName) ?? 0;
    if (failed >= RepeatedFailureGuard.SAME_TOOL) {
      return `Not sent: ${toolName} failed ${failed} times in a row. Stop using it for now, and tell the user what you tried and the last error. Do not switch to shell commands for this.`;
    }
    return null;
  }

  /** Counts a call that was not sent. The result asks for a pause once a tool collected too many. */
  recordUnsent(toolName: string): LoopGuardResult | null {
    const count = (this.unsent.get(toolName) ?? 0) + 1;
    this.unsent.set(toolName, count);
    if (count < RepeatedFailureGuard.UNSENT) return null;
    return {
      action: 'pause',
      count,
      pattern: 'repeat',
      message: `Paused: ${toolName} was called ${count} times in ways that cannot work. Choose a different approach, continue once, or cancel.`,
    };
  }

  record(toolName: string, signature: string, outcome: { isError: boolean; changedState: boolean }): void {
    if (outcome.isError) {
      this.calls.set(signature, (this.calls.get(signature) ?? 0) + 1);
      this.tools.set(toolName, (this.tools.get(toolName) ?? 0) + 1);
      return;
    }
    this.tools.delete(toolName);
    this.calls.delete(signature);
    this.unsent.delete(toolName);
    if (outcome.changedState) this.reset();
  }

  reset(): void {
    this.calls.clear();
    this.tools.clear();
    this.unsent.clear();
  }
}

export interface LoopRecordEntry {
  signature: string;
  isError: boolean;
  errorClass: ErrorClass;
  outputHash: string;
  progressMarker?: string | null;
}

export interface LoopGuardResult {
  action: 'none' | 'warn' | 'require_strategy' | 'pause';
  count: number;
  pattern: 'repeat' | 'cycle';
  message?: string;
}

/**
 * Detects stuck repeating failures and 2-step alternating failure cycles while
 * exempting legitimate progressing builds, polling, and pagination calls whose
 * output hash or progress marker advances cleanly.
 */
export class StuckLoopDetector {
  readonly warnAt: number;
  readonly strategyAt: number;
  readonly pauseAt: number;
  private readonly history: LoopRecordEntry[] = [];
  private failedStrategyCount = 0;

  constructor(opts: { warnAt?: number; strategyAt?: number; pauseAt?: number } = {}) {
    this.warnAt = Math.max(2, opts.warnAt ?? 3);
    this.strategyAt = Math.max(this.warnAt + 1, opts.strategyAt ?? 5);
    this.pauseAt = Math.max(this.strategyAt + 1, opts.pauseAt ?? 7);
  }

  failedStrategies(): number {
    return this.failedStrategyCount;
  }

  resetAfterOverride(): void {
    this.history.length = 0;
  }

  record(entry: LoopRecordEntry): LoopGuardResult {
    const prev = this.history[this.history.length - 1];
    // Progressing non-error call (e.g. pagination/build log/polling) resets streak cleanly
    if (
      prev &&
      !entry.isError &&
      prev.signature === entry.signature &&
      (prev.outputHash !== entry.outputHash ||
        (entry.progressMarker && entry.progressMarker !== prev.progressMarker))
    ) {
      this.history.length = 0;
      this.history.push(entry);
      return { action: 'none', count: 0, pattern: 'repeat' };
    }

    this.history.push(entry);
    if (this.history.length > 32) {
      this.history.shift();
    }

    // Check consecutive equivalent calls with identical output (or repeated errors)
    let repeatCount = 1;
    for (let i = this.history.length - 2; i >= 0; i--) {
      const cur = this.history[i];
      const sameSig = cur.signature === entry.signature;
      const sameOutput = cur.outputHash === entry.outputHash;
      const bothErr = cur.isError && entry.isError && cur.errorClass === entry.errorClass;
      if (sameSig && (sameOutput || bothErr)) {
        repeatCount++;
      } else {
        break;
      }
    }

    // Check 2-step alternating cycle: A, B, A, B, A, B...
    let cyclePairs = 0;
    const len = this.history.length;
    if (len >= 4) {
      const a = this.history[len - 1];
      const b = this.history[len - 2];
      if (a.signature !== b.signature && (a.isError || b.isError)) {
        let idx = len - 1;
        while (idx >= 1) {
          const curA = this.history[idx];
          const curB = this.history[idx - 1];
          if (
            curA.signature === a.signature &&
            curA.outputHash === a.outputHash &&
            curB.signature === b.signature &&
            curB.outputHash === b.outputHash
          ) {
            cyclePairs++;
            idx -= 2;
          } else {
            break;
          }
        }
      }
    }
    const cycleTotal = cyclePairs * 2;

    if (repeatCount >= this.pauseAt) {
      this.failedStrategyCount++;
      return {
        action: 'pause',
        count: repeatCount,
        pattern: 'repeat',
        message: `Paused after ${repeatCount} equivalent failed/unchanged calls to ${entry.signature.split('::')[0]}. Choose a different approach, continue once, or cancel.`,
      };
    }
    if (cycleTotal >= this.pauseAt - 1 && cyclePairs >= 3) {
      this.failedStrategyCount++;
      return {
        action: 'pause',
        count: cycleTotal,
        pattern: 'cycle',
        message: `Paused after detecting an alternating 2-step failure cycle (${cyclePairs} cycles). Choose how to proceed.`,
      };
    }

    if (repeatCount === this.strategyAt) {
      this.failedStrategyCount++;
      return {
        action: 'require_strategy',
        count: repeatCount,
        pattern: 'repeat',
        message: `[Loop Guard] ${repeatCount} equivalent attempts produced no progress. Stop repeating this call and try a genuinely different strategy (or ask the user with ask_user_question).`,
      };
    }
    if (cyclePairs === 2 && cycleTotal >= 4) {
      return {
        action: 'require_strategy',
        count: cycleTotal,
        pattern: 'cycle',
        message: `[Loop Guard] Detected an alternating 2-step failure cycle (${cyclePairs}x). Switch strategy before retrying.`,
      };
    }

    if (repeatCount === this.warnAt) {
      return {
        action: 'warn',
        count: repeatCount,
        pattern: 'repeat',
        message: `[Loop Guard] This call has failed or returned unchanged output ${repeatCount} times. Re-check assumptions before retrying.`,
      };
    }

    return { action: 'none', count: repeatCount, pattern: 'repeat' };
  }
}
