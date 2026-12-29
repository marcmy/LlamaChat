import crypto from 'node:crypto';
import type { StallAdvisory, StallMetrics } from './types.ts';

const MAX_RAM_WINDOW_CHARS = 16_000;
const CHUNK_WINDOW_LEN = 420;
const MIN_STREAM_CHARS_FOR_CHECK = 6_000;
const REPEAT_SHINGLE_THRESHOLD = 0.85;
const REPEAT_WINDOW_COUNT = 6;

function shingleSet(text: string, k = 8): Set<string> {
  const tokens = text
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .trim()
    .split(' ')
    .filter(Boolean);
  const out = new Set<string>();
  if (tokens.length < k) {
    if (tokens.length > 0) out.add(tokens.join(' '));
    return out;
  }
  for (let i = 0; i <= tokens.length - k; i++) {
    out.add(tokens.slice(i, i + k).join(' '));
  }
  return out;
}

function jaccardSimilarity(a: Set<string>, b: Set<string>): number {
  if (a.size === 0 || b.size === 0) return 0;
  let inter = 0;
  const [small, big] = a.size <= b.size ? [a, b] : [b, a];
  for (const item of small) {
    if (big.has(item)) inter++;
  }
  const union = a.size + b.size - inter;
  return union === 0 ? 0 : inter / union;
}

/**
 * Observation-only conservative stall monitor.
 *
 * Key safety invariants:
 * - Rolling stream text lives strictly in RAM and is NEVER persisted to SQLite/events/logs.
 * - Length alone, "wait", "let me reconsider", or a single repeated phrase NEVER triggers.
 * - Never aborts an active stream, never injects fake tool results, never force-closes </think>,
 *   never lowers effort, and never discards work.
 * - Emits at most one gentle advisory per sustained no-progress streak at a safe turn boundary.
 */
export class StallObserver {
  private readonly startedAtMs: number;
  private ramTail = '';
  private nextRamCheckAt = MIN_STREAM_CHARS_FOR_CHECK;
  private totalRamCharsSeen = 0;
  private readonly seenActionSigs = new Set<string>();
  private readonly seenEvidenceHashes = new Set<string>();
  private noProgressStreak = 0;
  private advisoryIssuedForStreak = false;
  private lastTurnSig: string | null = null;
  private metrics: StallMetrics;

  constructor(startedAtMs = Date.now(), initial?: StallMetrics | null) {
    this.startedAtMs = startedAtMs;
    this.metrics = initial
      ? { ...initial, mode: 'observe' }
      : {
          mode: 'observe',
          elapsedMs: 0,
          promptTokens: 0,
          completionTokens: 0,
          reasoningTokens: 0,
          firstUsefulToolCallMs: null,
          turnCount: 0,
          repeatedActionCount: 0,
          changedInputCount: 0,
          newEvidenceCount: 0,
          testDeltaCount: 0,
          unresolvedBlockerCount: 0,
          inStreamLoopSignals: 0,
          boundaryAdvisoriesIssued: 0,
          lastProgressTurn: 0,
        };
  }

  getMetrics(): StallMetrics {
    this.metrics.elapsedMs = Math.max(0, Date.now() - this.startedAtMs);
    return { ...this.metrics };
  }

  resetAfterUserGuidance(): void {
    this.noProgressStreak = 0;
    this.advisoryIssuedForStreak = false;
    this.ramTail = '';
    this.nextRamCheckAt = this.totalRamCharsSeen + MIN_STREAM_CHARS_FOR_CHECK;
  }

  recordTimings(timings?: {
    prompt_n?: number;
    predicted_n?: number;
    reasoning_n?: number;
  } | null): void {
    if (!timings) return;
    if (typeof timings.prompt_n === 'number' && timings.prompt_n > 0) {
      this.metrics.promptTokens += timings.prompt_n;
    }
    if (typeof timings.predicted_n === 'number' && timings.predicted_n > 0) {
      this.metrics.completionTokens += timings.predicted_n;
    }
    if (typeof timings.reasoning_n === 'number' && timings.reasoning_n > 0) {
      this.metrics.reasoningTokens += timings.reasoning_n;
    }
  }

  /**
   * Observe streamed reasoning/text deltas in memory only (observation-only counter).
   * Returns true ONLY if sustained verbatim OR >=85% shingle-similar block repetition occurs
   * across >=6 consecutive 420-char windows (never triggered by length or "wait"/"reconsider").
   */
  observeStreamChunk(delta: string, kind: 'reasoning' | 'text'): boolean {
    if (!delta) return false;
    if (kind === 'reasoning') {
      this.totalRamCharsSeen += delta.length;
    }
    this.ramTail += delta;
    if (this.ramTail.length > MAX_RAM_WINDOW_CHARS) {
      this.ramTail = this.ramTail.slice(-MAX_RAM_WINDOW_CHARS);
    }
    if (this.totalRamCharsSeen < this.nextRamCheckAt) return false;
    this.nextRamCheckAt = this.totalRamCharsSeen + 1500;

    if (this.ramTail.length < CHUNK_WINDOW_LEN * REPEAT_WINDOW_COUNT) return false;
    const windows: string[] = [];
    for (let i = 0; i < REPEAT_WINDOW_COUNT; i++) {
      const end = this.ramTail.length - i * CHUNK_WINDOW_LEN;
      const start = Math.max(0, end - CHUNK_WINDOW_LEN);
      windows.push(this.ramTail.slice(start, end));
    }
    const baseShingles = shingleSet(windows[0], 8);
    if (baseShingles.size < 12) return false;

    let matching = 1;
    for (let i = 1; i < windows.length; i++) {
      const sim = jaccardSimilarity(baseShingles, shingleSet(windows[i], 8));
      if (sim >= REPEAT_SHINGLE_THRESHOLD) matching++;
    }
    if (matching >= REPEAT_WINDOW_COUNT - 1) {
      this.metrics.inStreamLoopSignals++;
      return true;
    }
    return false;
  }

  recordToolOutcome(input: {
    toolName: string;
    rawArgs: string;
    outputText: string;
    isError: boolean;
    hasTestDelta?: boolean;
    isBlocker?: boolean;
    isUsefulTool?: boolean;
  }): { madeProgress: boolean; repeatedAction: boolean } {
    if (
      input.isUsefulTool !== false &&
      this.metrics.firstUsefulToolCallMs === null &&
      !input.isError
    ) {
      this.metrics.firstUsefulToolCallMs = Math.max(0, Date.now() - this.startedAtMs);
    }

    const actionSig = crypto
      .createHash('sha256')
      .update(`${input.toolName}::${(input.rawArgs || '').trim()}`, 'utf8')
      .digest('hex')
      .slice(0, 16);
    const outHash = crypto
      .createHash('sha256')
      .update((input.outputText || '').slice(0, 8000), 'utf8')
      .digest('hex')
      .slice(0, 16);

    const repeatedAction = this.seenActionSigs.has(actionSig);
    if (repeatedAction) {
      this.metrics.repeatedActionCount++;
    } else {
      this.seenActionSigs.add(actionSig);
      this.metrics.changedInputCount++;
    }

    const newEvidence = !input.isError && !this.seenEvidenceHashes.has(outHash);
    if (newEvidence) {
      this.seenEvidenceHashes.add(outHash);
      this.metrics.newEvidenceCount++;
    }

    if (input.hasTestDelta) {
      this.metrics.testDeltaCount++;
    }
    if (input.isBlocker) {
      this.metrics.unresolvedBlockerCount++;
    }

    const madeProgress = (!repeatedAction && !input.isError) || newEvidence || Boolean(input.hasTestDelta);
    if (madeProgress) {
      this.noProgressStreak = 0;
      this.advisoryIssuedForStreak = false;
      this.metrics.lastProgressTurn = this.metrics.turnCount;
    }
    return { madeProgress, repeatedAction };
  }

  /**
   * Safe turn-boundary evaluation. Issues ONE gentle advisory only after >=3
   * consecutive turns with sustained repetition and zero new evidence/input changes.
   */
  evaluateTurnBoundary(input: {
    turn: number;
    madeProgressThisTurn: boolean;
    repeatedThisTurn: boolean;
    turnSignature?: string;
    hasSkills?: boolean;
  }): StallAdvisory | null {
    this.metrics.turnCount = Math.max(this.metrics.turnCount, input.turn);
    this.metrics.elapsedMs = Math.max(0, Date.now() - this.startedAtMs);

    const sameTurnSig =
      Boolean(input.turnSignature) && input.turnSignature === this.lastTurnSig;
    this.lastTurnSig = input.turnSignature ?? null;

    if (input.madeProgressThisTurn) {
      this.noProgressStreak = 0;
      this.advisoryIssuedForStreak = false;
      this.metrics.lastProgressTurn = input.turn;
      return null;
    }

    if (input.repeatedThisTurn || sameTurnSig || this.metrics.inStreamLoopSignals > 0) {
      this.noProgressStreak++;
    }

    if (this.noProgressStreak >= 3 && !this.advisoryIssuedForStreak) {
      this.advisoryIssuedForStreak = true;
      this.metrics.boundaryAdvisoriesIssued++;
      const consultHint = input.hasSkills
        ? 'consult a relevant skill or doc source'
        : 'consult docs/source directly';
      return {
        id: `adv_${crypto.randomUUID().slice(0, 10)}`,
        turn: input.turn,
        reason: `No new evidence or changed inputs across ${this.noProgressStreak} recent turns.`,
        suggestion: `Consider running a smaller decisive check, ${consultHint}, or asking the user for missing information via ask_user_question.`,
        streamNote:
          'An active inference stream requires cancellation to change direction mid-stream; queued guidance applies on the next turn.',
        createdAt: new Date().toISOString(),
      };
    }

    return null;
  }
}
