/**
 * What each active run is doing right now, and how long its stages take. All of it lives in memory
 * and is numbers and names: no prompt, reply, argument or picture ever reaches it.
 *
 * Durations come from the monotonic clock, so a changed system time cannot distort them.
 */

export type RunStage =
  | 'starting'
  | 'compacting'
  | 'queued'
  | 'processing_prompt'
  | 'reasoning'
  | 'responding'
  | 'preparing_tool'
  | 'checking_permission'
  | 'waiting_approval'
  | 'waiting_input'
  | 'executing_tool'
  | 'processing_result';

export interface ContextUsage {
  prompt_n: number;
  cache_n: number;
  predicted_n: number;
}

/** What a run has cost so far, over all its requests. */
export interface RunTotals extends ContextUsage {
  requests: number;
  prompt_ms: number;
  predicted_ms: number;
}

export interface RunActivitySnapshot {
  runId: string;
  stage: RunStage;
  toolName: string | null;
  turn: number;
  turnSeq: number;
  stageMs: number;
  idleMs: number;
  prompt: { cached: number; processed: number; total: number } | null;
  context: ContextUsage | null;
  totals: RunTotals;
  notice: { code: string; message: string } | null;
}

const WINDOW = 200;
const PROMPT_PUBLISH_MS = 400;

export interface MetricSummary {
  count: number;
  last: number;
  avg: number;
  p50: number;
  p95: number;
}

/** The last values of each measurement. Averages and percentiles are over that window. */
export class PerformanceStats {
  private readonly series = new Map<string, { count: number; values: number[] }>();

  record(name: string, value: number | null | undefined): void {
    if (typeof value !== 'number' || !Number.isFinite(value) || value < 0) return;
    const entry = this.series.get(name) ?? { count: 0, values: [] };
    entry.count++;
    entry.values.push(value);
    if (entry.values.length > WINDOW) entry.values.shift();
    this.series.set(name, entry);
  }

  summary(): Record<string, MetricSummary> {
    const out: Record<string, MetricSummary> = {};
    for (const [name, { count, values }] of this.series) {
      const sorted = [...values].sort((a, b) => a - b);
      const at = (p: number) => sorted[Math.min(sorted.length - 1, Math.floor(p * sorted.length))];
      out[name] = {
        count,
        last: round(values[values.length - 1]),
        avg: round(values.reduce((sum, v) => sum + v, 0) / values.length),
        p50: round(at(0.5)),
        p95: round(at(0.95)),
      };
    }
    return out;
  }
}

function round(value: number): number {
  return Math.round(value * 10) / 10;
}

interface NoticeRule {
  afterMs: number;
  code: string;
  message: string;
}

/**
 * After how long without any sign of progress a stage is worth a notice. Nothing is stopped: a long
 * thought or a big prompt that still moves never gets here.
 */
const NOTICE_RULES: Partial<Record<RunStage, NoticeRule>> = {
  compacting: {
    afterMs: 180_000,
    code: 'compaction_slow',
    message: 'Summarizing the earlier conversation is taking long. It goes on by itself; you can also cancel the run.',
  },
  queued: {
    afterMs: 60_000,
    code: 'model_busy',
    message: 'Another request is using the model. This run continues as soon as it is free.',
  },
  processing_prompt: {
    afterMs: 90_000,
    code: 'prompt_slow',
    message:
      'The model has not reported progress on the prompt for a while. Many pictures can take minutes to read again. You can wait, or cancel the run.',
  },
  reasoning: {
    afterMs: 90_000,
    code: 'model_silent',
    message: 'The model has sent nothing for a while. You can wait, or cancel the run and continue from here.',
  },
  responding: {
    afterMs: 90_000,
    code: 'model_silent',
    message: 'The model has sent nothing for a while. You can wait, or cancel the run and continue from here.',
  },
  preparing_tool: {
    afterMs: 60_000,
    code: 'tool_not_sent',
    message: 'The model started a tool call and has sent nothing since. The tool has not run yet.',
  },
  checking_permission: {
    afterMs: 15_000,
    code: 'permission_check_slow',
    message: 'Finding out which app the action would reach is taking long. Nothing has been done yet.',
  },
  executing_tool: {
    afterMs: 120_000,
    code: 'tool_slow',
    message: 'The tool is still running and has not answered. Cancel the run if it should have finished by now.',
  },
};
const DESKTOP_TOOL_NOTICE_MS = 20_000;

export class RunActivity {
  readonly stats = new PerformanceStats();
  readonly runId: string;
  private readonly publish: (snapshot: RunActivitySnapshot) => void;
  private readonly now: () => number;
  private stage: RunStage = 'starting';
  private toolName: string | null = null;
  private turn = 0;
  private turnSeq = 0;
  private stageAt: number;
  private progressAt: number;
  private publishedAt = 0;
  private prompt: RunActivitySnapshot['prompt'] = null;
  private context: ContextUsage | null;
  private totals: RunTotals;

  constructor(params: {
    runId: string;
    publish: (snapshot: RunActivitySnapshot) => void;
    /** The run's stored timings, so a resumed run goes on from its last measurement. */
    timings?: Record<string, unknown> | null;
    now?: () => number;
  }) {
    this.runId = params.runId;
    this.publish = params.publish;
    this.now = params.now ?? (() => performance.now());
    this.stageAt = this.progressAt = this.now();
    this.context = usageOf(params.timings);
    const stored = (params.timings?.totals ?? {}) as Partial<RunTotals>;
    this.totals = {
      requests: stored.requests ?? 0,
      prompt_n: stored.prompt_n ?? 0,
      cache_n: stored.cache_n ?? 0,
      predicted_n: stored.predicted_n ?? 0,
      prompt_ms: stored.prompt_ms ?? 0,
      predicted_ms: stored.predicted_ms ?? 0,
    };
  }

  startTurn(turn: number, seq: number): void {
    this.turn = turn;
    this.turnSeq = seq;
  }

  enter(stage: RunStage, toolName: string | null = null): void {
    const at = this.now();
    if (stage !== this.stage || toolName !== this.toolName) {
      this.stage = stage;
      this.toolName = toolName;
      this.stageAt = at;
      this.prompt = null;
      this.progressAt = at;
      this.send(at);
      return;
    }
    this.progressAt = at;
  }

  /** Something arrived: the stage moves, however slowly. */
  progress(): void {
    this.progressAt = this.now();
  }

  promptProgress(progress: { cache?: number; processed?: number; total?: number }): void {
    const at = this.now();
    this.progressAt = at;
    this.prompt = {
      cached: progress.cache ?? 0,
      processed: progress.processed ?? 0,
      total: progress.total ?? 0,
    };
    if (this.prompt.total > 0) {
      this.context = {
        cache_n: this.prompt.cached,
        prompt_n: Math.max(0, this.prompt.total - this.prompt.cached),
        predicted_n: 0,
      };
    }
    if (at - this.publishedAt >= PROMPT_PUBLISH_MS) this.send(at);
  }

  /** The server's own count of a finished request. */
  requestDone(timings: Record<string, unknown> | null | undefined): void {
    const usage = usageOf(timings);
    if (!usage) return;
    const ms = (key: string) => (typeof timings?.[key] === 'number' ? (timings[key] as number) : 0);
    this.context = usage;
    this.totals.requests++;
    this.totals.prompt_n += usage.prompt_n;
    this.totals.cache_n += usage.cache_n;
    this.totals.predicted_n += usage.predicted_n;
    this.totals.prompt_ms += ms('prompt_ms');
    this.totals.predicted_ms += ms('predicted_ms');
    this.stats.record('prompt_ms', ms('prompt_ms'));
    this.stats.record('generation_ms', ms('predicted_ms'));
    this.stats.record('prompt_fresh_tokens', usage.prompt_n);
    this.stats.record('prompt_cached_tokens', usage.cache_n);
    this.stats.record('generated_tokens', usage.predicted_n);
    this.send(this.now());
  }

  getTotals(): RunTotals {
    return { ...this.totals };
  }

  getStage(): RunStage {
    return this.stage;
  }

  snapshot(): RunActivitySnapshot {
    const at = this.now();
    const idleMs = Math.round(at - this.progressAt);
    return {
      runId: this.runId,
      stage: this.stage,
      toolName: this.toolName,
      turn: this.turn,
      turnSeq: this.turnSeq,
      stageMs: Math.round(at - this.stageAt),
      idleMs,
      prompt: this.prompt,
      context: this.context,
      totals: this.getTotals(),
      notice: this.noticeAfter(idleMs),
    };
  }

  /** Repeated while the run is active, so a client can tell a quiet run from a dead connection. */
  tick(): void {
    this.send(this.now());
  }

  private noticeAfter(idleMs: number): RunActivitySnapshot['notice'] {
    const rule = NOTICE_RULES[this.stage];
    if (!rule) return null;
    const afterMs =
      this.stage === 'executing_tool' && this.toolName?.startsWith('computer_')
        ? DESKTOP_TOOL_NOTICE_MS
        : rule.afterMs;
    return idleMs >= afterMs ? { code: rule.code, message: rule.message } : null;
  }

  private send(at: number): void {
    this.publishedAt = at;
    this.publish(this.snapshot());
  }
}

function usageOf(timings: Record<string, unknown> | null | undefined): ContextUsage | null {
  const count = (key: string) => (typeof timings?.[key] === 'number' ? (timings[key] as number) : 0);
  const usage = { prompt_n: count('prompt_n'), cache_n: count('cache_n'), predicted_n: count('predicted_n') };
  return usage.prompt_n + usage.cache_n > 0 ? usage : null;
}
