interface Waiter {
  runId: string;
  priority: number;
  enqueuedAt: number;
  resolve: (release: () => void) => void;
  reject: (err: Error) => void;
  cleanupAbort?: () => void;
}

/**
 * Single-slot inference scheduler matching llama-server's `-np 1` constraint.
 * Prioritizes interactive work with aging to avoid starving queued background runs,
 * and releases the slot immediately when waiting on tools or human decisions.
 */
export class InferenceQueue {
  private readonly maxConcurrent: number;
  private activeRunId: string | null = null;
  private activeCount = 0;
  private waiters: Waiter[] = [];

  constructor(maxConcurrent = 1) {
    this.maxConcurrent = Math.max(1, maxConcurrent);
  }

  stats(): { activeCount: number; queuedCount: number; activeRunId: string | null } {
    return {
      activeCount: this.activeCount,
      queuedCount: this.waiters.length,
      activeRunId: this.activeRunId,
    };
  }

  acquire(runId: string, priority = 0, signal?: AbortSignal): Promise<() => void> {
    if (signal?.aborted) {
      return Promise.reject(createAbortError('Inference queue wait aborted.'));
    }

    if (this.activeCount < this.maxConcurrent) {
      this.activeCount++;
      this.activeRunId = runId;
      return Promise.resolve(this.makeReleaser(runId));
    }

    return new Promise<() => void>((resolve, reject) => {
      const waiter: Waiter = {
        runId,
        priority,
        enqueuedAt: Date.now(),
        resolve,
        reject,
      };

      if (signal) {
        const onAbort = () => {
          const idx = this.waiters.indexOf(waiter);
          if (idx !== -1) this.waiters.splice(idx, 1);
          reject(createAbortError('Inference queue wait aborted.'));
        };
        signal.addEventListener('abort', onAbort, { once: true });
        waiter.cleanupAbort = () => signal.removeEventListener('abort', onAbort);
      }

      this.waiters.push(waiter);
    });
  }

  private makeReleaser(runId: string): () => void {
    let released = false;
    return () => {
      if (released) return;
      released = true;
      this.activeCount = Math.max(0, this.activeCount - 1);
      if (this.activeRunId === runId) {
        this.activeRunId = null;
      }
      this.pump();
    };
  }

  private pump(): void {
    while (this.activeCount < this.maxConcurrent && this.waiters.length > 0) {
      const now = Date.now();
      // Effective score = priority + 1 point per 10 seconds waited (prevents starvation)
      let bestIdx = 0;
      let bestScore = -Infinity;
      for (let i = 0; i < this.waiters.length; i++) {
        const w = this.waiters[i];
        const ageBonus = (now - w.enqueuedAt) / 10_000;
        const score = w.priority + ageBonus;
        if (score > bestScore) {
          bestScore = score;
          bestIdx = i;
        }
      }
      const next = this.waiters.splice(bestIdx, 1)[0];
      next.cleanupAbort?.();
      this.activeCount++;
      this.activeRunId = next.runId;
      next.resolve(this.makeReleaser(next.runId));
    }
  }
}

function createAbortError(message: string): Error {
  const err = new Error(message);
  err.name = 'AbortError';
  return err;
}
