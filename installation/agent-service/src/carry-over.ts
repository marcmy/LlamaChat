import { settleHistory } from './resume-history.ts';
import { RUN_STATUS, type RunRecord, type SteeringItemRecord, type ToolAttemptRecord } from './types.ts';

type Stored = Record<string, unknown> & { role?: unknown };

/** A run that nothing works on any more, so that its history is complete. */
const AT_REST: readonly string[] = [
  RUN_STATUS.COMPLETED,
  RUN_STATUS.FAILED,
  RUN_STATUS.CANCELLED,
  RUN_STATUS.PAUSED,
  RUN_STATUS.INTERRUPTED,
];

export function canCarryOver(previous: RunRecord | null, conversationId: string | null | undefined): previous is RunRecord {
  return previous !== null && Boolean(conversationId) && previous.conversationId === conversationId && AT_REST.includes(previous.status);
}

/**
 * The history for the next run of a conversation: all that the run before it read, thought and did, instead of
 * only the texts the chat shows. The system prompt is that of the new run, permissions are not part of a history.
 */
export function carryOver(params: {
  previous: RunRecord;
  attempts: readonly ToolAttemptRecord[];
  steering: readonly SteeringItemRecord[];
  /** What the chat shows, for its system prompt. */
  history: readonly unknown[];
  /** What was said in the chat since the previous run. */
  since: readonly unknown[];
}): unknown[] {
  const { previous, attempts, steering, history, since } = params;
  const system = (history as Stored[]).filter((m) => m.role === 'system').slice(0, 1);
  const done = settleHistory(
    (previous.messages as Stored[]).filter((m) => m.role !== 'system'),
    (id) => attempts.findLast((a) => a.toolCallId === id)
  ).messages;
  // sent to the run, but it ended before it read them
  const unread = steering
    .filter((item) => !item.consumed)
    .map((item) => ({
      role: 'user',
      content: item.parts?.length ? [{ type: 'text', text: item.content }, ...item.parts] : item.content,
    }));
  return [...system, ...done, ...unread, ...(since as Stored[]).filter((m) => m.role !== 'system')];
}
