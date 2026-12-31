import { TOOL_ATTEMPT_STATUS, type ToolAttemptRecord } from './types.ts';

type Stored = Record<string, unknown> & { role?: unknown };
type Call = { id: string; function?: { name?: string } };

const callsOf = (m: Stored | undefined): Call[] => (Array.isArray(m?.tool_calls) ? (m.tool_calls as Call[]) : []);
const text = (v: unknown): string => (typeof v === 'string' ? v : '');

function endedWith(name: string, attempt: ToolAttemptRecord | undefined): string {
  switch (attempt?.status) {
    case TOOL_ATTEMPT_STATUS.COMPLETED:
      return `${name} finished just before the job was paused, and its output was not kept (${attempt.resultSummary ?? 'no summary'}). Do not repeat it unless you need the output.`;
    case TOOL_ATTEMPT_STATUS.DENIED:
      return `${name} was denied by the user.`;
    case undefined:
    case TOOL_ATTEMPT_STATUS.INTENDED:
    case TOOL_ATTEMPT_STATUS.WAITING_APPROVAL:
    case TOOL_ATTEMPT_STATUS.APPROVED:
      return `${name} was not run: the job was paused first. Call it again if it is still needed.`;
    default:
      return `${name} was stopped when the job was paused. It may have done part or all of its work: check what is there before you repeat it.`;
  }
}

/**
 * The history of a run that stopped in the middle of a step, so that a model can go on from it. The model server
 * refuses a history that ends with a call without its result, or with two unfinished answers. No call is repeated.
 */
export function settleHistory(
  messages: readonly unknown[],
  attemptFor: (toolCallId: string) => ToolAttemptRecord | undefined
): { messages: unknown[]; closed: string[]; changed: boolean } {
  const next = [...messages] as Stored[];
  const closed: string[] = [];
  let changed = false;

  const at = next.findLastIndex((m) => callsOf(m).length > 0);
  if (at >= 0) {
    let end = at + 1;
    while (next[end]?.role === 'tool') end++;
    const answered = new Set(next.slice(at + 1).filter((m) => m.role === 'tool').map((m) => m.tool_call_id));
    const missing = callsOf(next[at]).filter((c) => !answered.has(c.id));
    next.splice(
      end,
      0,
      ...missing.map((c) => ({
        role: 'tool',
        tool_call_id: c.id,
        content: endedWith(c.function?.name ?? 'This call', attemptFor(c.id)),
      }))
    );
    closed.push(...missing.map((c) => c.id));
    changed = missing.length > 0;
  }

  // A thought stopped twice: the second part goes on where the first one ended
  while (
    next.length > 1 &&
    next.slice(-2).every((m) => m.role === 'assistant' && callsOf(m).length === 0 && !Array.isArray(m.content))
  ) {
    const [first, second] = next.splice(-2);
    const reasoning = text(first.reasoning_content) + text(second.reasoning_content);
    next.push({
      ...first,
      content: text(first.content) + text(second.content),
      ...(reasoning ? { reasoning_content: reasoning } : {}),
    });
    changed = true;
  }
  return { messages: next, closed, changed };
}
