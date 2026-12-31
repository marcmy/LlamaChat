import type { InferenceClient, InferenceEvent, Message } from '../../../ui/lib/harness/dist/index.js';

/**
 * A model copies what it did before: after some steps without reasoning it gives none for the rest of the run.
 * Asking for it does not last, as the model copies having ignored that as well. So the service begins the
 * thought and the model goes on with it, for as long as many of the steps in sight were silent.
 * Measured with a local model on synthetic long jobs.
 */
export const THOUGHT_START = 'Let me think this through.';

/**
 * Up to agent9.8.12 the beginning ended in a space. The model writes a space as part of the word after it, so what
 * fits after a loose one is a digit: such thoughts began with a number and went on about something made up, and the
 * steps after them copied it. They stay in the run's record, but the model is not given them again.
 */
const MADE_UP = /^Let me think this through\. \d/;

/** The message as the model may read it. It depends on this message alone, so what was read before stays the same. */
export function withoutMadeUpThought<T extends object>(message: T): T {
  const { reasoning_content: thought } = message as Stored;
  if (typeof thought !== 'string' || !MADE_UP.test(thought)) return message;
  const kept = { ...message };
  delete (kept as Stored).reasoning_content;
  return kept;
}

/** Steps looked back at. */
const WINDOW = 40;
/** From this share of silent steps on, the model tends to go on without reasoning. */
const SILENT_SHARE = 0.2;

type Stored = { role?: unknown; reasoning_content?: unknown };

const hasReasoning = (m: Stored): boolean => typeof m.reasoning_content === 'string' && m.reasoning_content.trim() !== '';

/** `hasReasonedBefore`: the run had reasoning at some time, though a compaction may have taken it away. */
export function needsThoughtBegun(messages: readonly object[], hasReasonedBefore: boolean): boolean {
  const all = messages as readonly Stored[];
  // an unfinished answer is gone on with as it is
  if (all.at(-1)?.role === 'assistant') return false;
  const steps = all.filter((m) => m.role === 'assistant');
  if (!hasReasonedBefore && !steps.some(hasReasoning)) return false;
  const seen = steps.slice(-WINDOW);
  const silent = seen.filter((m) => !hasReasoning(m)).length;
  return silent >= 2 && (silent >= seen.length * SILENT_SHARE || seen.slice(-2).every((m) => !hasReasoning(m)));
}

/** The client with thoughts begun where `isNeeded` says so. A server that refuses such a request gets the plain one. */
export function beginThoughts(client: InferenceClient, isNeeded: (messages: readonly Message[]) => boolean): InferenceClient {
  let refused = false;
  return {
    async *stream(req): AsyncGenerator<InferenceEvent> {
      if (refused || !isNeeded(req.messages)) return yield* client.stream(req);

      const begun = { role: 'assistant', content: '', reasoning_content: THOUGHT_START } as Message;
      let answered = false;
      let thought = false;
      try {
        for await (const ev of client.stream({ ...req, messages: [...req.messages, begun] })) {
          answered = true;
          // the server sends only what comes after the beginning
          if (ev.type === 'reasoning' && !thought) {
            thought = true;
            yield { type: 'reasoning', delta: THOUGHT_START };
          }
          yield ev;
        }
        return;
      } catch (error) {
        if (answered || req.signal?.aborted || !(error instanceof Error) || !error.message.startsWith('HTTP 400')) throw error;
        refused = true;
      }
      yield* client.stream(req);
    },
  };
}
