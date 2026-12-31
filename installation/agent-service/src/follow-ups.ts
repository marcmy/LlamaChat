/**
 * What the user might say next to a finished run, asked of the model while it has nothing else to do. The request is
 * the run's own, its tools and parameters included, with one message more: the server has read all but that already.
 */

/** The page sends the same in Chat (`follow-ups.constants.ts`) and reads the suggestions out of the answer. */
export const FOLLOW_UPS_PROMPT =
  '[Not from a tool: a note from the app the user reads this in.] Below your reply the app can offer messages that the user sends with one click. Write the ones that the user is really likely to send next, as the user would write them: an answer to what you asked, or the obvious next step. That is often one or two, never more than four; do not fill up the list, and leave out questions that the user would have no reason to ask. If nothing is likely, write only: none. Each is specific to this conversation, at most 12 words, in the language of the user. If one is clearly the best next step, put it first and end it with (recommended). One per line and nothing else: no numbers, no introduction, no tool calls.';

/**
 * Who asks. A message of the user makes many chat templates leave out all thoughts before it, so that the server
 * reads nearly the whole run again, a minute for a long one. After a tool's result they stay. A template that
 * wants no result without a call gets the message of the user.
 */
export const FOLLOW_UPS_ASKED_BY = [
  { role: 'tool', tool_call_id: 'follow_ups', content: FOLLOW_UPS_PROMPT },
  { role: 'user', content: FOLLOW_UPS_PROMPT },
] as const;

/** A budget of 0 ends the thought at once. Thinking switched off would change the first line of the prompt, and with it all of it. */
export const FOLLOW_UPS_PARAMS = { max_tokens: 200, thinking_budget_tokens: 0 };

/** Runs whose answer is kept for the next one who looks at them. */
const MAX_KEPT = 20;

interface Request {
  answer: Promise<string>;
  stop: AbortController;
  viewers: number;
}

/** One request per run at a time, shared by everyone who looks at the run, and ended when nobody waits for it. */
export class FollowUps {
  private readonly requests = new Map<string, Request>();

  has(key: string): boolean {
    return this.requests.has(key);
  }

  /** The model is needed for a run. */
  stopAll(): void {
    for (const [key, request] of this.requests) {
      if (request.viewers > 0) this.requests.delete(key);
      request.stop.abort();
    }
  }

  async get(key: string, signal: AbortSignal, ask: (signal: AbortSignal) => Promise<string>): Promise<string> {
    let request = this.requests.get(key);

    if (!request) {
      const stop = new AbortController();
      request = { answer: ask(stop.signal), stop, viewers: 0 };
      this.requests.set(key, request);
      if (this.requests.size > MAX_KEPT) this.requests.delete(this.requests.keys().next().value!);
    }

    const { answer, stop } = request;
    const leave = () => {
      request.viewers--;
      if (request.viewers > 0) return;
      if (this.requests.get(key) === request) this.requests.delete(key);
      stop.abort();
    };

    request.viewers++;
    signal.addEventListener('abort', leave, { once: true });

    try {
      const text = await answer;
      if (!signal.aborted) request.viewers--;
      return text;
    } catch (error) {
      if (this.requests.get(key) === request) this.requests.delete(key);
      // stopped, by the viewer or for a run: there is nothing to suggest
      if (stop.signal.aborted) return '';
      throw error;
    } finally {
      signal.removeEventListener('abort', leave);
    }
  }
}
