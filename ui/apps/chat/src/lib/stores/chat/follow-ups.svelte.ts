/**
 * followUpsStore - What the user might say next, suggested after a reply
 *
 * Kept in memory only, per conversation, for the message they follow: once the conversation goes
 * on they are not shown any more. One request runs at a time and any message sent ends it, so a
 * suggestion never makes the user wait.
 */

import type { FollowUp } from '#lib/utils/follow-ups.ts';
import { SvelteMap } from 'svelte/reactivity';

class FollowUpsStore {
	/** Puts a picked suggestion in the text box; set by the screen that has one. */
	onPick: ((text: string) => void) | null = null;
	private readonly byConversation = new SvelteMap<string, { afterId: string; items: FollowUp[] }>();
	private request: AbortController | null = null;

	/** End the request at work, before the model is needed for something else. */
	cancel(): void {
		this.request?.abort();
		this.request = null;
	}

	dismiss(convId: string): void {
		this.byConversation.delete(convId);
	}

	/** The suggestions for a conversation whose last message is `lastMessageId`. */
	of(convId: string | undefined, lastMessageId: string | undefined): FollowUp[] {
		const found = convId ? this.byConversation.get(convId) : undefined;

		return found && found.afterId === lastMessageId ? found.items : [];
	}

	/** Ask `load` for suggestions that follow `afterId`. They are a bonus: a failure shows nothing. */
	async suggest(
		convId: string,
		afterId: string,
		load: (signal: AbortSignal) => Promise<FollowUp[]>
	): Promise<void> {
		this.cancel();

		const request = new AbortController();

		this.request = request;

		try {
			const items = await load(request.signal);

			if (!request.signal.aborted && items.length > 0) {
				this.byConversation.set(convId, { afterId, items });
			}
		} catch (error) {
			if (!request.signal.aborted) console.warn('[FollowUps] No suggestions:', error);
		} finally {
			if (this.request === request) this.request = null;
		}
	}
}

export const followUpsStore = new FollowUpsStore();
