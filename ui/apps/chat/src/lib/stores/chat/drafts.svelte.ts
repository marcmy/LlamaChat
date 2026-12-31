/**
 * DraftMessagesStore - Per-conversation input drafts
 *
 * Keeps in-memory drafts (message text + files) keyed by conversation id,
 * plus a dedicated key for the new-chat screen, so the input box restores
 * its content when switching conversations.
 *
 * The text alone is kept in local storage too, each conversation under a key of
 * its own, so it survives a reload or a closed browser. It stays in this
 * browser: no sync, export or log takes it. Files and other attachments are
 * in memory only.
 *
 * A message queued while a conversation was busy comes back here when its
 * turn never comes (the run was stopped or failed), so it can be edited and
 * sent again instead of being lost.
 */

import {
	DRAFT_LOCALSTORAGE_KEY_PREFIX,
	DRAFT_SAVED_MAX_CHARS,
	DRAFT_SAVED_MAX_COUNT,
	NEW_CHAT_DRAFT_KEY
} from '#lib/constants/index.ts';
import type { DatabaseMessageExtra } from '#lib/types/index.ts';
import { browser } from '$app/env';
import { SvelteMap } from 'svelte/reactivity';

interface DraftMessage {
	message: string;
	files: ChatUploadedFile[];
	/** Attachments already processed for sending, e.g. those of a returned queued message. */
	extras?: DatabaseMessageExtra[];
}

interface ReturnedMessage {
	message: string;
	extras: DatabaseMessageExtra[];
}

interface SavedText {
	message: string;
	/** When it was saved: the oldest go first when there are too many. */
	savedAt: number;
}

function readSavedText(storageKey: string): SavedText | null {
	try {
		const saved = JSON.parse(localStorage.getItem(storageKey) ?? 'null') as SavedText | null;

		return typeof saved?.message === 'string' && saved.message ? saved : null;
	} catch {
		return null;
	}
}

/** Puts a returned message in front of what the input box already holds. */
export function mergeReturnedMessage(returned: ReturnedMessage, message: string): string {
	return [returned.message, message].filter((part) => part.trim()).join('\n\n');
}

class DraftMessagesStore {
	private drafts = new Map<string, DraftMessage>();
	/** Reactive: queued messages handed back to the input box of the conversation on screen. */
	private returned = new SvelteMap<string, ReturnedMessage>();

	clearDraftMessage(chatId: string | undefined): void {
		const key = chatId ?? NEW_CHAT_DRAFT_KEY;

		this.drafts.delete(key);
		this.saveText(chatId, '');
	}

	/** Forgets what was typed in conversations that are gone. */
	forgetConversations(chatIds: string[]): void {
		for (const chatId of chatIds) {
			this.clearDraftMessage(chatId);
			this.returned.delete(chatId);
		}
	}

	getDraftMessage(chatId: string | undefined): DraftMessage {
		const key = chatId ?? NEW_CHAT_DRAFT_KEY;

		return (
			this.drafts.get(key) ?? {
				files: [],
				message: (browser && readSavedText(DRAFT_LOCALSTORAGE_KEY_PREFIX + key)?.message) || ''
			}
		);
	}

	hasReturnedMessage(chatId: string | undefined): boolean {
		return !!chatId && this.returned.has(chatId);
	}

	/**
	 * Hands a queued message back to its conversation's input box. The input
	 * box on screen picks it up live (`displayed`); any other conversation gets
	 * it in its saved draft, restored when the conversation is opened.
	 */
	returnQueuedMessage(
		chatId: string,
		message: string,
		extras: DatabaseMessageExtra[] = [],
		displayed: boolean
	): void {
		if (displayed) {
			const prev = this.returned.get(chatId);

			this.returned.set(chatId, {
				extras: [...(prev?.extras ?? []), ...extras],
				message: prev ? mergeReturnedMessage(prev, message) : message
			});

			return;
		}

		const draft = this.getDraftMessage(chatId);

		this.saveDraftMessage(
			chatId,
			mergeReturnedMessage({ extras, message }, draft.message),
			draft.files,
			[...extras, ...(draft.extras ?? [])]
		);
	}

	saveDraftMessage(
		chatId: string | undefined,
		message: string,
		files: ChatUploadedFile[],
		extras: DatabaseMessageExtra[] = []
	): void {
		const key = chatId ?? NEW_CHAT_DRAFT_KEY;

		if (message || files.length > 0 || extras.length > 0) {
			this.drafts.set(key, { extras: [...extras], files: [...files], message });
		} else {
			this.drafts.delete(key);
		}

		this.saveText(chatId, message);
	}

	/** Saves the text typed so far for after a reload; an empty one removes what was saved. */
	saveText(chatId: string | undefined, message: string): void {
		if (!browser) return;

		const storageKey = DRAFT_LOCALSTORAGE_KEY_PREFIX + (chatId ?? NEW_CHAT_DRAFT_KEY);

		try {
			// one too long to keep must not leave an older version to come back
			if (!message || message.length > DRAFT_SAVED_MAX_CHARS) {
				localStorage.removeItem(storageKey);

				return;
			}

			this.makeRoomFor(storageKey, message.length);
			localStorage.setItem(
				storageKey,
				JSON.stringify({ message, savedAt: Date.now() } satisfies SavedText)
			);
		} catch {
			// storage is full or blocked: the text stays in the form and in memory
		}
	}

	/** Takes the queued message returned to `chatId`'s input box, if any. */
	takeReturnedMessage(chatId: string | undefined): ReturnedMessage | null {
		if (!chatId) return null;

		const returned = this.returned.get(chatId);

		if (!returned) return null;

		this.returned.delete(chatId);

		return returned;
	}

	/** Removes the oldest saved texts, until `length` characters under `storageKey` fit in. */
	private makeRoomFor(storageKey: string, length: number): void {
		const others = Object.keys(localStorage)
			.filter((key) => key.startsWith(DRAFT_LOCALSTORAGE_KEY_PREFIX) && key !== storageKey)
			.map((key) => ({ key, saved: readSavedText(key) }))
			.sort((a, b) => (b.saved?.savedAt ?? 0) - (a.saved?.savedAt ?? 0));

		let chars = length;

		for (const [index, { key, saved }] of others.entries()) {
			chars += saved?.message.length ?? 0;

			if (!saved || index + 1 >= DRAFT_SAVED_MAX_COUNT || chars > DRAFT_SAVED_MAX_CHARS) {
				localStorage.removeItem(key);
			}
		}
	}
}

export const draftMessagesStore = new DraftMessagesStore();
