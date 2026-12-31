import { DRAFT_SAVE_DELAY_MS } from '#lib/constants/index.ts';
import { draftMessagesStore, mergeReturnedMessage } from '#lib/stores/chat/drafts.svelte.ts';
import type { DatabaseMessageExtra } from '#lib/types/index.ts';
import { afterNavigate, beforeNavigate } from '$app/navigation';
import { onDestroy, onMount, untrack } from 'svelte';

interface UseDraftMessagesOptions {
	getChatId: () => string | undefined;
	getMessage: () => string;
	getFiles: () => ChatUploadedFile[];
	getAttachments: () => DatabaseMessageExtra[];
	setMessage: (message: string) => void;
	setFiles: (files: ChatUploadedFile[]) => void;
	setAttachments: (attachments: DatabaseMessageExtra[]) => void;
}

export function useDraftMessages(options: UseDraftMessagesOptions) {
	// The conversation whose text is in the form. During a navigation the route names the next
	// one while the form still holds this one's text.
	let shownChatId = untrack(options.getChatId);
	/** The text as last saved or restored. */
	let savedMessage = '';
	let saveTimer: ReturnType<typeof setTimeout> | undefined;

	function cancelSave() {
		clearTimeout(saveTimer);
		saveTimer = undefined;
	}

	/** Saves the typed text if a change is waiting for it. */
	function flushSave() {
		if (saveTimer === undefined) return;

		cancelSave();
		savedMessage = options.getMessage();
		draftMessagesStore.saveText(shownChatId, savedMessage);
	}

	function restoreDraft() {
		const draft = draftMessagesStore.getDraftMessage(shownChatId);

		cancelSave();
		savedMessage = draft.message;
		options.setMessage(draft.message);
		options.setFiles(draft.files);
		options.setAttachments(draft.extras ?? []);
	}

	onMount(() => {
		const draft = draftMessagesStore.getDraftMessage(shownChatId);

		if (draft.message || draft.files.length > 0 || (draft.extras?.length ?? 0) > 0) {
			restoreDraft();
		}
	});

	// Typed text is saved for after a reload shortly after it changes, and at once when the page
	// goes away: a phone may never bring a hidden one back
	$effect(() => {
		if (options.getMessage() === savedMessage) cancelSave();
		else saveTimer ??= setTimeout(flushSave, DRAFT_SAVE_DELAY_MS);
	});

	onMount(() => {
		const onHidden = () => document.hidden && flushSave();

		window.addEventListener('pagehide', flushSave);
		document.addEventListener('visibilitychange', onHidden);

		return () => {
			window.removeEventListener('pagehide', flushSave);
			document.removeEventListener('visibilitychange', onHidden);
		};
	});

	onDestroy(cancelSave);

	beforeNavigate(() => {
		cancelSave();
		savedMessage = options.getMessage();
		draftMessagesStore.saveDraftMessage(
			shownChatId,
			options.getMessage(),
			options.getFiles(),
			options.getAttachments()
		);
	});

	afterNavigate((navigation) => {
		shownChatId = options.getChatId();

		if (navigation?.from != null) restoreDraft();
	});

	// a queued message handed back to the conversation on screen (its run was
	// stopped or failed) goes in front of whatever is being typed
	$effect(() => {
		const chatId = options.getChatId();

		if (!draftMessagesStore.hasReturnedMessage(chatId)) return;

		untrack(() => {
			const returned = draftMessagesStore.takeReturnedMessage(chatId);

			if (!returned) return;

			options.setMessage(mergeReturnedMessage(returned, options.getMessage()));
			options.setAttachments([...returned.extras, ...options.getAttachments()]);
		});
	});

	function clearDraft() {
		cancelSave();
		savedMessage = '';
		draftMessagesStore.clearDraftMessage(shownChatId);
	}

	return { clearDraft };
}
