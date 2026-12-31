/**
 * directChatsStore - A phone's use of the chats on the PC
 *
 * While the PC shares its chats, a page opened on another device keeps none itself: DatabaseService
 * hands everything to `DirectChats`. This sets that up as the page starts, passes on what other
 * devices change, tells the user when something cannot be saved, and moves chats this browser still has
 * from before. While sharing is off the page keeps its own chats, as any other browser does.
 */

import { agenticStore } from './agentic/index.svelte.ts';
import { chatStore } from './chat/index.svelte.ts';
import { managedAgentStore } from './chat/managed-agent.svelte.ts';
// direct imports between stores, not via the barrel, to avoid circular deps
import { chatSyncStore } from './chat-sync.svelte.ts';
import { conversationsStore } from './conversations/index.svelte.ts';
import { STORAGE_APP_NAME } from '#lib/constants/index.ts';
import {
	type ChatSyncApi,
	type ChatTables,
	type SyncHead
} from '#lib/services/chat-sync/engine.ts';
import { ChatMove } from '#lib/services/chat-sync/move.ts';
import { chatSyncState } from '#lib/services/chat-sync/state.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { DirectChats } from '#lib/services/direct-chats.ts';
import { isPageOnThisPc } from '#lib/utils/agent-service-url.ts';
import { toast } from 'svelte-sonner';

/** Whether this browser used the chats on the PC the last time, for when the PC does not answer. */
const FLAG = `${STORAGE_APP_NAME}.chatsOnPc`;
const NAME = `${STORAGE_APP_NAME}-sync`;
const START_TRIES = 3;
const TRY_AGAIN_MS = 1000;
/** A phone away from home gets no answer at all, not even an error. */
const ANSWER_WAIT_MS = 4000;
/** How long the first page waits for old chats to be sent; it goes on by itself after that. */
const UPLOAD_WAIT_MS = 6000;
const RETRY_MIN_MS = 1000;
const RETRY_MAX_MS = 30_000;
const TOLD_AFTER_MS = 4000;
const TOAST = { LEFT: 'chats-left', SAVING: 'chats-saving', SHARING: 'chats-sharing' } as const;
const isUsable = ({ direct, enabled }: SyncHead) => enabled && Boolean(direct);
const wait = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

class DirectChatsStore {
	private direct: DirectChats | null = null;
	private failingSince = 0;
	private move: ChatMove | null = null;
	private retryMs = RETRY_MIN_MS;
	private timer: ReturnType<typeof setTimeout> | undefined;
	private unsubscribe: (() => void) | null = null;
	private uploaded: Promise<boolean> | null = null;

	/** Called as the page starts, before the lists are read: decides where the chats are. */
	async prepare(): Promise<void> {
		if (isPageOnThisPc()) return;

		const head = await this.askPc();

		if (head) localStorage.setItem(FLAG, String(isUsable(head)));

		if (head ? !isUsable(head) : localStorage.getItem(FLAG) !== 'true') return;

		const client = managedAgentStore.serviceClient;
		const direct = new DirectChats({
			api: {
				changes: (after) => client.getChatChanges(after),
				head: () => client.getSharedChats(),
				messages: (conv, after) => client.getChatMessages(conv, after),
				texts: (query) => client.getChatTexts(query),
				write: (store, id, ops, isLeaving) => client.writeChats(store, id, ops, isLeaving)
			},
			onApplied: (applied) => void chatSyncStore.show(applied),
			onLoadFailed: () =>
				toast.error('The PC cannot be reached right now, and the chats are there.'),
			onRefused: () => toast.error('Part of this chat could not be saved on the PC.'),
			onSaving: (isFailing) => this.tellSaving(isFailing)
		});

		this.direct = direct;
		DatabaseService.direct = direct;
		chatSyncState.isSharing = true;

		if (!head)
			return void toast.warning('The PC does not answer. Trying again…', { id: TOAST.SAVING });

		const api: ChatSyncApi = {
			changes: (after) => client.getChatChanges(after),
			head: () => client.getSharedChats(),
			messages: (conv, after) => client.getChatMessages(conv, after),
			push: (store, rows) => client.pushChats(store, rows)
		};

		this.move = new ChatMove({
			api,
			db: DatabaseService.tables as unknown as ChatTables,
			name: NAME
		});

		try {
			if (await this.move.isNeeded()) {
				this.uploaded = this.move.upload();
				await Promise.race([this.uploaded, wait(UPLOAD_WAIT_MS)]);
			}
		} catch (error) {
			console.warn('Chats on the PC: this phone could not send its own yet', error);
		}

		await direct.refresh().catch(() => {});
	}

	/** Called once the lists are shown. */
	start(): void {
		if (isPageOnThisPc()) return;

		this.listen();
		void this.clearMoved();

		document.addEventListener('visibilitychange', () => {
			if (document.visibilityState === 'visible') this.reconnect();
			else this.direct?.saveNow();
		});
		window.addEventListener('online', () => this.reconnect());
		window.addEventListener('pagehide', () => this.direct?.saveOnLeaving());
		window.addEventListener('beforeunload', (event) => {
			if (this.failingSince && this.direct?.hasUnsaved) event.preventDefault();
		});
	}

	private async askPc(): Promise<SyncHead | null> {
		for (let i = 0; i < START_TRIES; i++) {
			if (i > 0) await wait(TRY_AGAIN_MS);

			try {
				return await Promise.race([
					managedAgentStore.serviceClient.getSharedChats(),
					wait(ANSWER_WAIT_MS).then(() => Promise.reject(new Error('No answer')))
				]);
			} catch (error) {
				// an Agent Service without shared chats
				if ((error as { status?: number }).status === 404)
					return { enabled: false, seq: 0, store: null };
			}
		}

		return null;
	}

	private async clearMoved(): Promise<void> {
		try {
			if (!this.uploaded || !(await this.uploaded)) return;

			const left = await this.move!.clear();

			if (left > 0) {
				toast.warning(
					`${left} ${left === 1 ? 'chat' : 'chats'} could not be moved to the PC and will stay on this device. Turning off shared chats on the PC shows them here.`,
					{ duration: Infinity, id: TOAST.LEFT }
				);
			}
		} catch (error) {
			// they are still here, and sent the next time
			console.warn('Chats on the PC: this phone still has its own', error);
		}
	}

	private hear(head: SyncHead): void {
		this.retryMs = RETRY_MIN_MS;

		const { direct } = this;
		const isOtherStore = Boolean(direct?.storeId && head.store && head.store !== direct.storeId);

		// where the chats are has changed: the page starts again there
		if (isUsable(head) !== Boolean(direct) || isOtherStore) {
			localStorage.setItem(FLAG, String(isUsable(head)));
			this.startAgain(isUsable(head));

			return;
		}

		if (head.enabled && !direct) {
			toast.info('Close LlamaChat on the PC and start it again to see its chats here.', {
				duration: Infinity,
				id: TOAST.SHARING
			});

			return;
		}

		toast.dismiss(TOAST.SHARING);

		if (!direct) return;

		void direct.refresh().then(
			() => {
				if (direct.hasUnsaved) direct.saveNow();
				else this.tellSaving(false);
			},
			() => this.later()
		);
	}

	private isBusy(): boolean {
		const composer = document.querySelector('.cm-content');
		const hasText = Boolean(composer && !composer.querySelector('.cm-placeholder'));
		const openId = conversationsStore.activeConversation?.id;

		return (
			hasText ||
			chatStore.isAnyLoading ||
			Boolean(openId && agenticStore.isRunning(openId)) ||
			Boolean(this.direct?.hasUnsaved)
		);
	}

	private later(): void {
		clearTimeout(this.timer);
		this.timer = setTimeout(() => this.listen(), this.retryMs);
		this.retryMs = Math.min(this.retryMs * 2, RETRY_MAX_MS);
	}

	/** The PC says when something changed, and at once how things stand. */
	private listen(): void {
		clearTimeout(this.timer);
		this.unsubscribe?.();
		this.unsubscribe = managedAgentStore.serviceClient.subscribeSharedChats({
			onEvent: (head) => this.hear(head),
			onLost: () => {
				this.unsubscribe = null;
				this.later();
			}
		});
	}

	private reconnect(): void {
		this.retryMs = RETRY_MIN_MS;
		this.direct?.saveNow();
		// a connection the phone slept through may look open and be dead
		this.listen();
	}

	private startAgain(isSharing: boolean): void {
		if (!this.isBusy()) {
			this.direct?.close();
			location.reload();

			return;
		}

		toast.info(
			isSharing
				? 'The PC shares its chats now. Reload the page to see them.'
				: 'The PC does not share its chats any more. What you write now is not saved there.',
			{
				action: {
					label: 'Reload',
					onClick: () => {
						this.direct?.close();
						this.failingSince = 0;
						location.reload();
					}
				},
				duration: Infinity,
				id: TOAST.SHARING
			}
		);
	}

	private tellSaving(isFailing: boolean): void {
		if (!isFailing) {
			this.failingSince = 0;
			toast.dismiss(TOAST.SAVING);

			return;
		}

		this.failingSince ||= Date.now();

		// a short gap in the connection is nothing to tell
		if (Date.now() - this.failingSince >= TOLD_AFTER_MS) {
			toast.warning('Not saved on the PC yet. Keep this page open; it is tried again.', {
				duration: Infinity,
				id: TOAST.SAVING
			});
		}
	}
}

export const directChatsStore = new DirectChatsStore();
