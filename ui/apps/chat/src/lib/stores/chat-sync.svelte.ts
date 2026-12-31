/**
 * chatSyncStore - Runs the shared chats
 *
 * The engine (`services/chat-sync`) does the merging. This decides when it runs, tells the lists and the
 * open chat what changed, and fetches a chat's messages when it is opened. One tab of a browser syncs;
 * the others tell it when they wrote something, and hear from it what came in. Sharing is turned on in
 * Settings on the PC; until then this only listens for that. For browsers on this PC: a phone keeps no
 * chats and uses `directChatsStore`.
 */

import { agenticStore } from './agentic/index.svelte.ts';
import { chatStore } from './chat/index.svelte.ts';
import { managedAgentStore } from './chat/managed-agent.svelte.ts';
// direct imports between stores, not via the barrel, to avoid circular deps
import { conversationsStore } from './conversations/index.svelte.ts';
import { groupsStore } from './groups.svelte.ts';
import { STORAGE_APP_NAME } from '#lib/constants/index.ts';
import {
	ChatSyncEngine,
	type ChatTables,
	type SyncApplied,
	type SyncHead
} from '#lib/services/chat-sync/engine.ts';
import { chatSyncState } from '#lib/services/chat-sync/state.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import { isPageOnThisPc } from '#lib/utils/agent-service-url.ts';
import { toast } from 'svelte-sonner';

const NAME = `${STORAGE_APP_NAME}-sync`;
const PUSH_DELAY_MS = 1500;
/** While an answer keeps being written, it is sent at least this often. */
const PUSH_MAX_DELAY_MS = 5000;
const RETRY_MIN_MS = 5000;
const RETRY_MAX_MS = 60_000;
const BUSY_RETRY_MS = 2000;

type TabMessage =
	| { kind: 'applied'; applied: SyncApplied }
	| { kind: 'dirty' }
	| { kind: 'sharing'; isSharing: boolean };

class ChatSyncStore {
	/** Messages too large to share stay on their device; the chats they are in. */
	chatsWithTooLarge = $state(0);
	/** Whether the last attempt to sync failed. */
	hasFailed = $state(false);
	isSyncing = $state(false);

	private channel: BroadcastChannel | null = null;
	private dirtySince = 0;
	private engine: ChatSyncEngine | null = null;
	private isAgain = false;
	private isContending = false;
	private isLeading = false;
	private retryMs = RETRY_MIN_MS;
	private running: Promise<void> | null = null;
	private timer: ReturnType<typeof setTimeout> | undefined;
	private unsubscribe: (() => void) | null = null;

	private waiting: SyncApplied | null = null;

	/** Called once, when the stores start. */
	async initialize(): Promise<void> {
		if (!isPageOnThisPc()) return;

		const client = managedAgentStore.serviceClient;

		this.engine = new ChatSyncEngine({
			api: {
				changes: (after) => client.getChatChanges(after),
				head: () => client.getSharedChats(),
				messages: (conv, after) => client.getChatMessages(conv, after),
				push: (store, rows) => client.pushChats(store, rows)
			},
			db: DatabaseService.tables as unknown as ChatTables,
			isOpen: (convId) => conversationsStore.activeConversation?.id === convId,
			name: NAME,
			onApplied: (applied) => {
				this.tell({ applied, kind: 'applied' });
				void this.show(applied);
			},
			onDirty: () => {
				if (this.isLeading) this.schedule(PUSH_DELAY_MS);
				else this.tell({ kind: 'dirty' });
			}
		});

		try {
			if (await this.engine.isKnownDevice()) {
				chatSyncState.isSharing = true;
				this.engine.watch();
			}
		} catch (error) {
			console.error('Shared chats: this browser cannot keep track of them', error);

			return;
		}

		DatabaseService.loadMessages = (convIds) => this.load(convIds);

		if ('BroadcastChannel' in globalThis) {
			this.channel = new BroadcastChannel(NAME);
			this.channel.onmessage = ({ data }: MessageEvent<TabMessage>) => this.hear(data);
		}

		document.addEventListener('visibilitychange', () => {
			if (document.visibilityState === 'visible') {
				void this.contend();
				this.reconnect();
			}
		});
		window.addEventListener('online', () => this.reconnect());
		void this.contend();
	}

	/** Brings the lists and the open chat up to date with the database. */
	async show(applied: SyncApplied): Promise<void> {
		if (this.waiting) {
			this.waiting.changed.push(...applied.changed);
			this.waiting.deleted.push(...applied.deleted);
			this.waiting.groups ||= applied.groups;

			return;
		}

		const openId = conversationsStore.activeConversation?.id;
		const isOpenAffected =
			openId !== undefined && [...applied.changed, ...applied.deleted].includes(openId);

		// an answer being written here holds on to the messages on screen
		if (isOpenAffected && (chatStore.isChatLoading(openId) || agenticStore.isRunning(openId))) {
			this.waiting = {
				changed: [...applied.changed],
				deleted: [...applied.deleted],
				groups: applied.groups
			};
			setTimeout(() => {
				const waiting = this.waiting!;

				this.waiting = null;
				void this.show(waiting);
			}, BUSY_RETRY_MS);

			return;
		}

		try {
			if (applied.groups) await groupsStore.reload();

			if (applied.changed.length > 0) await conversationsStore.loadConversations();

			if (applied.deleted.length > 0)
				await conversationsStore.dropDeletedElsewhere(applied.deleted);

			if (
				openId &&
				applied.changed.includes(openId) &&
				conversationsStore.activeConversation?.id === openId
			) {
				await conversationsStore.reloadActiveConversation();
			}

			if (applied.changed.some((id) => chatStore.activity.isRemote(id))) {
				await chatStore.syncRemoteRunningStreams();
			}
		} catch (error) {
			console.error('Shared chats: could not show what changed', error);
		}
	}

	/** Syncs until this tab closes. One tab at a time. */
	private async contend(): Promise<void> {
		if (this.isContending) return;

		this.isContending = true;

		const lead = () =>
			new Promise<void>(() => {
				this.isLeading = true;
				this.listen();
			});

		try {
			if (navigator.locks) await navigator.locks.request(`${NAME}-leader`, lead);
			else await lead();
		} finally {
			this.isContending = false;
		}
	}

	private hear(message: TabMessage): void {
		if (message.kind === 'dirty') {
			this.schedule(PUSH_DELAY_MS);
		} else if (message.kind === 'sharing') {
			chatSyncState.isSharing = message.isSharing;

			// what this tab writes counts as well
			if (message.isSharing) this.engine?.watch();
		} else {
			void this.show(message.applied);
		}
	}

	private later(work: () => void): void {
		clearTimeout(this.timer);
		this.timer = setTimeout(() => {
			if (this.isLeading) work();
		}, this.retryMs);
		this.retryMs = Math.min(this.retryMs * 2, RETRY_MAX_MS);
	}

	/** The PC says when something changed; what changed is asked for. */
	private listen(): void {
		this.unsubscribe?.();
		this.unsubscribe = managedAgentStore.serviceClient.subscribeSharedChats({
			onEvent: (head) => {
				this.retryMs = RETRY_MIN_MS;
				this.setSharing(head);

				if (head.enabled) this.run();
			},
			onLost: () => {
				this.unsubscribe = null;
				this.later(() => this.listen());
			}
		});
	}

	private async load(convIds: string[]): Promise<void> {
		try {
			await this.engine?.load(convIds);
		} catch (error) {
			toast.error('The messages of this chat are on the PC, which cannot be reached right now.');

			throw error;
		}
	}

	private reconnect(): void {
		if (!this.isLeading) return;

		this.retryMs = RETRY_MIN_MS;

		if (this.unsubscribe) this.schedule(0);
		else this.listen();
	}

	private run(): void {
		if (this.running) {
			this.isAgain = true;

			return;
		}

		this.dirtySince = 0;
		this.isSyncing = true;
		this.running = this.engine!.run()
			.then(() => {
				this.hasFailed = false;
				this.retryMs = RETRY_MIN_MS;
			})
			.catch((error) => {
				console.warn('Shared chats: not in sync yet', error);
				this.hasFailed = true;
				this.isAgain = false;
				this.later(() => (this.unsubscribe ? this.run() : this.listen()));
			})
			.finally(() => {
				this.chatsWithTooLarge = this.engine!.tooLarge.size;
				this.isSyncing = false;
				this.running = null;

				if (this.isAgain) {
					this.isAgain = false;
					this.run();
				}
			});
	}

	private schedule(delay: number): void {
		// not connected: what is noted goes out once the PC is back
		if (!this.isLeading || !this.unsubscribe || !chatSyncState.isSharing) return;

		const now = Date.now();

		this.dirtySince ||= now;
		clearTimeout(this.timer);
		this.timer = setTimeout(
			() => this.run(),
			Math.max(0, Math.min(delay, this.dirtySince + PUSH_MAX_DELAY_MS - now))
		);
	}

	private setSharing(head: SyncHead): void {
		chatSyncState.isSharing = head.enabled;
		this.tell({ isSharing: head.enabled, kind: 'sharing' });
	}

	private tell(message: TabMessage): void {
		this.channel?.postMessage(message);
	}
}

export const chatSyncStore = new ChatSyncStore();
