/**
 * DirectChats - the chats on the PC, used from another device that keeps none itself
 *
 * What a phone's page shows is held in memory: the list, and the messages of the chats it opened. A
 * change is made there at once and sent to the PC field by field, so there are no two copies to merge.
 * What could not be sent yet is held and tried again. Each write has a name, so that one whose answer
 * was lost on the way is not done twice.
 */

import type { SyncApplied, SyncHead } from './chat-sync/engine.ts';
import { sharedBody, type SyncRow, type SyncRowKind } from './chat-sync/merge.ts';
import { MessageRole } from '#lib/enums/index.ts';
import type {
	DatabaseConversation,
	DatabaseMessage,
	ExportedConversation
} from '#lib/types/database.js';
import type { Group } from '#lib/types/groups.js';
import { findDescendantMessages } from '#lib/utils/branching.ts';
import { forkOf } from '#lib/utils/fork-conversation.ts';
import { uuid } from '#lib/utils/uuid.ts';

export interface DirectWriteOp {
	k: SyncRowKind;
	id: string;
	conv?: string;
	put?: Record<string, unknown>;
	set?: Record<string, unknown>;
	unset?: string[];
	del?: 1;
}

export interface DirectTextQuery {
	convs?: string[];
	from?: number;
	to?: number;
	find?: string;
	limit?: number;
}

export interface DirectChatsApi {
	changes(after: number): Promise<{ store: string; seq: number; more: boolean; rows: SyncRow[] }>;
	head(): Promise<SyncHead>;
	messages(
		conv: string,
		after: number
	): Promise<{ gone: boolean; rev: number; more: boolean; rows: SyncRow[] }>;
	texts(query: DirectTextQuery): Promise<{ rows: DatabaseMessage[] }>;
	write(
		store: string,
		id: string,
		ops: DirectWriteOp[],
		isLeaving?: boolean
	): Promise<{ from: number; seq: number; chats: Record<string, { was: number; rev: number }> }>;
}

export interface DirectChatsOptions {
	api: DirectChatsApi;
	/** Something another device did. */
	onApplied?: (applied: SyncApplied) => void;
	/** A chat could not be fetched. */
	onLoadFailed?: () => void;
	/** The PC took none of a change, and will not: it is too large, say. */
	onRefused?: () => void;
	/** How saving goes: whether something waits because the last try did not work. */
	onSaving?: (isFailing: boolean) => void;
}

interface OpenChat {
	messages: Map<string, DatabaseMessage>;
	/** The version up to which the messages are here. */
	rev: number;
	usedAt: number;
}

interface Write {
	id: string;
	ops: DirectWriteOp[];
}

const SAVE_DELAY_MS = 50;
/** An answer is written many times while it comes in. */
const TEXT_SAVE_DELAY_MS = 1200;
const RETRY_MIN_MS = 1000;
const RETRY_MAX_MS = 15_000;
const WRITE_ROWS = 500;
const WRITE_CHARS = 8 * 1024 * 1024;
/** What a browser still sends for a page that is being closed. */
const LEAVING_CHARS = 60_000;
const KEPT_CHATS = 8;
const keyOf = (k: SyncRowKind, id: string) => `${k}:${id}`;
const ids = (list: string[]) => list.filter((id) => typeof id === 'string' && id.length > 0);

/** `updates` as a write: a field set to undefined is one to remove. */
function fieldsOf(kind: SyncRowKind, updates: object): Pick<DirectWriteOp, 'set' | 'unset'> {
	return {
		set: structuredClone(sharedBody(kind, updates)),
		unset: Object.keys(updates).filter(
			(name) => (updates as Record<string, unknown>)[name] === undefined
		)
	};
}

function change<T extends object>(row: T, { set, unset }: DirectWriteOp): T {
	const next = { ...row, ...set } as Record<string, unknown>;

	for (const name of unset ?? []) delete next[name];

	return next as T;
}

export class DirectChats {
	/** Whether the list has been read from the PC. */
	isReady = false;

	private after = 0;
	private readonly chats = new Map<string, OpenChat>();
	private readonly conversations = new Map<string, DatabaseConversation>();
	private readonly groups = new Map<string, Group>();
	/** The chat of each message seen here. */
	private readonly home = new Map<string, string>();
	private isClosed = false;
	private readonly options: DirectChatsOptions;
	/** Not sent yet, by row; what is written twice before that is sent once. */
	private readonly pending = new Map<string, DirectWriteOp>();
	private queue: Promise<unknown> = Promise.resolve();
	private retryMs = RETRY_MIN_MS;
	private store = '';
	private timer: ReturnType<typeof setTimeout> | undefined;
	private timerAt = Infinity;
	/** On its way, or waiting to be tried again just as it is. */
	private readonly writes: Write[] = [];

	get hasUnsaved(): boolean {
		return this.writes.length > 0 || this.pending.size > 0;
	}

	get storeId(): string {
		return this.store;
	}

	async bulkDeleteConversations(convIds: string[]): Promise<void> {
		const gone = new Set(ids(convIds));

		for (const id of gone) this.reparent(id, gone);
		for (const id of gone) this.dropConversation(id);
	}

	async bulkSetConversationsArchived(convIds: string[], archived: boolean): Promise<void> {
		for (const id of ids(convIds)) await this.updateConversation(id, { archived });
	}

	async bulkToggleConversationPins(convIds: string[]): Promise<Map<string, boolean>> {
		const result = new Map<string, boolean>();

		for (const id of ids(convIds)) {
			const conversation = this.conversations.get(id);

			if (!conversation) continue;

			const pinned = !conversation.pinned;

			// a pinned chat shows under Pinned, which files no archived chat away
			await this.updateConversation(id, pinned ? { archived: undefined, pinned } : { pinned });
			result.set(id, pinned);
		}

		return result;
	}

	/** Stops everything; what was not saved is lost. */
	close(): void {
		this.isClosed = true;
		clearTimeout(this.timer);
	}

	constructor(options: DirectChatsOptions) {
		this.options = options;
	}

	async createConversation(
		name: string,
		fields?: Partial<Omit<DatabaseConversation, 'id' | 'name' | 'lastModified'>>
	): Promise<DatabaseConversation> {
		const conversation: DatabaseConversation = {
			currNode: '',
			id: uuid(),
			lastModified: Date.now(),
			name,
			...fields
		};

		this.addConversation(conversation);

		return conversation;
	}

	async createGroup(group: Group): Promise<Group> {
		this.groups.set(group.id, structuredClone(group));
		this.note({ id: group.id, k: 'g', put: { ...group } });

		return group;
	}

	async createMessageBranch(
		message: Omit<DatabaseMessage, 'id'>,
		parentId: string | null
	): Promise<DatabaseMessage> {
		await this.open(message.convId);
		this.expectParent(message.convId, parentId);

		const created: DatabaseMessage = {
			...message,
			children: [],
			id: uuid(),
			parent: parentId,
			toolCalls: message.toolCalls ?? ''
		};

		this.addMessage(created);
		await this.updateConversation(message.convId, { currNode: created.id });

		return created;
	}

	async createRootMessage(convId: string): Promise<string> {
		await this.open(convId);

		const id = uuid();

		this.addMessage({
			children: [],
			content: '',
			convId,
			id,
			parent: null,
			role: MessageRole.SYSTEM,
			timestamp: Date.now(),
			toolCalls: '',
			type: 'root'
		});

		return id;
	}

	async createSystemMessage(
		convId: string,
		content: string,
		parentId: string
	): Promise<DatabaseMessage> {
		await this.open(convId);
		this.expectParent(convId, parentId);

		const created: DatabaseMessage = {
			children: [],
			content,
			convId,
			id: uuid(),
			parent: parentId,
			role: MessageRole.SYSTEM,
			timestamp: Date.now(),
			type: MessageRole.SYSTEM
		};

		this.addMessage(created);

		return created;
	}

	async deleteConversation(id: string, options?: { deleteWithForks?: boolean }): Promise<void> {
		if (options?.deleteWithForks) {
			const found = [id];

			for (const parent of found) {
				for (const { forkedFromConversationId, id: fork } of this.conversations.values()) {
					if (forkedFromConversationId === parent && !found.includes(fork)) found.push(fork);
				}
			}

			for (const fork of found) this.dropConversation(fork);
		} else {
			this.reparent(id);
			this.dropConversation(id);
		}
	}

	async deleteGroup(id: string): Promise<void> {
		this.groups.delete(id);
		this.note({ del: 1, id, k: 'g' });

		for (const conversation of [...this.conversations.values()]) {
			if (conversation.groupId === id) {
				await this.updateConversation(conversation.id, { groupId: undefined });
			}
		}
	}

	async deleteMessage(messageId: string): Promise<void> {
		const convId = this.home.get(messageId);

		if (!convId) return;

		await this.open(convId);
		this.dropMessage(convId, messageId);
	}

	async deleteMessageCascading(convId: string, messageId: string): Promise<string[]> {
		await this.open(convId);

		const all = [...(this.chats.get(convId)?.messages.values() ?? [])];
		const gone = [messageId, ...findDescendantMessages(all, messageId)];

		for (const id of gone) this.dropMessage(convId, id);

		return gone;
	}

	async forkConversation(
		sourceId: string,
		atMessageId: string,
		options: { name: string; includeAttachments: boolean }
	): Promise<DatabaseConversation> {
		await this.open(sourceId);

		const source = this.conversations.get(sourceId);

		if (!source) throw new Error(`Source conversation ${sourceId} not found`);

		const { conv, messages } = forkOf(source, this.read(sourceId), atMessageId, options);

		this.addConversation(conv);
		for (const message of messages) this.addMessage(message);

		return conv;
	}

	async getAllConversations(): Promise<DatabaseConversation[]> {
		return structuredClone([...this.conversations.values()]).sort(
			(a, b) => b.lastModified - a.lastModified
		);
	}

	async getAllGroups(): Promise<Group[]> {
		return structuredClone([...this.groups.values()]).sort((a, b) => b.createdAt - a.createdAt);
	}

	async getConversation(id: string): Promise<DatabaseConversation | undefined> {
		return structuredClone(this.conversations.get(id));
	}

	async getConversationMessages(convId: string): Promise<DatabaseMessage[]> {
		await this.open(convId);

		return this.read(convId);
	}

	async getConversationsWithMessages(
		convIds: string[]
	): Promise<Map<string, ExportedConversation>> {
		const result = new Map<string, ExportedConversation>();

		for (const id of ids(convIds)) {
			const conv = await this.getConversation(id);

			if (conv) result.set(id, { conv, messages: await this.getConversationMessages(id) });
		}

		return result;
	}

	/** Of the chats that were opened here. */
	async getMessagesSince(timestamp: number): Promise<DatabaseMessage[]> {
		return [...this.chats.values()].flatMap(({ messages }) =>
			structuredClone([...messages.values()].filter((message) => message.timestamp >= timestamp))
		);
	}

	async importConversations(
		data: ExportedConversation[]
	): Promise<{ imported: DatabaseConversation[]; skipped: DatabaseConversation[] }> {
		const imported: DatabaseConversation[] = [];
		const skipped: DatabaseConversation[] = [];

		for (const item of data) {
			if (this.conversations.has(item.conv.id)) {
				skipped.push(item.conv);

				continue;
			}

			const conv = { ...item.conv };
			const groupId = await this.importGroup(item);

			if (groupId) conv.groupId = groupId;
			else delete conv.groupId;

			this.addConversation(conv);
			for (const message of item.messages) this.addMessage(message);

			imported.push(conv);
		}

		return { imported, skipped };
	}

	/** Reads what changed on the PC; everything the first time. */
	async refresh(): Promise<void> {
		await this.inTurn(() => this.pull());
	}

	/** Sends what waits now, as when the connection is back. */
	saveNow(): void {
		this.retryMs = RETRY_MIN_MS;
		this.saveIn(0);
	}

	/** The page is being closed: a last try, for as much as a browser still sends then. */
	saveOnLeaving(): void {
		if (!this.isReady || !this.hasUnsaved) return;

		// one that is on its way may be cut off; it keeps its name, so it is not done twice
		this.collect(LEAVING_CHARS);

		let room = LEAVING_CHARS;

		for (const { id, ops } of this.writes) {
			room -= JSON.stringify(ops).length;

			if (room < 0) return;

			this.options.api.write(this.store, id, ops, true).catch(() => {});
		}
	}

	async setConversationsGroup(convIds: string[], groupId: string | null): Promise<void> {
		for (const id of ids(convIds)) {
			const conversation = this.conversations.get(id);

			if (!conversation) continue;

			await this.updateConversation(
				id,
				groupId
					? {
							groupId,
							...(conversation.pinned ? { pinned: false } : {}),
							...(conversation.archived ? { archived: false } : {})
						}
					: { groupId: undefined }
			);
		}
	}

	/** Messages without their files, found on the PC. */
	async texts(query: DirectTextQuery): Promise<DatabaseMessage[]> {
		return (await this.options.api.texts(query)).rows;
	}

	async toggleConversationPin(id: string): Promise<boolean> {
		const conversation = this.conversations.get(id);

		if (!conversation) throw new Error(`Conversation ${id} not found`);

		const pinned = !conversation.pinned;

		await this.updateConversation(id, { pinned });

		return pinned;
	}

	async updateConversation(
		id: string,
		updates: Partial<Omit<DatabaseConversation, 'id'>>
	): Promise<void> {
		const conversation = this.conversations.get(id);

		if (!conversation) return;

		const op: DirectWriteOp = { id, k: 'c', ...fieldsOf('c', updates) };

		this.conversations.set(id, change(conversation, op));
		this.note(op);
	}

	async updateGroup(id: string, updates: Partial<Omit<Group, 'id'>>): Promise<void> {
		const group = this.groups.get(id);

		if (!group) return;

		const op: DirectWriteOp = { id, k: 'g', ...fieldsOf('g', updates) };

		this.groups.set(id, change(group, op));
		this.note(op);
	}

	async updateMessage(id: string, updates: Partial<Omit<DatabaseMessage, 'id'>>): Promise<void> {
		const conv = this.home.get(id);

		if (!conv || !this.conversations.has(conv)) return;

		const op: DirectWriteOp = { conv, id, k: 'm', ...fieldsOf('m', updates) };
		const chat = this.chats.get(conv);
		const message = chat?.messages.get(id);

		// deleted meanwhile; without the chat here, the PC knows whether it is
		if (chat && !message) return;

		if (message) {
			const next = change(message, op);

			if (updates.children) next.children = [...updates.children];

			chat!.messages.set(id, next);
		}

		this.note(op);
	}

	private addConversation(conversation: DatabaseConversation): void {
		const { id } = conversation;

		this.conversations.set(id, structuredClone(conversation));
		this.chats.set(id, { messages: new Map(), rev: 0, usedAt: Date.now() });
		this.note({ id, k: 'c', put: structuredClone(sharedBody('c', conversation)) });
	}

	private addMessage(message: DatabaseMessage): void {
		const { convId, id, parent } = message;
		const chat = this.chats.get(convId);

		if (!chat) throw new Error(`Conversation ${convId} not found`);

		chat.messages.set(id, structuredClone(message));
		this.home.set(id, convId);

		const above = parent ? chat.messages.get(parent) : undefined;

		if (above && !above.children.includes(id)) {
			chat.messages.set(above.id, { ...above, children: [...above.children, id] });
		}

		this.note({ conv: convId, id, k: 'm', put: structuredClone(sharedBody('m', message)) });
	}

	/** Takes what waits into writes, chats before their messages, and what points at a message after it. */
	private collect(maxChars = WRITE_CHARS): void {
		const rank = ({ del, k, put }: DirectWriteOp) => (del ? 4 : k === 'm' ? 2 : put ? 1 : 3);
		const all = [...this.pending.values()].sort((a, b) => rank(a) - rank(b));

		let ops: DirectWriteOp[] = [];
		let size = 0;

		this.pending.clear();

		for (const op of all) {
			const length = JSON.stringify(op).length;

			if (ops.length > 0 && (ops.length >= WRITE_ROWS || size + length > maxChars)) {
				this.writes.push({ id: uuid(), ops });
				ops = [];
				size = 0;
			}

			ops.push(op);
			size += length;
		}

		if (ops.length > 0) this.writes.push({ id: uuid(), ops });
	}

	private dropConversation(id: string): void {
		const isNew = Boolean(this.pending.get(keyOf('c', id))?.put);

		this.forget(id);

		// the PC never heard of it
		if (!isNew) this.note({ del: 1, id, k: 'c' });
	}

	private dropMessage(conv: string, id: string): void {
		const chat = this.chats.get(conv);
		const message = chat?.messages.get(id);

		if (!chat || !message) return;

		const above = message.parent ? chat.messages.get(message.parent) : undefined;

		if (above) {
			chat.messages.set(above.id, {
				...above,
				children: above.children.filter((child) => child !== id)
			});
		}

		chat.messages.delete(id);
		this.home.delete(id);

		const key = keyOf('m', id);

		if (this.pending.get(key)?.put) this.pending.delete(key);
		else this.note({ conv, del: 1, id, k: 'm' });
	}

	private expectParent(convId: string, parentId: string | null): void {
		if (parentId !== null && !this.chats.get(convId)?.messages.has(parentId)) {
			throw new Error(`Parent message ${parentId} not found`);
		}
	}

	/** Fetches what is new in a chat's messages into `chat`. False when the chat is gone. */
	private async fetchInto(id: string, chat: OpenChat): Promise<boolean> {
		for (;;) {
			const page = await this.options.api.messages(id, chat.rev);

			if (page.gone) return false;

			for (const row of page.rows) {
				const message = this.withUnsaved<DatabaseMessage>(
					'm',
					row.id,
					row.del ? undefined : row.body
				);

				if (message) {
					chat.messages.set(row.id, { ...message, children: [] });
					this.home.set(row.id, id);
				} else {
					chat.messages.delete(row.id);
				}
			}

			chat.rev = page.rev;

			if (!page.more) break;
		}

		this.link(chat);

		return true;
	}

	private forget(id: string): void {
		this.conversations.delete(id);
		this.chats.delete(id);

		for (const [key, op] of this.pending) {
			if (op.conv === id || key === keyOf('c', id)) this.pending.delete(key);
		}
	}

	private async importGroup(item: ExportedConversation): Promise<string | undefined> {
		if (!item.group) {
			const { groupId } = item.conv;

			return groupId && this.groups.has(groupId) ? groupId : undefined;
		}

		const { id, name } = item.group;

		if (this.groups.has(id)) return id;

		const sameName = [...this.groups.values()].find((group) => group.name === name);

		if (sameName) return sameName.id;

		const now = Date.now();

		await this.createGroup({ createdAt: now, id, name, updatedAt: now });

		return id;
	}

	/** One request about the chats at a time, so that no answer is older than what is here. */
	private inTurn<T>(work: () => Promise<T>): Promise<T> {
		const next = this.queue.then(work, work);

		this.queue = next.catch(() => {});

		return next;
	}

	/** Which messages answer which, from what each one answers. */
	private link(chat: OpenChat): void {
		const children = new Map<string, string[]>();
		const all = [...chat.messages.values()].sort((a, b) => a.timestamp - b.timestamp);

		for (const { id, parent } of all) {
			if (!parent) continue;

			const own = children.get(parent);

			if (own) own.push(id);
			else children.set(parent, [id]);
		}

		for (const message of all) message.children = children.get(message.id) ?? [];
	}

	private makeRoom(): void {
		const idle = [...this.chats].filter(
			([id]) =>
				![...this.pending.values(), ...this.writes.flatMap(({ ops }) => ops)].some(
					(op) => (op.conv ?? op.id) === id
				)
		);

		idle.sort(([, a], [, b]) => a.usedAt - b.usedAt);

		while (this.chats.size > KEPT_CHATS && idle.length > 1) this.chats.delete(idle.shift()![0]);
	}

	private note(op: DirectWriteOp): void {
		const key = keyOf(op.k, op.id);
		const before = this.pending.get(key);

		// at the end again, so what points at a message comes after it
		this.pending.delete(key);

		if (op.put || op.del || !before || before.del) {
			this.pending.set(key, op);
		} else if (before.put) {
			this.pending.set(key, { ...before, put: change(before.put, op) });
		} else {
			const set = { ...before.set, ...op.set };

			for (const name of op.unset ?? []) delete set[name];

			this.pending.set(key, {
				...op,
				set,
				unset: [...new Set([...(before.unset ?? []), ...(op.unset ?? [])])].filter(
					(name) => !(name in set)
				)
			});
		}

		this.saveIn(op.k === 'm' && op.set ? TEXT_SAVE_DELAY_MS : SAVE_DELAY_MS);
	}

	/** Makes sure a chat's messages are here. */
	private async open(id: string): Promise<void> {
		const here = this.chats.get(id);

		if (here) {
			here.usedAt = Date.now();

			return;
		}

		if (!this.conversations.has(id)) return;

		try {
			await this.inTurn(async () => {
				if (this.chats.has(id)) return;

				const chat: OpenChat = { messages: new Map(), rev: 0, usedAt: Date.now() };

				// written here and not saved yet, or the PC has it by now
				if (await this.fetchInto(id, chat)) this.chats.set(id, chat);
			});
		} catch (error) {
			this.options.onLoadFailed?.();

			throw error;
		}

		this.makeRoom();
	}

	private async pull(): Promise<void> {
		const applied: SyncApplied = { changed: [], deleted: [], groups: false };

		for (;;) {
			const page = await this.options.api.changes(this.after);

			if (this.store && page.store !== this.store) return;

			this.store = page.store;

			for (const row of page.rows) {
				const { id } = row;

				if (row.k === 'g') {
					const group = this.withUnsaved<Group>('g', id, row.del ? undefined : row.body);

					if (group) this.groups.set(id, group);
					else this.groups.delete(id);

					applied.groups = true;

					continue;
				}

				if (row.del) {
					if (this.conversations.has(id)) applied.deleted.push(id);

					this.forget(id);

					continue;
				}

				const chat = this.chats.get(id);

				// before the chat itself, which may point at a new message
				if (chat && (row.msgRev ?? 0) > chat.rev && !(await this.fetchInto(id, chat))) continue;

				const conversation = this.withUnsaved<DatabaseConversation>('c', id, row.body);

				if (!conversation) continue;

				this.conversations.set(id, conversation);
				applied.changed.push(id);
			}

			this.after = page.seq;

			if (!page.more) break;
		}

		this.isReady = true;

		if (applied.changed.length > 0 || applied.deleted.length > 0 || applied.groups) {
			this.options.onApplied?.(applied);
		}
	}

	private read(convId: string): DatabaseMessage[] {
		const messages = [...(this.chats.get(convId)?.messages.values() ?? [])];

		return structuredClone(messages.sort((a, b) => a.timestamp - b.timestamp));
	}

	/** Hangs the forks of a chat that goes on the nearest chat above it that stays. */
	private reparent(id: string, gone: ReadonlySet<string> = new Set()): void {
		const seen = new Set([id]);

		let above = this.conversations.get(id)?.forkedFromConversationId;

		while (above && gone.has(above)) {
			if (seen.has(above)) {
				above = undefined;

				break;
			}

			seen.add(above);
			above = this.conversations.get(above)?.forkedFromConversationId;
		}

		for (const conversation of [...this.conversations.values()]) {
			if (conversation.forkedFromConversationId === id && !gone.has(conversation.id)) {
				void this.updateConversation(conversation.id, { forkedFromConversationId: above });
			}
		}
	}

	private async save(): Promise<void> {
		if (this.writes.length === 0) this.collect();

		const write = this.writes[0];

		if (!write || this.isClosed) return;

		// the first time there is nothing to compare with yet
		if (!this.isReady) await this.pull();

		try {
			const { chats, from, seq } = await this.options.api.write(this.store, write.id, write.ops);

			for (const [id, { rev, was }] of Object.entries(chats)) {
				const chat = this.chats.get(id);

				// nothing of another device's came in between, so there is nothing to fetch
				if (chat && chat.rev === was) chat.rev = rev;
			}

			this.writes.shift();

			if (from === this.after) this.after = seq;
			else await this.pull().catch(() => {});
		} catch (error) {
			const { status } = error as { status?: number };

			if (status !== 400 && status !== 413) throw error;

			// it is one of these; the others are fine
			this.writes.shift();

			if (write.ops.length === 1) {
				console.error('Chats on the PC: a change was refused', status);
				this.options.onRefused?.();
			} else {
				const half = Math.ceil(write.ops.length / 2);

				this.writes.unshift(
					{ id: uuid(), ops: write.ops.slice(0, half) },
					{ id: uuid(), ops: write.ops.slice(half) }
				);
			}
		}
	}

	private saveIn(delay: number): void {
		const at = Date.now() + delay;

		if (this.isClosed || (this.timer !== undefined && at >= this.timerAt)) return;

		clearTimeout(this.timer);
		this.timerAt = at;
		this.timer = setTimeout(() => {
			void this.inTurn(() => this.save()).then(
				() => {
					this.timer = undefined;
					this.retryMs = RETRY_MIN_MS;
					this.options.onSaving?.(false);

					if (this.writes.length > 0) this.saveIn(0);
					else if (this.pending.size > 0) {
						const isTextOnly = [...this.pending.values()].every(({ k, set }) => k === 'm' && set);

						this.saveIn(isTextOnly ? TEXT_SAVE_DELAY_MS : SAVE_DELAY_MS);
					}
				},
				() => {
					this.timer = undefined;
					this.options.onSaving?.(true);
					this.saveIn(this.retryMs);
					this.retryMs = Math.min(this.retryMs * 2, RETRY_MAX_MS);
				}
			);
		}, delay);
	}

	/** A row of the PC's with what was written here since on top. Undefined for one that is gone. */
	private withUnsaved<T>(k: SyncRowKind, id: string, row: unknown): T | undefined {
		const key = keyOf(k, id);

		let result = row as object | undefined;

		for (const op of [
			...this.writes.flatMap(({ ops }) => ops.filter((op) => keyOf(op.k, op.id) === key)),
			this.pending.get(key)
		]) {
			if (!op) continue;

			if (op.del) result = undefined;
			else if (op.put) result = structuredClone(op.put);
			else if (result) result = change(result, op);
		}

		return result as T | undefined;
	}
}
