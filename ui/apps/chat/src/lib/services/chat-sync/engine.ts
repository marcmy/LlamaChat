/**
 * ChatSyncEngine - keeps this browser's chats and the shared copy on the PC the same
 *
 * The browser's own database stays what the app reads and writes. The engine notes each write, sends it
 * on, and brings in what other devices wrote. What it knows of the shared copy is in a database of its
 * own, so an older version of the app still opens the chats.
 *
 * Only a deletion the user made is passed on. A chat that is missing for any other reason, such as
 * storage the browser cleared, is fetched again.
 */

import {
	bodyHash,
	chooseMessage,
	mergeFields,
	sharedBody,
	type SyncRow,
	type SyncRowKind
} from './merge.ts';
import { IDXDB_TABLES } from '#lib/constants/index.ts';
import type { DatabaseConversation, DatabaseMessage } from '#lib/types/database.js';
import type { Group } from '#lib/types/groups.js';
import { uuid } from '#lib/utils/uuid.ts';
import Dexie, { type EntityTable, type Transaction } from 'dexie';

export interface SyncHead {
	/** Whether a phone can use the chats there; an Agent Service from before that does not say so. */
	direct?: boolean;
	enabled: boolean;
	store: string | null;
	seq: number;
}

export interface SyncPushRow {
	k: SyncRowKind;
	id: string;
	conv?: string;
	base: number;
	del?: 1 | 2;
	body?: Record<string, unknown>;
}

export type SyncPushResult = { rev: number; was?: number } | { conflict: SyncRow } | { gone: true };

/** The shared copy, as the Agent Service offers it. */
export interface ChatSyncApi {
	head(): Promise<SyncHead>;
	changes(after: number): Promise<{ store: string; seq: number; more: boolean; rows: SyncRow[] }>;
	messages(
		conv: string,
		after: number
	): Promise<{ store: string; gone: boolean; rev: number; more: boolean; rows: SyncRow[] }>;
	push(store: string, rows: SyncPushRow[]): Promise<{ results: SyncPushResult[] }>;
}

/** What changed in this browser's database, for the lists and the open chat to follow. */
export interface SyncApplied {
	changed: string[];
	deleted: string[];
	groups: boolean;
}

export type ChatTables = Dexie & {
	[IDXDB_TABLES.conversations]: EntityTable<DatabaseConversation, 'id'>;
	[IDXDB_TABLES.groups]: EntityTable<Group, 'id'>;
	[IDXDB_TABLES.messages]: EntityTable<DatabaseMessage, 'id'>;
};

/** The version of a row both sides last had in common. */
interface KnownRow {
	key: string;
	conv: string;
	rev: number;
	hash: string;
	del?: boolean;
	/** Chats and groups only, to tell who changed which field. */
	body?: Record<string, unknown>;
}

interface DirtyRow {
	key: string;
	k: SyncRowKind;
	id: string;
	conv: string;
	del: boolean;
	/** Another value after each write, so one that came while sending is not taken for sent. */
	mark: number;
}

/** How much of a chat's messages this browser has: all up to version `pulled` of `msgRev`. */
interface ChatProgress {
	id: string;
	pulled: number;
	msgRev: number;
	bytes: number;
}

class SyncDatabase extends Dexie {
	chats!: EntityTable<ChatProgress, 'id'>;
	dirty!: EntityTable<DirtyRow, 'key'>;
	known!: EntityTable<KnownRow, 'key'>;
	meta!: EntityTable<{ key: string; value: unknown }, 'key'>;

	constructor(name: string) {
		super(name);
		this.version(1).stores({ chats: 'id', dirty: 'key, conv', known: 'key, conv', meta: 'key' });
	}
}

const FROM_SYNC = Symbol('from sync');
const PUSH_BYTES = 4 * 1024 * 1024;
const PUSH_ROWS = 300;
/** Well under what the service takes at once; one message that is larger stays on this device. */
const LARGEST_ROW = 48 * 1024 * 1024;
const MAX_ROUNDS = 8;
const MAX_FAILURES = 3;
const keyOf = (k: SyncRowKind, id: string) => `${k}:${id}`;

export interface ChatSyncOptions {
	api: ChatSyncApi;
	db: ChatTables;
	/** Name of the engine's own database, and of the lock that keeps two tabs apart. */
	name: string;
	/** Whether a chat is on screen here. */
	isOpen?: (convId: string) => boolean;
	/** Whether to fetch a chat's messages now rather than when it is opened. */
	isWanted?: (chat: { bytes: number; id: string; lastModified: number }) => boolean;
	onApplied?: (applied: SyncApplied) => void;
	/** A write here is waiting to be sent. */
	onDirty?: () => void;
}

export class ChatSyncEngine {
	/** Messages that are too large to share, by chat; told to the user. */
	readonly tooLarge = new Set<string>();

	private flushing: Promise<void> = Promise.resolve();
	private hasScanned = false;
	private isFlushDue = false;
	private isWatching = false;
	private readonly options: ChatSyncOptions;
	private pending = new Map<string, DirtyRow>();
	private queue: Promise<unknown> = Promise.resolve();
	private stop: Array<() => void> = [];
	private readonly sync: SyncDatabase;

	private get conversations() {
		return this.options.db[IDXDB_TABLES.conversations];
	}

	private get groups() {
		return this.options.db[IDXDB_TABLES.groups];
	}

	private get messages() {
		return this.options.db[IDXDB_TABLES.messages];
	}

	close(): void {
		for (const stop of this.stop) stop();

		this.stop = [];
		this.isWatching = false;
		this.sync.close();
	}

	constructor(options: ChatSyncOptions) {
		this.options = options;
		this.sync = new SyncDatabase(options.name);
	}

	/** Whether this browser has shared its chats before, so that writes must be noted from the start. */
	async isKnownDevice(): Promise<boolean> {
		return Boolean(await this.meta('store'));
	}

	/** Gets the messages of chats this browser only has the names of. */
	async load(convIds: string[]): Promise<void> {
		for (const id of convIds) {
			const progress = await this.sync.chats.get(id);

			if (!progress || progress.pulled > 0 || progress.msgRev === 0) continue;

			await this.exclusive(async () => {
				const now = await this.sync.chats.get(id);

				if (!now || now.pulled > 0) return;

				try {
					await this.fetchMessages(now);
				} catch (error) {
					// what is here can be shown; with nothing here, an empty chat would be a wrong answer
					if ((await this.messages.where('convId').equals(id).count()) === 0) throw error;
				}
			});
		}
	}

	/**
	 * Brings both sides up to date. Returns false while sharing is off. Throws when the PC cannot be
	 * reached; what was not sent stays noted.
	 */
	async run(): Promise<boolean> {
		for (let round = 0; round < MAX_ROUNDS; round++) {
			const head = await this.options.api.head();

			if (!head.enabled || !head.store) return false;

			this.watch();

			if ((await this.meta('store')) !== head.store) await this.startOver(head.store);
			else if (!this.hasScanned) await this.exclusive(() => this.scan());

			this.hasScanned = true;

			await this.pull();

			if (await this.push(head.store)) return true;
		}

		throw new Error('The chats are changing too fast to settle; trying again.');
	}

	/** Notes every write to the chats from now on. */
	watch(): void {
		if (this.isWatching) return;

		this.isWatching = true;

		const tables = [
			[this.conversations, 'c'],
			[this.groups, 'g'],
			[this.messages, 'm']
		] as const;

		for (const [table, k] of tables) {
			const note = (id: string, conv: string, del: boolean, trans: Transaction) => {
				if (!(trans as Transaction & { [FROM_SYNC]?: boolean })[FROM_SYNC]) {
					this.note({ conv, del, id, k, key: keyOf(k, id), mark: Math.random() });
				}
			};
			const convOf = (row: unknown) =>
				k === 'm' ? (row as DatabaseMessage).convId : k === 'c' ? (row as { id: string }).id : '';
			const creating = (_key: unknown, row: unknown, trans: Transaction) =>
				note((row as { id: string }).id, convOf(row), false, trans);
			const updating = (_mods: unknown, key: unknown, row: unknown, trans: Transaction) => {
				note(String(key), convOf(row), false, trans);
			};
			const deleting = (key: unknown, row: unknown, trans: Transaction) => {
				if (row) note(String(key), convOf(row), true, trans);
			};
			const hook = table.hook as unknown as HookSet;

			hook('creating', creating);
			hook('updating', updating);
			hook('deleting', deleting);
			this.stop.push(() => {
				hook('creating').unsubscribe(creating);
				hook('updating').unsubscribe(updating);
				hook('deleting').unsubscribe(deleting);
			});
		}
	}

	private async applyChat(row: SyncRow, applied: SyncApplied): Promise<void> {
		await this.flush();

		const { id } = row;
		const key = keyOf('c', id);
		const [known, progress, mine] = await Promise.all([
			this.sync.known.get(key),
			this.sync.chats.get(id),
			this.conversations.get(id)
		]);
		const msgRev = row.msgRev ?? 0;

		// the shared copy does not have it: it is sent as a new one
		if (row.rev === 0) {
			await this.sync.known.delete(key);
			await this.forgetMessages([id]);

			return;
		}

		if (known && known.rev >= row.rev && msgRev <= (progress?.msgRev ?? 0)) {
			if (row.del || msgRev <= (progress?.pulled ?? 0) || !mine) return;
		}

		if (row.del) return this.applyDeletedChat(row, known, mine, applied);

		if (mine?.deviceOnly) return;

		const theirs = row.body as unknown as DatabaseConversation;
		const deletion = mine ? undefined : await this.sync.dirty.get(key);

		if (deletion?.del) {
			// deleted here, unless another device has written in it since
			if (msgRev <= (progress?.msgRev ?? 0)) {
				await this.know(row, 'c', id);

				return;
			}

			await this.sync.dirty.delete(key);
			await this.forgetMessages([id]);
		}

		const next: ChatProgress = {
			bytes: row.bytes ?? 0,
			id,
			msgRev,
			pulled: mine ? (progress?.pulled ?? 0) : 0
		};
		// read before the messages are, so an answer that is lost on the way is asked for again
		const isHere = next.pulled > 0 || (await this.messages.where('convId').equals(id).count()) > 0;
		const isWanted =
			isHere ||
			this.options.isOpen?.(id) ||
			(this.options.isWanted?.({ ...next, lastModified: theirs.lastModified }) ?? true);

		await this.sync.chats.put(next);

		if (msgRev > next.pulled && isWanted) await this.fetchMessages(next);

		const isRowNew = !known || known.rev < row.rev;

		if (isRowNew || !mine) {
			await this.writeQuietly(async () => {
				const now = await this.conversations.get(id);

				if (!now) return void (await this.conversations.put(theirs));

				const isMineChanged = !known || known.hash !== bodyHash('c', now);
				const merged = isMineChanged
					? mergeFields(known?.body, now, row.body!)
					: ({ ...theirs } as DatabaseConversation);

				// the branch on screen stays, unless theirs is that one written further
				if (this.options.isOpen?.(id) && !(await this.leadsTo(theirs.currNode, now.currNode))) {
					merged.currNode = now.currNode;
				}

				await this.conversations.put(merged);
			});
			await this.know(row, 'c', id);
		} else if (theirs.currNode !== mine.currNode) {
			// the chat was brought up to date before the message it points at had come
			await this.writeQuietly(async () => {
				const now = await this.conversations.get(id);

				if (now?.currNode && (await this.leadsTo(theirs.currNode, now.currNode))) {
					await this.conversations.update(id, { currNode: theirs.currNode });
				}
			});
		}

		applied.changed.push(id);
	}

	private async applyDeletedChat(
		row: SyncRow,
		known: KnownRow | undefined,
		mine: DatabaseConversation | undefined,
		applied: SyncApplied
	): Promise<void> {
		const { id } = row;
		const key = keyOf('c', id);
		const unsent = await this.sync.dirty
			.where('conv')
			.equals(id)
			.filter((entry) => entry.k === 'm' && !entry.del)
			.toArray();

		await this.sync.known.put({ conv: id, del: true, hash: '', key, rev: row.rev });
		await this.forgetMessages([id]);

		if (!mine || mine.deviceOnly)
			return void (await this.sync.dirty.where('conv').equals(id).delete());

		const hasOwn = !known || (await this.hasUnsent(unsent));

		if (hasOwn && row.del === 1) {
			// written in here since: it comes back for everyone
			await this.sync.dirty.put({ conv: id, del: false, id, k: 'c', key, mark: Math.random() });

			return;
		}

		await this.sync.dirty.where('conv').equals(id).delete();

		if (hasOwn) {
			await this.writeQuietly(() => this.conversations.update(id, { deviceOnly: true }));
			applied.changed.push(id);

			return;
		}

		await this.writeQuietly(async () => {
			await this.conversations.delete(id);
			await this.messages.where('convId').equals(id).delete();
		});
		applied.deleted.push(id);
	}

	private async applyGroup(row: SyncRow, applied: SyncApplied): Promise<void> {
		const key = keyOf('g', row.id);
		const [known, mine] = await Promise.all([this.sync.known.get(key), this.groups.get(row.id)]);

		if (row.rev === 0) return void (await this.sync.known.delete(key));

		if (known && known.rev >= row.rev) return;

		const isMineChanged = Boolean(mine) && (!known || known.hash !== bodyHash('g', mine!));

		if (row.del) {
			await this.sync.known.put({ conv: '', del: true, hash: '', key, rev: row.rev });

			if (mine && !isMineChanged) {
				await this.writeQuietly(() => this.groups.delete(row.id));
				applied.groups = true;
			}

			return;
		}

		const theirs = row.body!;
		const isDeletedHere = !mine && (await this.sync.dirty.get(key))?.del;

		await this.sync.known.put({
			body: theirs,
			conv: '',
			hash: bodyHash('g', theirs),
			key,
			rev: row.rev
		});

		if (isDeletedHere) return;

		const next = mine && isMineChanged ? mergeFields(known?.body, mine, theirs) : theirs;

		await this.writeQuietly(() => this.groups.put(next as unknown as Group));
		applied.groups = true;
	}

	private async applyMessages(convId: string, rows: SyncRow[]): Promise<void> {
		await this.flush();

		const known = new Map(
			(await this.sync.known.bulkGet(rows.map((row) => keyOf('m', row.id))))
				.filter((row): row is KnownRow => Boolean(row))
				.map((row) => [row.key, row])
		);
		const fresh = rows.filter((row) => (known.get(keyOf('m', row.id))?.rev ?? 0) < row.rev);

		if (fresh.length === 0) return;

		const notes = await this.sync.dirty.where('conv').equals(convId).toArray();
		const isDeletedHere = new Set(notes.filter((note) => note.del).map((note) => note.id));
		const writtenHere = notes.filter((note) => note.k === 'm' && !note.del).map((note) => note.id);
		const again: DirtyRow[] = [];
		const done = new Set<string>();
		const markAgain = (id: string) =>
			again.push({
				conv: convId,
				del: false,
				id,
				k: 'm',
				key: keyOf('m', id),
				mark: Math.random()
			});

		await this.writeQuietly(async () => {
			// Everything is read first and worked out without a pause: Dexie loses its transaction after about
			// a hundred awaits in a row that do not read or write, which a long chat gets to.
			const cache = new Map<string, DatabaseMessage | undefined>();
			const read = async (ids: Array<string | null | undefined>) => {
				const missing = [...new Set(ids)].filter((id): id is string => !!id && !cache.has(id));

				if (missing.length === 0) return;

				const found = await this.messages.bulkGet(missing);

				missing.forEach((id, i) => cache.set(id, found[i]));
			};

			await read([
				...fresh.map((row) => row.id),
				...fresh.map((row) => (row.body as DatabaseMessage | undefined)?.parent)
			]);
			await read(fresh.map((row) => cache.get(row.id)?.parent));

			// answers may have come before the message they are to
			const answers = new Map<string, string[]>();
			const unknown = fresh.filter((row) => !cache.get(row.id)).map((row) => row.id);

			if (unknown.length > 0) {
				await this.messages
					.where('parent')
					.anyOf(unknown)
					.eachKey((parent, { primaryKey }) => {
						const id = String(parent);

						answers.set(id, [...(answers.get(id) ?? []), String(primaryKey)]);
					});
			}

			// what an answer written here hangs on must not go with a branch deleted elsewhere
			const keep = new Set<string>();

			for (const id of writtenHere) {
				for (let next: string | null | undefined = id; next && !keep.has(next);) {
					if (!cache.has(next)) await read([next]);

					const node = cache.get(next);

					if (!node) break;

					keep.add(node.id);
					next = node.parent;
				}
			}

			const touched = new Set<string>();
			const put = (message: DatabaseMessage) => {
				cache.set(message.id, message);
				touched.add(message.id);
			};
			const unlink = (parentId: string | null | undefined, id: string) => {
				const parent = parentId ? cache.get(parentId) : undefined;

				if (parent?.children.includes(id)) {
					put({ ...parent, children: parent.children.filter((child) => child !== id) });
				}
			};
			const link = (parentId: string | null | undefined, id: string) => {
				const parent = parentId ? cache.get(parentId) : undefined;

				if (parent && !parent.children.includes(id)) {
					put({ ...parent, children: [...parent.children, id] });
				}
			};
			const added: DatabaseMessage[] = [];

			for (const row of fresh) {
				const before = known.get(keyOf('m', row.id));
				const mine = cache.get(row.id);

				if (row.del) {
					if (!mine) continue;

					if (keep.has(row.id)) {
						markAgain(row.id);

						continue;
					}

					unlink(mine.parent, row.id);
					cache.set(row.id, undefined);
					touched.add(row.id);
					done.add(keyOf('m', row.id));

					continue;
				}

				const theirs = row.body as unknown as DatabaseMessage;

				if (!mine) {
					if (isDeletedHere.has(row.id)) continue;

					added.push({ ...theirs, children: answers.get(row.id) ?? [] });
					put(added[added.length - 1]);

					continue;
				}

				if (bodyHash('m', mine) === bodyHash('m', theirs)) {
					done.add(keyOf('m', row.id));

					continue;
				}

				const isMineChanged = !before || before.del || before.hash !== bodyHash('m', mine);
				const choice = isMineChanged ? chooseMessage(mine, theirs) : 'theirs';

				if (choice === 'mine') {
					markAgain(row.id);

					continue;
				}

				if (choice === 'both') {
					const copy = { ...mine, children: [], id: uuid() };

					put(copy);
					link(copy.parent, copy.id);
					markAgain(copy.id);
				}

				if (mine.parent !== theirs.parent) unlink(mine.parent, row.id);

				put({ ...theirs, children: cache.get(row.id)!.children });
				link(theirs.parent, row.id);
				done.add(keyOf('m', row.id));
			}

			// in the order they were written, which is the order of the branches
			added.sort((a, b) => a.timestamp - b.timestamp);

			for (const message of added) link(message.parent, message.id);

			const removed = [...touched].filter((id) => !cache.get(id));

			await this.messages.bulkDelete(removed);
			await this.messages.bulkPut(
				[...touched]
					.map((id) => cache.get(id))
					.filter((row): row is DatabaseMessage => Boolean(row))
			);
		});
		await this.sync.known.bulkPut(fresh.map((row) => this.knownFrom(row, 'm', convId)));
		await this.settle(notes.filter((note) => done.has(note.key)));

		if (again.length > 0) await this.sync.dirty.bulkPut(again);
	}

	/**
	 * The next changes to send. A chat that is new to the shared copy goes before its messages, and one
	 * that is there goes after them, so that it never points at a message the others do not have.
	 */
	private async collect(): Promise<Outgoing[]> {
		const notes = await this.sync.dirty.toArray();
		const out = new Outbox();
		const settled: DirtyRow[] = [];
		const changedChats: DirtyRow[] = [];
		const byChat = new Map<string, DirtyRow[]>();

		for (const note of notes) {
			if (note.k === 'm') {
				const own = byChat.get(note.conv);

				if (own) own.push(note);
				else byChat.set(note.conv, [note]);

				continue;
			}

			const { id, k } = note;
			const known = await this.sync.known.get(note.key);
			const mine = await (k === 'c' ? this.conversations.get(id) : this.groups.get(id));
			const base = known?.rev ?? 0;
			const isShared = Boolean(known && !known.del);
			const isDeviceOnly = k === 'c' && (mine as DatabaseConversation | undefined)?.deviceOnly;

			if (!mine || isDeviceOnly) {
				if (!isShared || (!note.del && !isDeviceOnly)) settled.push(note);
				else out.add(note, { base, del: isDeviceOnly ? 2 : 1, id, k }, 0);
			} else if (isShared && known!.hash === bodyHash(k, mine)) {
				settled.push(note);
			} else if (isShared && k === 'c') {
				changedChats.push(note);
			} else {
				out.add(note, { base, body: sharedBody(k, mine), id, k }, 1000);
			}
		}

		// messages by age, as the others need the question before the answer
		const ages = new Map<string, number>();

		if (byChat.size > 0) {
			const ids = await this.messages.orderBy('timestamp').primaryKeys();

			ids.forEach((id, i) => ages.set(String(id), i));
		}

		for (const [conv, own] of byChat) {
			if (out.isFull) break;

			const [chat, known] = await Promise.all([
				this.conversations.get(conv),
				this.sync.known.get(keyOf('c', conv))
			]);

			if (!chat || chat.deviceOnly) {
				settled.push(...own);
			} else if (known && !known.del) {
				own.sort((a, b) => (ages.get(a.id) ?? Infinity) - (ages.get(b.id) ?? Infinity));
				settled.push(...(await this.collectMessages(own, out)));
			} else if (!out.has(keyOf('c', conv))) {
				// its messages are noted again once the chat is there
				const key = keyOf('c', conv);
				const note: DirtyRow = { conv, del: false, id: conv, k: 'c', key, mark: Math.random() };

				await this.sync.dirty.put(note);
				out.add(
					note,
					{ base: known?.rev ?? 0, body: sharedBody('c', chat), id: conv, k: 'c' },
					1000
				);
			}
		}

		if (!out.isFull) {
			for (const note of changedChats) {
				const [chat, known] = await Promise.all([
					this.conversations.get(note.id),
					this.sync.known.get(note.key)
				]);

				if (!chat || !known) continue;

				out.add(note, { base: known.rev, body: sharedBody('c', chat), id: note.id, k: 'c' }, 1000);
			}
		}

		await this.settle(settled);

		return out.rows;
	}

	/** Adds a chat's messages, one read at a time as they may hold large pictures. Returns what needs no sending. */
	private async collectMessages(notes: DirtyRow[], out: Outbox): Promise<DirtyRow[]> {
		const settled: DirtyRow[] = [];

		for (const note of notes) {
			if (out.isFull) break;

			const known = await this.sync.known.get(note.key);
			const mine = await this.messages.get(note.id);
			const row = { base: known?.rev ?? 0, conv: note.conv, id: note.id, k: 'm' as const };

			if (!mine) {
				if (note.del && known && !known.del) out.add(note, { ...row, del: 1 }, 0);
				else settled.push(note);

				continue;
			}

			if (known && !known.del && known.hash === bodyHash('m', mine)) {
				settled.push(note);

				continue;
			}

			const body = sharedBody('m', mine);
			const size = JSON.stringify(body).length;

			if (size > LARGEST_ROW) {
				this.tooLarge.add(note.conv);
				settled.push(note);

				continue;
			}

			out.add(note, { ...row, body }, size);
		}

		return settled;
	}

	/** One at a time, in this tab and among all tabs. */
	private exclusive<T>(work: () => Promise<T>): Promise<T> {
		if (globalThis.navigator?.locks) {
			return navigator.locks.request(`${this.options.name}-apply`, work) as Promise<T>;
		}

		const next = this.queue.then(work, work);

		this.queue = next.catch(() => {});

		return next;
	}

	/** Fetches and stores what is new in a chat's messages. */
	private async fetchMessages(progress: ChatProgress): Promise<void> {
		const { id } = progress;

		let after = progress.pulled;

		for (;;) {
			const page = await this.options.api.messages(id, after);

			if (page.gone) return;

			await this.applyMessages(id, page.rows);
			after = page.rev;

			if (!page.more) break;
		}

		await this.sync.chats.put({
			...progress,
			msgRev: Math.max(progress.msgRev, after),
			pulled: after
		});
	}

	/** Writes down what was noted so far. */
	private flush(): Promise<void> {
		if (this.pending.size > 0) {
			const rows = [...this.pending.values()];

			this.pending = new Map();
			this.flushing = this.flushing
				.then(() => this.store(rows))
				.catch((error) => console.error('Shared chats: could not note a change', error));
		}

		return this.flushing;
	}

	private async forgetMessages(convIds: string[]): Promise<void> {
		await this.sync.known
			.where('conv')
			.anyOf(convIds)
			.filter((row) => row.key.startsWith('m:'))
			.delete();
		await this.sync.chats.bulkDelete(convIds);
	}

	/** Whether any of these notes stands for a message that is really there. */
	private async hasUnsent(notes: DirtyRow[]): Promise<boolean> {
		const rows = await this.messages.bulkGet(notes.map((note) => note.id));

		return rows.some(Boolean);
	}

	private async know(row: SyncRow, k: SyncRowKind, conv: string): Promise<void> {
		await this.sync.known.put(this.knownFrom(row, k, conv));
	}

	private knownFrom(row: SyncRow, k: SyncRowKind, conv: string): KnownRow {
		const key = keyOf(k, row.id);

		if (row.del) return { conv, del: true, hash: '', key, rev: row.rev };

		return {
			...(k === 'm' ? {} : { body: row.body }),
			conv,
			hash: bodyHash(k, row.body!),
			key,
			rev: row.rev
		};
	}

	/** Whether `from` is `to` or an answer somewhere below it. */
	private async leadsTo(from: string | null, to: string | null): Promise<boolean> {
		if (!to) return true;

		const seen = new Set<string>();

		for (let id = from; id && !seen.has(id);) {
			if (id === to) return true;

			seen.add(id);
			id = (await this.messages.get(id))?.parent ?? null;
		}

		return false;
	}

	private async meta<T = unknown>(key: string): Promise<T | undefined> {
		return (await this.sync.meta.get(key))?.value as T | undefined;
	}

	private note(row: DirtyRow): void {
		// a deleted chat takes its messages along
		if (row.k === 'c' && row.del) {
			for (const [key, other] of this.pending) if (other.conv === row.id) this.pending.delete(key);
		}

		if (row.k === 'm' && row.del && this.pending.get(keyOf('c', row.conv))?.del) return;

		this.pending.set(row.key, row);

		if (this.isFlushDue) return;

		this.isFlushDue = true;
		// after the write that is being noted, whose transaction does not know this database
		setTimeout(() => {
			this.isFlushDue = false;
			void this.flush().then(() => this.options.onDirty?.());
		}, 0);
	}

	private async noteMessages(convId: string): Promise<void> {
		const ids = await this.messages.where('convId').equals(convId).primaryKeys();

		await this.sync.dirty.bulkPut(
			ids.map((id) => ({
				conv: convId,
				del: false,
				id,
				k: 'm' as const,
				key: keyOf('m', id),
				mark: Math.random()
			}))
		);
	}

	private async pull(): Promise<void> {
		for (;;) {
			const page = await this.options.api.changes((await this.meta<number>('after')) ?? 0);
			const applied: SyncApplied = { changed: [], deleted: [], groups: false };
			const failures: unknown[] = [];

			// a chat that does not work does not hold up the others; it is asked for again next time
			for (const row of page.rows) {
				try {
					await this.exclusive(() =>
						row.k === 'c' ? this.applyChat(row, applied) : this.applyGroup(row, applied)
					);
				} catch (error) {
					failures.push(error);

					// so many are not about one chat, but about the PC or this browser
					if (failures.length >= MAX_FAILURES) break;
				}
			}

			this.tell(applied);

			if (failures.length > 0) throw failures[0];

			await this.setMeta('after', page.seq);

			if (!page.more) return;
		}
	}

	/** Sends what is noted. Returns false when the shared copy has to be read again first. */
	private async push(store: string): Promise<boolean> {
		let isSettled = true;

		for (;;) {
			await this.flush();

			const batch = await this.collect();

			if (batch.length === 0) return isSettled;

			const { results } = await this.options.api.push(
				store,
				batch.map(({ row }) => row)
			);
			const applied: SyncApplied = { changed: [], deleted: [], groups: false };

			let isStuck = false;

			await this.exclusive(async () => {
				const chats = new Set<string>();

				for (let i = 0; i < batch.length; i++) {
					const { note, row } = batch[i];
					const result = results[i];

					if ('gone' in result) {
						isStuck = true;
					} else if ('conflict' in result) {
						isSettled = false;

						if (row.k === 'g') await this.applyGroup(result.conflict, applied);
						else if (row.k === 'c') await this.applyChat(result.conflict, applied);
						else if (result.conflict.rev === 0) await this.sync.known.delete(note.key);
						else {
							await this.applyMessages(note.conv, [result.conflict]);
							chats.add(note.conv);
						}
					} else {
						await this.sent(note, row, result);
					}
				}

				applied.changed.push(...chats);
			});
			this.tell(applied);

			if (isStuck || !isSettled) return false;
		}
	}

	/**
	 * Finds what was written while no engine was watching, such as before sharing was turned on. Compares
	 * keys, and content only for chats' own rows, so it does not read every message.
	 */
	private async scan(): Promise<void> {
		await this.flush();

		const [chats, groups, known, dirty] = await Promise.all([
			this.conversations.toArray(),
			this.groups.toArray(),
			this.sync.known.toArray(),
			this.sync.dirty.toArray()
		]);
		const knownByKey = new Map(known.map((row) => [row.key, row]));
		const dirtyKeys = new Set(dirty.map((row) => row.key));
		const found: DirtyRow[] = [];
		const add = (k: SyncRowKind, id: string, conv: string) => {
			const key = keyOf(k, id);

			if (!dirtyKeys.has(key)) found.push({ conv, del: false, id, k, key, mark: Math.random() });
		};
		const isChanged = (k: SyncRowKind, row: { id: string }) => {
			const before = knownByKey.get(keyOf(k, row.id));

			return !before || before.del || before.hash !== bodyHash(k, row);
		};

		for (const chat of chats)
			if (!chat.deviceOnly && isChanged('c', chat)) add('c', chat.id, chat.id);
		for (const group of groups) if (isChanged('g', group)) add('g', group.id, '');

		const local = new Set<string>();
		const here = new Map(chats.map((chat) => [chat.id, chat]));
		const byChat = this.messages.orderBy('convId');
		const [convs, ids] = await Promise.all([byChat.keys(), byChat.primaryKeys()]);

		for (let i = 0; i < ids.length; i++) {
			const id = String(ids[i]);
			const conv = String(convs[i]);
			const chat = here.get(conv);

			local.add(id);

			if (chat && !chat.deviceOnly && !knownByKey.has(keyOf('m', id))) add('m', id, conv);
		}

		// what was here, and is gone without having been deleted, comes back from the shared copy
		const lost = new Set<string>();

		for (const row of known) {
			if (row.del || dirtyKeys.has(row.key)) continue;

			const [k, id] = [row.key[0], row.key.slice(2)];

			if (
				k === 'm'
					? !local.has(id) && !dirtyKeys.has(keyOf('c', row.conv))
					: k === 'c' && !here.has(id)
			)
				lost.add(row.conv);
		}

		// unless the user deleted it just now
		await this.flush();
		await this.sync.dirty.each((note) => {
			if (note.del) lost.delete(note.conv);
		});

		if (lost.size > 0) {
			await this.forgetMessages([...lost]);
			await this.sync.known.bulkDelete(
				[...lost].filter((id) => !here.has(id)).map((id) => keyOf('c', id))
			);
			await this.setMeta('after', 0);
		}

		if (found.length > 0) await this.sync.dirty.bulkPut(found);
	}

	private async sent(
		note: DirtyRow,
		row: SyncPushRow,
		{ rev, was }: { rev: number; was?: number }
	): Promise<void> {
		const before = await this.sync.known.get(note.key);

		if (rev === 0) await this.sync.known.delete(note.key);
		else await this.know({ ...row, rev }, row.k, note.conv);

		await this.settle([note]);

		if (row.k === 'm') {
			const progress = await this.sync.chats.get(note.conv);
			const pulled = progress?.pulled ?? 0;

			// nothing of another device's came in between, so there is nothing to fetch
			if (was === pulled) {
				await this.sync.chats.put({
					bytes: progress?.bytes ?? 0,
					id: note.conv,
					msgRev: Math.max(progress?.msgRev ?? 0, rev),
					pulled: rev
				});
			}
		} else if (row.k === 'c' && row.del) {
			await this.forgetMessages([row.id]);
		} else if (row.k === 'c' && (!before || before.del)) {
			// new to the shared copy, or back in it: all its messages have to follow
			await this.forgetMessages([row.id]);
			await this.noteMessages(row.id);
		}
	}

	private async setMeta(key: string, value: unknown): Promise<void> {
		await this.sync.meta.put({ key, value });
	}

	/** Drops notes that are dealt with, unless another write to the same row came since. */
	private async settle(notes: DirtyRow[]): Promise<void> {
		if (notes.length === 0) return;

		await this.sync.transaction('rw', this.sync.dirty, async () => {
			const now = await this.sync.dirty.bulkGet(notes.map((note) => note.key));

			await this.sync.dirty.bulkDelete(
				notes.filter((note, i) => now[i]?.mark === note.mark).map((note) => note.key)
			);
		});
	}

	/** The shared copy is a new one: everything here is compared with it from the start. */
	private async startOver(store: string): Promise<void> {
		await this.exclusive(async () => {
			await this.flush();
			await Promise.all([
				this.sync.known.clear(),
				this.sync.chats.clear(),
				this.sync.dirty.filter((row) => row.del).delete()
			]);
			await this.setMeta('after', 0);
			await this.scan();
			await this.setMeta('store', store);
		});
	}

	private async store(rows: DirtyRow[]): Promise<void> {
		await this.sync.transaction('rw', this.sync.dirty, async () => {
			const deleted = rows.filter((row) => row.k === 'c' && row.del).map((row) => row.id);

			if (deleted.length > 0) await this.sync.dirty.where('conv').anyOf(deleted).delete();

			await this.sync.dirty.bulkPut(rows);
		});
	}

	private tell(applied: SyncApplied): void {
		if (applied.changed.length > 0 || applied.deleted.length > 0 || applied.groups) {
			this.options.onApplied?.(applied);
		}
	}

	/** Writes to the chats without noting it as the user's. `work` may await this database only. */
	private async writeQuietly<T>(work: () => PromiseLike<T>): Promise<T> {
		return this.options.db.transaction(
			'rw',
			[this.conversations, this.groups, this.messages],
			async (trans) => {
				(trans as Transaction & { [FROM_SYNC]?: boolean })[FROM_SYNC] = true;

				return await work();
			}
		);
	}
}

interface Outgoing {
	note: DirtyRow;
	row: SyncPushRow;
}

/** One push: takes rows until it is full, and a large one only as its first. */
class Outbox {
	isFull = false;
	readonly rows: Outgoing[] = [];
	private bytes = 0;

	add(note: DirtyRow, row: SyncPushRow, size: number): void {
		if (this.isFull) return;

		if (this.rows.length > 0 && this.bytes + size > PUSH_BYTES) {
			this.isFull = true;

			return;
		}

		this.rows.push({ note, row });
		this.bytes += size;
		this.isFull = this.rows.length >= PUSH_ROWS || this.bytes >= PUSH_BYTES;
	}

	has(key: string): boolean {
		return this.rows.some(({ note }) => note.key === key);
	}
}

interface HookSet {
	(event: 'creating' | 'deleting' | 'updating', listener: (...args: never[]) => void): void;
	(event: 'creating' | 'deleting' | 'updating'): {
		unsubscribe(listener: (...args: never[]) => void): void;
	};
}
