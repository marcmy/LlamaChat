import type { SyncApplied } from '#lib/services/chat-sync/engine.ts';
import type { SyncRow } from '#lib/services/chat-sync/merge.ts';
import {
	DirectChats,
	type DirectChatsApi,
	type DirectWriteOp
} from '#lib/services/direct-chats.ts';
import type { DatabaseMessage } from '#lib/types/database.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

interface Row {
	body?: Record<string, unknown>;
	conv?: string;
	id: string;
	k: 'c' | 'g' | 'm';
	rev: number;
}

/** The PC, as far as a phone can tell. `down`: it does not answer; `lost`: its next answers get lost. */
class Pc {
	api: DirectChatsApi = {
		changes: async (after) => {
			this.answer();

			const rows = [...this.rows.values()].filter((row) => row.k !== 'm');

			return {
				more: false,
				rows: rows
					.map((row) => ({ ...row, msgRev: this.msgRev(row.id) }))
					.filter((row) => Math.max(row.rev, row.msgRev) > after)
					.map(({ body, id, k, msgRev, rev }) => ({
						body,
						del: body ? 0 : 1,
						id,
						k,
						msgRev,
						rev
					})) as unknown as SyncRow[],
				seq: this.seq,
				store: 's'
			};
		},
		head: async () => ({ enabled: true, seq: this.seq, store: 's' }),
		messages: async (conv, after) => {
			this.answer();

			const rows = [...this.rows.values()].filter((row) => row.conv === conv && row.rev > after);

			return {
				gone: !this.rows.get(`c:${conv}`)?.body,
				more: false,
				rev: Math.max(after, this.msgRev(conv)),
				rows: rows.map(({ body, id, k, rev }) => ({
					body,
					del: body ? 0 : 1,
					id,
					k,
					rev
				})) as unknown as SyncRow[]
			};
		},
		texts: async () => ({ rows: [] }),
		write: async (_store, id, ops) => {
			this.answer();

			if (ops.some(this.refuses)) throw Object.assign(new Error(), { status: 413 });

			const from = this.seq;
			const chats: Record<string, { was: number; rev: number }> = {};

			if (!this.seen.has(id)) {
				this.seen.add(id);
				this.writes++;

				for (const op of ops) {
					const was = op.conv ? this.msgRev(op.conv) : 0;

					this.apply(op);

					if (op.conv) chats[op.conv] = { rev: this.seq, was: chats[op.conv]?.was ?? was };
				}
			}

			if (this.lost > 0) {
				this.lost--;

				throw new TypeError('Failed to fetch');
			}

			return { chats, from, seq: this.seq };
		}
	};
	down = false;
	lost = 0;
	refuses: (op: DirectWriteOp) => boolean = () => false;
	rows = new Map<string, Row>();
	seen = new Set<string>();
	seq = 0;

	writes = 0;

	apply(op: DirectWriteOp): void {
		const key = `${op.k}:${op.id}`;
		const old = this.rows.get(key);

		if (!op.put && !old?.body) return;

		if (op.conv && !this.rows.get(`c:${op.conv}`)?.body) return;

		const body = op.del ? undefined : { ...(op.put ?? old!.body), ...op.set };

		for (const name of op.unset ?? []) delete body?.[name];

		this.rows.set(key, { body, conv: op.conv, id: op.id, k: op.k, rev: ++this.seq });
	}

	body(id: string): Record<string, unknown> | undefined {
		return [...this.rows.values()].find((row) => row.id === id)?.body;
	}

	msgRev(conv: string): number {
		return Math.max(0, ...[...this.rows.values()].filter((r) => r.conv === conv).map((r) => r.rev));
	}

	private answer(): void {
		if (this.down) throw new TypeError('Failed to fetch');
	}
}

const message = (convId: string, content: string, parent: string | null) =>
	({
		children: [],
		content,
		convId,
		parent,
		role: 'user',
		timestamp: Date.now(),
		type: 'text'
	}) as unknown as Omit<DatabaseMessage, 'id'>;

describe('DirectChats', () => {
	let pc: Pc;
	let applied: SyncApplied[];
	let failing: boolean[];
	let refused: number;

	const phone = async () => {
		const direct = new DirectChats({
			api: pc.api,
			onApplied: (a) => applied.push(a),
			onRefused: () => refused++,
			onSaving: (isFailing) => failing.push(isFailing)
		});

		await direct.refresh();

		return direct;
	};
	const settle = (ms = 5000) => vi.advanceTimersByTimeAsync(ms);

	beforeEach(() => {
		vi.useFakeTimers();
		pc = new Pc();
		applied = [];
		failing = [];
		refused = 0;
	});
	afterEach(() => void vi.useRealTimers());

	it('saves a chat with its messages, and another device reads the same', async () => {
		const a = await phone();
		const chat = await a.createConversation('Chat');
		const root = await a.createRootMessage(chat.id);
		const first = await a.createMessageBranch(message(chat.id, 'one', root), root);

		await settle();

		const b = await phone();
		const seen = await b.getConversationMessages(chat.id);

		expect(seen.map((m) => m.id)).toEqual([root, first.id]);
		expect(seen[0].children).toEqual([first.id]);
		expect((await b.getConversation(chat.id))?.currNode).toBe(first.id);
		expect(pc.body(first.id)).not.toHaveProperty('children');
		expect(a.hasUnsaved).toBe(false);
	});

	it('holds what cannot be sent, and sends it once', async () => {
		const a = await phone();
		const chat = await a.createConversation('Chat');
		const root = await a.createRootMessage(chat.id);

		await settle();
		pc.down = true;

		const answer = await a.createMessageBranch(message(chat.id, '', root), root);

		for (let i = 1; i <= 20; i++) {
			await a.updateMessage(answer.id, { content: 'word '.repeat(i) });
			await settle(500);
		}

		expect(failing.at(-1)).toBe(true);
		expect(pc.body(answer.id)).toBeUndefined();
		expect((await a.getConversationMessages(chat.id)).at(-1)?.content).toBe('word '.repeat(20));

		pc.down = false;
		await settle(20_000);

		expect(failing.at(-1)).toBe(false);
		expect(pc.body(answer.id)?.content).toBe('word '.repeat(20));
		expect(a.hasUnsaved).toBe(false);
	});

	it('does not do a write twice whose answer was lost, nor undo what came after it', async () => {
		const a = await phone();
		const chat = await a.createConversation('Before');

		await settle();
		pc.lost = 1;
		await a.updateConversation(chat.id, { name: 'Mine' });
		await settle(100);
		pc.apply({ id: chat.id, k: 'c', set: { name: 'Theirs' } });
		await settle(20_000);

		expect(pc.body(chat.id)?.name).toBe('Theirs');
		expect((await a.getConversation(chat.id))?.name).toBe('Theirs');
	});

	it('keeps an unsaved change on top of what another device changes', async () => {
		const a = await phone();
		const chat = await a.createConversation('Chat');

		await settle();
		pc.down = true;
		await a.updateConversation(chat.id, { pinned: true });
		pc.apply({ id: chat.id, k: 'c', set: { name: 'Renamed' } });
		await settle(2000);
		pc.down = false;
		await a.refresh();

		expect(await a.getConversation(chat.id)).toMatchObject({ name: 'Renamed', pinned: true });
		await settle(20_000);
		expect(pc.body(chat.id)).toMatchObject({ name: 'Renamed', pinned: true });
	});

	it('follows an open chat and drops one deleted elsewhere', async () => {
		const a = await phone();
		const chat = await a.createConversation('Chat');
		const root = await a.createRootMessage(chat.id);

		await settle();

		const b = await phone();

		await b.getConversationMessages(chat.id);

		const added = await a.createMessageBranch(message(chat.id, 'new', root), root);

		await settle();
		await b.refresh();

		const seen = await b.getConversationMessages(chat.id);

		expect(seen.at(-1)?.id).toBe(added.id);
		expect(seen[0].children).toEqual([added.id]);

		await a.deleteConversation(chat.id);
		await settle();
		await b.refresh();

		expect(applied.at(-1)?.deleted).toEqual([chat.id]);
		expect(await b.getConversation(chat.id)).toBeUndefined();
		await b.updateMessage(added.id, { content: 'too late' });
		await settle();
		expect(b.hasUnsaved).toBe(false);
	});

	it('deletes a branch, and hangs forks on the chat above', async () => {
		const a = await phone();
		const top = await a.createConversation('Top');
		const middle = await a.createConversation('Middle', {
			forkedFromConversationId: top.id
		} as never);
		const low = await a.createConversation('Low', { forkedFromConversationId: middle.id } as never);
		const root = await a.createRootMessage(top.id);
		const one = await a.createMessageBranch(message(top.id, 'one', root), root);

		await a.createMessageBranch(message(top.id, 'two', one.id), one.id);
		await settle();
		await a.deleteMessageCascading(top.id, one.id);
		await a.deleteConversation(middle.id);
		await settle();

		const b = await phone();

		expect((await b.getConversationMessages(top.id)).map((m) => m.id)).toEqual([root]);
		expect((await b.getConversation(low.id))?.forkedFromConversationId).toBe(top.id);
	});

	it('says so when one message is refused, and saves the rest', async () => {
		pc.refuses = (op) => String(op.put?.content).startsWith('huge');

		const a = await phone();
		const chat = await a.createConversation('Chat');
		const root = await a.createRootMessage(chat.id);
		const good = await a.createMessageBranch(message(chat.id, 'good', root), root);
		const huge = await a.createMessageBranch(message(chat.id, 'huge', good.id), good.id);

		await settle(20_000);

		expect(refused).toBe(1);
		expect(pc.body(good.id)?.content).toBe('good');
		expect(pc.body(huge.id)).toBeUndefined();
		expect(a.hasUnsaved).toBe(false);
	});

	it('writes an answer that comes in word by word in few requests', async () => {
		const a = await phone();
		const chat = await a.createConversation('Chat');
		const root = await a.createRootMessage(chat.id);
		const answer = await a.createMessageBranch(message(chat.id, '', root), root);

		await settle();
		pc.writes = 0;

		for (let i = 1; i <= 100; i++) {
			await a.updateMessage(answer.id, { content: 'x'.repeat(i) });
			await settle(50);
		}

		await settle();
		expect(pc.body(answer.id)?.content).toBe('x'.repeat(100));
		expect(pc.writes).toBeLessThan(8);
	});
});
