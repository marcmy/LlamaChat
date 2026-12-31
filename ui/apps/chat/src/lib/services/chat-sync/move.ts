/**
 * Moves the chats a phone still has in its own browser to the PC, once it uses the chats there.
 *
 * `upload` sends what the PC does not have, by the same rules as any sync. `clear` then removes here
 * what the PC has shown to have, chat by chat; anything else stays where it is and is counted.
 */

import { type ChatSyncApi, ChatSyncEngine, type ChatTables } from './engine.ts';
import { IDXDB_TABLES } from '#lib/constants/index.ts';
import Dexie from 'dexie';

export class ChatMove {
	private readonly api: ChatSyncApi;
	private readonly db: ChatTables;
	private readonly name: string;
	/** Chats of which the PC did not take everything. */
	private refused: ReadonlySet<string> = new Set();

	/** Removes what the PC has. Returns how many chats had to stay. */
	async clear(): Promise<number> {
		const conversations = this.db[IDXDB_TABLES.conversations];
		const messages = this.db[IDXDB_TABLES.messages];

		let left = 0;

		for (const conversation of await conversations.toArray()) {
			const { deviceOnly, id } = conversation;
			const onPc = deviceOnly || this.refused.has(id) ? null : await this.idsOnPc(id);
			const isMoved =
				onPc !== null &&
				(await this.db.transaction('rw', [conversations, messages], async () => {
					const here = await messages.where('convId').equals(id).primaryKeys();

					if (!here.every((key) => onPc.has(String(key)))) return false;

					await messages.bulkDelete(here);
					await conversations.delete(id);

					return true;
				}));

			if (!isMoved) left++;
		}

		if (left === 0) {
			await this.db[IDXDB_TABLES.groups].clear();
			await Dexie.delete(this.name);
		}

		return left;
	}

	constructor(options: { api: ChatSyncApi; db: ChatTables; name: string }) {
		this.api = options.api;
		this.db = options.db;
		this.name = options.name;
	}

	async isNeeded(): Promise<boolean> {
		const counts = await Promise.all([
			this.db[IDXDB_TABLES.conversations].count(),
			this.db[IDXDB_TABLES.groups].count()
		]);

		return counts.some((count) => count > 0);
	}

	/** False when it did not get done, as when sharing is off. */
	async upload(): Promise<boolean> {
		// what this browser only has the name of, it need not fetch any more
		const engine = new ChatSyncEngine({
			api: this.api,
			db: this.db,
			isWanted: () => false,
			name: this.name
		});

		try {
			const isDone = await engine.run();

			this.refused = engine.tooLarge;

			return isDone;
		} finally {
			engine.close();
		}
	}

	/** The messages of a chat the PC has or knows to be deleted. Null when it does not have the chat. */
	private async idsOnPc(convId: string): Promise<Set<string> | null> {
		const found = new Set<string>();

		for (let after = 0; ;) {
			const page = await this.api.messages(convId, after);

			if (page.gone) return null;

			for (const { id } of page.rows) found.add(id);

			if (!page.more) return found;

			after = page.rev;
		}
	}
}
