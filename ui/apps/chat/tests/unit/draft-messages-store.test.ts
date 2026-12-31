// The saved half of the drafts store: which typed texts stay in local storage, and that a full,
// blocked or damaged storage never gets in the way of typing.

import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('$app/env', () => ({ browser: true, dev: false }));

import { DRAFT_SAVED_MAX_CHARS, DRAFT_SAVED_MAX_COUNT } from '#lib/constants/index.ts';
import { draftMessagesStore as store } from '#lib/stores/chat/drafts.svelte.ts';

const PREFIX = 'LlamaUi.draft.';

/** Local storage as the browser has it: its keys are its own properties. */
function fakeStorage(): Storage {
	const methods = {
		getItem(this: Record<string, string>, key: string) {
			return Object.hasOwn(this, key) ? this[key] : null;
		},
		removeItem(this: Record<string, string>, key: string) {
			delete this[key];
		},
		setItem(this: Record<string, string>, key: string, value: string) {
			this[key] = value;
		}
	};

	return Object.create(methods) as Storage;
}

const savedIds = () =>
	Object.keys(localStorage)
		.filter((key) => key.startsWith(PREFIX))
		.map((key) => key.slice(PREFIX.length));

describe('saved drafts', () => {
	beforeEach(() => {
		vi.useFakeTimers();
		vi.stubGlobal('localStorage', fakeStorage());
	});
	afterEach(() => {
		vi.useRealTimers();
		vi.unstubAllGlobals();
	});

	it('saves the text of a draft, never its files or attachments', () => {
		const file = { id: 'f', name: 'secret.txt' } as unknown as ChatUploadedFile;

		store.saveDraftMessage('a', 'hello', [file]);

		expect(JSON.parse(localStorage.getItem(`${PREFIX}a`)!)).toEqual({
			message: 'hello',
			savedAt: Date.now()
		});
		store.clearDraftMessage('a');
		expect(savedIds()).toEqual([]);
	});

	it('saves a queued message returned to a conversation that is not open', () => {
		store.saveText('a', 'typed');
		store.returnQueuedMessage('a', 'queued', [], false);

		expect(JSON.parse(localStorage.getItem(`${PREFIX}a`)!).message).toBe('queued\n\ntyped');
		store.clearDraftMessage('a');
	});

	it('forgets the conversations that are gone, and only those', () => {
		for (const id of ['a', 'b', undefined]) store.saveText(id, 'text');

		store.forgetConversations(['a']);

		expect(savedIds()).toEqual(['b', '__new_chat__']);
	});

	it('keeps the ones changed last when there are too many', () => {
		localStorage.setItem('LlamaUi.config', '{}');

		for (let i = 0; i <= DRAFT_SAVED_MAX_COUNT; i++) {
			vi.setSystemTime(1000 + i);
			store.saveText(`c${i}`, 'text');
		}

		expect(savedIds()).toHaveLength(DRAFT_SAVED_MAX_COUNT);
		expect(savedIds()).not.toContain('c0');
		expect(localStorage.getItem('LlamaUi.config')).toBe('{}');
	});

	it('keeps all of them together within the size', () => {
		const half = 'x'.repeat(DRAFT_SAVED_MAX_CHARS / 2);

		for (const [i, id] of ['a', 'b', 'c'].entries()) {
			vi.setSystemTime(1000 + i);
			store.saveText(id, half);
		}

		expect(savedIds()).toEqual(['b', 'c']);

		// one that is too long by itself is not kept, nor an older version of it, nor at the cost of others
		store.saveText('c', 'x'.repeat(DRAFT_SAVED_MAX_CHARS + 1));
		expect(savedIds()).toEqual(['b']);
	});

	it('goes on without a storage that is damaged, full or blocked', () => {
		localStorage.setItem(`${PREFIX}a`, '{broken');
		expect(store.getDraftMessage('a').message).toBe('');

		vi.stubGlobal('localStorage', {
			...fakeStorage(),
			getItem: () => {
				throw new Error('blocked');
			},
			removeItem: () => {
				throw new Error('blocked');
			},
			setItem: () => {
				throw new Error('full');
			}
		});
		store.saveDraftMessage('a', 'text', []);
		expect(store.getDraftMessage('a').message).toBe('text');
		store.clearDraftMessage('a');
		expect(store.getDraftMessage('a').message).toBe('');
	});
});
