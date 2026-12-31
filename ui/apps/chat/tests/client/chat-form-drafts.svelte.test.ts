// Guards what is typed in the chat form and not sent: its text is kept in local storage for each
// conversation and for the new chat, so a reload (a new form here) brings it back.

import ChatScreenFormTestWrapper from './components/ChatScreenFormTestWrapper.svelte';
import { page } from './components/fake-page.svelte.ts';
import { EditorView } from '@codemirror/view';
import { tick } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

type Hook = (navigation: { from: object | null }) => void;

const app = vi.hoisted(() => ({ after: [] as Hook[], before: [] as Hook[] }));

vi.mock('$app/state', () => import('./components/fake-page.svelte.ts'));
vi.mock('$app/navigation', () => ({
	afterNavigate: (hook: Hook) => app.after.push(hook),
	beforeNavigate: (hook: Hook) => app.before.push(hook),
	goto: vi.fn()
}));

const PREFIX = 'LlamaUi.draft.';

function saved(): Record<string, string> {
	return Object.fromEntries(
		Object.keys(localStorage)
			.filter((key) => key.startsWith(PREFIX))
			.map((key) => [key.slice(PREFIX.length), JSON.parse(localStorage.getItem(key)!).message])
	);
}

/** Opens the form as a freshly loaded page would, with nothing left in memory. */
async function open(chatId?: string) {
	page.params = { id: chatId };

	const { draftMessagesStore } = await import('#lib/stores/chat/drafts.svelte.ts');

	(draftMessagesStore as unknown as { drafts: Map<string, unknown> }).drafts.clear();

	const screen = await render(ChatScreenFormTestWrapper);

	await tick();

	const content = screen.container.querySelector<HTMLElement>('.cm-content');
	const editor = content && EditorView.findFromDOM(content);

	if (!editor) throw new Error('editor not rendered');

	return {
		close: () => screen.unmount(),
		text: () => editor.state.doc.toString(),
		type: async (text: string) => {
			await userEvent.click(editor.contentDOM);
			editor.dispatch({ selection: { anchor: editor.state.doc.length } });
			await userEvent.keyboard(text);
			await tick();
		}
	};
}

async function goTo(chatId?: string) {
	const from = {};

	app.before.forEach((hook) => hook({ from }));
	page.params = { id: chatId };
	app.after.forEach((hook) => hook({ from }));
	await tick();
}

describe('chat form drafts', () => {
	beforeEach(() => {
		app.after.length = 0;
		app.before.length = 0;
		localStorage.clear();
	});
	afterEach(() => localStorage.clear());

	it.each([
		['a conversation', 'chat-a', 'chat-a'],
		['a new chat', undefined, '__new_chat__']
	])('brings the text of %s back after a reload', async (_name, chatId, key) => {
		const before = await open(chatId);

		await before.type('one{Shift>}{Enter}{Enter}{/Shift}two');
		await vi.waitFor(() => expect(saved()).toEqual({ [key]: 'one\n\ntwo' }));
		before.close();

		const after = await open(chatId);

		expect(after.text()).toBe('one\n\ntwo');
	});

	it('saves at once when the page goes away', async () => {
		const form = await open('chat-a');

		await form.type('unsaved');
		window.dispatchEvent(new Event('pagehide'));

		expect(saved()).toEqual({ 'chat-a': 'unsaved' });
	});

	it('keeps each conversation and the new chat apart', async () => {
		const form = await open();

		await form.type('new');
		await goTo('chat-a');
		expect(form.text()).toBe('');

		await form.type('for a');
		await goTo('chat-b');
		expect(form.text()).toBe('');
		expect(saved()).toEqual({ __new_chat__: 'new', 'chat-a': 'for a' });

		form.close();
		app.before.length = 0;
		app.after.length = 0;

		const reloaded = await open('chat-a');

		expect(reloaded.text()).toBe('for a');
		await goTo();
		expect(reloaded.text()).toBe('new');
	});

	it('forgets a text that was deleted again', async () => {
		const form = await open('chat-a');

		await form.type('ab');
		await vi.waitFor(() => expect(saved()).toEqual({ 'chat-a': 'ab' }));
		await form.type('{Backspace}{Backspace}');
		await vi.waitFor(() => expect(saved()).toEqual({}));
	});
});
