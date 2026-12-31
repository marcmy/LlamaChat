// Guards the chat form input contract: a markdown editor whose value stays the exact
// markdown source, with mention links shown as badges while their block is edited and,
// with the live preview setting on, every block rendered once the editor loses focus. The form's
// key and paste handlers run first and win when they handle the event.

import { EditorView } from '@codemirror/view';
import ChatFormInput from '#lib/components/app/chat/ChatForm/ChatFormInput/ChatFormInput.svelte';
import { SETTINGS_KEYS } from '#lib/constants/index.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { tick } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { userEvent } from 'vitest/browser';
import { render } from 'vitest-browser-svelte';

const MENTION = '[notes.md](file:///tmp/notes.md)';

function editorIn(container: HTMLElement): EditorView {
	const el = container.querySelector<HTMLElement>('.cm-content');
	const view = el && EditorView.findFromDOM(el);

	if (!view) throw new Error('editor not rendered');

	return view;
}

async function settle() {
	await tick();
	await new Promise((resolve) => requestAnimationFrame(() => resolve(null)));
}

describe('ChatFormInput', () => {
	it('keeps the typed markdown byte-exact in the value', async () => {
		const screen = await render(ChatFormInput, { value: '' });
		const editor = editorIn(screen.container);

		await userEvent.click(editor.contentDOM);
		await userEvent.keyboard('## Title{Shift>}{Enter}{Enter}{/Shift}- **bold** `code`');
		await settle();

		expect(editor.state.doc.toString()).toBe('## Title\n\n- **bold** `code`');
	});

	it('shows a mention link as a badge in the block being edited', async () => {
		const screen = await render(ChatFormInput, { value: `see ${MENTION} ok` });
		const editor = editorIn(screen.container);

		editor.focus();
		editor.dispatch({ selection: { anchor: 0 } });
		await settle();

		const line = screen.container.querySelector('.cm-line');

		expect(line?.textContent).toContain('notes.md');
		expect(line?.textContent).not.toContain('file://');
		expect(editor.state.doc.toString()).toBe(`see ${MENTION} ok`);
	});

	it('leaves a mention link in a code block as text', async () => {
		const screen = await render(ChatFormInput, { value: `~~~\n${MENTION}\n~~~` });
		const editor = editorIn(screen.container);

		editor.focus();
		editor.dispatch({ selection: { anchor: 0 } });
		await settle();

		expect(screen.container.querySelector('.cm-content')?.textContent).toContain('file://');
	});

	it('steps over a mention badge as one unit', async () => {
		const screen = await render(ChatFormInput, { value: `a ${MENTION}` });
		const editor = editorIn(screen.container);

		editor.focus();
		editor.dispatch({ selection: { anchor: editor.state.doc.length } });
		await settle();

		await userEvent.keyboard('{Backspace}');
		await settle();

		expect(editor.state.doc.toString()).toBe('a ');
	});

	it('renders every block like a chat message once blurred, with the live preview on', async () => {
		settingsStore.updateConfig(SETTINGS_KEYS.LIVE_MARKDOWN_PREVIEW, true);

		try {
			const screen = await render(ChatFormInput, { value: '# Title\n\nSome **bold** text' });
			const editor = editorIn(screen.container);

			editor.contentDOM.blur();
			await vi.waitFor(() => {
				expect(screen.container.querySelector('.cm-md-block h1')?.textContent).toBe('Title');
				expect(screen.container.querySelector('.cm-md-block strong')?.textContent).toBe('bold');
			});
		} finally {
			settingsStore.updateConfig(SETTINGS_KEYS.LIVE_MARKDOWN_PREVIEW, false);
		}
	});

	it('shows the plain markdown, with mention badges, by default', async () => {
		try {
			const screen = await render(ChatFormInput, { value: `# Title\n\nsee ${MENTION}` });
			const editor = editorIn(screen.container);

			editor.contentDOM.blur();
			await settle();

			const lines = [...screen.container.querySelectorAll('.cm-line')].map((l) => l.textContent);

			expect(screen.container.querySelector('.cm-md-block')).toBeNull();
			expect(lines[0]).toBe('# Title');
			expect(lines.at(-1)).toContain('notes.md');
			expect(lines.at(-1)).not.toContain('file://');

			settingsStore.updateConfig(SETTINGS_KEYS.LIVE_MARKDOWN_PREVIEW, true);

			await vi.waitFor(() =>
				expect(screen.container.querySelector('.cm-md-block h1')?.textContent).toBe('Title')
			);
		} finally {
			settingsStore.updateConfig(SETTINGS_KEYS.LIVE_MARKDOWN_PREVIEW, false);
		}
	});

	it('spellchecks, autocorrects and autocapitalizes like a textarea', async () => {
		const screen = await render(ChatFormInput, { value: '' });
		const content = editorIn(screen.container).contentDOM;

		expect(content.getAttribute('spellcheck')).toBe('true');
		expect(content.getAttribute('autocorrect')).toBe('on');
		expect(content.getAttribute('autocapitalize')).toBe('on');
	});

	describe.each([false, true])('arrow keys (live preview: %s)', (livePreview) => {
		beforeEach(() => settingsStore.updateConfig(SETTINGS_KEYS.LIVE_MARKDOWN_PREVIEW, livePreview));
		afterEach(() => settingsStore.updateConfig(SETTINGS_KEYS.LIVE_MARKDOWN_PREVIEW, false));

		/** The selection's anchor and head as `line:column`, before and after each of `count` presses. */
		async function press(value: string, start: number, key: string, count: number) {
			const screen = await render(ChatFormInput, { value });
			const editor = editorIn(screen.container);
			const at = (offset: number) => {
				const line = editor.state.doc.lineAt(offset);

				return `${line.number}:${offset - line.from}`;
			};

			editor.focus();
			editor.dispatch({ selection: { anchor: start } });
			await settle();

			const anchors = new Set<string>();
			const heads = [at(start)];

			for (let i = 0; i < count; i++) {
				await userEvent.keyboard(key);
				await settle();
				anchors.add(at(editor.state.selection.main.anchor));
				heads.push(at(editor.state.selection.main.head));
			}

			expect(editor.state.doc.toString()).toBe(value);

			return { anchors: [...anchors], heads };
		}

		it.each([
			['line breaks', 'aaa\naaa\naaa', ['3:3', '2:3', '1:3']],
			['blank lines', 'aaa\n\naaa\n\naaa', ['5:3', '4:0', '3:3', '2:0', '1:3']],
			[
				'a list and a code block',
				'- a\n- a\n\n~~~\naaa\n~~~',
				['6:3', '5:3', '4:3', '3:0', '2:3', '1:3']
			]
		])('go one line at a time over %s, keeping the column', async (_name, value, up) => {
			// `~`, `-` and `a` differ in width: compare columns only where the letters are the same
			const lines = (steps: string[]) =>
				value.includes('~') ? steps.map((step) => step.split(':')[0]) : steps;
			const count = up.length - 1;

			expect(lines((await press(value, value.length, '{ArrowUp}', count)).heads)).toEqual(
				lines(up)
			);
			expect(lines((await press(value, value.indexOf('\n'), '{ArrowDown}', count)).heads)).toEqual(
				lines([...up].reverse())
			);
		});

		// @codemirror/view before 6.44.5 hung here and lost the letter
		it('types on the empty line the arrows lead to, above another block', async () => {
			const screen = await render(ChatFormInput, { value: 'aaa\n\nbbb\n\nccc' });
			const editor = editorIn(screen.container);

			editor.focus();
			editor.dispatch({ selection: { anchor: editor.state.doc.length } });
			await settle();
			await userEvent.keyboard('{ArrowUp}x');
			await settle();
			expect(editor.state.doc.toString()).toBe('aaa\n\nbbb\nx\nccc');

			await userEvent.keyboard('{Backspace}{ArrowUp}{ArrowUp}y');
			await settle();
			expect(editor.state.doc.toString()).toBe('aaa\ny\nbbb\n\nccc');
		});

		it('extends the selection one line at a time with Shift', async () => {
			const value = 'aaa\n\naaa\n\naaa';
			const down = await press(value, 0, '{Shift>}{ArrowDown}{/Shift}', 4);

			expect(down).toEqual({ anchors: ['1:0'], heads: ['1:0', '2:0', '3:0', '4:0', '5:0'] });

			const up = await press(value, value.length, '{Shift>}{ArrowUp}{/Shift}', 4);

			expect(up).toEqual({ anchors: ['5:3'], heads: ['5:3', '4:0', '3:3', '2:0', '1:3'] });
		});

		it('goes through every row of a wrapped line before the next block', async () => {
			const value = `${'word '.repeat(200)}\n\nend`;
			const { heads } = await press(value, 0, '{ArrowDown}', 3);

			expect(heads.every((head) => head.startsWith('1:'))).toBe(true);
			expect(new Set(heads).size).toBe(4);

			const back = await press(value, value.length, '{ArrowUp}', 3);

			expect(back.heads.map((head) => head.split(':')[0])).toEqual(['3', '2', '1', '1']);
			// it comes in at the last row, not at the start of the paragraph
			expect(Number(back.heads[2].split(':')[1])).toBeGreaterThan(value.length / 2);
		});
	});

	it('lets the form handle a key first and keeps it from the editor', async () => {
		const onKeydown = vi.fn((event: KeyboardEvent) => {
			if (event.key === 'Enter') event.preventDefault();
		});
		const screen = await render(ChatFormInput, { onKeydown, value: 'hello' });
		const editor = editorIn(screen.container);

		editor.focus();
		editor.dispatch({ selection: { anchor: 5 } });
		await userEvent.keyboard('{Enter}');
		await settle();

		expect(onKeydown).toHaveBeenCalled();
		expect(editor.state.doc.toString()).toBe('hello');
	});

	it('leaves a paste the form handles out of the editor', async () => {
		const onPaste = vi.fn((event: ClipboardEvent) => event.preventDefault());
		const screen = await render(ChatFormInput, { onPaste, value: '' });
		const editor = editorIn(screen.container);
		const clipboardData = new DataTransfer();

		clipboardData.setData('text/plain', 'pasted');
		editor.focus();
		editor.contentDOM.dispatchEvent(
			new ClipboardEvent('paste', { bubbles: true, cancelable: true, clipboardData })
		);
		await settle();

		expect(onPaste).toHaveBeenCalled();
		expect(editor.state.doc.toString()).toBe('');
	});
});
