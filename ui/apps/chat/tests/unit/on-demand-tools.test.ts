// The desktop and Tor Browser tools are sent only when a conversation needs them. These check the
// choice itself: what opens a chat, what the loader can and cannot bring in, and what it costs.

import {
	neededOnDemandTools,
	offeredTools,
	resolveToolRequest,
	TOOL_LOADER_NAME,
	toolLoaderDefinition,
	toolLoaderResult
} from '#lib/utils/on-demand-tools.ts';
import {
	COMPUTER_INPUT_TOOLS,
	COMPUTER_LAUNCH_TOOLS,
	COMPUTER_READ_ONLY_TOOLS,
	TOR_BROWSER_INTERACTIVE_TOOLS,
	TOR_BROWSER_READ_ONLY_TOOLS
} from '#lib/utils/tool-permission-policy.ts';
import { describe, expect, it } from 'vitest';

const COMPUTER = [...COMPUTER_READ_ONLY_TOOLS, ...COMPUTER_INPUT_TOOLS, ...COMPUTER_LAUNCH_TOOLS];
const ALL = [...COMPUTER, ...TOR_BROWSER_READ_ONLY_TOOLS, ...TOR_BROWSER_INTERACTIVE_TOOLS];
const tool = (name: string) => ({ function: { name } });
const ask = (...tools: string[]) => JSON.stringify({ action: 'enable', tools });
const needed = (
	goals: string[],
	calls: { arguments?: string; name?: string }[] = [],
	available = ALL
) => [...neededOnDemandTools({ available, calls, goals })];

describe('on-demand tools', () => {
	it('names all 30 tools in the loader and can load every one of them', () => {
		expect(ALL).toHaveLength(30);

		const { description } = toolLoaderDefinition(ALL).function;

		for (const name of ALL) {
			expect(description).toContain(name.replace(/^(?:computer|tor_browser)_/, ''));
			expect(resolveToolRequest(ask(name), ALL)).toEqual({ enabled: [name], rejected: [] });
		}
	});

	it('opens an ordinary chat with the loader alone, and a desktop or onion request with what it needs', () => {
		expect(needed(['Explain quantum tunnelling', 'Click the link on https://example.com'])).toEqual(
			[]
		);
		expect(needed(['Open Notepad and type a poem'])).toEqual(
			expect.arrayContaining([
				'computer_launch_app',
				'computer_find_elements',
				'computer_element_action'
			])
		);
		expect(needed(['Read this .onion page'])).toEqual(
			expect.arrayContaining(['tor_browser_goto', 'tor_browser_extract'])
		);
	});

	it('keeps what the conversation loaded or used, and never drops a tool later on', () => {
		const calls = [{ arguments: ask('computer_drag'), name: TOOL_LOADER_NAME }];
		const first = needed(['Open Notepad'], calls);

		expect(first).toContain('computer_drag');
		expect(needed(['Open Notepad', 'thanks'], [...calls, { name: 'computer_click' }])).toEqual(
			expect.arrayContaining([...first, 'computer_click'])
		);
	});

	it('loads whole groups and short names, but not a short name two groups share', () => {
		expect(resolveToolRequest(ask('computer'), ALL).enabled).toHaveLength(COMPUTER.length);
		expect(resolveToolRequest(ask('tor_browser_*'), ALL).enabled).toHaveLength(13);
		expect(resolveToolRequest(ask('press_keys'), ALL).enabled).toEqual(['computer_press_keys']);
		expect(resolveToolRequest(ask('screenshot'), ALL)).toEqual({
			enabled: [],
			rejected: ['screenshot']
		});
	});

	it('cannot load a tool that is switched off, or anything outside the two groups', () => {
		const available = ALL.filter((name) => name !== 'computer_click');

		for (const name of ['computer_click', 'click', 'exec_shell_command']) {
			expect(resolveToolRequest(ask(name), ['tor_browser_goto', 'computer_wait']).enabled).toEqual(
				[]
			);
		}

		expect(
			needed(['Click with the mouse in Notepad'], [{ name: 'computer_click' }], available)
		).not.toContain('computer_click');
		expect(toolLoaderResult(ask('computer_click'), available)).toMatchObject({ isError: true });
		expect(toolLoaderDefinition(available).function.description).not.toMatch(
			/\bclick\b.*Tor Browser/
		);
	});

	it('answers malformed calls with the names, not with a tool', () => {
		for (const raw of [undefined, '', 'null', '[]', '{"tools":5}', '{"tools":', '{}']) {
			expect(toolLoaderResult(raw, ALL)).toMatchObject({ isError: true });
			expect(needed([], [{ arguments: raw, name: TOOL_LOADER_NAME }])).toEqual([]);
		}
	});

	it('leaves the other tools first and in order, and drops the loader once nothing is held back', () => {
		const tools = ['read_file', ...ALL, 'brave_search'].map(tool);
		const some = offeredTools(tools, new Set(['computer_wait']));

		expect(some.tools.map((t) => t.function.name)).toEqual([
			'read_file',
			'brave_search',
			'computer_wait'
		]);
		expect(some.loader?.function.name).toBe(TOOL_LOADER_NAME);
		expect(offeredTools(tools, new Set(ALL))).toEqual({ loader: null, tools });
		expect(offeredTools([tool('read_file')], new Set())).toMatchObject({ loader: null });
		// a tool of the user's with the loader's name: hold nothing back rather than hide either
		expect(offeredTools([tool(TOOL_LOADER_NAME), ...tools], new Set()).loader).toBeNull();
	});
});
