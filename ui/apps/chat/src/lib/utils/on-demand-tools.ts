/**
 * On-demand tool schemas: the desktop (computer_*) and Tor Browser (tor_browser_*) tools cost
 * thousands of tokens and most chats never use them. The model gets the few that fit the request,
 * and one small loader naming the rest.
 *
 * A loaded tool keeps its own name and schema and runs through the same permission check and the
 * same dispatch as before: the loader only decides which definitions are sent, it runs nothing.
 *
 * Shared with the Agent Service, which imports this file directly: no app imports here.
 */

import { desktopIntent, desktopToolPicks, torBrowserToolPicks } from './desktop-intent.ts';

/** The same name and arguments as the Agent Service's catalog, so one instruction fits both. */
export const TOOL_LOADER_NAME = 'tool_catalog';

export const ON_DEMAND_GROUPS = [
	{ about: 'Windows desktop apps', id: 'computer', prefix: 'computer_' },
	{ about: 'Tor Browser, .onion pages', id: 'tor_browser', prefix: 'tor_browser_' }
] as const;

interface NamedTool {
	function: { name: string };
}

/** A tool call as a conversation holds it: the name, and the arguments as the model wrote them. */
export interface PastToolCall {
	arguments?: string;
	name?: string;
}

export function isOnDemandTool(name: string): boolean {
	return ON_DEMAND_GROUPS.some((group) => name.startsWith(group.prefix));
}

/** The on-demand tools a request most likely needs, best first; none when it is about neither. */
export function onDemandPicks(goal: string): string[] {
	return [...(desktopIntent(goal) ? desktopToolPicks(goal) : []), ...torBrowserToolPicks(goal)];
}

/**
 * The tools a loader call asks for, out of the ones this conversation may use. A group's name
 * stands for all of its tools, and a name without its prefix counts when only one tool has it.
 */
export function resolveToolRequest(
	rawArgs: string | undefined,
	available: readonly string[]
): { enabled: string[]; rejected: string[] } {
	let requested: unknown;

	try {
		requested = (JSON.parse(rawArgs || '{}') as { tools?: unknown } | null)?.tools;
	} catch {
		requested = undefined;
	}

	const names = (Array.isArray(requested) ? requested : [requested])
		.filter((name): name is string => typeof name === 'string')
		.flatMap((name) => name.split(','))
		.map((name) => name.trim())
		.filter(Boolean);
	const enabled = new Set<string>();
	const rejected: string[] = [];

	for (const name of names) {
		const group = ON_DEMAND_GROUPS.find(({ id }) => id === name.replace(/_?\*$/, ''));
		const matches = available.filter((tool) =>
			group
				? tool.startsWith(group.prefix)
				: tool === name || ON_DEMAND_GROUPS.some(({ prefix }) => tool === prefix + name)
		);

		if (matches.length === 0 || (!group && matches.length > 1)) rejected.push(name);
		else for (const match of matches) enabled.add(match);
	}

	return { enabled: [...enabled], rejected };
}

/**
 * The on-demand tools a conversation needs: those its requests point at, and those it already
 * loaded or used. Read from the conversation alone, so it only grows and is the same for the next
 * request, for one that warms the cache and for the context gauge.
 */
export function neededOnDemandTools(params: {
	available: readonly string[];
	calls: Iterable<PastToolCall>;
	goals: Iterable<string>;
}): Set<string> {
	const available = new Set(params.available);
	const needed = new Set<string>();

	for (const goal of params.goals) {
		for (const name of onDemandPicks(goal)) if (available.has(name)) needed.add(name);
	}

	for (const call of params.calls) {
		if (!call.name) continue;

		if (available.has(call.name)) needed.add(call.name);
		else if (call.name === TOOL_LOADER_NAME) {
			for (const name of resolveToolRequest(call.arguments, params.available).enabled) {
				needed.add(name);
			}
		}
	}

	return needed;
}

export interface ToolLoaderDefinition {
	function: { description: string; name: string; parameters: Record<string, unknown> };
	type: 'function';
}

/** The loader's definition. It names every on-demand tool, loaded or not, so its text stays the same. */
export function toolLoaderDefinition(available: readonly string[]): ToolLoaderDefinition {
	const groups = ON_DEMAND_GROUPS.flatMap(({ about, prefix }) => {
		const names = available
			.filter((name) => name.startsWith(prefix))
			.map((name) => name.slice(prefix.length));

		return names.length > 0 ? [`${about}: ${prefix}{${names.join(', ')}}`] : [];
	});

	return {
		function: {
			description: `Load more tools. They can be called from your next step on. Ask for all the task needs in one call. ${groups.join('. ')}.`,
			name: TOOL_LOADER_NAME,
			parameters: {
				properties: {
					action: { enum: ['enable'], type: 'string' },
					tools: { description: 'Full tool names.', items: { type: 'string' }, type: 'array' }
				},
				required: ['tools'],
				type: 'object'
			}
		},
		type: 'function'
	};
}

/** What the model reads back from a loader call. */
export function toolLoaderResult(
	rawArgs: string | undefined,
	available: readonly string[]
): { content: string; isError: boolean } {
	const { enabled, rejected } = resolveToolRequest(rawArgs, available);
	const lines: string[] = [];

	if (enabled.length > 0) lines.push(`Loaded, call them now: ${enabled.join(', ')}.`);

	if (rejected.length > 0) {
		lines.push(`Not available (switched off, unknown, or in both groups): ${rejected.join(', ')}.`);
	}

	if (enabled.length === 0) lines.push(`Available: ${available.join(', ')}.`);

	return { content: lines.join('\n'), isError: enabled.length === 0 };
}

/**
 * What to send: every other tool as before, then the on-demand tools needed so far, and the loader
 * to send after them while any is held back.
 */
export function offeredTools<T extends NamedTool>(
	tools: readonly T[],
	needed: ReadonlySet<string>
): { loader: ToolLoaderDefinition | null; tools: T[] } {
	const onDemand = tools.filter((tool) => isOnDemandTool(tool.function.name));
	const others = tools.filter((tool) => !isOnDemandTool(tool.function.name));
	const loaded = onDemand.filter((tool) => needed.has(tool.function.name));

	// all of them needed, or a tool of the user's has the loader's name: nothing to hold back
	if (
		loaded.length === onDemand.length ||
		others.some((tool) => tool.function.name === TOOL_LOADER_NAME)
	) {
		return { loader: null, tools: [...tools] };
	}

	return {
		loader: toolLoaderDefinition(onDemand.map((tool) => tool.function.name)),
		tools: [...others, ...loaded]
	};
}
