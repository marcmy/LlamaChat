/**
 * What fills the context, part by part, for the gauge's panel: the messages, the system prompt and
 * each group of tools the model is given, which depends on who runs the message: plain Chat gives
 * none, the browser's loop the ones the conversation needs, and the Agent Service reports its own.
 * The server only reports the whole, so the fixed parts are counted with the model's tokenizer
 * through /tokenize and the messages are what is left of it.
 */

import {
	CONTEXT_CHARS_PER_TOKEN_ESTIMATE,
	CONTEXT_CHARS_PER_TOKEN_ESTIMATE_TOOLS,
	CONTEXT_COUNT_CACHE_MAX_ENTRIES,
	CONTEXT_MCP_SERVER_COLOR_CLASSES,
	CONTEXT_MESSAGES_AND_TOOLS_LABEL,
	CONTEXT_PART,
	CONTEXT_PART_COLOR_CLASSES,
	CONTEXT_PART_LABELS,
	CONTEXT_TOOL_SOURCE_COLOR_CLASSES,
	CONTEXT_TOOLS_LABEL,
	CONTEXT_TOOLS_NOTE,
	SETTINGS_KEYS
} from '#lib/constants/index.ts';
import { MessageRole } from '#lib/enums/index.ts';
import { TokenizeService } from '#lib/services/tokenize.service.ts';
import type { ToolNeeds } from '#lib/stores/agentic/index.svelte.ts';
import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';
import {
	agenticStore,
	chatStore,
	contextStatsStore,
	conversationsStore,
	settingsStore,
	toolsStore
} from '#lib/stores/index.ts';
import type { DatabaseMessage } from '#lib/types/index.ts';
import { parseToolCalls } from '#lib/utils/agentic.ts';
import { sliceAtLastCompaction } from '#lib/utils/index.ts';
import { TOOL_LOADER_NAME } from '#lib/utils/on-demand-tools.ts';
import { SvelteMap, SvelteSet } from 'svelte/reactivity';

export interface ContextPart {
	key: string;
	label: string;
	colorClass: string;
	tokens: number;
	/** Share of the whole context, 0 to 100; null while the context size is unknown. */
	percent: number | null;
	/** Counted roughly from its length: not counted by the tokenizer yet, or it could not. */
	estimated: boolean;
}

export interface UseContextBreakdownReturn {
	/** Every part that takes room, largest claims first as the context lists them, then the free space. */
	readonly parts: ContextPart[];
	/** The parts that fill the bar: all but the free space. */
	readonly used: ContextPart[];
	/** Why no tools are listed, or fewer than are switched on; null when there is nothing to say. */
	readonly toolsNote: string | null;
}

interface FixedPart {
	key: string;
	label: string;
	colorClass: string;
	text: string;
	charsPerToken: number;
}

/** The same reading of the conversation the chat's requests are built from, off the stored messages. */
function toolNeedsOfStored(messages: DatabaseMessage[]): ToolNeeds {
	return {
		calls: messages.flatMap((message) =>
			parseToolCalls(message.toolCalls).map((call) => call.function ?? {})
		),
		goals: messages
			.filter((message) => message.role === MessageRole.USER)
			.map((message) => message.content)
	};
}

// counts by model and text: a tool list or a system prompt is counted once per model. What was
// asked is not reactive state: a count that fails is not asked again, so the part keeps its rough
// estimate rather than the panel asking in a loop. Both are bounded, the oldest text dropped first
const counts = new SvelteMap<string, number>();
// eslint-disable-next-line svelte/prefer-svelte-reactivity
const asked = new Set<string>();
const countKey = (model: string | null, text: string) => `${model ?? ''}\u0000${text}`;

function ask(model: string | null, text: string): void {
	const key = countKey(model, text);

	if (asked.has(key)) return;

	if (asked.size >= CONTEXT_COUNT_CACHE_MAX_ENTRIES) {
		const oldest = asked.values().next().value;

		if (oldest !== undefined) {
			asked.delete(oldest);
			counts.delete(oldest);
		}
	}

	asked.add(key);

	TokenizeService.count(text, model)
		.then((tokens) => counts.set(key, tokens))
		.catch(() => {});
}

export function useContextBreakdown(): UseContextBreakdownReturn {
	const model = $derived(contextStatsStore.activeModelId);
	const systemPrompt = $derived.by(() => {
		const own = conversationsStore.activeMessages.find(
			(message) => message.role === MessageRole.SYSTEM
		)?.content;

		return own ?? String(settingsStore.config[SETTINGS_KEYS.SYSTEM_MESSAGE] ?? '');
	});
	const isManaged = $derived(managedAgentStore.shouldHandleMode());
	const managedTools = $derived.by(() => {
		const convId = conversationsStore.activeConversation?.id;

		return isManaged && convId
			? (managedAgentStore.contextBreakdownByConv.get(convId) ?? null)
			: null;
	});
	// what the next request of the browser's loop sends: the tools switched on, less those held back
	const offered = $derived.by(() => {
		if (!chatStore.offersTools) return [];

		const { preferences } = conversationsStore;
		const enabled = toolsStore.getEnabledToolsForLLM(
			new SvelteSet(preferences.getDisabledTools()),
			new SvelteSet(preferences.getDisabledToolCategories())
		);

		return agenticStore.offeredFor(
			enabled,
			toolNeedsOfStored(
				sliceAtLastCompaction(conversationsStore.activeMessages as DatabaseMessage[])
			)
		);
	});
	// the system prompt, then the tools the conversation gives the model, a group at a time
	const fixedParts = $derived.by((): FixedPart[] => {
		const fixed: FixedPart[] = [];

		if (systemPrompt.trim()) {
			fixed.push({
				charsPerToken: CONTEXT_CHARS_PER_TOKEN_ESTIMATE,
				colorClass: CONTEXT_PART_COLOR_CLASSES[CONTEXT_PART.SYSTEM_PROMPT],
				key: CONTEXT_PART.SYSTEM_PROMPT,
				label: CONTEXT_PART_LABELS[CONTEXT_PART.SYSTEM_PROMPT],
				text: systemPrompt
			});
		}

		// by name: a server's definitions are built anew each time they are listed
		const isOffered = (name: string) => offered.some((tool) => tool.function.name === name);
		const groups = toolsStore.toolGroups
			.map((group) => ({
				group,
				tools: group.tools.filter(
					(tool) =>
						conversationsStore.preferences.isToolActive(tool) &&
						isOffered(tool.definition.function.name)
				)
			}))
			.filter(({ tools }) => tools.length > 0);

		let mcpServers = 0;

		for (const { group, tools } of groups) {
			const colorClass =
				(group.serverId ? undefined : CONTEXT_TOOL_SOURCE_COLOR_CLASSES[group.source]) ??
				CONTEXT_MCP_SERVER_COLOR_CLASSES[mcpServers++ % CONTEXT_MCP_SERVER_COLOR_CLASSES.length];
			const definitions = tools.map((tool) => tool.definition);

			fixed.push({
				charsPerToken: CONTEXT_CHARS_PER_TOKEN_ESTIMATE_TOOLS,
				colorClass,
				key: group.key,
				label: CONTEXT_TOOLS_LABEL(group.label),
				text: JSON.stringify(definitions)
			});
		}

		// the one tool no group lists is the loader the chat adds itself
		const loader = offered.find(
			({ function: { name } }) =>
				name === TOOL_LOADER_NAME &&
				!toolsStore.allTools.some((t) => t.definition.function.name === name)
		);

		if (loader) {
			fixed.push({
				charsPerToken: CONTEXT_CHARS_PER_TOKEN_ESTIMATE_TOOLS,
				colorClass: CONTEXT_PART_COLOR_CLASSES[CONTEXT_PART.TOOL_LOADER],
				key: CONTEXT_PART.TOOL_LOADER,
				label: CONTEXT_PART_LABELS[CONTEXT_PART.TOOL_LOADER],
				text: JSON.stringify([loader])
			});
		}

		return fixed;
	});
	const toolsNote = $derived.by(() => {
		if (isManaged) {
			if (managedTools?.toolSchemas) return null;

			return contextStatsStore.contextUsed > 0
				? CONTEXT_TOOLS_NOTE.MANAGED_NOT_SPLIT
				: CONTEXT_TOOLS_NOTE.MANAGED_UNKNOWN;
		}

		if (!chatStore.offersTools) {
			return toolsStore.allTools.length > 0 ? CONTEXT_TOOLS_NOTE.CHAT : null;
		}

		return fixedParts.some((part) => part.key === CONTEXT_PART.TOOL_LOADER)
			? CONTEXT_TOOLS_NOTE.ON_DEMAND
			: null;
	});

	// only a loaded model can count: asking an unloaded one would load it
	$effect(() => {
		if (!contextStatsStore.isActiveModelLoaded) return;

		for (const part of fixedParts) ask(model, part.text);
	});

	const breakdown = $derived.by(() => {
		const total = contextStatsStore.contextTotal;
		const percentOf = (tokens: number) =>
			total !== null && total > 0 ? (tokens / total) * 100 : null;
		// a run's system prompt is the user's with the service's own directions after it
		const runSystemTokens = managedTools?.groups.system ?? 0;
		const fixed = fixedParts.map((part): ContextPart => {
			const counted = counts.get(countKey(model, part.text));
			const tokens = counted ?? Math.ceil(part.text.length / part.charsPerToken);

			return {
				colorClass: part.colorClass,
				estimated: counted === undefined,
				key: part.key,
				label: part.label,
				percent: percentOf(tokens),
				tokens
			};
		});

		if (runSystemTokens > 0) {
			const own = fixed.findIndex((part) => part.key === CONTEXT_PART.SYSTEM_PROMPT);

			fixed.splice(Math.max(own, 0), own < 0 ? 0 : 1, {
				colorClass: CONTEXT_PART_COLOR_CLASSES[CONTEXT_PART.SYSTEM_PROMPT],
				estimated: managedTools?.tokenSource !== 'tokenizer',
				key: CONTEXT_PART.SYSTEM_PROMPT,
				label: CONTEXT_PART_LABELS[CONTEXT_PART.SYSTEM_PROMPT],
				percent: percentOf(runSystemTokens),
				tokens: runSystemTokens
			});
		}

		(managedTools?.toolSchemas?.providers ?? []).forEach(({ provider, tokens }, index) => {
			fixed.push({
				colorClass:
					CONTEXT_MCP_SERVER_COLOR_CLASSES[index % CONTEXT_MCP_SERVER_COLOR_CLASSES.length],
				estimated: managedTools?.tokenSource !== 'tokenizer',
				key: `managed-tools:${provider}`,
				label: CONTEXT_TOOLS_LABEL(provider),
				percent: percentOf(tokens),
				tokens
			});
		});

		const fixedTokens = fixed.reduce((sum, part) => sum + part.tokens, 0);
		// before the first turn nothing is in the context yet: the fixed parts are what it will open with
		const usedTokens = Math.max(contextStatsStore.contextUsed, fixedTokens);
		const messageTokens = usedTokens - fixedTokens;
		const used: ContextPart[] = [
			{
				colorClass: CONTEXT_PART_COLOR_CLASSES[CONTEXT_PART.MESSAGES],
				estimated: false,
				key: CONTEXT_PART.MESSAGES,
				label:
					isManaged && !managedTools?.toolSchemas && messageTokens > 0
						? CONTEXT_MESSAGES_AND_TOOLS_LABEL
						: CONTEXT_PART_LABELS[CONTEXT_PART.MESSAGES],
				percent: percentOf(messageTokens),
				tokens: messageTokens
			},
			...fixed
		];
		const parts = [...used];

		if (total !== null && total > 0) {
			const freeTokens = Math.max(0, total - usedTokens);

			parts.push({
				colorClass: CONTEXT_PART_COLOR_CLASSES[CONTEXT_PART.FREE],
				estimated: false,
				key: CONTEXT_PART.FREE,
				label: CONTEXT_PART_LABELS[CONTEXT_PART.FREE],
				percent: percentOf(freeTokens),
				tokens: freeTokens
			});
		}

		return { parts, used };
	});

	return {
		get parts() {
			return breakdown.parts;
		},
		get toolsNote() {
			return toolsNote;
		},
		get used() {
			return breakdown.used;
		}
	};
}
