import { ToolSource } from '#lib/enums/index.ts';

/** The parts of the context the gauge's panel tells apart. */
export const CONTEXT_PART = {
	FREE: 'free',
	MESSAGES: 'messages',
	SYSTEM_PROMPT: 'system-prompt',
	TOOL_LOADER: 'tool-loader'
} as const;

export const CONTEXT_PART_LABELS = {
	[CONTEXT_PART.FREE]: 'Free space',
	[CONTEXT_PART.MESSAGES]: 'Messages',
	[CONTEXT_PART.SYSTEM_PROMPT]: 'System prompt',
	[CONTEXT_PART.TOOL_LOADER]: 'Tool loader'
} as const;

/** The messages' row while the Agent Service has not said how much of a run its tools took. */
export const CONTEXT_MESSAGES_AND_TOOLS_LABEL = 'Messages and tools';

/** A tools group's row: the group's own name, then what it is. */
export const CONTEXT_TOOLS_LABEL = (group: string) => `${group} tools`;

/** The fill of each part's swatch and of its stretch of the bar. */
export const CONTEXT_PART_COLOR_CLASSES = {
	[CONTEXT_PART.FREE]: 'bg-muted',
	[CONTEXT_PART.MESSAGES]: 'bg-(--blue-550)',
	[CONTEXT_PART.SYSTEM_PROMPT]: 'bg-muted-foreground/60',
	[CONTEXT_PART.TOOL_LOADER]: 'bg-muted-foreground/40'
} as const;

/** Tool groups by where they come from; an MCP server takes the next of CONTEXT_MCP_SERVER_COLOR_CLASSES. */
export const CONTEXT_TOOL_SOURCE_COLOR_CLASSES: Partial<Record<ToolSource, string>> = {
	[ToolSource.BROWSER]: 'bg-(--green-550)',
	[ToolSource.CUSTOM]: 'bg-(--amber-650)',
	[ToolSource.SERVER]: 'bg-(--amber-400)'
};

export const CONTEXT_MCP_SERVER_COLOR_CLASSES = [
	'bg-(--fill-info)',
	'bg-(--fill-info)/70',
	'bg-(--fill-info)/45'
] as const;

/** A rough token count for a text not counted yet, or that no loaded model can count. */
export const CONTEXT_CHARS_PER_TOKEN_ESTIMATE = 4;

/** The same for tool definitions: JSON takes more tokens than prose. */
export const CONTEXT_CHARS_PER_TOKEN_ESTIMATE_TOOLS = 3.5;

/** Why the panel lists no tools, or fewer than are switched on. */
/** Said under the gauge's bar when its numbers are not the current turn's own. */
export const CONTEXT_READING_NOTE = {
	CARRIED_OVER: 'Last measured size. This turn has not reported its own yet.',
	OTHER_MODEL: 'Measured with another model. The next reply updates it.'
} as const;

export const CONTEXT_TOOLS_NOTE = {
	CHAT: 'Chat mode sends no tool definitions.',
	MANAGED_NOT_SPLIT: 'The tools get their own rows again after the next run.',
	MANAGED_UNKNOWN:
		'The Agent Service picks the tools for each run. Their size shows once it reports it.',
	ON_DEMAND: 'Computer and Tor Browser tools are added when a request needs them.'
} as const;

/** The most texts kept counted at once; past it, the one asked first is dropped. */
export const CONTEXT_COUNT_CACHE_MAX_ENTRIES = 64;

/** A part under this share of the context still gets a sliver of the bar. */
export const CONTEXT_PART_MIN_BAR_PERCENT = 0.5;
