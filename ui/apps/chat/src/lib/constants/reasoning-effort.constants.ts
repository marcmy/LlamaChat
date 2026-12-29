import { ReasoningEffort } from '#lib/enums/index.ts';
import type { ReasoningEffortLevel } from '#lib/types/index.ts';

/** The effort of a chat without a choice, on a model that documents no default of its own. */
export const DEFAULT_REASONING_EFFORT = ReasoningEffort.MEDIUM;

/**
 * Reasoning effort UI labels.
 * Keys match the ReasoningEffort enum values for type-safe lookups.
 */
/** The reasoning effort row's label, in the desktop and phone model pickers. */
export const REASONING_EFFORT_ROW_LABEL = 'Reasoning';

/** Shown for a chat without a choice until the model's own default is known. */
export const REASONING_EFFORT_UNSET_LABEL = 'Default';

export const REASONING_EFFORT_LABELS: Record<string, string> = {
	[ReasoningEffort.HIGH]: 'High',
	[ReasoningEffort.LOW]: 'Low',
	[ReasoningEffort.MAX]: 'Max',
	[ReasoningEffort.MEDIUM]: 'Medium',
	[ReasoningEffort.MINIMAL]: 'Minimal',
	[ReasoningEffort.OFF]: 'Off',
	[ReasoningEffort.XHIGH]: 'Extra High'
};

/** Levels of every menu, ahead of the template levels or the budget levels. */
export const REASONING_EFFORT_BASE_LEVELS: ReasoningEffortLevel[] = [
	{ label: 'Off', value: ReasoningEffort.OFF }
];

/** Menu of a chat template that honors no effort level: each level is a token budget. */
export const REASONING_EFFORT_BUDGET_LEVELS: ReasoningEffortLevel[] = [
	...REASONING_EFFORT_BASE_LEVELS,
	{ label: 'Low', value: ReasoningEffort.LOW },
	{ label: 'Medium', value: ReasoningEffort.MEDIUM },
	{ label: 'High', value: ReasoningEffort.HIGH },
	{ hasInfo: true, label: 'Max', value: ReasoningEffort.MAX }
];

/** Menu while it is unknown whether the model's template honors levels: those of either kind. */
export const REASONING_EFFORT_UNKNOWN_LEVELS: ReasoningEffortLevel[] = [
	...REASONING_EFFORT_BASE_LEVELS,
	{ label: 'Low', value: ReasoningEffort.LOW },
	{ label: 'Medium', value: ReasoningEffort.MEDIUM },
	{ label: 'High', value: ReasoningEffort.HIGH },
	{ label: 'Extra High', value: ReasoningEffort.XHIGH },
	{ hasInfo: true, label: 'Max', value: ReasoningEffort.MAX }
];

/**
 * Levels a request carries as they are while the model's own are unknown. Medium and Max stay out:
 * they also name token budgets, and a template with levels of its own may refuse them.
 */
export const REASONING_EFFORT_ASSUMED_LEVELS: ReasoningEffort[] = [
	ReasoningEffort.LOW,
	ReasoningEffort.HIGH,
	ReasoningEffort.XHIGH
];

/**
 * Reasoning effort to token budget mapping.
 * Maps the ReasoningEffort enum values to concrete token counts for the server.
 */
export const REASONING_EFFORT_TOKENS: Record<string, number> = {
	[ReasoningEffort.HIGH]: 8192,
	[ReasoningEffort.LOW]: 512,
	[ReasoningEffort.MAX]: -1, // unlimited
	[ReasoningEffort.MEDIUM]: 2048
};

export interface EffortSamplingPreset {
	temperature: number;
	top_p: number;
	top_k: number;
	min_p: number;
	presence_penalty: number;
	repeat_penalty: number;
}

export const EFFORT_SAMPLING_KEYS: readonly (keyof EffortSamplingPreset)[] = [
	'temperature',
	'top_p',
	'top_k',
	'min_p',
	'presence_penalty',
	'repeat_penalty'
];

/** Effort-matched preset for thinking modes (low/medium/high/xhigh/max). */
export const THINKING_SAMPLING_PRESET: EffortSamplingPreset = {
	min_p: 0,
	presence_penalty: 0,
	repeat_penalty: 1.0,
	temperature: 1.0,
	top_k: 20,
	top_p: 0.95
};

/** Effort-matched preset for non-thinking mode (Off). */
export const NON_THINKING_SAMPLING_PRESET: EffortSamplingPreset = {
	min_p: 0,
	presence_penalty: 1.5,
	repeat_penalty: 1.0,
	temperature: 0.7,
	top_k: 20,
	top_p: 0.8
};
