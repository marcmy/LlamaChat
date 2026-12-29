/**
 * Reasoning effort levels: which of a model's levels stands for a saved one, and what the model's
 * chat template or launch flags start from when none was saved.
 */

import {
	EFFORT_SAMPLING_KEYS,
	NON_THINKING_SAMPLING_PRESET,
	REASONING_EFFORT_LABELS,
	THINKING_SAMPLING_PRESET,
	type EffortSamplingPreset
} from '#lib/constants/index.ts';
import { ReasoningEffort } from '#lib/enums/index.ts';

/** Levels from the least to the most thinking. */
const EFFORT_ORDER = [
	ReasoningEffort.MINIMAL,
	ReasoningEffort.LOW,
	ReasoningEffort.MEDIUM,
	ReasoningEffort.HIGH,
	ReasoningEffort.XHIGH,
	ReasoningEffort.MAX
];
/** How the bundled chat templates name the level of a request that carries none. */
const TEMPLATE_DEFAULT_PATTERNS: RegExp[] = [
	// {%- set effort = reasoning_effort | default('high', true) -%}
	/\breasoning_effort\s*\|\s*default\(\s*['"](\w+)['"]/g,
	// {%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}
	/\breasoning_effort\s+if\s+reasoning_effort\s+is\s[^%}]*?\belse\s+['"](\w+)['"]/g,
	// {%- if reasoning_effort is not defined %}{%- set reasoning_effort = "medium" %}
	/\breasoning_effort\s+is\s+not\s+defined\s*-?%\}\s*\{%-?\s*set\s+reasoning_effort\s*=\s*['"](\w+)['"]/g
];
/** The values llama-server reads as "off". */
const OFF_FLAG_VALUES = ['off', 'disabled', 'false', '0'];

/** The effort level a chat template falls back to, when it names exactly one the model offers. */
export function detectDefaultEffort(
	template: string,
	levels: ReasoningEffort[]
): ReasoningEffort | undefined {
	const named = new Set(
		TEMPLATE_DEFAULT_PATTERNS.flatMap((pattern) =>
			[...template.matchAll(pattern)].map((match) => match[1])
		)
	);

	return named.size === 1 ? levels.find((level) => named.has(level)) : undefined;
}

/** A level the UI can show, Off included; neither the removed Default option nor an unknown value. */
export function isReasoningEffort(value: unknown): value is ReasoningEffort {
	return typeof value === 'string' && Object.hasOwn(REASONING_EFFORT_LABELS, value);
}

/** The level closest to an effort, the higher of two that are as close. */
export function nearestEffort(levels: ReasoningEffort[], effort: ReasoningEffort): ReasoningEffort {
	const rank = (level: ReasoningEffort) => EFFORT_ORDER.indexOf(level);
	const distance = (level: ReasoningEffort) => Math.abs(rank(level) - rank(effort));

	return levels.reduce((best, level) => {
		const isCloser = distance(level) < distance(best);
		const isHigherTie = distance(level) === distance(best) && rank(level) > rank(best);

		return isCloser || isHigherTie ? level : best;
	});
}

/** The effort a model's launch flags set, Off when they turn reasoning off. */
export function presetReasoningEffort(args: string[] = []): ReasoningEffort | undefined {
	const valueOf = (...flags: string[]): string | undefined => {
		const index = args.findLastIndex((arg) => flags.includes(arg));

		return index === -1 ? undefined : args[index + 1];
	};
	const effort = valueOf('--reasoning-effort');

	if (OFF_FLAG_VALUES.includes(valueOf('--reasoning', '-rea') ?? '')) return ReasoningEffort.OFF;

	return isReasoningEffort(effort) ? effort : undefined;
}

export interface EffectiveSamplingResolution {
	presetKind: 'thinking' | 'non_thinking' | 'none';
	values: Partial<EffortSamplingPreset>;
	overriddenKeys: string[];
}

/**
 * Resolve effective sampling values for a conversation's reasoning effort.
 * Thinking vs Off selects the matched preset; explicit `userOverrides` and
 * `customJson` entries always win over preset defaults.
 */
export function resolveEffectiveSamplingForEffort(params: {
	effort: ReasoningEffort | undefined;
	config: Record<string, unknown>;
	userOverrides?: ReadonlySet<string> | null;
	customJson?: string | Record<string, unknown> | null;
}): EffectiveSamplingResolution {
	const { config, customJson, effort, userOverrides } = params;
	const hasVal = (v: unknown): boolean => v !== undefined && v !== null && v !== '';
	const presetKind: EffectiveSamplingResolution['presetKind'] =
		effort === ReasoningEffort.OFF
			? 'non_thinking'
			: effort
				? 'thinking'
				: 'none';
	const preset =
		presetKind === 'non_thinking'
			? NON_THINKING_SAMPLING_PRESET
			: presetKind === 'thinking'
				? THINKING_SAMPLING_PRESET
				: null;

	let customObj: Record<string, unknown> | null = null;

	if (customJson) {
		if (typeof customJson === 'string') {
			try {
				const parsed: unknown = JSON.parse(customJson);

				if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
					customObj = parsed as Record<string, unknown>;
				}
			} catch {
				customObj = null;
			}
		} else if (typeof customJson === 'object' && !Array.isArray(customJson)) {
			customObj = customJson;
		}
	}

	const values: Partial<EffortSamplingPreset> = {};
	const overriddenKeys: string[] = [];

	for (const key of EFFORT_SAMPLING_KEYS) {
		const isCustom =
			customObj !== null &&
			Object.prototype.hasOwnProperty.call(customObj, key) &&
			typeof customObj[key] === 'number' &&
			Number.isFinite(customObj[key]);
		const isUserOverride = Boolean(userOverrides?.has(key)) && hasVal(config[key]);

		if (isCustom) {
			values[key] = Number(customObj![key]);
			overriddenKeys.push(key);
		} else if (isUserOverride) {
			values[key] = Number(config[key]);
			overriddenKeys.push(key);
		} else if (preset) {
			values[key] = preset[key];
		} else if (hasVal(config[key])) {
			values[key] = Number(config[key]);
		}
	}

	return { overriddenKeys, presetKind, values };
}
