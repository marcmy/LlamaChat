import { COMPACTION, SETTINGS_KEYS } from '#lib/constants/index.ts';

/**
 * Pure translation helpers between Llama Chat options and Agent Service requests.
 * Kept free of Svelte/DOM imports so Vitest can verify full parity directly.
 */

export type ComposerMode = 'chat' | 'agent' | 'plan';
export type ManagedPermissionMode = 'ask' | 'auto' | 'bypass';

export interface ServiceContextBudget {
	enabled: boolean;
	maxContextTokens: number;
	autoCompactPercent: number;
	preserveSteps: number;
	reserveOutputTokens: number;
}

export function buildServiceContextBudget(
	config: Record<string, unknown>,
	maxContextTokens: number,
	apiOptions: Record<string, unknown> = {}
): ServiceContextBudget {
	const enabled = Boolean(config[SETTINGS_KEYS.AGENTIC_AUTO_COMPACT]);
	const rawPct = Number(
		config[SETTINGS_KEYS.AGENTIC_AUTO_COMPACT_BUDGET_PERCENT] ?? COMPACTION.DEFAULT_BUDGET_PERCENT
	);
	const autoCompactPercent =
		Number.isFinite(rawPct) &&
		rawPct >= COMPACTION.MIN_BUDGET_PERCENT &&
		rawPct <= COMPACTION.MAX_BUDGET_PERCENT
			? rawPct
			: COMPACTION.DEFAULT_BUDGET_PERCENT;
	const rawPreserve = Number(
		config[SETTINGS_KEYS.COMPACTION_PRESERVED_STEPS] ?? COMPACTION.DEFAULT_PRESERVED_STEPS
	);
	const preserveSteps =
		Number.isFinite(rawPreserve) && rawPreserve >= 1
			? Math.floor(rawPreserve)
			: COMPACTION.DEFAULT_PRESERVED_STEPS;
	const maxTokRaw = Number(apiOptions.max_tokens ?? config[SETTINGS_KEYS.MAX_TOKENS] ?? 0);
	const reserveOutputTokens = Number.isFinite(maxTokRaw) && maxTokRaw > 0 ? Math.floor(maxTokRaw) : 0;
	const safeMaxCtx =
		Number.isFinite(maxContextTokens) && maxContextTokens > 0 ? Math.floor(maxContextTokens) : 131072;

	return {
		autoCompactPercent,
		enabled,
		maxContextTokens: safeMaxCtx,
		preserveSteps,
		reserveOutputTokens
	};
}

/**
 * Always Ask must never be downgraded to Auto just because built-in server tools
 * are turned off; otherwise preserve the conversation's effective permission mode.
 */
export function resolveManagedPermissionMode(
	storeMode: string | undefined,
	prefMode: string | undefined
): ManagedPermissionMode {
	if (storeMode === 'ask' || prefMode === 'ask') return 'ask';

	if (prefMode === 'bypass' || storeMode === 'bypass') return 'bypass';

	return 'auto';
}

export function buildServiceInferenceParams(
	apiOptions: Record<string, unknown>
): Record<string, unknown> {
	const out: Record<string, unknown> = {};
	const numericKeys = [
		'temperature',
		'dynatemp_range',
		'dynatemp_exponent',
		'top_k',
		'top_p',
		'min_p',
		'xtc_probability',
		'xtc_threshold',
		'typ_p',
		'repeat_last_n',
		'repeat_penalty',
		'presence_penalty',
		'frequency_penalty',
		'dry_multiplier',
		'dry_base',
		'dry_allowed_length',
		'dry_penalty_last_n'
	] as const;

	for (const key of numericKeys) {
		const v = apiOptions[key];

		if (typeof v === 'number' && Number.isFinite(v)) {
			out[key] = v;
		}
	}

	if (apiOptions.max_tokens !== undefined && apiOptions.max_tokens !== null) {
		const n = Number(apiOptions.max_tokens);

		out.max_tokens = Number.isFinite(n) && n !== 0 ? n : -1;
	}

	out.reasoning_format = apiOptions.disableReasoningParsing ? 'none' : 'auto';

	if (apiOptions.enableThinking !== undefined) {
		out.chat_template_kwargs = {
			enable_thinking: Boolean(apiOptions.enableThinking)
		};
	}

	if (typeof apiOptions.reasoningEffort === 'string' && apiOptions.reasoningEffort.trim()) {
		out.reasoning_effort = apiOptions.reasoningEffort;
	}

	if (typeof apiOptions.thinkingBudgetTokens === 'number') {
		out.thinking_budget_tokens = apiOptions.thinkingBudgetTokens;
	}

	if (apiOptions.samplers !== undefined) {
		if (typeof apiOptions.samplers === 'string') {
			out.samplers = apiOptions.samplers
				.split(';')
				.map((s) => s.trim())
				.filter(Boolean);
		} else if (Array.isArray(apiOptions.samplers)) {
			out.samplers = apiOptions.samplers;
		}
	}

	if (apiOptions.backend_sampling === true) {
		out.backend_sampling = true;
	}

	if (apiOptions.custom) {
		try {
			const parsed =
				typeof apiOptions.custom === 'string'
					? (JSON.parse(apiOptions.custom) as Record<string, unknown>)
					: (apiOptions.custom as Record<string, unknown>);

			if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) {
				Object.assign(out, parsed);
			}
		} catch {
			// ignore malformed custom JSON
		}
	}

	return out;
}

export function parseImageDataUrl(url: string): { mimeType: string; dataBase64: string } | null {
	const m = /^data:(image\/(?:png|jpeg|jpg|webp|gif));base64,([A-Za-z0-9+/=\s]+)$/i.exec(
		url.trim()
	);

	if (!m) return null;

	const mimeType = m[1].toLowerCase() === 'image/jpg' ? 'image/jpeg' : m[1].toLowerCase();

	return {
		dataBase64: m[2].replace(/\s+/g, ''),
		mimeType
	};
}

export function extractGoalText(content: unknown): string {
	if (typeof content === 'string') return content.trim();

	if (Array.isArray(content)) {
		return content
			.map((p) => {
				const rec = p as { type?: string; text?: string };

				return rec.type === 'text' && typeof rec.text === 'string' ? rec.text : '';
			})
			.filter(Boolean)
			.join('\n')
			.trim();
	}

	return '';
}

const VERIFY_ELIGIBLE_RX =
	/\b(?:fix|bug|edit|implement|refactor|parser|semver|gitignore|regex|algorithm|test|unit\s+test|pytest|vitest|compile|build|exact|how\s+many|combinations?|ways|sum\b|mod\s+\d+|modulo|count\b|integral|derivative|solve|matrix|factorial|prime|polynomial)\b/i;

const SHORT_CONCEPT_RX =
	/^(?:in\s+(?:one|a\s+few|two|three)\s+(?:sentence|line|word)s?|explain|what\s+is|what\s+are|define|compare|difference\s+between|why\s+(?:does|is|do))\b/i;

/** Lightweight client check for suggesting opt-in Verify on eligible drafts. */
export function isVerifyEligibleDraft(text: string): boolean {
	const trimmed = (text ?? '').trim();

	if (trimmed.length < 12) return false;

	if (trimmed.length < 180 && SHORT_CONCEPT_RX.test(trimmed) && !VERIFY_ELIGIBLE_RX.test(trimmed)) {
		return false;
	}

	return VERIFY_ELIGIBLE_RX.test(trimmed);
}
