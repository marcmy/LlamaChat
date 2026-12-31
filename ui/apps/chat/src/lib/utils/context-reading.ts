/**
 * How full the context is, read off a branch's messages and the request in progress.
 */

import { MessageRole, MessageType } from '#lib/enums/index.ts';
import type { ContextUsage } from '#lib/types/database.js';
import type {
	ApiProcessingState,
	ChatMessageAgenticTimings,
	DatabaseMessage
} from '#lib/types/index.ts';

/** How full the context was at one request, all of it from the same report of the server. */
export interface ContextReading extends ContextUsage {
	/** The model that counted these tokens, when it is known. */
	model?: string;
	/** An earlier turn's reading, shown until the turn in progress reports its own. */
	isCarriedOver: boolean;
}

export const NO_READING: ContextReading = {
	cache_n: 0,
	isCarriedOver: false,
	predicted_n: 0,
	prompt_n: 0
};

interface AssistantTimingsSummary {
	lastAgenticLlm: ChatMessageAgenticTimings['llm'] | undefined;
	lastReading: ContextReading | undefined;
	cacheTotal: number;
	output: number;
	outputMs: number;
	/** Milliseconds spent reading prompts: the prefill side of the same run. */
	promptMs: number;
	read: number;
}

/** A reading, unless the counts say nothing: a request always has a prompt. */
function readingOf(
	usage: Partial<ContextUsage> | undefined,
	model?: string
): ContextReading | undefined {
	const prompt_n = usage?.prompt_n ?? 0;
	const cache_n = usage?.cache_n ?? 0;

	if (prompt_n + cache_n <= 0) return undefined;

	return { cache_n, isCarriedOver: false, model, predicted_n: usage?.predicted_n ?? 0, prompt_n };
}

/**
 * One forward pass over the messages computing everything the deriveds
 * below need: the last context bearing timings (per-turn gauges), the last
 * agentic llm totals (cumulative gauge) and the cumulative sums. During
 * streaming activeMessages churns every chunk, and each of these used to be
 * its own O(n) scan re-run per chunk.
 *
 * An Agent Service run keeps its timings itself, so `runUsageOf` gives those of its last request.
 * They count for the current size only: the earlier requests of the run are not in them.
 *
 * A turn that has reported nothing yet leaves the last reading standing: not measured is not empty.
 */
export function summarizeAssistantTimings(
	messages: DatabaseMessage[],
	runUsageOf: (message: DatabaseMessage) => ContextUsage | undefined
): AssistantTimingsSummary {
	let lastAgenticLlm: ChatMessageAgenticTimings['llm'] | undefined;
	let lastReading: ContextReading | undefined;
	let read = 0;
	let cacheTotal = 0;
	let output = 0;
	let outputMs = 0;
	let promptMs = 0;

	for (const m of messages) {
		// A stamped compaction node carries the prompt timings of the reduced
		// context, so it supersedes earlier assistant turns as the current
		// context size while staying out of the cumulative sums.
		if (m.type === MessageType.COMPACTION && m.timings) {
			lastReading = readingOf(m.timings, m.model) ?? lastReading;

			continue;
		}

		if (m.role !== MessageRole.ASSISTANT) continue;

		const reading = readingOf(m.timings ?? (m.agentRunId ? runUsageOf(m) : undefined), m.model);

		if (reading) lastReading = reading;
		else if (lastReading) lastReading = { ...lastReading, isCarriedOver: true };

		if (!m.timings) continue;

		if (m.timings.agentic?.llm?.predicted_n != null) {
			lastAgenticLlm = m.timings.agentic.llm;
		}

		read += m.timings.prompt_n ?? 0;
		cacheTotal += m.timings.cache_n ?? 0;
		output += m.timings.predicted_n ?? 0;
		outputMs += m.timings.predicted_ms ?? 0;
		promptMs += m.timings.prompt_ms ?? 0;
	}

	return { cacheTotal, lastAgenticLlm, lastReading, output, outputMs, promptMs, read };
}

export function deriveLiveReading(state: ApiProcessingState | null): ContextReading | null {
	if (!state) return null;

	// tokens are coming: the prompt's counts are final
	if (state.status === 'generating') {
		return (
			readingOf({
				cache_n: state.cacheTokens,
				predicted_n: state.outputTokensUsed,
				prompt_n: state.promptTokens
			}) ?? null
		);
	}

	// the prompt is still read, but the server already knows how long it is
	if (state.status === 'preparing' && state.promptProgress && state.promptProgress.total > 0) {
		const { cache, total } = state.promptProgress;

		return { cache_n: cache, isCarriedOver: false, predicted_n: 0, prompt_n: total - cache };
	}

	return null;
}
