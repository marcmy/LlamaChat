/**
 * ContextStatsStore - Context window usage stats for the active conversation
 *
 * Combines token usage persisted in message timings metadata with
 * server-originating data: model context size from /props (modelsStore)
 * and live processing state while streaming (chatStore).
 */

import { CONTEXT_READING_NOTE, MS_PER_SECOND } from '#lib/constants/index.ts';
// direct imports between stores, not via the barrel, to avoid circular deps
import { agenticStore } from '#lib/stores/agentic/index.svelte.ts';
import { chatStore } from '#lib/stores/chat/index.svelte.ts';
import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import type { ContextUsage } from '#lib/types/database.js';
import type { DatabaseMessage } from '#lib/types/index.ts';
import {
	deriveLiveReading,
	NO_READING,
	summarizeAssistantTimings
} from '#lib/utils/context-reading.ts';
import { percentOfContext } from '#lib/utils/index.ts';

/** What the message's Agent Service run last measured: live from the run, else as stored with it. */
function managedRunUsage(message: DatabaseMessage): ContextUsage | undefined {
	return (
		managedAgentStore.contextUsageOf(message.convId, message.agentRunId ?? '') ??
		message.contextUsage
	);
}

class ContextStatsStore {
	// The canonical resolution lives in modelsStore.activeModelId.
	activeModelId = $derived(modelsStore.activeModelId);

	// shared by currentRead/Fresh/Cache/Output and cumulative so a per-chunk
	// churn of activeMessages triggers exactly one scan instead of one per
	// derived
	private assistantTimings = $derived.by(() =>
		summarizeAssistantTimings(
			conversationsStore.activeMessages as DatabaseMessage[],
			managedRunUsage
		)
	);

	private cumulative = $derived.by(() => {
		const convId = conversationsStore.activeConversation?.id;
		// A running agentic flow stamps llm totals on messages only when it
		// exits, so read its live session totals instead.
		const liveLlm = convId ? agenticStore.getLiveLlmTotals(convId) : null;

		if (liveLlm) {
			const outputMs = liveLlm.predicted_ms;
			const averageTokensPerSecond =
				outputMs > 0 && liveLlm.predicted_n > 0
					? (liveLlm.predicted_n / outputMs) * MS_PER_SECOND
					: null;
			const averagePrefillTokensPerSecond =
				liveLlm.prompt_ms > 0 && liveLlm.prompt_n > 0
					? (liveLlm.prompt_n / liveLlm.prompt_ms) * MS_PER_SECOND
					: null;

			return {
				averagePrefillTokensPerSecond,
				averageTokensPerSecond,
				cacheTotal: 0,
				output: liveLlm.predicted_n,
				read: liveLlm.prompt_n
			};
		}

		const { cacheTotal, lastAgenticLlm, output, outputMs, promptMs, read } = this.assistantTimings;

		// Agentic sessions stamp the same agentic.llm totals onto every
		// assistant message; cache_n is never per-turn so cache_total stays 0.
		if (lastAgenticLlm) {
			const averageTokensPerSecond =
				lastAgenticLlm.predicted_ms > 0 && lastAgenticLlm.predicted_n > 0
					? (lastAgenticLlm.predicted_n / lastAgenticLlm.predicted_ms) * MS_PER_SECOND
					: null;
			const averagePrefillTokensPerSecond =
				lastAgenticLlm.prompt_ms > 0 && lastAgenticLlm.prompt_n > 0
					? (lastAgenticLlm.prompt_n / lastAgenticLlm.prompt_ms) * MS_PER_SECOND
					: null;

			return {
				averagePrefillTokensPerSecond,
				averageTokensPerSecond,
				cacheTotal: 0,
				output: lastAgenticLlm.predicted_n ?? 0,
				read: lastAgenticLlm.prompt_n ?? 0
			};
		}

		const averageTokensPerSecond =
			outputMs > 0 && output > 0 ? (output / outputMs) * MS_PER_SECOND : null;
		const averagePrefillTokensPerSecond =
			promptMs > 0 && read > 0 ? (read / promptMs) * MS_PER_SECOND : null;

		return { averagePrefillTokensPerSecond, averageTokensPerSecond, cacheTotal, output, read };
	});

	averagePrefillTokensPerSecond = $derived(this.cumulative.averagePrefillTokensPerSecond);
	averageTokensPerSecond = $derived(this.cumulative.averageTokensPerSecond);

	contextTotal = $derived.by(() => {
		void modelsStore.props.cacheVersion;

		return this.activeModelId ? modelsStore.props.getModelContextSize(this.activeModelId) : null;
	});

	// one report at a time: a smaller one, after a compaction, replaces a larger one
	private reading = $derived(
		deriveLiveReading(chatStore.processing.activeState) ??
			this.assistantTimings.lastReading ??
			NO_READING
	);

	currentOutput = $derived(this.reading.predicted_n);

	currentRead = $derived(this.reading.prompt_n + this.reading.cache_n);

	contextUsed = $derived(this.currentRead + this.currentOutput);

	contextAvailable = $derived(
		this.contextTotal !== null ? this.contextTotal - this.contextUsed : null
	);

	contextPercent = $derived(percentOfContext(this.contextUsed, this.contextTotal));

	cumulativeCacheTotal = $derived(this.cumulative.cacheTotal);

	cumulativeOutput = $derived(this.cumulative.output);

	cumulativeRead = $derived(this.cumulative.read);

	currentCache = $derived(this.reading.cache_n);

	currentFresh = $derived(this.reading.prompt_n);

	isActiveModelLoaded = $derived(
		this.activeModelId !== null &&
			(!serverStore.isRouterMode || modelsStore.isModelLoaded(this.activeModelId))
	);

	// loading as the server reports it too, not only a load this page started
	isActiveModelLoading = $derived(
		this.activeModelId !== null && modelsStore.isModelLoading(this.activeModelId)
	);

	kvTotal = $derived(this.currentRead + this.currentOutput);

	/** Why the numbers are not the current model's or the current turn's; null when they are. */
	readingNote = $derived.by(() => {
		const { isCarriedOver, model } = this.reading;

		if (model && this.activeModelId && model !== this.activeModelId)
			return CONTEXT_READING_NOTE.OTHER_MODEL;

		return isCarriedOver ? CONTEXT_READING_NOTE.CARRIED_OVER : null;
	});
}

export const contextStatsStore = new ContextStatsStore();
