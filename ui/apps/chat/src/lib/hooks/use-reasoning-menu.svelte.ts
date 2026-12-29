import {
	REASONING_EFFORT_LABELS,
	REASONING_EFFORT_TOKENS,
	REASONING_EFFORT_UNSET_LABEL
} from '#lib/constants/index.ts';
import { ReasoningEffort } from '#lib/enums/index.ts';
import { conversationsStore, modelsStore, serverStore } from '#lib/stores/index.ts';
import type { DatabaseMessage } from '#lib/types/database.js';
import type { ReasoningEffortLevel } from '#lib/types/index.ts';
import { getConversationModel } from '#lib/utils/index.ts';

export interface UseReasoningMenuReturn {
	readonly modelSupportsThinking: boolean;
	readonly thinkingEnabled: boolean;
	readonly isReasoningActive: boolean;
	readonly isOff: boolean;
	/** Undefined while the server decides. */
	readonly currentEffort: ReasoningEffort | undefined;
	readonly currentLabel: string;
	readonly levels: ReasoningEffortLevel[];
	isSelected(level: ReasoningEffortLevel): boolean;
	tokenLabel(level: ReasoningEffortLevel): string | null;
	select(level: ReasoningEffortLevel): void;
}

/**
 * Shared reactive state and helpers for the reasoning effort menu.
 *
 * Shared by the reasoning trigger and its menu.
 */
export function useReasoningMenu(): UseReasoningMenuReturn {
	const conversationModel = $derived(
		getConversationModel(conversationsStore.activeMessages as DatabaseMessage[])
	);
	// a router chat can carry reasoning from an earlier turn before the props
	// cache is primed, so a model that already produced thinking still qualifies
	const modelSupportsThinkingFromMessages = $derived.by(() => {
		const modelId = serverStore.isRouterMode
			? modelsStore.selectedModelName || conversationModel
			: null;

		if (!modelId) return false;

		return conversationsStore.activeMessages.some(
			(m) => m.role === 'assistant' && m.model === modelId && !!m.reasoningContent
		);
	});
	const modelSupportsThinking = $derived.by(() => {
		void modelsStore.loadedModelIds;
		void modelsStore.props.cacheVersion;

		if (serverStore.isRouterMode) {
			const modelId = modelsStore.selectedModelName || conversationModel;

			return (
				modelsStore.props.checkModelSupportsThinking(modelId ?? '') ||
				modelSupportsThinkingFromMessages
			);
		}

		return modelsStore.props.supportsThinking || modelSupportsThinkingFromMessages;
	});
	const modelId = $derived(modelsStore.requestModelId ?? '');
	// only a model known to honor no level of its own has token budgets in its menu
	const hasTokenBudgets = $derived.by(() => {
		void modelsStore.props.cacheVersion;

		return modelsStore.props.getReasoningEfforts(modelId)?.length === 0;
	});
	const levels = $derived.by(() => {
		void modelsStore.props.cacheVersion;

		return modelsStore.props.getReasoningLevels(modelId);
	});
	const currentEffort = $derived.by(() => {
		void modelsStore.props.cacheVersion;

		return modelsStore.reasoningEffortFor(modelId);
	});
	const thinkingEnabled = $derived(currentEffort !== ReasoningEffort.OFF);
	const isReasoningActive = $derived(thinkingEnabled);

	return {
		get currentEffort() {
			return currentEffort;
		},
		get currentLabel() {
			return currentEffort ? REASONING_EFFORT_LABELS[currentEffort] : REASONING_EFFORT_UNSET_LABEL;
		},
		get isOff() {
			return currentEffort === ReasoningEffort.OFF;
		},
		get isReasoningActive() {
			return isReasoningActive;
		},
		isSelected(level: ReasoningEffortLevel): boolean {
			return currentEffort === level.value;
		},
		get levels() {
			return levels;
		},
		get modelSupportsThinking() {
			return modelSupportsThinking;
		},
		select(level: ReasoningEffortLevel): void {
			conversationsStore.preferences.setReasoningEffort(level.value as ReasoningEffort, modelId);
		},
		get thinkingEnabled() {
			return thinkingEnabled;
		},
		tokenLabel(level: ReasoningEffortLevel): string | null {
			if (!hasTokenBudgets) return null;

			const tokens = REASONING_EFFORT_TOKENS[level.value];

			if (tokens === undefined) return null;

			return tokens === -1 ? 'Unlimited' : `Max ${tokens.toLocaleString()} tokens`;
		}
	};
}
