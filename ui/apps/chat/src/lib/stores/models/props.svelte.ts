/**
 * ModelPropsManager - Per-model props cache, modalities and thinking detection
 *
 * Owns the /props?model=<id> cache with TTL, the modality views over it,
 * and chat-template thinking detection. Created and owned by modelsStore;
 * the host owns the model lists that fetched modalities are mirrored onto.
 *
 * **API Inconsistency Workaround:**
 * In MODEL mode, `/props` returns modalities for the single model.
 * In ROUTER mode, `/props` has no modalities - must use `/props?model=<id>` per model.
 */

import {
	DEFAULT_REASONING_EFFORT,
	MODEL_PROPS_CACHE,
	REASONING_EFFORT_ASSUMED_LEVELS,
	REASONING_EFFORT_BASE_LEVELS,
	REASONING_EFFORT_BUDGET_LEVELS,
	REASONING_EFFORT_LABELS,
	REASONING_EFFORT_UNKNOWN_LEVELS
} from '#lib/constants/index.ts';
import { FileTypeCategory, ModelModality, ReasoningEffort } from '#lib/enums/index.ts';
import { PropsService } from '#lib/services/props.service.ts';
// direct imports between stores, not via the barrel, to avoid circular deps
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import type { ReasoningEffortLevel } from '#lib/types/index.ts';
// deep imports, not the '#lib/utils/index.ts' barrel: it re-exports modules that reach back
// into the stores, and going through it here would read a half-built module
import { TTLCache } from '#lib/utils/cache-ttl.ts';
import { detectThinkingSupport } from '#lib/utils/chat-template-thinking-detector.ts';
import {
	detectDefaultEffort,
	isReasoningEffort,
	nearestEffort
} from '#lib/utils/reasoning-effort.ts';
import { untrack } from 'svelte';
import { SvelteMap } from 'svelte/reactivity';

/**
 * The slice of modelsStore the manager reads. Kept narrow on purpose so it
 * cannot reach around the host's full surface; modelsStore implements this
 * structurally.
 */
export interface ModelPropsHost {
	/** Model rows the manager mirrors fetched modalities onto. */
	models: ModelOption[];
	readonly routerModels?: ApiModelDataEntry[];
	readonly selectedModelName: string | null;
	readonly loadedModelIds: string[];
	isModelLoaded(modelId: string): boolean;
}

/** The levels of the token budget menu, without Off. */
const BUDGET_EFFORTS = REASONING_EFFORT_BUDGET_LEVELS.map((level) => level.value).filter(
	(value): value is ReasoningEffort => isReasoningEffort(value) && value !== ReasoningEffort.OFF
);

/** What a model's chat template does with a reasoning effort. */
interface ReasoningSupport {
	/** The level it runs at when a request names none, if the template says so. */
	defaultEffort?: ReasoningEffort;
	/** The levels it honors, from lowest to highest. */
	efforts: ReasoningEffort[];
}

function readReasoningSupport(props: ApiLlamaCppServerProps): ReasoningSupport {
	const efforts = (props.chat_template_caps?.reasoning_effort_levels ?? []).filter(
		isReasoningEffort
	);

	return { defaultEffort: detectDefaultEffort(props.chat_template ?? '', efforts), efforts };
}

export class ModelPropsManager {
	/** Version counter for the cache - bumped on writes so $derived consumers recompute. */
	cacheVersion = $state(0);
	/**
	 * Model-specific props cache with TTL.
	 * Key: modelId, Value: props data including modalities.
	 */
	private cache = new TTLCache<string, ApiLlamaCppServerProps>({
		maxEntries: MODEL_PROPS_CACHE.MAX_ENTRIES,
		ttlMs: MODEL_PROPS_CACHE.TTL_MS
	});
	/** Props requests in flight, a second caller awaits the same request. */
	private fetching = new SvelteMap<string, Promise<ApiLlamaCppServerProps | null>>();
	/** Last observed context size per model, retained beyond the /props TTL so auto-compact stays active. */
	private knownContextSizes = new SvelteMap<string, number>();
	/** Reasoning support of every model whose props were read, retained beyond the /props TTL like the sizes above. */
	private knownReasoning = new SvelteMap<string, ReasoningSupport>();
	/** Bumped a while after a failed fetch, so the effects that still miss the props ask again. */
	private retries = $state(0);
	private retryTimer: ReturnType<typeof setTimeout> | undefined;

	/**
	 * Whether the selected model's chat template supports thinking/reasoning.
	 * Uses heuristic detection on the model's chat_template from /props.
	 *
	 * - MODEL mode: the global /props already describes the single loaded model,
	 *   so its chat_template is used directly and no per-model cache is involved
	 * - ROUTER mode: fetches /props?model=<id> for the selected model (cached),
	 *   triggering an async fetch if not yet cached
	 */
	get supportsThinking(): boolean {
		if (!serverStore.isRouterMode) {
			return detectThinkingSupport(serverStore.props?.chat_template ?? '');
		}

		const modelId = this.host.selectedModelName;

		if (!modelId) return false;

		this.refreshProps(modelId);

		const props = this.getModelProps(modelId);

		return detectThinkingSupport(props?.chat_template ?? '');
	}

	/** Map the router modalities, the only source available while a model is not loaded. */
	buildArchitectureModalities(
		architecture: ApiModelDataEntry['architecture']
	): ModelModalities | undefined {
		if (!architecture) return undefined;

		const inputs = architecture.input_modalities;

		return {
			audio: inputs.includes(FileTypeCategory.AUDIO),
			video: inputs.includes(FileTypeCategory.VIDEO),
			vision: inputs.includes(FileTypeCategory.IMAGE)
		};
	}

	/**
	 * Check if a specific model supports thinking.
	 * In MODEL mode the global /props describes the single loaded model.
	 * In ROUTER mode, fetches model props if not cached.
	 */
	checkModelSupportsThinking(modelId: string): boolean {
		if (!serverStore.isRouterMode) {
			return detectThinkingSupport(serverStore.props?.chat_template ?? '');
		}

		if (!modelId) return false;

		this.refreshProps(modelId);

		const props = this.getModelProps(modelId);

		return detectThinkingSupport(props?.chat_template ?? '');
	}

	constructor(private host: ModelPropsHost) {}

	/** Fetch modalities for all loaded models from /props endpoint. */
	async fetchModalitiesForLoadedModels(): Promise<void> {
		const loadedModelIds = this.host.loadedModelIds;

		if (loadedModelIds.length === 0) return;

		const propsPromises = loadedModelIds.map((modelId) => this.fetchModelProps(modelId));

		try {
			const results = await Promise.all(propsPromises);

			this.host.models = this.host.models.map((model) => {
				const modelIndex = loadedModelIds.indexOf(model.model);

				if (modelIndex === -1) return model;

				const props = results[modelIndex];

				if (!props?.modalities) return model;

				return { ...model, modalities: this.buildModalities(props.modalities) };
			});

			this.cacheVersion++;
		} catch (error) {
			console.warn('Failed to fetch modalities for loaded models:', error);
		}
	}

	/**
	 * Fetch props for a specific model from /props endpoint.
	 * Uses caching to avoid redundant requests.
	 *
	 * In ROUTER mode, this only fetches props if the model is loaded,
	 * since unloaded models return 400 from /props endpoint.
	 *
	 * @param modelId - Model identifier to fetch props for
	 * @returns Props data or null if fetch failed or model not loaded
	 */
	async fetchModelProps(modelId: string): Promise<ApiLlamaCppServerProps | null> {
		const cached = this.cache.get(modelId);

		if (cached) return cached;

		if (serverStore.isRouterMode && !this.host.isModelLoaded(modelId)) {
			return null;
		}

		// an effect that calls this runs again after the pause below, not as soon as its request fails
		void this.retries;
		const inFlight = untrack(() => this.fetching.get(modelId));

		if (inFlight) return inFlight;

		const request = PropsService.fetchForModel(modelId)
			.then((props) => {
				this.cache.set(modelId, props);
				this.knownReasoning.set(modelId, readReasoningSupport(props));
				const nCtx = props?.default_generation_settings?.n_ctx;

				if (typeof nCtx === 'number' && Number.isFinite(nCtx) && nCtx > 0) {
					this.knownContextSizes.set(modelId, nCtx);
				}

				this.cacheVersion++;

				return props;
			})
			.catch((error) => {
				console.warn(`Failed to fetch props for model ${modelId}:`, error);
				this.retryTimer ??= setTimeout(() => {
					this.retryTimer = undefined;
					this.retries++;
				}, MODEL_PROPS_CACHE.RETRY_MS);

				return null;
			})
			.finally(() => this.fetching.delete(modelId));

		this.fetching.set(modelId, request);

		return request;
	}

	getModelContextSize(modelId: string): number | null {
		const props = this.getModelProps(modelId);
		const nCtx = props?.default_generation_settings?.n_ctx;

		if (typeof nCtx === 'number' && nCtx > 0) {
			return nCtx;
		}

		if (!props && serverStore.isRouterMode && this.host.isModelLoaded(modelId)) {
			// Defer background refresh out of synchronous $derived reads to avoid state_unsafe_mutation.
			queueMicrotask(() => {
				void this.fetchModelProps(modelId);
			});
		}

		const known = this.knownContextSizes.get(modelId);

		if (typeof known === 'number' && known > 0) {
			return known;
		}

		const entry = this.host.routerModels?.find(
			(m) => m.id === modelId || m.name === modelId || m.aliases?.includes(modelId)
		);
		const metaCtx = entry?.meta?.n_ctx;

		if (typeof metaCtx === 'number' && metaCtx > 0) {
			return metaCtx;
		}

		if (typeof entry?.context_length === 'number' && entry.context_length > 0) {
			return entry.context_length;
		}

		if (!serverStore.isRouterMode) {
			const singleCtx = serverStore.props?.default_generation_settings?.n_ctx;

			if (typeof singleCtx === 'number' && singleCtx > 0) {
				return singleCtx;
			}
		}

		return null;
	}

	getModelModalities(modelId: string): ModelModalities | null {
		if (!serverStore.isRouterMode && serverStore.props?.modalities) {
			return this.buildModalities(serverStore.props.modalities);
		}

		const model = this.host.models.find((m) => m.model === modelId || m.id === modelId);

		if (model?.modalities) {
			return model.modalities;
		}

		const props = this.cache.get(modelId);

		if (props?.modalities) {
			return this.buildModalities(props.modalities);
		}

		return null;
	}

	getModelModalitiesArray(modelId: string): ModelModality[] {
		const modalities = this.getModelModalities(modelId);

		if (!modalities) return [];

		const result: ModelModality[] = [];

		if (modalities.vision) result.push(ModelModality.VISION);

		if (modalities.audio) result.push(ModelModality.AUDIO);

		if (modalities.video) result.push(ModelModality.VIDEO);

		return result;
	}

	getModelProps(modelId: string): ApiLlamaCppServerProps | null {
		return this.cache.get(modelId);
	}

	/**
	 * Reasoning effort levels the model's chat template honors, from lowest to highest.
	 * Empty when the template honors none, the menu then maps its levels to token budgets.
	 * Null until the model's props were read once, so which of the two holds is unknown.
	 */
	getReasoningEfforts(modelId: string): ReasoningEffort[] | null {
		return this.getReasoningSupport(modelId)?.efforts ?? null;
	}

	/** Reasoning menu of the model: the template levels, the token budget levels, or both while unknown. */
	getReasoningLevels(modelId: string): ReasoningEffortLevel[] {
		const efforts = this.getReasoningEfforts(modelId);

		if (!efforts) return REASONING_EFFORT_UNKNOWN_LEVELS;

		if (efforts.length === 0) return REASONING_EFFORT_BUDGET_LEVELS;

		return [
			...REASONING_EFFORT_BASE_LEVELS,
			...efforts.map((value) => ({ label: REASONING_EFFORT_LABELS[value], value }))
		];
	}

	isModelPropsFetching(modelId: string): boolean {
		return this.fetching.has(modelId);
	}

	modelSupportsAudio(modelId: string): boolean {
		return this.getModelModalities(modelId)?.audio ?? false;
	}

	/**
	 * Whether the model's chat template knows tools. Unknown counts as no: a template without them
	 * makes the server put the model on a JSON-only answer.
	 */
	modelSupportsTools(modelId: string): boolean {
		const props = serverStore.isRouterMode ? this.getModelProps(modelId) : serverStore.props;
		const caps = props?.chat_template_caps;

		return Boolean(caps?.supports_tools && caps.supports_tool_calls);
	}

	modelSupportsVideo(modelId: string): boolean {
		return this.getModelModalities(modelId)?.video ?? false;
	}

	modelSupportsVision(modelId: string): boolean {
		return this.getModelModalities(modelId)?.vision ?? false;
	}

	/** Persist an authoritative context size observed outside /props (e.g. from a server overflow error). */
	recordContextSize(modelId: string, nCtx: number): void {
		if (!modelId || !Number.isFinite(nCtx) || nCtx <= 0) return;

		this.knownContextSizes.set(modelId, nCtx);
		this.cacheVersion++;
	}

	/**
	 * The level of the model's menu a saved effort stands for: itself, or the closest one the model
	 * has. Without a saved effort, the default of the model. While the levels are unknown a saved
	 * effort stays as it is, and undefined leaves the choice to the server.
	 */
	resolveReasoningEffort(modelId: string, effort?: ReasoningEffort): ReasoningEffort | undefined {
		const saved = isReasoningEffort(effort) ? effort : undefined;
		const support = this.getReasoningSupport(modelId);

		if (saved === ReasoningEffort.OFF) return saved;

		if (!support) {
			return saved && REASONING_EFFORT_ASSUMED_LEVELS.includes(saved) ? saved : undefined;
		}

		const levels = support.efforts.length > 0 ? support.efforts : BUDGET_EFFORTS;

		return saved
			? nearestEffort(levels, saved)
			: (support.defaultEffort ?? nearestEffort(levels, DEFAULT_REASONING_EFFORT));
	}

	/**
	 * Update modalities for a specific model.
	 * Called when a model is loaded or when we need fresh modality data.
	 */
	async updateModelModalities(modelId: string): Promise<void> {
		const props = await this.fetchModelProps(modelId);

		if (!props?.modalities) return;

		this.host.models = this.host.models.map((model) =>
			model.model === modelId
				? { ...model, modalities: this.buildModalities(props.modalities!) }
				: model
		);

		this.cacheVersion++;
	}

	private buildModalities(
		modalities: NonNullable<ApiLlamaCppServerProps['modalities']>
	): ModelModalities {
		return {
			audio: modalities.audio ?? false,
			video: modalities.video ?? false,
			vision: modalities.vision ?? false
		};
	}

	/** Null while the model's props were never read. */
	private getReasoningSupport(modelId: string): ReasoningSupport | null {
		if (!serverStore.isRouterMode) {
			return serverStore.props ? readReasoningSupport(serverStore.props) : null;
		}

		this.refreshProps(modelId);

		return this.knownReasoning.get(modelId) ?? null;
	}

	/**
	 * Read the props of a loaded model again once they expired. The request starts after the calling
	 * $derived, which must not write the state it keeps.
	 */
	private refreshProps(modelId: string): void {
		if (!this.host.isModelLoaded(modelId) || this.cache.get(modelId)) return;

		queueMicrotask(() => void this.fetchModelProps(modelId));
	}
}
