// Regression: views fetch missing model props from effects. A failed request must not start the next
// one at once, or a page sends hundreds a second for as long as the server answers with an error.

import ChatFormTestWrapper from './components/ChatFormTestWrapper.svelte';
import { MODEL_PROPS_CACHE } from '#lib/constants/index.ts';
import { ServerModelStatus, ServerRole } from '#lib/enums/index.ts';
import { PropsService } from '#lib/services/props.service.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import type { ApiLlamaCppServerProps, ApiModelDataEntry } from '#lib/types/index.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

const MODEL = 'org/props-down:Q4_K_M';

beforeEach(async () => {
	vi.useFakeTimers();
	vi.spyOn(console, 'warn').mockImplementation(() => {});
	serverStore.role = ServerRole.ROUTER;
	conversationsStore.activeMessages = [];
	modelsStore.models = [{ capabilities: [], id: MODEL, model: MODEL, name: MODEL }];
	modelsStore.routerModels = [
		{
			id: MODEL,
			status: { args: [], value: ServerModelStatus.LOADED }
		} as unknown as ApiModelDataEntry
	];
});

afterEach(() => {
	modelsStore.clearSelection();
	modelsStore.models = [];
	modelsStore.routerModels = [];
	vi.restoreAllMocks();
	vi.useRealTimers();
});

describe('model props that cannot be read', () => {
	it('are asked for again after a pause, until they arrive', async () => {
		const fetchProps = vi.spyOn(PropsService, 'fetchForModel').mockImplementation(async () => {
			// an endless loop of requests would freeze the page, so the server stops answering
			if (fetchProps.mock.calls.length > 50) await new Promise(() => {});

			throw new Error('props are down');
		});

		await modelsStore.selectModelById(MODEL);
		fetchProps.mockClear();
		await render(ChatFormTestWrapper, { initialValue: 'Hi' });

		await vi.advanceTimersByTimeAsync(MODEL_PROPS_CACHE.RETRY_MS - 1);
		expect(fetchProps.mock.calls.length).toBeLessThanOrEqual(1);

		await vi.advanceTimersByTimeAsync(3 * MODEL_PROPS_CACHE.RETRY_MS);
		expect(fetchProps.mock.calls.length).toBeGreaterThanOrEqual(3);
		expect(fetchProps.mock.calls.length).toBeLessThanOrEqual(4);

		fetchProps.mockResolvedValue({ chat_template: '' } as ApiLlamaCppServerProps);
		await vi.advanceTimersByTimeAsync(MODEL_PROPS_CACHE.RETRY_MS);
		expect(modelsStore.props.getModelProps(MODEL)).not.toBeNull();

		fetchProps.mockClear();
		await vi.advanceTimersByTimeAsync(5 * MODEL_PROPS_CACHE.RETRY_MS);
		expect(fetchProps).not.toHaveBeenCalled();
	});
});
