// Regression: a speech-to-text model that is kept loaded for dictation is the first loaded model
// the page sees. A chat must not start with it while there is a model to chat with.

import { ServerModelStatus, ServerRole } from '#lib/enums/index.ts';
import { ModelsService } from '#lib/services/models.service.ts';
import { PropsService } from '#lib/services/props.service.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import type { ApiLlamaCppServerProps, ApiModelDataEntry } from '#lib/types/index.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const SPEECH = 'Qwen3-ASR-0.6B';
const CHAT = 'SC117-UD-Q4_K_M';

function setModels(...models: [string, ServerModelStatus][]): void {
	modelsStore.models = models.map(([id]) => ({
		capabilities: [],
		id,
		model: id,
		name: id
	}));
	modelsStore.routerModels = models.map(
		([id, value]) => ({ id, status: { args: [], value } }) as unknown as ApiModelDataEntry
	);
}

beforeEach(() => {
	serverStore.role = ServerRole.ROUTER;
	conversationsStore.activeMessages = [];
	modelsStore.clearSelection();
	vi.spyOn(PropsService, 'fetchForModel').mockResolvedValue({
		chat_template: ''
	} as ApiLlamaCppServerProps);
	vi.spyOn(ModelsService, 'load').mockRejectedValue(new Error('nothing may be loaded here'));
});

afterEach(() => {
	modelsStore.clearSelection();
	modelsStore.models = [];
	modelsStore.routerModels = [];
	vi.restoreAllMocks();
});

describe('the model a chat starts with', () => {
	it.each([ServerModelStatus.LOADED, ServerModelStatus.LOADING, ServerModelStatus.SLEEPING])(
		'is not a speech-to-text model that is %s',
		async (status) => {
			setModels([SPEECH, status], [CHAT, ServerModelStatus.UNLOADED]);
			await modelsStore.ensureFirstModelSelected();

			expect(modelsStore.selectedModelName).toBe(CHAT);
			expect(modelsStore.getLoadingModelToPreselect()).toBeNull();
		}
	);

	it('is the speech-to-text model when there is no other', async () => {
		setModels([SPEECH, ServerModelStatus.LOADED]);
		await modelsStore.ensureFirstModelSelected();

		expect(modelsStore.selectedModelName).toBe(SPEECH);
	});
});
