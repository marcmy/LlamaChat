import { ServerRole, ServerModelStatus } from '#lib/enums/index.ts';
import { ModelsService } from '#lib/services/models.service.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import {
	DEFAULT_MODEL_LOAD_TIMEOUT_MS,
	DEFAULT_MODEL_UNLOAD_TIMEOUT_MS,
	ModelStatusManager,
	type ModelStatusHost
} from '#lib/stores/models/status.svelte.ts';
import { toast } from 'svelte-sonner';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

function makeHost(initialStatus: ServerModelStatus = ServerModelStatus.UNLOADED): ModelStatusHost {
	const host: ModelStatusHost = {
		error: null,
		fetchRouterModels: vi.fn(async () => {}),
		isModelLoaded: (id: string) =>
			host.routerModels.some((m) => m.id === id && m.status.value === ServerModelStatus.LOADED),
		props: { updateModelModalities: vi.fn(async () => {}) } as never,
		routerModels: [
			{
				id: 'model-a',
				object: 'model',
				status: { value: initialStatus }
			} as ApiModelDataEntry
		],
		toDisplayName: (id: string) => id
	};
	return host;
}

describe('ModelStatusManager bounded deadlines & reconciliation', () => {
	beforeEach(() => {
		vi.useFakeTimers();
		serverStore.role = ServerRole.ROUTER;
		vi.spyOn(ModelsService, 'watchModelEvents').mockImplementation(async () => {});
		vi.spyOn(toast, 'error').mockImplementation(() => '');
		vi.spyOn(toast, 'success').mockImplementation(() => '');
		vi.spyOn(toast, 'info').mockImplementation(() => '');
	});

	afterEach(() => {
		vi.useRealTimers();
		vi.restoreAllMocks();
	});

	it('exports sensible default deadlines (180s load, 60s unload)', () => {
		expect(DEFAULT_MODEL_LOAD_TIMEOUT_MS).toBe(180_000);
		expect(DEFAULT_MODEL_UNLOAD_TIMEOUT_MS).toBe(60_000);
	});

	it('aborts hung POST /models/load on deadline without calling unload, cleans up state, and offers Retry', async () => {
		const host = makeHost(ServerModelStatus.UNLOADED);
		const manager = new ModelStatusManager(host, { loadTimeoutMs: 500 });
		let capturedSignal: AbortSignal | undefined;

		vi.spyOn(ModelsService, 'load').mockImplementation((_id, _args, signal) => {
			capturedSignal = signal;
			return new Promise(() => {});
		});
		const unloadSpy = vi.spyOn(ModelsService, 'unload').mockResolvedValue({ success: true } as never);
		vi.spyOn(ModelsService, 'list').mockResolvedValue({
			data: [{ id: 'model-a', status: { value: ServerModelStatus.LOADING } }]
		} as never);

		const loadPromise = manager.load('model-a');
		loadPromise.catch(() => {});

		await vi.advanceTimersByTimeAsync(500);
		await expect(loadPromise).rejects.toThrow(/Timed out/i);

		expect(capturedSignal?.aborted).toBe(true);
		expect(unloadSpy).not.toHaveBeenCalled();
		expect(manager.isOperationInProgress('model-a')).toBe(false);
		expect(host.error).toMatch(/Timed out/i);
		expect(toast.error).toHaveBeenCalledWith(
			expect.stringMatching(/not stopped/i),
			expect.objectContaining({ action: expect.objectContaining({ label: 'Retry' }) })
		);

		manager.unsubscribe();
	});

	it('reconciles a lost SSE LOADED event cleanly on deadline without showing an error', async () => {
		const host = makeHost(ServerModelStatus.UNLOADED);
		const manager = new ModelStatusManager(host, { loadTimeoutMs: 400 });

		vi.spyOn(ModelsService, 'load').mockResolvedValue({ success: true } as never);
		vi.spyOn(ModelsService, 'list').mockResolvedValue({
			data: [{ id: 'model-a', status: { value: ServerModelStatus.LOADED } }]
		} as never);

		const loadPromise = manager.load('model-a');
		await vi.advanceTimersByTimeAsync(400);
		await expect(loadPromise).resolves.toBeUndefined();

		expect(host.isModelLoaded('model-a')).toBe(true);
		expect(host.props.updateModelModalities).toHaveBeenCalledWith('model-a');
		expect(host.error).toBeNull();
		expect(toast.error).not.toHaveBeenCalled();
		expect(toast.success).toHaveBeenCalledWith('Model loaded: model-a');
		expect(manager.isOperationInProgress('model-a')).toBe(false);

		manager.unsubscribe();
	});

	it('reports real exit code when reconciliation finds a failed load', async () => {
		const host = makeHost(ServerModelStatus.UNLOADED);
		const manager = new ModelStatusManager(host, { loadTimeoutMs: 400 });

		vi.spyOn(ModelsService, 'load').mockResolvedValue({ success: true } as never);
		vi.spyOn(ModelsService, 'list').mockResolvedValue({
			data: [{ id: 'model-a', status: { exit_code: 137, value: ServerModelStatus.UNLOADED } }]
		} as never);

		const loadPromise = manager.load('model-a');
		loadPromise.catch(() => {});

		await vi.advanceTimersByTimeAsync(400);
		await expect(loadPromise).rejects.toThrow(/exit code 137/i);
		expect(manager.isOperationInProgress('model-a')).toBe(false);
		expect(toast.error).toHaveBeenCalledWith(
			expect.stringMatching(/exit code 137/i),
			expect.objectContaining({ action: expect.objectContaining({ label: 'Retry' }) })
		);

		manager.unsubscribe();
	});

	it('reconciles unload timeout cleanly when server is already UNLOADED', async () => {
		const host = makeHost(ServerModelStatus.LOADED);
		const manager = new ModelStatusManager(host, { unloadTimeoutMs: 300 });

		vi.spyOn(ModelsService, 'unload').mockResolvedValue({ success: true } as never);
		vi.spyOn(ModelsService, 'list').mockResolvedValue({
			data: [{ id: 'model-a', status: { value: ServerModelStatus.UNLOADED } }]
		} as never);

		const p = manager.unload('model-a');
		await vi.advanceTimersByTimeAsync(300);
		await expect(p).resolves.toBeUndefined();
		expect(host.isModelLoaded('model-a')).toBe(false);
		expect(toast.error).not.toHaveBeenCalled();
		expect(manager.isOperationInProgress('model-a')).toBe(false);

		manager.unsubscribe();
	});

	it('preserves deliberate cancelLoad without toasting a load failure', async () => {
		const host = makeHost(ServerModelStatus.UNLOADED);
		const manager = new ModelStatusManager(host, { loadTimeoutMs: 5000 });

		vi.spyOn(ModelsService, 'load').mockImplementation((_id, _args, signal) => {
			return new Promise((_resolve, reject) => {
				signal?.addEventListener('abort', () => reject(new Error('Aborted')));
			});
		});
		vi.spyOn(ModelsService, 'unload').mockResolvedValue({ success: true } as never);

		const loadPromise = manager.load('model-a');
		loadPromise.catch(() => {});

		await manager.cancelLoad('model-a');
		await expect(loadPromise).rejects.toThrow();
		expect(manager.isOperationInProgress('model-a')).toBe(false);
		expect(toast.error).not.toHaveBeenCalled();
		expect(toast.info).toHaveBeenCalledWith('Load cancelled: model-a');

		manager.unsubscribe();
	});

	it('unwinds waitForStatus immediately on cancelLoad even after POST /models/load returned 200', async () => {
		const host = makeHost(ServerModelStatus.UNLOADED);
		const manager = new ModelStatusManager(host, { loadTimeoutMs: 5000 });

		vi.spyOn(ModelsService, 'load').mockResolvedValue({ success: true } as never);
		vi.spyOn(ModelsService, 'unload').mockResolvedValue({ success: true } as never);

		const loadPromise = manager.load('model-a');
		loadPromise.catch(() => {});

		// flush microtasks so load() is parked inside waitForStatus()
		await Promise.resolve();
		await Promise.resolve();

		await manager.cancelLoad('model-a');
		await expect(loadPromise).rejects.toThrow(/cancelled/i);
		expect(manager.isOperationInProgress('model-a')).toBe(false);
		expect(toast.error).not.toHaveBeenCalled();
		expect(toast.info).toHaveBeenCalledWith('Load cancelled: model-a');

		manager.unsubscribe();
	});
});
