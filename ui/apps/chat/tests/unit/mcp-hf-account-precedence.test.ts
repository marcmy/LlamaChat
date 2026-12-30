// The Hub's MCP server takes the Hugging Face account's token only while that helps: its own
// sign-in wins, and a token it cannot use never stands in the way of that sign-in.

import type { MCPConnection } from '@ggml-org/llama-mcp';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

vi.mock('#lib/extensions/mcp/client.ts', async (importOriginal) => ({
	...(await importOriginal<typeof import('#lib/extensions/mcp/client.ts')>()),
	MCPService: {
		connect: vi.fn(),
		disconnect: vi.fn(async () => {}),
		supportsResources: () => false
	}
}));

import { MCPService } from '#lib/extensions/mcp/client.ts';
import { HealthCheckStatus } from '#lib/extensions/mcp/enums.ts';
import { mcpStore } from '#lib/extensions/mcp/stores/index.svelte.ts';
import { huggingFace } from '#lib/stores/index.ts';

const connectMock = vi.mocked(MCPService.connect);
const HUB = { enabled: true, id: 'hub', url: 'https://huggingface.co/mcp' };
const CONNECTION = { serverName: 'hub', tools: [] } as unknown as MCPConnection;


let isGranted: boolean;
let identityCounter = 0;


const transportOf = (server: typeof HUB & { headers?: string }) =>
	mcpStore.buildServerConfig(server)?.customFetch;

describe("the Hugging Face account's token on the Hub's MCP server", () => {
	beforeEach(() => {
		isGranted = true;
		huggingFace.user = { name: 'fixture-' + (++identityCounter) };
		vi.spyOn(huggingFace, 'refreshStatus').mockResolvedValue();
		vi.spyOn(huggingFace, 'grants').mockImplementation(() => isGranted);
		connectMock.mockReset();
	});

	afterEach(() => {
		mcpStore.clearHealthCheck(HUB.id);
		vi.restoreAllMocks();
	});

	it('is sent while the server has no sign-in of its own', () => {
		expect(transportOf(HUB)).toBeTypeOf('function');
	});

	it("gives way to the server's own sign-in", () => {
		expect(transportOf({ ...HUB, headers: '{"Authorization":"Basic fixture"}' })).toBeUndefined();
	});

	it('is not sent without the scope the server needs', () => {
		isGranted = false;

		expect(transportOf(HUB)).toBeUndefined();
	});

	it('is dropped once refused, and the server is connected without it', async () => {
		connectMock.mockImplementation(async (_name, config) => {
			if (config.customFetch) throw new Error('HTTP 401: Unauthorized');

			return CONNECTION;
		});

		// both at once, as at startup: neither is left with the refusal
		const other = { ...HUB, id: 'hub-login', url: `${HUB.url}?login` };

		await Promise.all([mcpStore.runHealthCheck(HUB), mcpStore.runHealthCheck(other)]);

		expect(connectMock).toHaveBeenCalledTimes(4);
		expect(mcpStore.getHealthCheckState(HUB.id).status).toBe(HealthCheckStatus.SUCCESS);
		expect(mcpStore.getHealthCheckState(other.id).status).toBe(HealthCheckStatus.SUCCESS);
		expect(transportOf(HUB)).toBeUndefined();

		// the token of a new sign-in is sent again
		huggingFace.user = { name: 'new-fixture' };
		expect(transportOf(HUB)).toBeTypeOf('function');
		mcpStore.clearHealthCheck(other.id);
	});

	it("leaves a refusal of the server's own token alone", async () => {
		const own = { ...HUB, headers: '{"Authorization":"Basic fixture"}' };

		connectMock.mockRejectedValue(new Error('HTTP 401: Unauthorized'));
		await mcpStore.runHealthCheck(own);

		expect(connectMock).toHaveBeenCalledOnce();
		expect(mcpStore.getHealthCheckState(HUB.id).status).toBe(HealthCheckStatus.ERROR);
	});
});
