// Regression: the composer mode is remembered between visits, but the page only asked whether the
// Agent Service runs when the mode was clicked, so a page opened in Agent mode called it offline.

import ChatFormTestWrapper from './components/ChatFormTestWrapper.svelte';
import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

const HEALTH_PATH = '/api/v1/health';

let running = true;

function healthChecks(): number {
	return vi.mocked(fetch).mock.calls.filter(([url]) => String(url).endsWith(HEALTH_PATH)).length;
}

function shows(title: string): Promise<void> {
	return vi.waitFor(() => expect(document.querySelector(`span[title="${title}"]`)).not.toBeNull(), {
		timeout: 9000
	});
}

beforeEach(() => {
	const realFetch = window.fetch.bind(window);

	running = true;
	vi.spyOn(window, 'fetch').mockImplementation(async (input, init) => {
		if (!String(input).endsWith(HEALTH_PATH)) return realFetch(input, init);

		if (!running) throw new TypeError('Failed to fetch');

		return new Response(JSON.stringify({ ok: true }), { status: 200 });
	});
	managedAgentStore.serviceOnline = null;
});

afterEach(() => {
	managedAgentStore.composerMode = 'chat';
	managedAgentStore.serviceOnline = null;
	vi.restoreAllMocks();
});

describe('Agent Service status under the composer', () => {
	it('follows the service without a click when Agent mode was remembered', async () => {
		managedAgentStore.composerMode = 'agent';
		render(ChatFormTestWrapper);
		await shows('Agent Service online');

		running = false;
		await shows('Agent Service offline');

		running = true;
		await shows('Agent Service online');
	}, 30000);

	it('does not ask in Chat mode', async () => {
		render(ChatFormTestWrapper);
		await new Promise((resolve) => setTimeout(resolve, 300));
		expect(healthChecks()).toBe(0);
	});
});
