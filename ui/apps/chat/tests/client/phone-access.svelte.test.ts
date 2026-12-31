// The Phone settings: the switch, the code for a new phone and the list. The Agent Service that
// keeps them is a stand-in here.

import '../../src/app.css';
import { SettingsChatPhoneTab } from '#lib/components/app/settings/index.ts';
import type { AgentPhoneAccess } from '#lib/services/agent-service.client.ts';
import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

const client = managedAgentStore.serviceClient;
const OFF: AgentPhoneAccess = {
	devices: [],
	enabled: false,
	error: null,
	networks: [{ address: '192.168.1.5', name: 'Ethernet' }],
	pairing: null,
	pairingEnded: null,
	state: 'off',
	url: null
};
const PHONE = { addedAt: 1, id: 'p1', lastSeenAt: 2, name: 'Android phone' };

let access: AgentPhoneAccess;

const answer = (next: Partial<AgentPhoneAccess>) => async () => (access = { ...access, ...next });

beforeEach(() => {
	access = OFF;
	vi.spyOn(client, 'getPhoneAccess').mockImplementation(async () => access);
	vi.spyOn(client, 'setPhoneAccess').mockImplementation(async (enabled) =>
		answer({
			enabled,
			state: enabled ? 'on' : 'off',
			url: enabled ? 'https://192.168.1.5:8443' : null
		})()
	);
	vi.spyOn(client, 'startPhonePairing').mockImplementation(
		answer({ pairing: { code: '01234567', expiresAt: Date.now() + 290_000 } })
	);
	vi.spyOn(client, 'cancelPhonePairing').mockImplementation(answer({ pairing: null }));
	vi.spyOn(client, 'removePhone').mockImplementation(answer({ devices: [] }));
});

afterEach(() => vi.restoreAllMocks());

describe('phone access', () => {
	it('is off and shows no address until it is turned on', async () => {
		const screen = await render(SettingsChatPhoneTab);
		const toggle = screen.getByRole('switch', { name: 'Allow phone access' });

		await expect.element(toggle).not.toBeChecked();
		expect(screen.container.textContent).not.toContain('https://');

		await toggle.click();
		expect(client.setPhoneAccess).toHaveBeenCalledExactlyOnceWith(true);
		await expect.element(screen.getByText('https://192.168.1.5:8443')).toBeVisible();
		await expect.element(toggle).toBeChecked();
	});

	it('shows a code, and the phone once it is paired, and removes it', async () => {
		access = { ...OFF, enabled: true, state: 'on', url: 'https://192.168.1.5:8443' };

		const screen = await render(SettingsChatPhoneTab);

		await screen.getByRole('button', { name: 'Add a phone' }).click();
		await expect.element(screen.getByText('0123 4567')).toBeVisible();
		await expect.element(screen.getByText('5 minutes more')).toBeVisible();

		// paired on the phone meanwhile: the next look at the service finds it
		access = { ...access, devices: [PHONE], pairing: null, pairingEnded: 'paired' };
		await expect.element(screen.getByText('Android phone'), { timeout: 5000 }).toBeVisible();
		await expect.element(screen.getByText('The phone is paired.')).toBeVisible();

		await screen.getByRole('button', { name: 'Remove Android phone' }).click();
		expect(client.removePhone).toHaveBeenCalledExactlyOnceWith('p1');
		await expect.element(screen.getByText('No phones are paired yet.')).toBeVisible();
	});

	it('says what is wrong', async () => {
		access = { ...OFF, enabled: true, error: 'Another program uses port 8443.', state: 'failed' };

		const screen = await render(SettingsChatPhoneTab);

		await expect.element(screen.getByText('Another program uses port 8443.')).toBeVisible();
		await expect.element(screen.getByRole('button', { name: 'Add a phone' })).toBeDisabled();

		vi.mocked(client.getPhoneAccess).mockRejectedValue(new TypeError('Failed to fetch'));
		await expect
			.element(screen.getByText('The Agent Service is not running', { exact: false }), {
				timeout: 5000
			})
			.toBeVisible();
	});
});
