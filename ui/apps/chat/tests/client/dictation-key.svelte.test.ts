// The dictation key, pressed while another program is in front: one press starts, the next one
// sends, holding it discards. The Agent Service that sees the key is a stand-in here.

import '../../src/app.css';
import { modelServerProps, seedStores } from '../stories/chat/form/fixtures';
import { FakeVoiceRecorder } from '../stories/voice/fake-voice-recorder.svelte';
import ChatFormVoiceTestWrapper from './components/ChatFormVoiceTestWrapper.svelte';
import { VoiceRecorderStatus } from '@ggml-org/llama-voice';
import { SETTINGS_KEYS, VOICE_DICTATION_KEY_RETRY_MS } from '#lib/constants/index.ts';
import { ServerRole, VoiceInputMode } from '#lib/enums/index.ts';
import type { AgentDictationKeyEvent } from '#lib/services/agent-service.client.ts';
import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { tick } from 'svelte';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { render } from 'vitest-browser-svelte';

type Subscription = {
	isOpen: boolean;
	key: string;
	lose: () => void;
	tell: (event: AgentDictationKeyEvent['event'], reason?: string) => void;
};

let restore: (() => void) | undefined;
let subscriptions: Subscription[] = [];

beforeEach(() => {
	subscriptions = [];
	vi.spyOn(managedAgentStore.serviceClient, 'subscribeDictationKey').mockImplementation(
		(key, { onEvent, onLost }) => {
			const subscription: Subscription = {
				isOpen: true,
				key,
				lose: onLost,
				tell: (event, reason) => onEvent({ event, reason })
			};

			subscriptions.push(subscription);

			return () => (subscription.isOpen = false);
		}
	);
});

afterEach(() => {
	restore?.();
	restore = undefined;
	vi.restoreAllMocks();
});

async function renderForm({
	key,
	takesDictationKey = true
}: { key?: string; takesDictationKey?: boolean } = {}) {
	restore = seedStores({
		config: {
			[SETTINGS_KEYS.VOICE_INPUT_MODE]: VoiceInputMode.DICTATION,
			...(key ? { [SETTINGS_KEYS.VOICE_DICTATION_KEY]: key } : {})
		},
		serverProps: modelServerProps({ modalities: { audio: true, video: false, vision: false } }),
		serverRole: ServerRole.MODEL
	});

	const recorder = new FakeVoiceRecorder();
	const state = $state({ files: [] as ChatUploadedFile[], sent: 0, stopped: 0, value: '' });
	const screen = await render(ChatFormVoiceTestWrapper, {
		state,
		takesDictationKey,
		voiceRecorder: recorder
	});

	await tick();

	return { recorder, screen, state };
}

async function tap(): Promise<void> {
	subscriptions.at(-1)!.tell('press');
	await new Promise((resolve) => setTimeout(resolve, 50));
	subscriptions.at(-1)!.tell('release');
}

describe('the dictation key', () => {
	it('is F8 unless changed: one press records, the next one sends', async () => {
		const { recorder, state } = await renderForm();

		await expect.poll(() => subscriptions.length).toBe(1);
		expect(subscriptions[0].key).toBe('f8');

		await tap();
		await expect.poll(() => recorder.status).toBe(VoiceRecorderStatus.RECORDING);
		expect(state.sent).toBe(0);

		recorder.transcript = Promise.resolve('Use the red seven');
		recorder.say('Use the red seven');
		await tap();
		await expect.poll(() => state.sent).toBe(1);
		expect(state.value).toBe('Use the red seven');
		expect(recorder.status).toBe(VoiceRecorderStatus.IDLE);
	});

	it('keeps recording when the press that started it is a long one', async () => {
		const { recorder, state } = await renderForm();

		await expect.poll(() => subscriptions.length).toBe(1);
		subscriptions[0].tell('press');
		await expect.poll(() => recorder.status).toBe(VoiceRecorderStatus.RECORDING);
		subscriptions[0].tell('hold');
		await new Promise((resolve) => setTimeout(resolve, 100));
		expect(recorder.status).toBe(VoiceRecorderStatus.RECORDING);
		expect(state.sent).toBe(0);
	});

	it('discards when held while recording', async () => {
		const { recorder, state } = await renderForm();

		await expect.poll(() => subscriptions.length).toBe(1);
		await tap();
		await expect.poll(() => recorder.status).toBe(VoiceRecorderStatus.RECORDING);
		recorder.say('Never mind');
		subscriptions[0].tell('press');
		subscriptions[0].tell('hold');
		await expect.poll(() => recorder.cancelled).toBe(1);
		await expect.poll(() => state.value).toBe('');
		expect(state.sent).toBe(0);
	});

	it('sends nothing when nothing was said', async () => {
		const { recorder, state } = await renderForm();

		await expect.poll(() => subscriptions.length).toBe(1);
		recorder.transcript = Promise.resolve('');
		await tap();
		await expect.poll(() => recorder.status).toBe(VoiceRecorderStatus.RECORDING);
		await tap();
		await expect.poll(() => recorder.status).toBe(VoiceRecorderStatus.IDLE);
		await new Promise((resolve) => setTimeout(resolve, 100));
		expect(state.sent).toBe(0);
	});

	it('follows the setting at once, and Off gives the key back', async () => {
		await renderForm({ key: 'pause' });
		await expect.poll(() => subscriptions.map((s) => s.key)).toEqual(['pause']);

		settingsStore.updateConfig(SETTINGS_KEYS.VOICE_DICTATION_KEY, 'f9');
		await expect.poll(() => subscriptions.map((s) => s.key)).toEqual(['pause', 'f9']);
		expect(subscriptions[0].isOpen).toBe(false);

		settingsStore.updateConfig(SETTINGS_KEYS.VOICE_DICTATION_KEY, 'off');
		await expect.poll(() => subscriptions[1].isOpen).toBe(false);
		expect(subscriptions.length).toBe(2);
	});

	it('goes to one page: this one asks again when the user comes back to it', async () => {
		await renderForm();
		await expect.poll(() => subscriptions.length).toBe(1);
		subscriptions[0].tell('replaced');
		expect(subscriptions[0].isOpen).toBe(false);
		await new Promise((resolve) => setTimeout(resolve, 100));
		expect(subscriptions.length).toBe(1);

		window.dispatchEvent(new Event('focus'));
		expect(subscriptions.length).toBe(2);
		window.dispatchEvent(new Event('focus'));
		expect(subscriptions.length).toBe(2);
	});

	it('asks again by itself after the service was away', async () => {
		await renderForm();
		await expect.poll(() => subscriptions.length).toBe(1);
		subscriptions[0].lose();
		await expect
			.poll(() => subscriptions.length, { timeout: VOICE_DICTATION_KEY_RETRY_MS + 3000 })
			.toBe(2);
	}, 15000);

	it('is left alone by a form that does not take it, and given back when the form goes', async () => {
		const other = await renderForm({ takesDictationKey: false });

		await new Promise((resolve) => setTimeout(resolve, 100));
		expect(subscriptions.length).toBe(0);
		await other.screen.unmount();

		const { screen } = await renderForm();

		await expect.poll(() => subscriptions.length).toBe(1);
		await screen.unmount();
		expect(subscriptions[0].isOpen).toBe(false);
	});
});
