import {
	SETTINGS_KEYS,
	VOICE_DICTATION_KEY_OFF,
	VOICE_DICTATION_KEY_OPTIONS,
	VOICE_DICTATION_KEY_RETRY_MS
} from '#lib/constants/index.ts';
import type { AgentDictationKeyEvent } from '#lib/services/agent-service.client.ts';
import { managedAgentStore } from '#lib/stores/chat/managed-agent.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { isPageOnThisPc } from '#lib/utils/agent-service-url.ts';
import { playDictationSound } from '#lib/utils/dictation-sounds.ts';
import { toast } from 'svelte-sonner';

interface UseDictationKeyOptions {
	/** Drops the recording. */
	discard: () => void;
	/** Whether this form takes the key at all. */
	isEnabled: () => boolean;
	isRecording: () => boolean;
	/** Stops the recording and sends it; false when there was nothing to send. */
	send: () => Promise<boolean>;
	/** Starts recording; false when it did not start. */
	start: () => Promise<boolean>;
}

/**
 * Dictating with one key while another program is in front, for example while the model uses the
 * mouse. The browser does not see keys pressed elsewhere, so the Agent Service passes them on.
 * One press starts, the next one sends, and holding it while recording discards.
 */
export function useDictationKey(options: UseDictationKeyOptions) {
	const key = $derived(String(settingsStore.config[SETTINGS_KEYS.VOICE_DICTATION_KEY] ?? ''));

	// the press that started the recording is still to be let go: its end sends nothing
	let isStartingPress = false;
	let isBusy = false;

	async function handle({ event }: AgentDictationKeyEvent) {
		if (event === 'press') {
			isStartingPress = !options.isRecording();

			if (!isStartingPress || isBusy) return;

			isBusy = true;

			try {
				void playDictationSound((await options.start()) ? 'start' : 'problem');
			} finally {
				isBusy = false;
			}

			return;
		}

		if (isStartingPress || isBusy || !options.isRecording()) return;

		if (event === 'hold') {
			options.discard();
			void playDictationSound('discarded');
		} else if (event === 'release') {
			isBusy = true;

			try {
				void playDictationSound((await options.send()) ? 'sent' : 'problem');
			} finally {
				isBusy = false;
			}
		}
	}

	$effect(() => {
		const wanted = key;

		// the key is on the PC's keyboard: a page open on a phone must not take it over
		if (!isPageOnThisPc() || !options.isEnabled()) return;

		if (!wanted || wanted === VOICE_DICTATION_KEY_OFF) return;

		let leave: (() => void) | null = null;
		let retry: ReturnType<typeof setTimeout> | undefined;
		let hasToldTaken = false;
		let releaseLock: (() => void) | undefined;

		const listen = () => {
			clearTimeout(retry);
			leave = managedAgentStore.serviceClient.subscribeDictationKey(wanted, {
				onEvent: (ev) => {
					if (ev.event === 'replaced') {
						// another tab has it now; this one asks again once the user comes back to it
						leave?.();
						leave = null;
					} else if (ev.event === 'failed') {
						leave?.();
						leave = null;

						if (ev.reason === 'taken' && !hasToldTaken) {
							hasToldTaken = true;

							const label = VOICE_DICTATION_KEY_OPTIONS.find((o) => o.value === wanted)?.label;

							toast.error(
								`${label ?? wanted} is used by another program, so it does not start dictation. You can pick another key in Settings > Voice, with advanced settings shown.`
							);
						}
					} else {
						void handle(ev);
					}
				},
				onLost: () => {
					leave = null;
					retry = setTimeout(listen, VOICE_DICTATION_KEY_RETRY_MS);
				}
			});
		};
		const onFocus = () => {
			if (!leave) listen();
		};

		listen();
		window.addEventListener('focus', onFocus);

		// browsers freeze a page that was behind other windows for minutes, unless it holds a lock
		const held = new Promise<void>((resolve) => (releaseLock = resolve));

		void navigator.locks
			?.request('llama-dictation-key', { mode: 'shared' }, () => held)
			.catch(() => {});

		return () => {
			clearTimeout(retry);
			leave?.();
			releaseLock?.();
			window.removeEventListener('focus', onFocus);
		};
	});
}
