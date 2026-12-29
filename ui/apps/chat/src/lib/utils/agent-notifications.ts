/**
 * Opt-in, cross-tab deduplicated, privacy-safe notifications and chime for
 * durable Agent Service events. Never embeds task goals, file paths, or prompts.
 */

export type AgentNotificationEventType =
	| 'approval_needed'
	| 'clarification_needed'
	| 'completed'
	| 'failed'
	| 'loop_paused'
	| 'budget_exhausted';

const DEDUPE_PREFIX = 'llama_agent_notify_dedupe:';
const CHANNEL_NAME = 'llama-agent-notify';

const GENERIC_MESSAGES: Record<AgentNotificationEventType, { title: string; body: string }> = {
	approval_needed: {
		body: 'A durable agent run is waiting for permission.',
		title: 'Llama Agent — Approval needed'
	},
	budget_exhausted: {
		body: 'A durable agent run paused at its budget limit.',
		title: 'Llama Agent — Budget reached'
	},
	clarification_needed: {
		body: 'A durable agent run has a question for you.',
		title: 'Llama Agent — Input needed'
	},
	completed: {
		body: 'A durable agent run finished.',
		title: 'Llama Agent — Run completed'
	},
	failed: {
		body: 'A durable agent run stopped with an error.',
		title: 'Llama Agent — Run failed'
	},
	loop_paused: {
		body: 'A durable agent run paused after repeated failures.',
		title: 'Llama Agent — Paused by loop guard'
	}
};

export function getGenericNotificationCopy(type: AgentNotificationEventType): {
	title: string;
	body: string;
} {
	return GENERIC_MESSAGES[type];
}

export function shouldDispatchNotification(
	dedupeKey: string,
	ttlMs = 15_000,
	storage: Pick<Storage, 'getItem' | 'setItem'> | null = typeof localStorage !== 'undefined'
		? localStorage
		: null,
	nowMs = Date.now()
): boolean {
	if (!dedupeKey) return true;

	const storageKey = `${DEDUPE_PREFIX}${dedupeKey}`;

	if (storage) {
		try {
			const raw = storage.getItem(storageKey);

			if (raw) {
				const prev = Number.parseInt(raw, 10);

				if (Number.isFinite(prev) && nowMs - prev < ttlMs) {
					return false;
				}
			}

			storage.setItem(storageKey, String(nowMs));
		} catch {
			// storage blocked: fall through
		}
	}

	return true;
}

export function playGentleChime(): void {
	if (typeof window === 'undefined') return;

	try {
		const AudioCtx =
			window.AudioContext ||
			(window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;

		if (!AudioCtx) return;

		const ctx = new AudioCtx();
		const osc = ctx.createOscillator();
		const gain = ctx.createGain();

		osc.type = 'sine';
		osc.frequency.setValueAtTime(587.33, ctx.currentTime); // D5
		osc.frequency.exponentialRampToValueAtTime(880, ctx.currentTime + 0.14); // A5
		gain.gain.setValueAtTime(0.06, ctx.currentTime);
		gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.35);

		osc.connect(gain);
		gain.connect(ctx.destination);
		osc.start();
		osc.stop(ctx.currentTime + 0.36);
		setTimeout(() => void ctx.close().catch(() => {}), 500);
	} catch {
		// ignore autoplay/audio errors
	}
}

export function notifyAgentAttention(
	eventType: AgentNotificationEventType,
	options: {
		desktopEnabled: boolean;
		chimeEnabled: boolean;
		dedupeKey: string;
	}
): boolean {
	if (!options.desktopEnabled && !options.chimeEnabled) return false;

	if (!shouldDispatchNotification(options.dedupeKey)) return false;

	try {
		if (typeof BroadcastChannel !== 'undefined') {
			const bc = new BroadcastChannel(CHANNEL_NAME);

			bc.postMessage({ dedupeKey: options.dedupeKey, ts: Date.now() });
			bc.close();
		}
	} catch {
		// ignore BroadcastChannel failures
	}

	if (options.chimeEnabled) {
		playGentleChime();
	}

	if (
		options.desktopEnabled &&
		typeof Notification !== 'undefined' &&
		Notification.permission === 'granted'
	) {
		const copy = getGenericNotificationCopy(eventType);

		try {
			new Notification(copy.title, {
				body: copy.body,
				tag: options.dedupeKey
			});
		} catch {
			// ignore Notification construction errors
		}
	}

	return true;
}
