import { VoiceCapture, VoiceCaptureState } from '@ggml-org/llama-voice';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

interface FakeTrack {
	readyState: 'live' | 'ended';
	label: string;
	stop: ReturnType<typeof vi.fn>;
	getSettings: () => MediaTrackSettings;
	addEventListener: ReturnType<typeof vi.fn>;
	removeEventListener: ReturnType<typeof vi.fn>;
	emit: (event: string) => void;
	listenerCount: (event: string) => number;
}

function makeFakeTrack(): FakeTrack {
	const listeners = new Map<string, Set<() => void>>();
	const track: FakeTrack = {
		addEventListener: vi.fn((ev: string, fn: () => void) => {
			const set = listeners.get(ev) ?? new Set();
			set.add(fn);
			listeners.set(ev, set);
		}),
		emit: (ev: string) => {
			for (const fn of [...(listeners.get(ev) ?? [])]) fn();
		},
		getSettings: () => ({ sampleRate: 16000 }),
		label: 'Mock Mic',
		listenerCount: (ev: string) => listeners.get(ev)?.size ?? 0,
		readyState: 'live',
		removeEventListener: vi.fn((ev: string, fn: () => void) => {
			listeners.get(ev)?.delete(fn);
		}),
		stop: vi.fn(() => {
			track.readyState = 'ended';
		})
	};
	return track;
}

function makeFakeStream(track: FakeTrack): MediaStream {
	return {
		getAudioTracks: () => [track],
		getTracks: () => [track]
	} as unknown as MediaStream;
}

describe('VoiceCapture lifecycle and streamingOnly buffering', () => {
	let audioProcessCb: ((event: { inputBuffer: { getChannelData: (ch: number) => Float32Array } }) => void) | null;
	let windowListeners: Map<string, Set<() => void>>;
	let permissionState: 'granted' | 'denied';
	let permissionListeners: Set<() => void>;
	let permissionAddSpy: ReturnType<typeof vi.fn>;
	let permissionRemoveSpy: ReturnType<typeof vi.fn>;
	let rafId = 0;

	beforeEach(() => {
		vi.useFakeTimers();
		audioProcessCb = null;
		windowListeners = new Map();
		permissionState = 'granted';
		permissionListeners = new Set();
		permissionAddSpy = vi.fn((ev: string, fn: () => void) => {
			if (ev === 'change') permissionListeners.add(fn);
		});
		permissionRemoveSpy = vi.fn((ev: string, fn: () => void) => {
			if (ev === 'change') permissionListeners.delete(fn);
		});

		class FakeNode {
			connect = vi.fn();
			disconnect = vi.fn();
		}

		class FakeAudioContext {
			state = 'running';
			sampleRate = 16000;
			destination = new FakeNode();
			audioWorklet = undefined;
			resume = vi.fn(async () => {
				this.state = 'running';
			});
			suspend = vi.fn(async () => {
				this.state = 'suspended';
			});
			close = vi.fn(async () => {
				this.state = 'closed';
			});
			createMediaStreamSource = vi.fn(() => new FakeNode());
			createAnalyser = vi.fn(() => ({
				connect: vi.fn(),
				disconnect: vi.fn(),
				fftSize: 2048,
				getFloatTimeDomainData: vi.fn()
			}));
			createGain = vi.fn(() => ({
				connect: vi.fn(),
				disconnect: vi.fn(),
				gain: { value: 0 }
			}));
			createScriptProcessor = vi.fn(() => {
				const node = {
					connect: vi.fn(),
					disconnect: vi.fn(),
					set onaudioprocess(fn: typeof audioProcessCb) {
						audioProcessCb = fn;
					},
					get onaudioprocess() {
						return audioProcessCb;
					}
				};
				return node;
			});
		}

		vi.stubGlobal('AudioContext', FakeAudioContext);
		vi.stubGlobal('addEventListener', (ev: string, fn: () => void) => {
			const set = windowListeners.get(ev) ?? new Set();
			set.add(fn);
			windowListeners.set(ev, set);
		});
		vi.stubGlobal('removeEventListener', (ev: string, fn: () => void) => {
			windowListeners.get(ev)?.delete(fn);
		});
		vi.stubGlobal('requestAnimationFrame', () => ++rafId);
		vi.stubGlobal('cancelAnimationFrame', vi.fn());
		vi.stubGlobal('navigator', {
			mediaDevices: {
				getUserMedia: vi.fn(async () => makeFakeStream(makeFakeTrack()))
			},
			permissions: {
				query: vi.fn(async () => ({
					addEventListener: permissionAddSpy,
					removeEventListener: permissionRemoveSpy,
					get state() {
						return permissionState;
					}
				}))
			}
		});
	});

	afterEach(() => {
		vi.useRealTimers();
		vi.unstubAllGlobals();
	});

	async function startCapture(capture: VoiceCapture) {
		let settled = false;
		const started = capture.start().finally(() => {
			settled = true;
		});
		for (let i = 0; i < 40 && !settled; i++) {
			await vi.advanceTimersByTimeAsync(100);
		}
		await started;
	}

	function pushSamples(count: number, value = 0.25) {
		const buf = new Float32Array(count).fill(value);
		audioProcessCb?.({
			inputBuffer: { getChannelData: () => buf }
		});
	}

	it('emits every PCM chunk and retains 0 buffered samples when streamingOnly is true', async () => {
		const track = makeFakeTrack();
		const capture = new VoiceCapture({
			chunkMs: 100,
			sampleRate: 16000,
			stream: makeFakeStream(track),
			streamingOnly: true
		});
		const received: Int16Array[] = [];
		capture.onPcm((chunk) => received.push(chunk));

		await startCapture(capture);
		// 5 chunks of 1600 samples = 8000 samples = 500 ms
		pushSamples(8000, 0.2);

		const clip = await capture.stop();
		expect(received).toHaveLength(5);
		expect(clip.durationMs).toBe(500);
		// WAV header only (44 bytes) — no raw PCM retained
		expect(clip.blob.size).toBe(44);
		expect(track.stop).toHaveBeenCalledTimes(1);
		expect(track.listenerCount('ended')).toBe(0);
	});

	it('caps retained chunks at maxBufferedChunks while preserving full durationMs', async () => {
		const track = makeFakeTrack();
		const capture = new VoiceCapture({
			chunkMs: 100,
			maxBufferedChunks: 2,
			sampleRate: 16000,
			stream: makeFakeStream(track),
			streamingOnly: true
		});
		const received: Int16Array[] = [];
		capture.onPcm((chunk) => received.push(chunk));

		await startCapture(capture);
		pushSamples(8000, 0.2);

		const clip = await capture.stop();
		expect(received).toHaveLength(5);
		expect(clip.durationMs).toBe(500);
		// 2 chunks * 1600 samples * 2 bytes/sample + 44-byte WAV header
		expect(clip.blob.size).toBe(44 + 2 * 1600 * 2);
	});

	it('releases tracks and listeners on track ended and invokes onEnded("track_ended")', async () => {
		const track = makeFakeTrack();
		const onEnded = vi.fn();
		const capture = new VoiceCapture({
			onEnded,
			sampleRate: 16000,
			stream: makeFakeStream(track)
		});

		await startCapture(capture);
		expect(capture.state).toBe(VoiceCaptureState.RECORDING);
		expect(track.listenerCount('ended')).toBe(1);

		track.emit('ended');
		expect(capture.state).toBe(VoiceCaptureState.IDLE);
		expect(onEnded).toHaveBeenCalledWith('track_ended');
		expect(track.stop).toHaveBeenCalledTimes(1);
		expect(track.listenerCount('ended')).toBe(0);
		expect(windowListeners.get('pagehide')?.size ?? 0).toBe(0);
		expect(permissionListeners.size).toBe(0);
	});

	it('releases tracks and listeners when microphone permission is revoked', async () => {
		const track = makeFakeTrack();
		const onEnded = vi.fn();
		const capture = new VoiceCapture({
			onEnded,
			sampleRate: 16000,
			stream: makeFakeStream(track)
		});

		await startCapture(capture);
		await vi.advanceTimersByTimeAsync(0);
		expect(permissionListeners.size).toBe(1);

		permissionState = 'denied';
		for (const fn of [...permissionListeners]) fn();

		expect(capture.state).toBe(VoiceCaptureState.IDLE);
		expect(onEnded).toHaveBeenCalledWith('permission_revoked');
		expect(track.stop).toHaveBeenCalledTimes(1);
		expect(permissionListeners.size).toBe(0);
	});

	it('clears all registered listeners and stops active tracks on dispose()', async () => {
		const track = makeFakeTrack();
		const pcm = vi.fn();
		const levels = vi.fn();
		const quiet = vi.fn();
		const capture = new VoiceCapture({
			chunkMs: 100,
			sampleRate: 16000,
			stream: makeFakeStream(track)
		});
		capture.onPcm(pcm);
		capture.onLevels(levels);
		capture.onQuiet(quiet);

		await startCapture(capture);
		capture.dispose();
		pushSamples(3200, 0.3);

		expect(capture.state).toBe(VoiceCaptureState.IDLE);
		expect(track.stop).toHaveBeenCalledTimes(1);
		expect(pcm).not.toHaveBeenCalled();
	});
});
